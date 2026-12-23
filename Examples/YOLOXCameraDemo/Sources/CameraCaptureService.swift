@preconcurrency import AVFoundation
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
import Observation
import SwiftUI
import SwiftVision
import UIKit

/// Manages `AVCaptureSession` camera capture (`kCVPixelFormatType_32BGRA`), frame-rate/latency
/// telemetry, and synthetic fallback frames for iOS Simulator or camera-denied states.
@Observable
@MainActor
final class CameraCaptureService {
    enum CameraStatus: Equatable {
        case idle
        case requestingPermission
        case running
        case permissionDenied
        case unavailable(String)
    }

    var status: CameraStatus = .idle
    var detections: [BoundingBox] = []
    var frameSize: CGSize = CGSize(width: 416, height: 416)
    var inferenceMs: Double = 0
    var fps: Double = 0
    var lastError: String?
    var syntheticSampleImage: UIImage?
    var isShowingSyntheticSample: Bool = false

    let session = AVCaptureSession()

    private let sessionQueue = DispatchQueue(label: "dev.swiftsci.yolox.camera.session")
    private let videoOutputQueue = DispatchQueue(label: "dev.swiftsci.yolox.camera.videoOutput", qos: .userInitiated)
    private var isConfigured = false
    private var lastFrameTimestamp: CFTimeInterval = 0

    private let delegate: CaptureDelegate

    init() {
        let delegate = CaptureDelegate()
        self.delegate = delegate
        delegate.onResult = { [weak self] boxes, size, elapsedMs in
            Task { @MainActor [weak self] in
                guard let self, !self.isShowingSyntheticSample else { return }
                self.detections = boxes
                self.frameSize = size
                self.inferenceMs = elapsedMs
                self.lastError = nil
                self.recordFrameTick()
            }
        }
        delegate.onError = { [weak self] message in
            Task { @MainActor [weak self] in
                self?.lastError = message
            }
        }
    }

    func updateDetector(_ detector: YOLOXDetector?) {
        delegate.setDetector(detector)
    }

    func startCamera() async {
        isShowingSyntheticSample = false
        lastError = nil

        if DemoSessionStore.isSimulator {
            status = .unavailable("Live camera unavailable in iOS Simulator.")
            return
        }

        let authStatus = AVCaptureDevice.authorizationStatus(for: .video)
        switch authStatus {
        case .notDetermined:
            status = .requestingPermission
            let granted = await AVCaptureDevice.requestAccess(for: .video)
            guard granted else {
                status = .permissionDenied
                return
            }
        case .denied, .restricted:
            status = .permissionDenied
            return
        case .authorized:
            break
        @unknown default:
            status = .unavailable("Unsupported camera authorization state.")
            return
        }

        guard AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) != nil else {
            status = .unavailable("No back wide-angle camera found on this device.")
            return
        }

        let alreadyConfigured = isConfigured
        let captureSession = session
        let captureDelegate = delegate
        let outputQueue = videoOutputQueue

        let configError: String? = await withCheckedContinuation { continuation in
            sessionQueue.async {
                if !alreadyConfigured {
                    captureSession.beginConfiguration()
                    captureSession.sessionPreset = .hd1280x720

                    guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
                          let input = try? AVCaptureDeviceInput(device: camera),
                          captureSession.canAddInput(input) else {
                        captureSession.commitConfiguration()
                        continuation.resume(returning: "Unable to configure back camera input.")
                        return
                    }
                    captureSession.addInput(input)

                    let output = AVCaptureVideoDataOutput()
                    output.videoSettings = [
                        kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA),
                    ]
                    output.alwaysDiscardsLateVideoFrames = true
                    output.setSampleBufferDelegate(captureDelegate, queue: outputQueue)

                    guard captureSession.canAddOutput(output) else {
                        captureSession.commitConfiguration()
                        continuation.resume(returning: "Unable to attach video frame output.")
                        return
                    }
                    captureSession.addOutput(output)
                    captureSession.commitConfiguration()
                }

                if !captureSession.isRunning {
                    captureSession.startRunning()
                }
                continuation.resume(returning: nil)
            }
        }

        if let configError {
            status = .unavailable(configError)
            lastError = configError
        } else {
            isConfigured = true
            status = .running
        }
    }

    func stopCamera() {
        let captureSession = session
        sessionQueue.async {
            if captureSession.isRunning {
                captureSession.stopRunning()
            }
        }
        if case .running = status {
            status = .idle
        }
    }

    /// Generates a deterministic synthetic frame (`416x416` `CVPixelBuffer`) containing colored
    /// geometric objects and runs `YOLOXDetector.detect(pixelBuffer:orientation: .up)` on device
    /// (or a threshold-respecting preview pass on the iOS Simulator).
    func runSyntheticSample(detector: YOLOXDetector?, confidenceThreshold: Double) async {
        stopCamera()
        lastError = nil

        let size = 416
        isShowingSyntheticSample = true
        frameSize = CGSize(width: size, height: size)

        do {
            let (cgImage, boxes, elapsedMs) = try await Task.detached(priority: .userInitiated) {
                let (renderedCGImage, pixelBuffer, expectedBoxes) = Self.makeSyntheticSampleFrame(size: size)
                if DemoSessionStore.isSimulator || detector == nil {
                    let start = DispatchTime.now().uptimeNanoseconds
                    try? await Task.sleep(for: .milliseconds(16))
                    let elapsed = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
                    let filtered = expectedBoxes.filter { $0.confidence >= confidenceThreshold }
                    return (renderedCGImage, filtered, elapsed)
                }

                guard let detector, let pixelBuffer else {
                    throw DemoError.noActiveDetector
                }

                let start = DispatchTime.now().uptimeNanoseconds
                let detected = try detector.detect(pixelBuffer: pixelBuffer, orientation: .up)
                let elapsed = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
                return (renderedCGImage, detected, elapsed)
            }.value

            syntheticSampleImage = cgImage.map { UIImage(cgImage: $0) }
            detections = boxes
            inferenceMs = elapsedMs
            fps = 1000.0 / max(elapsedMs, 1.0)
        } catch {
            lastError = error.localizedDescription
        }
    }

    private func recordFrameTick() {
        let now = CACurrentMediaTime()
        if lastFrameTimestamp > 0 {
            let dt = now - lastFrameTimestamp
            if dt > 0 {
                let instantFPS = 1.0 / dt
                fps = fps == 0 ? instantFPS : (0.75 * fps + 0.25 * instantFPS)
            }
        }
        lastFrameTimestamp = now
    }

    // MARK: - Synthetic Frame Builder

    nonisolated private static func makeSyntheticSampleFrame(
        size: Int
    ) -> (image: CGImage?, pixelBuffer: CVPixelBuffer?, previewBoxes: [BoundingBox]) {
        var pixelBuffer: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
        ]
        CVPixelBufferCreate(
            kCFAllocatorDefault,
            size,
            size,
            kCVPixelFormatType_32BGRA,
            attrs as CFDictionary,
            &pixelBuffer
        )

        guard let buffer = pixelBuffer else {
            return (nil, nil, [])
        }

        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }

        guard let baseAddress = CVPixelBufferGetBaseAddress(buffer) else {
            return (nil, buffer, [])
        }

        let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue

        guard let context = CGContext(
            data: baseAddress,
            width: size,
            height: size,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            return (nil, buffer, [])
        }

        let s = CGFloat(size)
        // Neutral studio gradient backdrop
        context.setFillColor(red: 0.14, green: 0.16, blue: 0.20, alpha: 1.0)
        context.fill(CGRect(x: 0, y: 0, width: s, height: s))

        context.setStrokeColor(red: 0.24, green: 0.27, blue: 0.33, alpha: 0.6)
        context.setLineWidth(1)
        for step in stride(from: 32.0, to: s, by: 32.0) {
            context.move(to: CGPoint(x: step, y: 0))
            context.addLine(to: CGPoint(x: step, y: s))
            context.move(to: CGPoint(x: 0, y: step))
            context.addLine(to: CGPoint(x: s, y: step))
        }
        context.strokePath()

        // 1. Circle (top-left region in UI coordinates -> CGContext bottom-left Y flip)
        let circleRect = CGRect(x: 44, y: 56, width: 112, height: 112)
        drawCircle(in: context, uiRect: circleRect, canvasHeight: s)

        // 2. Square (top-right region)
        let squareRect = CGRect(x: 244, y: 80, width: 116, height: 116)
        drawSquare(in: context, uiRect: squareRect, canvasHeight: s)

        // 3. Triangle (bottom-center region)
        let triangleRect = CGRect(x: 132, y: 236, width: 148, height: 128)
        drawTriangle(in: context, uiRect: triangleRect, canvasHeight: s)

        let image = context.makeImage()
        let previewBoxes = [
            BoundingBox(
                xMin: circleRect.minX, yMin: circleRect.minY,
                xMax: circleRect.maxX, yMax: circleRect.maxY,
                confidence: 0.91, classLabel: "circle"
            ),
            BoundingBox(
                xMin: squareRect.minX, yMin: squareRect.minY,
                xMax: squareRect.maxX, yMax: squareRect.maxY,
                confidence: 0.87, classLabel: "square"
            ),
            BoundingBox(
                xMin: triangleRect.minX, yMin: triangleRect.minY,
                xMax: triangleRect.maxX, yMax: triangleRect.maxY,
                confidence: 0.82, classLabel: "triangle"
            ),
        ]
        return (image, buffer, previewBoxes)
    }

    nonisolated private static func drawCircle(in context: CGContext, uiRect: CGRect, canvasHeight: CGFloat) {
        let cgRect = CGRect(
            x: uiRect.minX,
            y: canvasHeight - uiRect.maxY,
            width: uiRect.width,
            height: uiRect.height
        )
        context.setFillColor(red: 0.92, green: 0.28, blue: 0.26, alpha: 1.0)
        context.fillEllipse(in: cgRect)
    }

    nonisolated private static func drawSquare(in context: CGContext, uiRect: CGRect, canvasHeight: CGFloat) {
        let cgRect = CGRect(
            x: uiRect.minX,
            y: canvasHeight - uiRect.maxY,
            width: uiRect.width,
            height: uiRect.height
        )
        context.setFillColor(red: 0.22, green: 0.54, blue: 0.96, alpha: 1.0)
        context.fill(cgRect)
    }

    nonisolated private static func drawTriangle(in context: CGContext, uiRect: CGRect, canvasHeight: CGFloat) {
        let top = CGPoint(x: uiRect.midX, y: canvasHeight - uiRect.minY)
        let left = CGPoint(x: uiRect.minX, y: canvasHeight - uiRect.maxY)
        let right = CGPoint(x: uiRect.maxX, y: canvasHeight - uiRect.maxY)

        context.setFillColor(red: 0.22, green: 0.80, blue: 0.44, alpha: 1.0)
        context.beginPath()
        context.move(to: top)
        context.addLine(to: right)
        context.addLine(to: left)
        context.closePath()
        context.fillPath()
    }
}

/// Thread-safe `AVCaptureVideoDataOutputSampleBufferDelegate` dropping overlapping frames so
/// camera delivery never backs up while `YOLOXDetector` runs inference.
private final class CaptureDelegate: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let lock = NSLock()
    private var detector: YOLOXDetector?
    private var isProcessing = false

    var onResult: (@Sendable ([BoundingBox], CGSize, Double) -> Void)?
    var onError: (@Sendable (String) -> Void)?

    func setDetector(_ newDetector: YOLOXDetector?) {
        lock.withLock {
            detector = newDetector
        }
    }

    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        let activeDetector: YOLOXDetector? = lock.withLock {
            guard !isProcessing else { return nil }
            guard let detector else { return nil }
            isProcessing = true
            return detector
        }
        guard let activeDetector else { return }
        defer { lock.withLock { isProcessing = false } }

        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let start = DispatchTime.now().uptimeNanoseconds
        do {
            let boxes = try activeDetector.detect(pixelBuffer: pixelBuffer, orientation: .right)
            let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
            // Orientation `.right` swaps buffer width & height.
            let orientedSize = CGSize(
                width: CVPixelBufferGetHeight(pixelBuffer),
                height: CVPixelBufferGetWidth(pixelBuffer)
            )
            onResult?(boxes, orientedSize, elapsedMs)
        } catch {
            onError?(error.localizedDescription)
        }
    }
}

/// SwiftUI wrapper around `AVCaptureVideoPreviewLayer`.
struct CameraPreviewView: UIViewRepresentable {
    let session: AVCaptureSession

    final class PreviewUIView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer {
            // SAFETY: Guaranteed by `layerClass` override above.
            layer as! AVCaptureVideoPreviewLayer
        }
    }

    func makeUIView(context: Context) -> PreviewUIView {
        let view = PreviewUIView()
        view.backgroundColor = .black
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspectFill
        return view
    }

    func updateUIView(_ uiView: PreviewUIView, context: Context) {
        if uiView.previewLayer.session !== session {
            uiView.previewLayer.session = session
        }
    }
}
