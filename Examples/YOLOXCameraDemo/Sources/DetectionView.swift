import SwiftUI
import SwiftVision
import UIKit
import UniformTypeIdentifiers

/// Live camera & synthetic sample detection tab with bounding-box overlay, latency/thermal HUD,
/// confidence threshold slider, and security-scoped `.safetensors` detector loading.
struct DetectionView: View {
    @Bindable var store: DemoSessionStore
    @State private var captureService = CameraCaptureService()
    @State private var showWeightImporter = false
    @State private var importError: String?

    private static let safeTensorsType = UTType(filenameExtension: "safetensors") ?? .data

    var body: some View {
        NavigationStack {
            VStack(spacing: 12) {
                detectorHeader

                previewViewport
                    .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 16, style: .continuous)
                            .strokeBorder(.quaternary, lineWidth: 1)
                    )

                controlsCard
            }
            .padding()
            .navigationTitle("YOLOX Detect")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        showWeightImporter = true
                    } label: {
                        Label("Load Weights", systemImage: "folder")
                    }
                }
            }
            .fileImporter(
                isPresented: $showWeightImporter,
                allowedContentTypes: [Self.safeTensorsType, .data],
                allowsMultipleSelection: false
            ) { result in
                handleWeightImport(result)
            }
            .alert("Weight Import Error", isPresented: .init(
                get: { importError != nil },
                set: { if !$0 { importError = nil } }
            )) {
                Button("OK", role: .cancel) {}
            } message: {
                Text(importError ?? "")
            }
            .task {
                store.refreshDeviceMetrics()
                captureService.updateDetector(store.activeDetector)
                if DemoSessionStore.isSimulator {
                    await captureService.runSyntheticSample(
                        detector: store.activeDetector,
                        confidenceThreshold: store.confidenceThreshold
                    )
                } else {
                    await captureService.startCamera()
                }
            }
            .onChange(of: store.activeDetector?.classNames ?? []) { _, _ in
                captureService.updateDetector(store.activeDetector)
            }
            .onChange(of: store.confidenceThreshold) { _, newValue in
                captureService.updateDetector(store.activeDetector)
                if captureService.isShowingSyntheticSample {
                    Task {
                        await captureService.runSyntheticSample(
                            detector: store.activeDetector,
                            confidenceThreshold: newValue
                        )
                    }
                }
            }
            .onDisappear {
                captureService.stopCamera()
            }
        }
    }

    private var detectorHeader: some View {
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                Text(store.detectorSummary)
                    .font(.subheadline.weight(.semibold))
                    .lineLimit(1)
                if let detector = store.activeDetector {
                    Text("\(detector.inputWidth)×\(detector.inputHeight) · \(detector.classNames.count) classes")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                } else if let error = store.detectorInitError {
                    Text(error)
                        .font(.caption)
                        .foregroundStyle(.red)
                } else {
                    Text("3 synthetic classes · Simulator preview")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }

            Spacer()

            HStack(spacing: 6) {
                Circle()
                    .fill(store.thermalColor)
                    .frame(width: 8, height: 8)
                Text(store.thermalLabel)
                    .font(.caption.weight(.medium))
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(.quaternary.opacity(0.6), in: Capsule())
        }
    }

    private var previewViewport: some View {
        ZStack {
            Color.black.opacity(0.92)

            if captureService.isShowingSyntheticSample, let sampleImage = captureService.syntheticSampleImage {
                Image(uiImage: sampleImage)
                    .resizable()
                    .aspectRatio(contentMode: .fit)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if case .running = captureService.status {
                CameraPreviewView(session: captureService.session)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                cameraFallbackState
            }

            DetectionOverlayCanvas(
                detections: captureService.detections,
                imageSize: captureService.frameSize,
                contentMode: captureService.isShowingSyntheticSample ? .fit : .fill
            )
            .allowsHitTesting(false)

            VStack {
                hudBar
                Spacer()
                if let error = captureService.lastError {
                    Text(error)
                        .font(.caption)
                        .foregroundStyle(.white)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(.red.opacity(0.85), in: Capsule())
                        .padding(.bottom, 10)
                }
            }
            .padding(10)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var hudBar: some View {
        HStack(spacing: 8) {
            hudPill(title: "FPS", value: String(format: "%.1f", captureService.fps))
            hudPill(title: "Latency", value: String(format: "%.1f ms", captureService.inferenceMs))
            hudPill(title: "Boxes", value: "\(captureService.detections.count)")
            Spacer()
            if captureService.isShowingSyntheticSample {
                Text("SYNTHETIC")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(.blue.opacity(0.85), in: Capsule())
            }
        }
    }

    private func hudPill(title: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(.white.opacity(0.75))
            Text(value)
                .font(.caption.monospacedDigit().weight(.semibold))
                .foregroundStyle(.white)
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 5)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
        .environment(\.colorScheme, .dark)
    }

    @ViewBuilder
    private var cameraFallbackState: some View {
        VStack(spacing: 12) {
            Image(systemName: "camera.metering.unknown")
                .font(.system(size: 36))
                .foregroundStyle(.secondary)

            switch captureService.status {
            case .requestingPermission:
                Text("Requesting camera access…")
                    .font(.subheadline)
                    .foregroundStyle(.white)
            case .permissionDenied:
                Text("Camera permission is denied. Enable access in Settings or test with a synthetic frame.")
                    .font(.subheadline)
                    .foregroundStyle(.white.opacity(0.85))
                    .multilineTextAlignment(.center)
                    .padding(.horizontal)
                if let settingsURL = URL(string: UIApplication.openSettingsURLString) {
                    Link("Open Settings", destination: settingsURL)
                        .buttonStyle(.borderedProminent)
                }
            case .unavailable(let reason):
                Text(reason)
                    .font(.subheadline)
                    .foregroundStyle(.white.opacity(0.85))
                    .multilineTextAlignment(.center)
                    .padding(.horizontal)
            case .idle, .running:
                Text("Camera paused.")
                    .font(.subheadline)
                    .foregroundStyle(.white.opacity(0.85))
            }

            Button {
                Task {
                    await captureService.runSyntheticSample(
                        detector: store.activeDetector,
                        confidenceThreshold: store.confidenceThreshold
                    )
                }
            } label: {
                Label("Run Synthetic Sample", systemImage: "sparkles.rectangle.stack")
            }
            .buttonStyle(.borderedProminent)
        }
        .padding()
    }

    private var controlsCard: some View {
        VStack(spacing: 10) {
            HStack {
                Text("Confidence Threshold")
                    .font(.subheadline.weight(.medium))
                Spacer()
                Text(String(format: "%.0f%%", store.confidenceThreshold * 100))
                    .font(.subheadline.monospacedDigit().weight(.semibold))
                    .foregroundStyle(.secondary)
            }

            Slider(
                value: Binding(
                    get: { store.confidenceThreshold },
                    set: { store.updateConfidenceThreshold($0) }
                ),
                in: 0.05...0.95,
                step: 0.05
            )

            HStack(spacing: 10) {
                Button {
                    Task {
                        await captureService.runSyntheticSample(
                            detector: store.activeDetector,
                            confidenceThreshold: store.confidenceThreshold
                        )
                        store.refreshDeviceMetrics()
                    }
                } label: {
                    Label("Synthetic Frame", systemImage: "wand.and.stars")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)

                Button {
                    Task {
                        await captureService.startCamera()
                        store.refreshDeviceMetrics()
                    }
                } label: {
                    Label("Live Camera", systemImage: "video")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .disabled(DemoSessionStore.isSimulator)
            }
        }
        .padding(12)
        .background(.quaternary.opacity(0.35), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
    }

    private func handleWeightImport(_ result: Result<[URL], any Error>) {
        switch result {
        case .failure(let error):
            importError = error.localizedDescription
        case .success(let urls):
            guard let url = urls.first else { return }
            Task {
                do {
                    try await store.loadDetector(from: url)
                    captureService.updateDetector(store.activeDetector)
                } catch {
                    importError = error.localizedDescription
                }
            }
        }
    }
}

/// Renders bounding boxes and class/confidence pills mapped cleanly from `imageSize` to view space.
private struct DetectionOverlayCanvas: View {
    let detections: [BoundingBox]
    let imageSize: CGSize
    let contentMode: ContentMode

    private static let palette: [Color] = [
        .red, .blue, .green, .orange, .purple, .pink, .teal, .yellow,
    ]

    var body: some View {
        GeometryReader { geometry in
            let viewSize = geometry.size
            let transform = imageToViewTransform(imageSize: imageSize, viewSize: viewSize, contentMode: contentMode)

            Canvas { context, _ in
                for box in detections {
                    let rect = CGRect(
                        x: transform.offsetX + box.xMin * transform.scale,
                        y: transform.offsetY + box.yMin * transform.scale,
                        width: max(2, (box.xMax - box.xMin) * transform.scale),
                        height: max(2, (box.yMax - box.yMin) * transform.scale)
                    )
                    let color = Self.color(for: box.classLabel)

                    let boxPath = Path(roundedRect: rect, cornerRadius: 4)
                    context.stroke(boxPath, with: .color(color), lineWidth: 2.5)

                    let labelText = "\(box.classLabel) \(Int((box.confidence * 100).rounded()))%"
                    let resolved = context.resolve(
                        Text(labelText)
                            .font(.caption2.weight(.bold))
                            .foregroundStyle(.white)
                    )
                    let textSize = resolved.measure(in: viewSize)
                    let badgeWidth = textSize.width + 10
                    let badgeHeight = textSize.height + 4
                    let badgeY = max(2, rect.minY - badgeHeight - 2)
                    let badgeRect = CGRect(x: rect.minX, y: badgeY, width: badgeWidth, height: badgeHeight)
                    context.fill(
                        Path(roundedRect: badgeRect, cornerRadius: 4),
                        with: .color(color.opacity(0.92))
                    )
                    context.draw(
                        resolved,
                        at: CGPoint(x: badgeRect.minX + 5, y: badgeRect.minY + 2),
                        anchor: .topLeading
                    )
                }
            }
        }
    }

    private func imageToViewTransform(
        imageSize: CGSize,
        viewSize: CGSize,
        contentMode: ContentMode
    ) -> (scale: CGFloat, offsetX: CGFloat, offsetY: CGFloat) {
        guard imageSize.width > 0, imageSize.height > 0, viewSize.width > 0, viewSize.height > 0 else {
            return (1, 0, 0)
        }
        let scaleX = viewSize.width / imageSize.width
        let scaleY = viewSize.height / imageSize.height
        let scale = contentMode == .fit ? min(scaleX, scaleY) : max(scaleX, scaleY)
        let drawWidth = imageSize.width * scale
        let drawHeight = imageSize.height * scale
        let offsetX = (viewSize.width - drawWidth) / 2.0
        let offsetY = (viewSize.height - drawHeight) / 2.0
        return (scale, offsetX, offsetY)
    }

    private static func color(for label: String) -> Color {
        let hash = label.unicodeScalars.reduce(0) { ($0 &* 31) &+ Int($1.value) }
        return palette[abs(hash) % palette.count]
    }
}
