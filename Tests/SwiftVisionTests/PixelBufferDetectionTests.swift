#if canImport(CoreVideo) && canImport(ImageIO)
import CoreVideo
import Foundation
import ImageIO
import Testing
@testable import SwiftVision
#if canImport(MLX)
import MLX
import SwiftSafeTensors
#endif

@Suite("CVPixelBuffer Ingestion & Detection (Phase 4-A)")
struct PixelBufferDetectionTests {

    // MARK: - Helpers

    private static let register32RGBAIfNeeded: Void = {
        if CVPixelFormatDescriptionCreateWithPixelFormatType(kCFAllocatorDefault, kCVPixelFormatType_32RGBA) == nil {
            let description: [CFString: Any] = [
                kCVPixelFormatName: "32RGBA" as CFString,
                kCVPixelFormatConstant: kCVPixelFormatType_32RGBA,
                kCVPixelFormatBitsPerBlock: 32,
                kCVPixelFormatBlockWidth: 1,
                kCVPixelFormatBlockHeight: 1,
                kCVPixelFormatContainsAlpha: true,
                kCVPixelFormatContainsRGB: true,
            ]
            CVPixelFormatDescriptionRegisterDescriptionWithPixelFormatType(
                description as CFDictionary,
                kCVPixelFormatType_32RGBA
            )
        }
    }()

    private func make32BitPixelBuffer(
        width: Int,
        height: Int,
        pixelFormat: OSType,
        extraRowPaddingBytes: Int = 0,
        pixelProvider: (_ x: Int, _ y: Int) -> (r: UInt8, g: UInt8, b: UInt8, a: UInt8)
    ) throws -> CVPixelBuffer {
        if pixelFormat == kCVPixelFormatType_32RGBA {
            _ = Self.register32RGBAIfNeeded
        }
        if extraRowPaddingBytes > 0 {
            let bytesPerRow = width * 4 + extraRowPaddingBytes
            let totalBytes = bytesPerRow * height
            let buffer = UnsafeMutablePointer<UInt8>.allocate(capacity: totalBytes)
            buffer.initialize(repeating: 0xA5, count: totalBytes)

            for y in 0..<height {
                for x in 0..<width {
                    let (r, g, b, a) = pixelProvider(x, y)
                    let idx = y * bytesPerRow + x * 4
                    if pixelFormat == kCVPixelFormatType_32BGRA {
                        buffer[idx + 0] = b
                        buffer[idx + 1] = g
                        buffer[idx + 2] = r
                        buffer[idx + 3] = a
                    } else {
                        buffer[idx + 0] = r
                        buffer[idx + 1] = g
                        buffer[idx + 2] = b
                        buffer[idx + 3] = a
                    }
                }
            }

            var pixelBuffer: CVPixelBuffer?
            let status = CVPixelBufferCreateWithBytes(
                kCFAllocatorDefault,
                width,
                height,
                pixelFormat,
                buffer,
                bytesPerRow,
                { releaseRefCon, _ in
                    releaseRefCon?.assumingMemoryBound(to: UInt8.self).deallocate()
                },
                buffer,
                nil,
                &pixelBuffer
            )
            if status != kCVReturnSuccess {
                buffer.deallocate()
            }
            #expect(status == kCVReturnSuccess)
            return try #require(pixelBuffer)
        }

        var pixelBufferOpt: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
        ]
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            pixelFormat,
            attrs as CFDictionary,
            &pixelBufferOpt
        )
        #expect(status == kCVReturnSuccess)
        let pixelBuffer = try #require(pixelBufferOpt)

        CVPixelBufferLockBaseAddress(pixelBuffer, [])
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }

        let base = try #require(CVPixelBufferGetBaseAddress(pixelBuffer)).assumingMemoryBound(to: UInt8.self)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        for y in 0..<height {
            for x in 0..<width {
                let (r, g, b, a) = pixelProvider(x, y)
                let idx = y * bytesPerRow + x * 4
                if pixelFormat == kCVPixelFormatType_32BGRA {
                    base[idx + 0] = b
                    base[idx + 1] = g
                    base[idx + 2] = r
                    base[idx + 3] = a
                } else {
                    base[idx + 0] = r
                    base[idx + 1] = g
                    base[idx + 2] = b
                    base[idx + 3] = a
                }
            }
        }
        return pixelBuffer
    }

    private func makeNV12FullRangePixelBuffer(
        width: Int,
        height: Int,
        yValue: (_ x: Int, _ y: Int) -> UInt8,
        cb: UInt8 = 128,
        cr: UInt8 = 128
    ) throws -> CVPixelBuffer {
        var pixelBufferOpt: CVPixelBuffer?
        let attrs: [CFString: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
        ]
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
            attrs as CFDictionary,
            &pixelBufferOpt
        )
        #expect(status == kCVReturnSuccess)
        let pixelBuffer = try #require(pixelBufferOpt)

        CVPixelBufferLockBaseAddress(pixelBuffer, [])
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }

        let yBase = try #require(CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0)).assumingMemoryBound(to: UInt8.self)
        let yBpr = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0)
        for y in 0..<height {
            for x in 0..<width {
                yBase[y * yBpr + x] = yValue(x, y)
            }
        }

        let uvBase = try #require(CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 1)).assumingMemoryBound(to: UInt8.self)
        let uvBpr = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 1)
        for y in 0..<(height / 2) {
            for x in 0..<(width / 2) {
                uvBase[y * uvBpr + x * 2 + 0] = cb
                uvBase[y * uvBpr + x * 2 + 1] = cr
            }
        }
        return pixelBuffer
    }

    // MARK: - ImageDataset CVPixelBuffer Conversion Tests

    @Test("ImageDataset(pixelBuffer:) accurately decodes 32BGRA and 32RGBA with non-trivial bytesPerRow padding")
    func decodes32BitFormatsWithStridePadding() throws {
        let width = 5
        let height = 3
        let pixelAt: (Int, Int) -> (r: UInt8, g: UInt8, b: UInt8, a: UInt8) = { x, y in
            (UInt8(20 + x * 40), UInt8(30 + y * 70), UInt8(210 - x * 25 - y * 15), 255)
        }

        let bgra = try make32BitPixelBuffer(
            width: width,
            height: height,
            pixelFormat: kCVPixelFormatType_32BGRA,
            extraRowPaddingBytes: 29,
            pixelProvider: pixelAt
        )
        let rgba = try make32BitPixelBuffer(
            width: width,
            height: height,
            pixelFormat: kCVPixelFormatType_32RGBA,
            extraRowPaddingBytes: 37,
            pixelProvider: pixelAt
        )

        #expect(CVPixelBufferGetBytesPerRow(bgra) == width * 4 + 29)
        #expect(CVPixelBufferGetBytesPerRow(rgba) == width * 4 + 37)

        let bgraDataset = try ImageDataset(pixelBuffer: bgra)
        let rgbaDataset = try ImageDataset.from(pixelBuffer: rgba)

        #expect(bgraDataset.width == width)
        #expect(bgraDataset.height == height)
        #expect(bgraDataset.channels == 3)
        #expect(rgbaDataset.width == width)
        #expect(rgbaDataset.height == height)
        #expect(rgbaDataset.channels == 3)

        let plane = width * height
        for y in 0..<height {
            for x in 0..<width {
                let p = y * width + x
                let (r, g, b, _) = pixelAt(x, y)
                let expectedR = Double(r) / 255.0
                let expectedG = Double(g) / 255.0
                let expectedB = Double(b) / 255.0

                #expect(abs(bgraDataset.data[p] - expectedR) < 1e-12)
                #expect(abs(bgraDataset.data[plane + p] - expectedG) < 1e-12)
                #expect(abs(bgraDataset.data[2 * plane + p] - expectedB) < 1e-12)

                #expect(abs(rgbaDataset.data[p] - expectedR) < 1e-12)
                #expect(abs(rgbaDataset.data[plane + p] - expectedG) < 1e-12)
                #expect(abs(rgbaDataset.data[2 * plane + p] - expectedB) < 1e-12)
            }
        }
    }

    @Test("ImageDataset(pixelBuffer:orientation:) swaps dimensions for .right and rotates 180 degrees for .down")
    func orientationTransforms() throws {
        let width = 4
        let height = 2
        let pixelAt: (Int, Int) -> (r: UInt8, g: UInt8, b: UInt8, a: UInt8) = { x, y in
            (UInt8((x + 1) * 50), UInt8((y + 1) * 100), UInt8(x * 20 + y * 40), 255)
        }

        let pb = try make32BitPixelBuffer(
            width: width,
            height: height,
            pixelFormat: kCVPixelFormatType_32BGRA,
            extraRowPaddingBytes: 16,
            pixelProvider: pixelAt
        )

        // .right (90 deg CW): 4x2 -> 2x4; dst(0, 0) comes from src(0, height - 1) = src(0, 1)
        let right = try ImageDataset(pixelBuffer: pb, orientation: .right)
        #expect(right.width == height)
        #expect(right.height == width)
        let rightPlane = right.width * right.height
        for dstY in 0..<right.height {
            for dstX in 0..<right.width {
                let expected = pixelAt(dstY, height - 1 - dstX)
                let p = dstY * right.width + dstX
                #expect(abs(right.data[p] - Double(expected.r) / 255.0) < 1e-12)
                #expect(abs(right.data[rightPlane + p] - Double(expected.g) / 255.0) < 1e-12)
                #expect(abs(right.data[2 * rightPlane + p] - Double(expected.b) / 255.0) < 1e-12)
            }
        }

        // .down (180 deg): 4x2 -> 4x2; dst(0, 0) comes from src(width - 1, height - 1)
        let down = try ImageDataset(pixelBuffer: pb, orientation: .down)
        #expect(down.width == width)
        #expect(down.height == height)
        let downPlane = down.width * down.height
        for dstY in 0..<down.height {
            for dstX in 0..<down.width {
                let expected = pixelAt(width - 1 - dstX, height - 1 - dstY)
                let p = dstY * down.width + dstX
                #expect(abs(down.data[p] - Double(expected.r) / 255.0) < 1e-12)
                #expect(abs(down.data[downPlane + p] - Double(expected.g) / 255.0) < 1e-12)
                #expect(abs(down.data[2 * downPlane + p] - Double(expected.b) / 255.0) < 1e-12)
            }
        }
    }

    @Test("ImageDataset(pixelBuffer:) converts NV12 (420YpCbCr8BiPlanarFullRange) and respects orientation")
    func decodesNV12BiPlanarFullRange() throws {
        // Left half bright (Y=235), right half dark (Y=20), neutral chroma (Cb=128, Cr=128)
        let nv12 = try makeNV12FullRangePixelBuffer(width: 8, height: 4) { x, _ in
            x < 4 ? 235 : 20
        }

        let up = try ImageDataset(pixelBuffer: nv12, orientation: .up)
        #expect(up.width == 8)
        #expect(up.height == 4)
        #expect(up.channels == 3)
        let plane = up.width * up.height
        // Top-left (x=0, y=0) is bright; top-right (x=7, y=0) is dark
        #expect(up.data[0] > 0.85)
        #expect(up.data[plane + 0] > 0.85)
        #expect(up.data[2 * plane + 0] > 0.85)
        #expect(up.data[7] < 0.15)
        #expect(up.data[plane + 7] < 0.15)
        #expect(up.data[2 * plane + 7] < 0.15)

        // Rotated .right: 8x4 becomes 4x8; top half (y < 4) is bright, bottom half (y >= 4) is dark
        let right = try ImageDataset(pixelBuffer: nv12, orientation: .right)
        #expect(right.width == 4)
        #expect(right.height == 8)
        #expect(right.data[0] > 0.85)
        #expect(right.data[7 * right.width] < 0.15)
    }

    // MARK: - Detector Parity Tests

    #if canImport(MLX)
    @Test("YOLOXDetector.detect(pixelBuffer:) matches YOLOXDetector.detect(image:) on identical pixels")
    func yoloxPixelBufferParity() throws {
        let directory = try #require(Bundle.module.url(forResource: "Fixtures", withExtension: nil))
        let model = YOLOXModel(configuration: .init(depth: 0.33, width: 0.0625, numClasses: 3))
        try model.loadWeights(SafeTensorsFile(contentsOf: directory.appendingPathComponent(
            "yolox-tiny-random.weights.safetensors")))

        let detector = try YOLOXDetector(
            model: model,
            classNames: ["a", "b", "c"],
            inputWidth: 96,
            inputHeight: 64,
            confidenceThreshold: 0.0,
            iouThreshold: 0.5
        )

        let width = 120
        let height = 80
        let pixelAt: (Int, Int) -> (r: UInt8, g: UInt8, b: UInt8, a: UInt8) = { x, y in
            (
                UInt8((x * 3 + y * 5) % 256),
                UInt8((x * 3 + y * 5 + 50) % 256),
                UInt8((x * 3 + y * 5 + 100) % 256),
                255
            )
        }
        let pb = try make32BitPixelBuffer(
            width: width,
            height: height,
            pixelFormat: kCVPixelFormatType_32BGRA,
            extraRowPaddingBytes: 24,
            pixelProvider: pixelAt
        )
        let image = try ImageDataset(pixelBuffer: pb)

        let expectedBoxes = try detector.detect(image: image)
        let pixelBufferBoxes = try detector.detect(pixelBuffer: pb)

        #expect(!expectedBoxes.isEmpty)
        #expect(pixelBufferBoxes.count == expectedBoxes.count)
        for (a, b) in zip(expectedBoxes, pixelBufferBoxes) {
            #expect(a.classLabel == b.classLabel)
            #expect(abs(a.confidence - b.confidence) < 1e-6)
            #expect(abs(a.xMin - b.xMin) < 1e-6)
            #expect(abs(a.yMin - b.yMin) < 1e-6)
            #expect(abs(a.xMax - b.xMax) < 1e-6)
            #expect(abs(a.yMax - b.yMax) < 1e-6)
        }
    }
    #endif

    @Test("NeuralObjectDetector.detect(pixelBuffer:) executes cleanly for systemVision and model engines")
    func neuralObjectDetectorPixelBufferExecution() async throws {
        let pb = try makeNV12FullRangePixelBuffer(width: 64, height: 64) { x, y in
            UInt8((x * 4 + y * 2) % 256)
        }

        let visionDetector = NeuralObjectDetector(engine: .systemVision, confidenceThreshold: 0.25)
        let visionBoxes = try await visionDetector.detect(pixelBuffer: pb, orientation: .up)
        #expect(visionBoxes.allSatisfy { $0.confidence >= 0.25 })

        let filtered = try await visionDetector.detect(pixelBuffer: pb, orientation: .right, targetClasses: [])
        #expect(filtered.isEmpty)

        #if canImport(MLX)
        let directory = try #require(Bundle.module.url(forResource: "Fixtures", withExtension: nil))
        let model = YOLOXModel(configuration: .init(depth: 0.33, width: 0.0625, numClasses: 3))
        try model.loadWeights(SafeTensorsFile(contentsOf: directory.appendingPathComponent(
            "yolox-tiny-random.weights.safetensors")))
        let yolox = try YOLOXDetector(
            model: model,
            classNames: ["a", "b", "c"],
            inputWidth: 96,
            inputHeight: 64,
            confidenceThreshold: 0.0,
            iouThreshold: 0.5
        )
        let neuralYOLOX = NeuralObjectDetector(yoloxDetector: yolox)
        let bgra = try make32BitPixelBuffer(width: 80, height: 60, pixelFormat: kCVPixelFormatType_32BGRA) { x, y in
            (UInt8((x * 7) % 256), UInt8((y * 9) % 256), 128, 255)
        }
        let directBoxes = try yolox.detect(pixelBuffer: bgra, orientation: .down)
        let neuralBoxes = try await neuralYOLOX.detect(pixelBuffer: bgra, orientation: .down)
        #expect(neuralBoxes == directBoxes)

        let onlyClassA = try await neuralYOLOX.detect(pixelBuffer: bgra, orientation: .down, targetClasses: ["a"])
        #expect(onlyClassA.allSatisfy { $0.classLabel == "a" })
        #endif
    }
}
#endif
