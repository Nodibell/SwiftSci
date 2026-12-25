#if canImport(MLX) && canImport(CoreVideo) && canImport(ImageIO)
import CoreVideo
import Foundation
import ImageIO
import Testing
@testable import SwiftVision
@testable import SwiftYOLO

@Suite("YOLODetector CVPixelBuffer Ingestion (Phase 4-A)")
struct YOLOPixelBufferTests {

    private func makeBGRAPixelBuffer(width: Int, height: Int) throws -> CVPixelBuffer {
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
            kCVPixelFormatType_32BGRA,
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
                let idx = y * bytesPerRow + x * 4
                base[idx + 0] = UInt8((x * 5 + y * 3) % 256)
                base[idx + 1] = UInt8((x * 2 + y * 7) % 256)
                base[idx + 2] = UInt8((x * 11 + y * 13) % 256)
                base[idx + 3] = 255
            }
        }
        return pixelBuffer
    }

    @Test("YOLODetector.detect(pixelBuffer:) matches YOLODetector.detect(image:)")
    func yoloDetectorPixelBufferParity() async throws {
        let detector = YOLODetector(confidenceThreshold: 0.0, iouThreshold: 0.45)
        let pb = try makeBGRAPixelBuffer(width: 64, height: 48)
        let dataset = try ImageDataset(pixelBuffer: pb, orientation: .right)

        let expectedBoxes = try await detector.detect(image: dataset)
        let pixelBufferBoxes = try await detector.detect(pixelBuffer: pb, orientation: .right)

        #expect(!expectedBoxes.isEmpty)
        #expect(pixelBufferBoxes == expectedBoxes)

        let wrapped = NeuralObjectDetector(yoloDetector: detector)
        let wrappedBoxes = try await wrapped.detect(pixelBuffer: pb, orientation: .right)
        #expect(wrappedBoxes == expectedBoxes)
    }
}
#endif
