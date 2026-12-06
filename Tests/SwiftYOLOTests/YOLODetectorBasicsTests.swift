#if canImport(MLX)
import Testing
import Foundation
@testable import SwiftVision
@testable import SwiftYOLO

@Suite("YOLODetector basics")
struct YOLODetectorBasicsTests {
    @Test("Test YOLODetector detect forward pass and error handling")
    func testYOLODetectorDetect() async throws {
        let img = ImageDataset(width: 32, height: 32, channels: 3, data: Array(repeating: 0.5, count: 32 * 32 * 3))
        // Untrained weights start from the Ultralytics class prior (~0.0001), so only a zero threshold yields boxes.
        let detector = YOLODetector(confidenceThreshold: 0, iouThreshold: 0.45)
        let boxes = try await detector.detect(image: img)

        #expect(!boxes.isEmpty)
        #expect(boxes.allSatisfy { $0.confidence < 0.25 })
        #expect(try await YOLODetector(confidenceThreshold: 0.25).detect(image: img).isEmpty)

        let invalidImg = ImageDataset(width: 0, height: 0, channels: 3, data: [])
        await #expect(throws: VisionError.self) {
            _ = try await detector.detect(image: invalidImg)
        }
    }
}
#endif // canImport(MLX)
