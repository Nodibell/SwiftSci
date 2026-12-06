import Testing
import Foundation
@testable import SwiftVision

@Suite("SwiftVision Tests (Phase 4)")
struct SwiftVisionTests {
    @Test("Test Vision Metrics calculation")
    func testVisionMetrics() {
        let pred: [[Double]] = [[1, 0], [1, 1]]
        let truth: [[Double]] = [[1, 0], [0, 1]]

        let dice = VisionMetrics.diceCoefficient(predicted: pred, groundTruth: truth)
        let iou = VisionMetrics.iouScore(predicted: pred, groundTruth: truth)

        #expect(dice > 0.0)
        #expect(iou > 0.0)

        // Edge case: empty input
        #expect(VisionMetrics.diceCoefficient(predicted: [], groundTruth: []) == 0.0)
        #expect(VisionMetrics.iouScore(predicted: [], groundTruth: []) == 0.0)
    }

    @Test("Test BoundingBox IoU and NMS")
    func testBoundingBoxIoU() {
        let box1 = BoundingBox(xMin: 0, yMin: 0, xMax: 10, yMax: 10, confidence: 0.9, classLabel: "cat")
        let box2 = BoundingBox(xMin: 5, yMin: 0, xMax: 15, yMax: 10, confidence: 0.8, classLabel: "cat")

        let iou = box1.iou(with: box2)
        #expect(iou > 0.0)

        let nms = NonMaximumSuppression.apply([box1, box2], iouThreshold: 0.45)
        #expect(nms.count == 2) // IoU 1/3 is below the 0.45 threshold, so both boxes stay
    }

    #if canImport(MLX)
    @Test("Test UNetSegmentation Model predict forward pass and error handling")
    func testUNetModelPredict() async throws {
        let img = ImageDataset(width: 8, height: 8, channels: 1, data: Array(repeating: 0.8, count: 64))
        let unet = UNetSegmentationModel(inputChannels: 1, numClasses: 2)
        let mask = try await unet.predict(image: img)

        #expect(mask.count == 8)
        #expect(mask[0].count == 8)
        #expect(mask[0][0] >= 0.0 && mask[0][0] <= 1.0)

        let invalidImg = ImageDataset(width: 0, height: 0, channels: 1, data: [])
        await #expect(throws: VisionError.self) {
            _ = try await unet.predict(image: invalidImg)
        }
    }
    #endif

}
