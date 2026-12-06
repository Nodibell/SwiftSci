#if canImport(MLX)
import Testing
import Foundation
import MLX
@testable import SwiftVision
@testable import SwiftYOLO

@Suite("NeuralObjectDetector with YOLODetector")
struct YOLONeuralObjectDetectorTests {
    @Test("NeuralObjectDetector(yoloDetector:) preserves custom confidence and IoU thresholds")
    func testNeuralObjectDetectorPreservesYOLOThresholds() {
        let yolo = YOLODetector(confidenceThreshold: 0.73, iouThreshold: 0.31)
        let detector = NeuralObjectDetector(yoloDetector: yolo)
        #expect(abs(detector.confidenceThreshold - 0.73) < 1e-9)
        #expect(abs(detector.iouThreshold - 0.31) < 1e-9)
    }

    @Test("NeuralObjectDetector(yoloDetector:).evaluate achieves positive IoU against YOLOAnnotationParser on 640x360 image")
    func testNeuralObjectDetectorEvaluatePositiveIoU() async throws {
        var weights: [String: MLXArray] = [:]
        weights["model.22.cv3.0.2.weight"] = MLXArray.zeros([1, 1, 1, 64])
        weights["model.22.cv3.0.2.bias"] = MLXArray([-10.0] as [Float])
        weights["model.22.cv3.1.2.weight"] = MLXArray.zeros([1, 1, 1, 64])
        weights["model.22.cv3.1.2.bias"] = MLXArray([-10.0] as [Float])
        weights["model.22.cv3.2.2.weight"] = MLXArray.zeros([1, 1, 1, 64])
        weights["model.22.cv3.2.2.bias"] = MLXArray([5.0] as [Float])
        weights["model.22.cv2.2.2.weight"] = MLXArray.zeros([64, 1, 1, 64])
        var boxBias = [Float](repeating: -20.0, count: 64)
        for side in 0..<4 {
            boxBias[side * 16 + 10] = 20.0 // bin 10 -> distance 320px at P5 stride 32
        }
        weights["model.22.cv2.2.2.bias"] = MLXArray(boxBias)

        let yolo = YOLODetector(confidenceThreshold: 0.5, iouThreshold: 0.45, classLabels: ["target"])
        await yolo.loadWeights(YOLOWeightLoader(weights: weights))
        let detector = NeuralObjectDetector(yoloDetector: yolo)

        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("yolo_pos_iou_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let imgDataset = ImageDataset(width: 640, height: 360, channels: 3, data: [Double](repeating: 0.5, count: 640 * 360 * 3))
        let imgURL = tempDir.appendingPathComponent("sample.png")
        let pngData = try #require(imgDataset.toPNGData())
        try pngData.write(to: imgURL)

        // Anchor (0, 0) at stride 32 with dist=320 yields raw [-304, -304, 336, 336]
        // Un-letterboxed on 640x360 (padY=140): [0.0, 0.0, 336/640=0.525, (336-140)/360=0.544444]
        let gtBoxes = YOLOAnnotationParser.parse(
            text: "0 0.2625 0.272222 0.525 0.544444",
            classLabels: ["target"]
        )
        #expect(gtBoxes.count == 1)

        let metrics = try await detector.evaluate(dataset: [(imageURL: imgURL, groundTruth: gtBoxes)])
        #expect(metrics.meanIoU > 0.5)
        #expect(metrics.map50 > 0.0)
    }
}
#endif // canImport(MLX)
