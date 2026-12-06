#if canImport(MLX)
import Foundation
import Testing
@testable import SwiftVision
@testable import SwiftYOLO

/// End-to-end parity of `YOLODetector` on real Ultralytics YOLOv8 or YOLO11 weights against Ultralytics' own pipeline.
///
/// Enabled only when `SWIFTSCI_YOLO_REFERENCE_JSON` points to a file produced by
/// `Benchmarks/Python/yolo_reference.py`; the weights are an external fixture and are never bundled.
@Suite("YOLOv8 reference parity on real weights",
       .enabled(if: ProcessInfo.processInfo.environment["SWIFTSCI_YOLO_REFERENCE_JSON"] != nil))
struct YOLOReferenceParityTests {

    struct Reference: Decodable {
        struct Detection: Decodable {
            let label: String
            let confidence: Double
            let box: [Double]
        }
        struct Image: Decodable {
            let path: String
            let detections: [Detection]
        }
        let onnx: String
        /// YOLOv8 variant of `onnx` (`n` when absent).
        let size: YOLOSize?
        /// Architecture family of `onnx` (`yolov8` when absent).
        let architecture: YOLOArchitecture?
        let confidenceThreshold: Double
        let iouThreshold: Double
        let images: [Image]
    }

    /// Reference detections at or above this confidence must be reproduced; borderline ones may differ by rounding.
    static let requiredConfidence = 0.5

    @Test("Confident reference detections are reproduced with matching class, box and score")
    func matchesUltralytics() async throws {
        let path = try #require(ProcessInfo.processInfo.environment["SWIFTSCI_YOLO_REFERENCE_JSON"])
        let reference = try JSONDecoder().decode(Reference.self, from: Data(contentsOf: URL(fileURLWithPath: path)))

        let detector = YOLODetector(
            scale: .detection(reference.size ?? .n, architecture: reference.architecture ?? .yolov8),
            confidenceThreshold: reference.confidenceThreshold,
            iouThreshold: reference.iouThreshold
        )
        try await detector.loadWeights(contentsOf: URL(fileURLWithPath: reference.onnx))

        for image in reference.images {
            let got = try await detector.detect(imageURL: URL(fileURLWithPath: image.path))
            var unmatched = got
            for expected in image.detections where expected.confidence >= Self.requiredConfidence {
                let target = BoundingBox(xMin: expected.box[0], yMin: expected.box[1],
                                         xMax: expected.box[2], yMax: expected.box[3],
                                         confidence: expected.confidence, classLabel: expected.label)
                let candidates = unmatched.enumerated().filter { $0.element.classLabel == expected.label }
                let best = candidates.max { $0.element.iou(with: target) < $1.element.iou(with: target) }
                guard let best else {
                    Issue.record("\(image.path): missing \(expected.label) @ \(expected.confidence)")
                    continue
                }
                let iou = best.element.iou(with: target)
                #expect(iou >= 0.85, "\(image.path): \(expected.label) IoU \(iou)")
                #expect(abs(best.element.confidence - expected.confidence) <= 0.05,
                        "\(image.path): \(expected.label) confidence \(best.element.confidence) vs \(expected.confidence)")
                unmatched.remove(at: best.offset)
            }
            let spurious = unmatched.filter { $0.confidence >= Self.requiredConfidence + 0.1 }
            #expect(spurious.isEmpty, "\(image.path): unexpected confident detections \(spurious)")
        }
    }
}
#endif // canImport(MLX)
