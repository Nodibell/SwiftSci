#if canImport(MLX)
import Foundation
import Testing
@testable import SwiftVision
@testable import SwiftYOLO

/// End-to-end parity of `YOLOClassifier` on real Ultralytics YOLOv8 or YOLO11 `-cls` weights against Ultralytics' own pipeline.
///
/// Enabled only when `SWIFTSCI_YOLO_CLS_REFERENCE_JSON` points to a file produced by
/// `Benchmarks/Python/yolo_reference.py --task classify`.
@Suite("YOLOv8-cls reference parity on real weights",
       .enabled(if: ProcessInfo.processInfo.environment["SWIFTSCI_YOLO_CLS_REFERENCE_JSON"] != nil))
struct YOLOClassifierReferenceParityTests {
    struct Reference: Decodable {
        struct Entry: Decodable { let label: String; let probability: Double }
        struct Image: Decodable { let path: String; let top5: [Entry] }
        let onnx: String
        let size: YOLOSize?
        /// Architecture family of `onnx` (`yolov8` when absent).
        let architecture: YOLOArchitecture?
        let images: [Image]
    }

    @Test("Top-1 label matches, class names come from ONNX metadata, and probabilities agree")
    func matchesUltralytics() async throws {
        let path = try #require(ProcessInfo.processInfo.environment["SWIFTSCI_YOLO_CLS_REFERENCE_JSON"])
        let reference = try JSONDecoder().decode(Reference.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
        let classifier = YOLOClassifier(scale: .classification(reference.size ?? .n,
                                                                 architecture: reference.architecture ?? .yolov8))
        try await classifier.loadWeights(contentsOf: URL(fileURLWithPath: reference.onnx))

        for image in reference.images {
            let prediction = try await classifier.classify(imageURL: URL(fileURLWithPath: image.path), topK: 5)
            let expected = try #require(image.top5.first)
            #expect(prediction.label == expected.label, "\(image.path): \(prediction.label) vs \(expected.label)")
            // Resampling differs slightly from torchvision's antialiased bilinear resize.
            #expect(abs(prediction.confidence - expected.probability) <= 0.05,
                    "\(image.path): \(prediction.confidence) vs \(expected.probability)")
            let overlap = Set(prediction.probabilities.keys).intersection(image.top5.map(\.label)).count
            #expect(overlap >= 4, "\(image.path): top-5 overlap \(overlap)")
        }
    }
}
#endif // canImport(MLX)
