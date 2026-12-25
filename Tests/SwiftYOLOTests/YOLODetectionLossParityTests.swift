#if canImport(MLX)
import Foundation
import MLX
import Testing
@testable import SwiftVision
@testable import SwiftYOLO

/// Parity of the native detection loss with Ultralytics `v8DetectionLoss`, enabled when
/// `SWIFTSCI_YOLO_LOSS_REFERENCE_JSON` points to a file written by `Benchmarks/Python/yolo_loss_reference.py`.
@Suite("YOLOv8 detection loss parity",
       .enabled(if: ProcessInfo.processInfo.environment["SWIFTSCI_YOLO_LOSS_REFERENCE_JSON"] != nil))
struct YOLODetectionLossParityTests {
    struct Reference: Decodable {
        let imgsz: Int
        let classes: Int
        let regMax: Int
        let distributions: [Float]
        let logits: [Float]
        let groundTruth: [[Double]]
        let box: Double
        let cls: Double
        let dfl: Double
    }

    @Test("Box, classification and DFL losses equal Ultralytics on identical inputs")
    func matchesUltralytics() throws {
        let path = try #require(ProcessInfo.processInfo.environment["SWIFTSCI_YOLO_LOSS_REFERENCE_JSON"])
        let ref = try JSONDecoder().decode(Reference.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
        let (anchors, strides) = yoloAnchors(imageSize: ref.imgsz)
        let a = anchors.dim(0), b = 2
        var perImage: [[[Double]]] = [[], []]
        for g in ref.groundTruth { perImage[Int(g[0])].append(g) }
        let maxBoxes = perImage.map(\.count).max()!
        var labels = [Int32](), boxes = [Float](), mask = [Float]()
        let s = Double(ref.imgsz)
        for image in perImage {
            for i in 0..<maxBoxes {
                if i < image.count {
                    let g = image[i]
                    labels.append(Int32(g[1]))
                    boxes += [(g[2] - g[4] / 2) * s, (g[3] - g[5] / 2) * s, (g[2] + g[4] / 2) * s, (g[3] + g[5] / 2) * s].map(Float.init)
                    mask.append(1)
                } else {
                    labels.append(0); boxes += [0, 0, 0, 0]; mask.append(0)
                }
            }
        }
        let loss = YOLODetectionLoss(numClasses: ref.classes, regMax: ref.regMax)
        let out = loss(distributions: MLXArray(ref.distributions, [b, a, 4 * ref.regMax]),
                       logits: MLXArray(ref.logits, [b, a, ref.classes]), anchors: anchors, strides: strides,
                       gtLabels: MLXArray(labels, [b, maxBoxes]), gtBoxes: MLXArray(boxes, [b, maxBoxes, 4]),
                       gtMask: MLXArray(mask, [b, maxBoxes]))
        let box = Double(out.box.item(Float.self)), cls = Double(out.classification.item(Float.self))
        let dfl = Double(out.distributionFocal.item(Float.self))
        #expect(abs(box - ref.box) <= 1e-4 * max(1, abs(ref.box)), "box \(box) vs \(ref.box)")
        #expect(abs(cls - ref.cls) <= 1e-4 * max(1, abs(ref.cls)), "cls \(cls) vs \(ref.cls)")
        #expect(abs(dfl - ref.dfl) <= 1e-4 * max(1, abs(ref.dfl)), "dfl \(dfl) vs \(ref.dfl)")
    }
}
#endif // canImport(MLX)
