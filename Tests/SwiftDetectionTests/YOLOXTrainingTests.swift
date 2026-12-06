#if canImport(MLX)
import Foundation
import MLX
import MLXNN
import Testing
import SwiftSafeTensors
@testable import SwiftDetection

/// Compares SimOTA and the YOLOX losses with Megvii's PyTorch training head, using
/// `scripts/yolox/make_training_fixtures.py`.
@Suite("YOLOX training loss matches PyTorch YOLOX", .serialized)
struct YOLOXTrainingTests {

    private static func fixtures() throws -> SafeTensorsFile {
        let directory = try #require(Bundle.module.url(forResource: "Fixtures", withExtension: nil))
        return try SafeTensorsFile(contentsOf: directory.appendingPathComponent("yolox-training.safetensors"))
    }

    private static func array(_ file: SafeTensorsFile, _ key: String) throws -> MLXArray {
        let tensor = try #require(file.tensors[key], "missing \(key)")
        return MLXArray(try tensor.floats(), tensor.shape)
    }

    private static func ints(_ file: SafeTensorsFile, _ key: String) throws -> [Int] {
        let tensor = try #require(file.tensors[key], "missing \(key)")
        switch tensor.dtype {
        case .uint8: return tensor.data.map(Int.init)
        case .int64:
            return tensor.data.withUnsafeBytes { raw in
                (0..<tensor.elementCount).map { Int(Int64(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 8, as: Int64.self))) }
            }
        default: return []
        }
    }

    /// `[batch, max, 5]` YOLOX labels (class, cx, cy, w, h) -> targets, skipping all-zero rows.
    private static func targets(_ labels: MLXArray) -> [[YOLOXTarget]] {
        let values = labels.asArray(Float.self)
        let (batch, rows) = (labels.dim(0), labels.dim(1))
        return (0..<batch).map { b in
            (0..<rows).compactMap { r in
                let v = Array(values[((b * rows + r) * 5)..<((b * rows + r) * 5 + 5)])
                guard v.reduce(0, +) > 0 else { return nil }
                return YOLOXTarget(classID: Int(v[0]), centerX: v[1], centerY: v[2], width: v[3], height: v[4])
            }
        }
    }

    private static func relativeError(_ actual: MLXArray, _ expected: MLXArray) -> Float {
        (abs(actual - expected) / maximum(abs(expected), MLXArray(Float(1e-2)))).max().item(Float.self)
    }

    private static func check(_ output: YOLOXLossOutput, against expected: [Float], label: String) {
        let actual = [output.total, output.iou, output.objectness, output.classification, output.l1]
            .map { $0.item(Float.self) } + [Float(output.foregroundPerTarget)]
        for (index, name) in ["total", "iou", "obj", "cls", "l1", "fg/gt"].enumerated() {
            let scale = max(abs(expected[index]), 1e-3)
            #expect(abs(actual[index] - expected[index]) / scale < 1e-4,
                    "\(label) \(name): \(actual[index]) vs \(expected[index])")
        }
    }

    private static let grid = YOLOXGrid(sizes: [(8, 12), (4, 6), (2, 3)], strides: [8, 16, 32])

    @Test("SimOTA picks the same anchors, objects and IoUs as YOLOX (dynamic k, shared anchors)")
    func assignment() throws {
        let file = try Self.fixtures()
        let outputs = try Self.array(file, "synthetic.outputs")
        let targets = Self.targets(try Self.array(file, "synthetic.labels"))
        let flat = outputs.asArray(Float.self)
        let (anchors, row) = (outputs.dim(1), outputs.dim(2))
        for b in 0..<2 {
            let base = b * anchors * row
            let boxes = (0..<anchors).map { a in SIMD4(flat[base + a * row], flat[base + a * row + 1],
                                                       flat[base + a * row + 2], flat[base + a * row + 3]) }
            let classLogits = (0..<anchors).flatMap { a in (0..<3).map { flat[base + a * row + 5 + $0] } }
            let objectLogits = (0..<anchors).map { flat[base + $0 * row + 4] }
            let result = SimOTA.assign(targets: targets[b], boxes: boxes, classLogits: classLogits,
                                       objectLogits: objectLogits, numClasses: 3, grid: Self.grid)
            #expect(result.foreground.map { $0 ? 1 : 0 } == (try Self.ints(file, "synthetic.fg\(b)")), "image \(b) mask")
            #expect(result.matchedTargets == (try Self.ints(file, "synthetic.gt\(b)")), "image \(b) objects")
            let ious = try #require(file.tensors["synthetic.iou\(b)"]).floats()
            #expect(zip(result.matchedIoUs, ious).allSatisfy { abs($0 - $1) < 1e-5 } && result.matchedIoUs.count == ious.count)
        }
        #expect(try Self.ints(file, "synthetic.fg0").reduce(0, +) > targets[0].count, "fixture exercises dynamic k > 1")
    }

    @Test("Losses and their gradients match YOLOX on synthetic head outputs")
    func syntheticLosses() throws {
        let file = try Self.fixtures()
        let outputs = try Self.array(file, "synthetic.outputs")
        let origin = try Self.array(file, "synthetic.origin")
        let targets = Self.targets(try Self.array(file, "synthetic.labels"))
        let loss = YOLOXLoss(useL1: true)
        let output = try loss.losses(outputs: outputs, origin: origin, grid: Self.grid, targets: targets, numClasses: 3)
        Self.check(output, against: try #require(file.tensors["synthetic.losses"]).floats(), label: "synthetic")

        let gradients = grad({ (arrays: [MLXArray]) -> [MLXArray] in
            [try! loss.losses(outputs: arrays[0], origin: arrays[1], grid: Self.grid, targets: targets, numClasses: 3).total]
        }, argumentNumbers: [0, 1])([outputs, origin])
        let gradOutputs = Self.relativeError(gradients[0], try Self.array(file, "synthetic.grad.outputs"))
        let gradOrigin = Self.relativeError(gradients[1], try Self.array(file, "synthetic.grad.origin"))
        #expect(gradOutputs < 1e-3, "d total / d outputs: relative error \(gradOutputs)")
        #expect(gradOrigin < 1e-3, "d total / d origin: relative error \(gradOrigin)")
    }

    @Test("The full model loss and parameter gradients match YOLOX in training mode",
          arguments: [("base", false), ("l1", true)])
    func modelLosses(mode: String, useL1: Bool) throws {
        let file = try Self.fixtures()
        let directory = try #require(Bundle.module.url(forResource: "Fixtures", withExtension: nil))
        let model = YOLOXModel(configuration: .init(depth: 0.33, width: 0.0625, numClasses: 3))
        try model.loadWeights(SafeTensorsFile(contentsOf: directory.appendingPathComponent(
            "yolox-tiny-random.weights.safetensors")))
        model.train(true)
        let images = try Self.array(file, "input")
        let targets = Self.targets(try Self.array(file, "labels"))
        let loss = YOLOXLoss(useL1: useL1)

        let output = try loss(model: model, images: images, targets: targets)
        Self.check(output, against: try #require(file.tensors["\(mode).losses"]).floats(), label: mode)

        let step = valueAndGrad(model: model) { model, arrays in
            [try! loss(model: model, images: arrays[0], targets: targets).total]
        }
        let (_, gradients) = step(model, [images])
        let flat = Dictionary(uniqueKeysWithValues: gradients.flattened())
        for (key, tensor) in file.tensors where key.hasPrefix("\(mode).grad.") {
            let name = String(key.dropFirst("\(mode).grad.".count))
            var actual = try #require(flat[name], "no gradient for \(name)")
            if actual.ndim == 4 { actual = actual.transposed(0, 3, 1, 2) }  // MLX OHWI -> PyTorch OIHW
            let expected = MLXArray(try tensor.floats(), tensor.shape)
            // Relative to the gradient's norm: deep layers accumulate float32 rounding over
            // the whole network, so single near-zero elements differ more than the tensor.
            let expectedNorm = sqrt((expected * expected).sum()).item(Float.self)
            #expect(expectedNorm > 0, "\(mode) gradient of \(name) is zero; the fixture does not exercise it")
            let error = sqrt(((actual - expected) * (actual - expected)).sum()).item(Float.self) / max(expectedNorm, 1e-12)
            #expect(error < 1e-3, "\(mode) gradient of \(name): relative error \(error)")
        }
    }

    @Test("Empty images, mismatched batches and bad classes")
    func edgeCases() throws {
        let outputs = MLXArray.zeros([1, Self.grid.count, 8])
        let loss = YOLOXLoss()
        let empty = try loss.losses(outputs: outputs, origin: MLXArray.zeros([1, Self.grid.count, 4]),
                                    grid: Self.grid, targets: [[]], numClasses: 3)
        #expect(empty.foregroundCount == 0)
        #expect(abs(empty.objectness.item(Float.self) - Float(Self.grid.count) * log(2)) < 1e-3)
        #expect(empty.iou.item(Float.self) == 0 && empty.classification.item(Float.self) == 0)
        #expect(throws: VisionError.self) {
            try loss.losses(outputs: outputs, origin: outputs, grid: Self.grid, targets: [], numClasses: 3)
        }
        #expect(throws: VisionError.self) {
            try loss.losses(outputs: outputs, origin: outputs, grid: Self.grid,
                            targets: [[YOLOXTarget(classID: 3, centerX: 10, centerY: 10, width: 5, height: 5)]],
                            numClasses: 3)
        }
    }
}
#endif
