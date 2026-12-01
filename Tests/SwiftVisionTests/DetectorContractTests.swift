import Foundation
import MLX
import Testing
@testable import SwiftVision

/// G-055: class filtering for `NeuralObjectDetector` and an explicit error contract for YOLOv8 weights.
@Suite("Detector class filtering & YOLOv8 weight contract (G-055)")
struct DetectorContractTests {

    private func box(_ label: String) -> BoundingBox {
        BoundingBox(xMin: 0, yMin: 0, xMax: 1, yMax: 1, confidence: 0.9, classLabel: label)
    }

    @Test("targetClasses: nil keeps all, a set keeps exact matches, an empty set keeps none")
    func filtering() {
        let boxes = [box("car"), box("person"), box("Car"), box("car")]
        #expect(NeuralObjectDetector.filter(boxes, to: nil) == boxes)
        #expect(NeuralObjectDetector.filter(boxes, to: ["car"]).map(\.classLabel) == ["car", "car"])
        #expect(NeuralObjectDetector.filter(boxes, to: []).isEmpty)
    }

    @Test("Filtered evaluation drops off-domain false positives on background images")
    func filteredEvaluationMetrics() throws {
        // Unfiltered: a `person` box on a `car` dataset is a prediction-only false positive.
        let gt = [[box("car")], []]
        let preds = [[box("car")], [box("person")]]
        let raw = try ObjectDetectionEvaluator.evaluate(predictions: preds, groundTruths: gt)
        #expect(raw.precision == 0.5)
        let filtered = preds.map { NeuralObjectDetector.filter($0, to: ["car"]) }
        let clean = try ObjectDetectionEvaluator.evaluate(predictions: filtered, groundTruths: gt)
        #expect(clean.precision == 1.0 && clean.map50 == 1.0 && clean.predictionOnlyClasses.isEmpty)
    }

    /// Minimal tensors in MLX layout covering backbone, neck, and a 1-class head.
    private func mlxLayoutWeights(headClasses: Int = 1) -> [String: MLXArray] {
        [
            "model.0.bn.weight": MLXArray.ones([16]),
            "model.16.conv.weight": MLXArray.zeros([64, 3, 3, 64]),
            "model.22.cv3.0.2.weight": MLXArray.zeros([headClasses, 1, 1, 64]),
        ]
    }

    @Test("Validated loading reports every component without tensors")
    func missingComponents() async throws {
        let detector = YOLOv8Detector(classLabels: ["car"])
        await #expect(throws: VisionError.self) {
            try await detector.loadWeights(validating: YOLOWeightLoader(weights: [:]))
        }
        var partial = mlxLayoutWeights()
        partial.removeValue(forKey: "model.22.cv3.0.2.weight")
        do {
            try await detector.loadWeights(validating: YOLOWeightLoader(weights: partial))
            Issue.record("expected missing-head error")
        } catch let VisionError.invalidInput(message) {
            #expect(message.contains("head (model.22)"))
            #expect(!message.contains("backbone"))
        }
    }

    @Test("Validated loading rejects shape mismatches, e.g. an 80-class head on a 1-class detector")
    func shapeMismatch() async throws {
        let detector = YOLOv8Detector(classLabels: ["car"])
        do {
            try await detector.loadWeights(validating: YOLOWeightLoader(weights: mlxLayoutWeights(headClasses: 80)))
            Issue.record("expected shape mismatch")
        } catch let VisionError.invalidInput(message) {
            #expect(message.contains("shape mismatch"))
            #expect(message.contains("[80, 1, 1, 64]"))
        }
        try await detector.loadWeights(validating: YOLOWeightLoader(weights: mlxLayoutWeights()))
    }

    // MARK: - ONNX file loading

    private func varint(_ value: Int) -> [UInt8] {
        var v = UInt64(value), out: [UInt8] = []
        repeat {
            var byte = UInt8(v & 0x7F); v >>= 7
            if v != 0 { byte |= 0x80 }
            out.append(byte)
        } while v != 0
        return out
    }

    private func field(_ number: Int, bytes: [UInt8]) -> [UInt8] { varint(number << 3 | 2) + varint(bytes.count) + bytes }

    /// Encodes `ModelProto { graph { initializer: TensorProto(float32, raw_data) } }`.
    private func onnx(_ tensors: [(name: String, shape: [Int], values: [Float])]) -> Data {
        var graph: [UInt8] = []
        for t in tensors {
            var tensor: [UInt8] = []
            for d in t.shape { tensor += varint(1 << 3) + varint(d) }
            tensor += varint(2 << 3) + varint(1)
            tensor += field(8, bytes: Array(t.name.utf8))
            tensor += field(9, bytes: t.values.withUnsafeBytes { Array($0) })
            graph += field(5, bytes: tensor)
        }
        return Data(field(7, bytes: graph))
    }

    @Test("ONNX files are converted from [out, in, kH, kW] and validated")
    func onnxLoading() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("g055-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let detector = YOLOv8Detector(classLabels: ["car"])

        let good = dir.appendingPathComponent("yolov8n.onnx")
        try onnx([
            ("model.0.bn.weight", [16], [Float](repeating: 1, count: 16)),
            ("model.16.conv.weight", [64, 64, 3, 3], (0..<(64 * 64 * 9)).map { Float($0 % 7) }),
            ("model.22.cv3.0.2.weight", [1, 64, 1, 1], [Float](repeating: 0, count: 64)),
        ]).write(to: good)
        #expect(ONNXWeightReader.parse(data: try Data(contentsOf: good))["model.16.conv.weight"]?.shape == [64, 64, 3, 3])
        try await detector.loadWeights(contentsOf: good)

        let missing = dir.appendingPathComponent("backbone_only.onnx")
        try onnx([("model.0.bn.weight", [16], [Float](repeating: 1, count: 16))]).write(to: missing)
        await #expect(throws: VisionError.self) { try await detector.loadWeights(contentsOf: missing) }

        await #expect(throws: VisionError.self) {
            try await detector.loadWeights(contentsOf: dir.appendingPathComponent("weights.safetensors"))
        }
        await #expect(throws: VisionError.self) {
            try await detector.loadWeights(contentsOf: dir.appendingPathComponent("absent.onnx"))
        }
    }

    // MARK: - Exported (fused) checkpoints

    @Test("A fused conv bias becomes an identity BatchNorm carrying the bias")
    func fusedBiasFolding() {
        let current: [String: MLXArray] = [
            "b0.conv.weight": MLXArray.zeros([2, 3, 3, 3]),
            "b0.bn.weight": MLXArray.zeros([2]), "b0.bn.bias": MLXArray.zeros([2]),
            "b0.bn.running_mean": MLXArray.zeros([2]), "b0.bn.running_var": MLXArray.zeros([2]),
        ]
        let folded = YOLOv8Detector.foldingFusedConvBias(
            ["b0.conv.weight": MLXArray.ones([2, 3, 3, 3]), "b0.conv.bias": MLXArray([0.5, -1.5] as [Float])],
            into: current)
        #expect(folded["b0.conv.bias"] == nil)
        #expect(folded["b0.bn.bias"]?.asArray(Float.self) == [0.5, -1.5])
        #expect(folded["b0.bn.weight"]?.asArray(Float.self) == [1, 1])
        #expect(folded["b0.bn.running_mean"]?.asArray(Float.self) == [0, 0])
        let variance = folded["b0.bn.running_var"]!.asArray(Float.self)
        #expect(variance.allSatisfy { abs(($0 + 1e-3).squareRoot() - 1) < 1e-6 })
    }

    /// Ultralytics YOLOv8n checkpoint names for one fused ConvBlock.
    private func fusedConv(_ name: String, _ shapes: [String: [Int]], into weights: inout [String: MLXArray],
                           module: [String: MLXArray], destination: String) {
        guard let w = module["\(destination).conv.weight"] else { return }
        weights["\(name).conv.weight"] = MLXArray.zeros(w.shape)
        weights["\(name).conv.bias"] = MLXArray.zeros([w.dim(0)])
    }

    @Test("Backbone and neck mappers cover every parameter of a fused YOLOv8n checkpoint")
    func mapperCoverage() {
        let backbone = YOLOBackbone()
        let neck = YOLONeck()
        let bParams = Dictionary(uniqueKeysWithValues: backbone.parameters().flattened())
        let nParams = Dictionary(uniqueKeysWithValues: neck.parameters().flattened())
        var weights: [String: MLXArray] = [:]
        func c2f(_ src: String, _ dst: String, _ module: [String: MLXArray], bottlenecks: Int) {
            fusedConv("\(src).cv1", [:], into: &weights, module: module, destination: "\(dst).cv1")
            fusedConv("\(src).cv2", [:], into: &weights, module: module, destination: "\(dst).cv2")
            for m in 0..<bottlenecks {
                fusedConv("\(src).m.\(m).cv1", [:], into: &weights, module: module, destination: "\(dst).bottleneckList.\(m).cv1")
                fusedConv("\(src).m.\(m).cv2", [:], into: &weights, module: module, destination: "\(dst).bottleneckList.\(m).cv2")
            }
        }
        for i in [0, 1, 3, 5, 7] { fusedConv("model.\(i)", [:], into: &weights, module: bParams, destination: "b\(i)") }
        c2f("model.2", "b2", bParams, bottlenecks: 1)
        c2f("model.4", "b4", bParams, bottlenecks: 2)
        c2f("model.6", "b6", bParams, bottlenecks: 2)
        c2f("model.8", "b8", bParams, bottlenecks: 1)
        fusedConv("model.9.cv1", [:], into: &weights, module: bParams, destination: "b9.cv1")
        fusedConv("model.9.cv2", [:], into: &weights, module: bParams, destination: "b9.cv2")
        for (i, name) in [(12, "c2f_p4"), (15, "c2f_p3"), (18, "c2f_n4"), (21, "c2f_n5")] {
            c2f("model.\(i)", name, nParams, bottlenecks: 1)
        }
        fusedConv("model.16", [:], into: &weights, module: nParams, destination: "conv_p4")
        fusedConv("model.19", [:], into: &weights, module: nParams, destination: "conv_p5")
        let loader = YOLOWeightLoader(weights: weights)

        let mappedBackbone = YOLOv8Detector.foldingFusedConvBias(backbone.weightParameters(from: loader, prefix: "model"), into: bParams)
        let mappedNeck = YOLOv8Detector.foldingFusedConvBias(neck.weightParameters(from: loader, prefix: "model"), into: nParams)
        #expect(Set(mappedBackbone.keys) == Set(bParams.keys), "unloaded: \(Set(bParams.keys).subtracting(mappedBackbone.keys).sorted().prefix(5))")
        #expect(Set(mappedNeck.keys) == Set(nParams.keys), "unloaded: \(Set(nParams.keys).subtracting(mappedNeck.keys).sorted().prefix(5))")
    }
}
