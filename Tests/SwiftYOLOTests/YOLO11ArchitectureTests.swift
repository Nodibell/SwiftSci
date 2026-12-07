#if canImport(MLX)
import Foundation
import MLX
import MLXNN
import Testing
@testable import SwiftVision
@testable import SwiftYOLO

@Suite("YOLO11 architecture")
struct YOLO11ArchitectureTests {

    private func parameterCount(_ module: Module) -> Int {
        module.trainableParameters().flattened().reduce(0) { $0 + $1.1.size }
    }

    /// Trainable parameter counts of Ultralytics 8.4 `yolo11{size}.yaml` / `yolo11{size}-cls.yaml` (80 / 1000 classes).
    static let ultralyticsDetection: [YOLOSize: Int] = [
        .n: 2_624_080, .s: 9_458_752, .m: 20_114_688, .l: 25_372_160, .x: 56_966_176,
    ]
    static let ultralyticsClassification: [YOLOSize: Int] = [
        .n: 2_812_104, .s: 6_724_008, .m: 11_634_216, .l: 14_115_624, .x: 29_637_064,
    ]

    @Test("Detection networks have exactly the Ultralytics parameter count for every size", arguments: YOLOSize.allCases)
    func detectionParameterCounts(size: YOLOSize) {
        let scale = YOLOScale.detection(size, architecture: .yolo11)
        let head = YOLOHead(numClasses: 80, regMax: 16,
                            inputChannels: [scale.channels(256), scale.channels(512), scale.channels(1024)],
                            architecture: .yolo11)
        let total = parameterCount(YOLOBackbone(scale: scale)) + parameterCount(YOLONeck(scale: scale)) + parameterCount(head)
        #expect(total == Self.ultralyticsDetection[size])
    }

    @Test("Classification networks have exactly the Ultralytics parameter count for every size", arguments: YOLOSize.allCases)
    func classificationParameterCounts(size: YOLOSize) {
        let model = YOLOClassificationModel(scale: .classification(size, architecture: .yolo11), numClasses: 1000)
        #expect(parameterCount(model) == Self.ultralyticsClassification[size])
    }

    @Test("Parameter paths follow Ultralytics naming for C3k, C2PSA and the depthwise class branch")
    func parameterPaths() {
        let keys = Set(YOLOBackbone(scale: .detection(.n, architecture: .yolo11)).parameters().flattened().map(\.0))
        #expect(keys.contains("b6.bottleneckList.0.m.1.cv2.conv.weight"))   // C3k inside C3k2(c3k=True)
        #expect(keys.contains("b10.m.0.attn.qkv.conv.weight"))
        #expect(keys.contains("b10.m.0.ffn.1.bn.weight"))
        let head = YOLOHead(numClasses: 80, regMax: 16, inputChannels: [64, 128, 256], architecture: .yolo11)
        let shape = head.cv3_0_0_dw?.conv.weight.shape
        #expect(shape == [64, 3, 3, 1])   // depthwise [out, kH, kW, in/groups]
    }

    @Test("Detector and classifier forward passes produce the expected shapes")
    func forwardShapes() async throws {
        let detector = YOLODetector(scale: .detection(.n, architecture: .yolo11), classLabels: ["a", "b", "c"],
                                      imageSize: 128)
        let image = ImageDataset(width: 96, height: 64, channels: 3,
                                 data: (0..<(96 * 64 * 3)).map { Double($0 % 251) / 250 })
        _ = try await detector.detect(image: image)
        let shapes = await detector.rawShapes(side: 128)
        #expect(shapes.distribution == [1, 336, 64])
        #expect(shapes.logits == [1, 336, 3])

        let classifier = YOLOClassifier(scale: .classification(.n, architecture: .yolo11), numClasses: 5, imageSize: 64)
        let prediction = try await classifier.classify(image: image, topK: 2)
        #expect(prediction.label.hasPrefix("class_"))
    }

    @Test("Attention matches a direct per-head reference computation")
    func attentionReference() {
        MLXRandom.seed(3)
        let attention = YOLOAttention(dim: 128, numHeads: 2)
        attention.train(false)
        let x = MLXRandom.normal([1, 3, 5, 128])
        let got = attention(x)

        // Reference written in Ultralytics' NCHW formulation.
        let n = 15, kd = attention.keyDim, hd = attention.headDim
        let qkv = attention.qkv(x).reshaped(1, n, 2, 2 * kd + hd)          // [B, N, heads, per-head]
        var outs: [MLXArray] = []
        var vs: [MLXArray] = []
        for head in 0..<2 {
            let q = qkv[0, 0..., head, 0..<kd]                               // [N, kd]
            let k = qkv[0, 0..., head, kd..<(2 * kd)]
            let v = qkv[0, 0..., head, (2 * kd)...]                          // [N, hd]
            let weights = softmax(matmul(q, k.T) * Float(pow(Double(kd), -0.5)), axis: -1)
            outs.append(matmul(weights, v))
            vs.append(v)
        }
        let attended = concatenated(outs, axis: 1).reshaped(1, 3, 5, 128)
        let values = concatenated(vs, axis: 1).reshaped(1, 3, 5, 128)
        let expected = attention.proj(attended + attention.pe(values))
        #expect(allClose(got, expected, rtol: 1e-4, atol: 1e-4).item(Bool.self))
    }

    @Test("Scales encode the architecture and decode older values as YOLOv8")
    func scaleCoding() throws {
        let scale = YOLOScale.detection(.m, architecture: .yolo11)
        #expect(scale.channels(1024) == 512 && scale.repeats(2) == 1 && scale.forcesC3k)
        #expect(YOLOScale.detection(.l, architecture: .yolo11).repeats(2) == 2)
        let decoded = try JSONDecoder().decode(YOLOScale.self, from: JSONEncoder().encode(scale))
        #expect(decoded == scale)
        let legacy = #"{"size":"s","depthMultiple":0.33,"widthMultiple":0.5,"maxChannels":1024}"#
        #expect(try JSONDecoder().decode(YOLOScale.self, from: Data(legacy.utf8)) == .detection(.s))
        #expect(YOLOScale.detection(.n, architecture: .yolov8) == .detection(.n))
    }

    @Test("Checkpoint descriptions recognise YOLO11 layers and resolve m versus l by depth")
    func checkpointDescription() throws {
        func shapes(_ module: Module, prefix: String = "") -> [String: [Int]] {
            Dictionary(uniqueKeysWithValues: module.parameters().flattened().map { ("\(prefix)\($0.0)", $0.1.shape) })
        }
        for size in YOLOSize.allCases {
            let scale = YOLOScale.detection(size, architecture: .yolo11)
            var all = shapes(YOLOBackbone(scale: scale), prefix: "backbone.")
            all["head.cv3_0_2.bias"] = [7]
            all["head.cv3_0_0_dw.conv.weight"] = [scale.channels(256), 3, 3, 1]
            let info = try YOLOCheckpointInfo.describe(shapes: all, metadata: [:])
            #expect(info.architecture == .yolo11 && info.size == size && info.task == .detect && info.classLabels.count == 7)
            #expect(info.scale == scale)
        }
        let v8 = try YOLOCheckpointInfo.describe(shapes: ["model.0.conv.weight": [48, 3, 3, 3], "model.22.cv3.0.2.bias": [80]],
                                                 metadata: [:])
        #expect(v8.architecture == .yolov8 && v8.size == .m)
    }

    @Test("Saved YOLO11 detector weights reopen with the same architecture and predictions")
    func saveAndReload() async throws {
        let detector = YOLODetector(scale: .detection(.n, architecture: .yolo11), classLabels: ["a", "b"], imageSize: 64)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("y11-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        try await detector.saveWeights(to: url)
        let reopened = try await YOLODetector.load(contentsOf: url)
        #expect(reopened.scale == detector.scale)
        let a = await detector.rawLogits(side: 64, seed: 9), b = await reopened.rawLogits(side: 64, seed: 9)
        #expect(a.count == b.count && zip(a, b).allSatisfy { abs($0 - $1) <= 1e-5 })
    }
}

extension YOLODetector {
    /// Shapes of the training outputs for a random `side × side` batch of one.
    func rawShapes(side: Int) -> (distribution: [Int], logits: [Int]) {
        let raw = network.raw(MLXRandom.uniform(0 ..< 1, [1, side, side, 3]))
        return (raw.0.shape, raw.1.shape)
    }

    /// Flattened class logits for a seeded random `side × side` image.
    func rawLogits(side: Int, seed: UInt64) -> [Float] {
        MLXRandom.seed(seed)
        return network.raw(MLXRandom.uniform(0 ..< 1, [1, side, side, 3])).1.asArray(Float.self)
    }
}
#endif // canImport(MLX)
