#if canImport(MLX)
import Foundation
import MLX
import MLXNN
import Testing
import SwiftSafeTensors
@testable import SwiftDetection

/// Compares the learning-rate schedule, SGD, BatchNorm statistics and the weight average
/// with Megvii's PyTorch YOLOX, using `scripts/yolox/make_optimization_fixtures.py`.
@Suite("YOLOX optimization matches PyTorch YOLOX", .serialized)
struct YOLOXOptimizationTests {

    private static func file(_ name: String) throws -> SafeTensorsFile {
        let directory = try #require(Bundle.module.url(forResource: "Fixtures", withExtension: nil))
        return try SafeTensorsFile(contentsOf: directory.appendingPathComponent(name))
    }

    private static func array(_ tensor: SafeTensor) throws -> MLXArray {
        MLXArray(try tensor.floats(), tensor.shape)
    }

    @Test("yoloxwarmcos: warm-up, cosine and the constant tail")
    func schedule() throws {
        let tensor = try #require(try Self.file("yolox-optimization.safetensors").tensors["schedule"])
        let expected = try tensor.floats().map(Double.init)
        let schedule = YOLOXLearningRateSchedule(baseRate: YOLOXLearningRateSchedule.baseRate(batchSize: 12),
                                                 iterationsPerEpoch: 7, epochs: 20, noAugmentationEpochs: 3)
        #expect(expected.count == 141)
        for (i, value) in expected.enumerated() {
            #expect(abs(schedule.rate(at: i) - value) <= 1e-7 * max(value, 1e-6), "iteration \(i)")
        }
        #expect(schedule.rate(at: 0) == 0)
        #expect(abs(schedule.rate(at: 35) - 0.01 * 12 / 64) < 1e-15)
    }

    @Test("Parameter groups: decay on convolution weights only, as Exp.get_optimizer")
    func groups() {
        let model = YOLOXModel(configuration: .init(depth: 0.33, width: 0.0625, numClasses: 3))
        let keys = model.trainableParameters().flattened().map(\.0)
        let decayed = keys.filter(YOLOXOptimizer.decays)
        let undecayedWeights = keys.filter { $0.hasSuffix(".weight") && !YOLOXOptimizer.decays($0) }
        // PyTorch: 74 BatchNorm weights, 83 convolution weights, 83 biases.
        #expect(undecayedWeights.count == 74 && undecayedWeights.allSatisfy { $0.hasSuffix(".bn.weight") })
        #expect(decayed.count == 83 && decayed.allSatisfy { !$0.contains(".bn.") })
        #expect(keys.filter { $0.hasSuffix(".bias") }.count == 83)
        #expect(!keys.contains { $0.contains("running_") }, "running statistics are not trained")
    }

    @Test("Two SGD steps with the loss, BatchNorm statistics and EMA match PyTorch")
    func steps() throws {
        let fixtures = try Self.file("yolox-optimization.safetensors")
        let training = try Self.file("yolox-training.safetensors")
        let model = YOLOXModel(configuration: .init(depth: 0.33, width: 0.0625, numClasses: 3))
        try model.loadWeights(Self.file("yolox-tiny-random.weights.safetensors"))
        model.train(true)
        let images = try Self.array(try #require(training.tensors["input"]))
        let labels = try Self.array(try #require(training.tensors["labels"])).asArray(Float.self)
        let targets: [[YOLOXTarget]] = (0..<3).map { b in
            (0..<4).compactMap { r in
                let v = Array(labels[((b * 4 + r) * 5)..<((b * 4 + r) * 5 + 5)])
                guard v.reduce(0, +) > 0 else { return nil }
                return YOLOXTarget(classID: Int(v[0]), centerX: v[1], centerY: v[2], width: v[3], height: v[4])
            }
        }

        let loss = YOLOXLoss()
        let optimizer = YOLOXOptimizer()
        let ema = YOLOXModelEMA(model: model, updates: 3000)
        let step = valueAndGrad(model: model) { model, arrays in
            [try! loss(model: model, images: arrays[0], targets: targets).total]
        }
        var losses: [Float] = []
        for rate in [0.002, 0.001] {
            let (values, gradients) = step(model, [images])
            losses.append(values[0].item(Float.self))
            optimizer.learningRate = rate
            optimizer.update(model: model, gradients: gradients)
            ema.update(from: model)
        }
        let expectedLosses = try #require(fixtures.tensors["steps.losses"]).floats()
        for (actual, expected) in zip(losses, expectedLosses) {
            #expect(abs(actual - expected) / expected < 1e-4, "loss \(actual) vs \(expected)")
        }
        #expect(ema.updates == 3002)

        let trained = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        var checked = 0
        for (key, tensor) in fixtures.tensors {
            let (source, name): ([String: MLXArray], String)
            if key.hasPrefix("steps.model.") {
                (source, name) = (trained, String(key.dropFirst("steps.model.".count)))
            } else if key.hasPrefix("steps.ema.") {
                (source, name) = (ema.parameters, String(key.dropFirst("steps.ema.".count)))
            } else { continue }
            var actual = try #require(source[name], "missing \(name)")
            if actual.ndim == 4 { actual = actual.transposed(0, 3, 1, 2) }  // MLX OHWI -> PyTorch OIHW
            let expected = try Self.array(tensor)
            let norm = sqrt((expected * expected).sum()).item(Float.self)
            let error = sqrt(((actual - expected) * (actual - expected)).sum()).item(Float.self) / max(norm, 1e-12)
            // Float32 rounding through the network: PyTorch's own float32 and float64 runs
            // differ by about 1e-4 here after two steps.
            #expect(error < 1e-3, "\(key): relative error \(error)")
            checked += 1
        }
        #expect(checked == 86)
    }

    @Test("BatchNorm keeps PyTorch's unbiased running variance")
    func runningVariance() {
        let bn = YOLOXBatchNorm(featureCount: 1, eps: 1e-3, momentum: 0.5)
        bn.train(true)
        _ = bn(MLXArray([Float(1), 2, 3, 4], [1, 2, 2, 1]))
        // Batch variance 1.25 (biased); PyTorch stores 1.25 × 4/3.
        #expect(abs(bn.runningVar.item(Float.self) - (0.5 + 0.5 * 1.25 * 4 / 3)) < 1e-6)
        #expect(abs(bn.runningMean.item(Float.self) - 1.25) < 1e-6)
    }

    @Test("Class and objectness biases start at the prior")
    func biases() {
        let model = YOLOXModel(configuration: .init(depth: 0.33, width: 0.0625, numClasses: 3))
        model.initializeBiases(prior: 0.01)
        for conv in model.head.clsPreds + model.head.objPreds {
            let bias = conv.bias!.asArray(Float.self)
            #expect(bias.allSatisfy { abs($0 - Float(-log(99.0))) < 1e-5 })
        }
        let decay = YOLOXModelEMA(model: model).decay(at: 2000)
        #expect(abs(decay - 0.9998 * (1 - exp(-1))) < 1e-12)
    }
}
#endif
