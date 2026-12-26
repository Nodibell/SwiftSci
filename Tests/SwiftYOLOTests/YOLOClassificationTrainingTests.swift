#if canImport(MLX)
import Foundation
import MLX
import MLXNN
import Testing
@testable import SwiftVision
@testable import SwiftYOLO
import SwiftPreprocessing

@Suite("YOLO classification training")
struct YOLOClassificationTrainingTests {

    @Test("SGD (Nesterov) and AdamW steps equal the PyTorch update rules")
    func optimizerSteps() {
        let p = ["x.weight": MLXArray([Float(1)]), "x.bias": MLXArray([Float(1)])]
        let g = ["x.weight": MLXArray([Float(0.5)]), "x.bias": MLXArray([Float(0.5)])]
        let rates: [YOLOParameterGroup: Double] = [.decayed: 0.1, .normalization: 0.1, .bias: 0.1]

        let sgd = YOLOOptimizer(kind: .sgd)
        let s = sgd.step(parameters: p, gradients: g, learningRates: rates, momentum: 0.9, weightDecay: 0.1)
        // d = 0.5 + 0.1·1 = 0.6; buf = 0.6; p = 1 − 0.1·(0.6 + 0.9·0.6) = 0.886. Bias: no decay → 1 − 0.1·0.95.
        #expect(abs(s["x.weight"]!.item(Float.self) - 0.886) < 1e-6)
        #expect(abs(s["x.bias"]!.item(Float.self) - 0.905) < 1e-6)

        let adam = YOLOOptimizer(kind: .adamW)
        let a = adam.step(parameters: p, gradients: g, learningRates: rates, momentum: 0.9, weightDecay: 0.1)
        // p·(1 − lr·wd) = 0.99, then the first bias-corrected Adam step moves by lr·sign(g) = 0.1.
        #expect(abs(a["x.weight"]!.item(Float.self) - 0.89) < 1e-5)
        #expect(abs(a["x.bias"]!.item(Float.self) - 0.9) < 1e-5)
    }

    @Test("Ultralytics auto optimizer, nominal batch and warmup resolution")
    func resolution() {
        let r = YOLOResolvedOptimization(settings: .init(), datasetSize: 3000, batchSize: 16, batchesPerEpoch: 188,
                                         epochs: 5, classCount: 2)
        #expect(r.kind == .adamW)
        #expect(r.learningRate == 0.001667)
        #expect(r.momentum == 0.9)
        #expect(r.accumulate == 4)
        #expect(abs(r.weightDecay - 0.0005) < 1e-12)
        #expect(r.warmupBiasLearningRate == 0)
        #expect(r.warmupIterations == 564)
        let long = YOLOResolvedOptimization(settings: .init(), datasetSize: 1_000_000, batchSize: 64,
                                            batchesPerEpoch: 15_625, epochs: 1, classCount: 10)
        #expect(long.kind == .sgd && long.learningRate == 0.01 && long.warmupIterations == 0)
        #expect(yoloLearningRateFactor(epoch: 0, epochs: 10, finalFraction: 0.01, cosine: false) == 1)
        #expect(abs(yoloLearningRateFactor(epoch: 10, epochs: 10, finalFraction: 0.01, cosine: true) - 0.01) < 1e-12)
        #expect(YOLOParameterGroup.of("b2.cv1.bn.weight") == .normalization)
        #expect(YOLOParameterGroup.of("head.linear.bias") == .bias)
        #expect(YOLOParameterGroup.of("b0.conv.weight") == .decayed)
    }

    @Test("Un-fusing an identity BatchNorm keeps evaluation outputs and matches training-mode outputs")
    func unfuse() {
        MLXRandom.seed(3)
        let block = ConvBlock(cIn: 3, cOut: 4, k: 3, s: 1)
        let bias = MLXRandom.normal([4])
        block.bn.update(parameters: ModuleParameters.unflattened([
            "weight": MLXArray.ones([4]), "bias": bias, "running_mean": MLXArray.zeros([4]),
            "running_var": MLXArray.full([4], values: MLXArray(Float(1 - 1e-3))),
        ]))
        block.train(false)
        let x = MLXRandom.normal([2, 8, 8, 3]) * 2 + 0.5
        let before = block(x)
        let calibration = YOLOBatchNormCalibration()
        block.calibration = calibration
        _ = block(x)
        block.calibration = nil
        let stats = calibration.statistics(for: block)!
        block.unfuseBatchNorm(mean: stats.mean, variance: stats.variance)
        #expect(abs(block(x) - before).max().item(Float.self) < 1e-4)
        block.train(true)
        #expect(abs(block(x) - before).max().item(Float.self) < 1e-3)
    }

    @Test("Fused checkpoint keys name the classifier's ConvBlock module paths")
    func fusedBlockPaths() {
        let model = YOLOClassificationModel(scale: .classification(.n), numClasses: 2)
        let current = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let raw = ["b2.bottleneckList.0.cv1.conv.bias": MLXArray.zeros([16]), "head.conv.conv.bias": MLXArray.zeros([1280])]
        let fused = YOLOClassifier.fusedBlocks(raw, current: current)
        let convBlocks = Set(model.namedModules().compactMap { $0.1 is ConvBlock ? $0.0 : nil })
        #expect(fused == ["b2.bottleneckList.0.cv1", "head.conv"])
        #expect(fused.isSubset(of: convBlocks))
    }

    @Test("Augmentation is deterministic per stream and keeps the output geometry")
    func augmentation() {
        let image = ImageDataset(width: 50, height: 30, channels: 3,
                                 data: (0..<(50 * 30 * 3)).map { Double($0 % 255) / 255 })
        let aug = YOLOClassificationAugmentation()
        var r1 = YOLORandom(1, 2, 3), r2 = YOLORandom(1, 2, 3), r3 = YOLORandom(1, 2, 4)
        let a = aug.apply(image, size: 24, random: &r1)
        #expect(a.count == 3 * 24 * 24)
        #expect(a == aug.apply(image, size: 24, random: &r2))
        #expect(a != aug.apply(image, size: 24, random: &r3))
        #expect(a.allSatisfy { $0 >= 0 && $0 <= 1 })
        var r4 = YOLORandom(seed: 0)
        #expect(YOLOClassificationAugmentation.none.apply(image, size: 24, random: &r4)
                == YOLOClassificationPreprocessor(size: 24).planes(image: image))
        let (h, s, v) = YOLOClassificationAugmentation.hsv(0.2, 0.6, 0.4)
        let (r, g, b) = YOLOClassificationAugmentation.rgb(h, s, v)
        #expect(abs(r - 0.2) < 1e-6 && abs(g - 0.6) < 1e-6 && abs(b - 0.4) < 1e-6)
    }

    /// Writes `count` solid-color PNGs per class (red, blue) with slight noise into an image-folder split.
    private func makeSplit(_ root: URL, count: Int, seed: UInt64) throws {
        var random = YOLORandom(seed: seed)
        for (name, rgb) in [("blue", [0.1, 0.2, 0.9]), ("red", [0.9, 0.15, 0.1])] {
            let dir = root.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            for i in 0..<count {
                let (w, h) = (20 + i % 7, 18 + i % 5)
                var data = [Double]()
                for c in 0..<3 { data += (0..<(w * h)).map { _ in min(1, max(0, rgb[c] + random.uniform(-0.1...0.1))) } }
                let png = try #require(ImageDataset(width: w, height: h, channels: 3, data: data).toPNGData())
                try png.write(to: dir.appendingPathComponent("\(i).png"))
            }
        }
    }

    @Test("Training separates two color classes; saved weights reload with identical predictions")
    func endToEnd() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("yolo-cls-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try makeSplit(root.appendingPathComponent("train"), count: 12, seed: 1)
        try makeSplit(root.appendingPathComponent("val"), count: 4, seed: 2)
        let train = try YOLOClassificationDataset(directory: root.appendingPathComponent("train"))
        let val = try YOLOClassificationDataset(directory: root.appendingPathComponent("val"))
        #expect(train.classNames == ["blue", "red"])
        #expect(train.samples.count == 24)

        // Task-local random state: the global MLX state is shared with tests running in parallel.
        let classifier = withRandomState(MLXRandom.RandomState(seed: 0)) {
            YOLOClassifier(scale: .classification(.n), classLabels: train.classNames, imageSize: 32)
        }
        // From scratch, BatchNorm running statistics (momentum 0.03) need ~100 steps to settle.
        var configuration = YOLOClassificationTrainingConfiguration(epochs: 16, batchSize: 4, workers: 4)
        configuration.optimization.optimizer = .adamW
        configuration.optimization.learningRate = 0.002
        configuration.optimization.nominalBatchSize = 4
        configuration.optimization.warmupEpochs = 1
        configuration.augmentation.hue = 0   // hue is the signal
        let epochs = LockedReports()
        let report = try await withRandomState(MLXRandom.RandomState(seed: 1)) {
            try await classifier.train(on: train, validation: val, configuration: configuration) { epochs.add($0) }
        }
        #expect(report.epochs.count == 16)
        #expect(epochs.values.map(\.epoch) == Array(1...16))
        #expect(report.epochs.last!.trainingLoss < report.epochs.first!.trainingLoss)
        #expect(report.epochs.allSatisfy { $0.trainingLoss.isFinite })
        let final = try await classifier.evaluate(on: val)
        #expect(final.top1Accuracy == 1.0, "validation \(final)")

        let file = root.appendingPathComponent("weights.safetensors")
        try await classifier.saveWeights(to: file)
        let reloaded = YOLOClassifier(scale: .classification(.n), numClasses: 2, imageSize: 32)
        try await reloaded.loadWeights(contentsOf: file)
        #expect(await reloaded.classLabels == ["blue", "red"])
        let image = try ImageDataset.load(from: val.samples[0].url)
        let p1 = try await classifier.probabilities(image: image), p2 = try await reloaded.probabilities(image: image)
        #expect(zip(p1, p2).allSatisfy { abs($0 - $1) < 1e-6 })

        // Transfer to a three-class head keeps every backbone tensor and re-initializes only the linear layer.
        let three = YOLOClassifier(scale: .classification(.n), classLabels: ["a", "b", "c"], imageSize: 32)
        let transfer = try await three.loadPretrainedWeights(contentsOf: file)
        #expect(transfer.reinitialized == ["head.linear.bias", "head.linear.weight"])
        let wrongSize = YOLOClassifier(scale: .classification(.s), numClasses: 2, imageSize: 32)
        await #expect(throws: VisionError.self) { try await wrongSize.loadPretrainedWeights(contentsOf: file) }
        await #expect(throws: VisionError.self) { try await three.train(on: train) }
    }
}

@Suite("YOLO classification image folders (G-068)")
struct YOLOClassificationFolderTests {
    private func writePNG(_ dir: URL, _ name: String) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let png = try #require(ImageDataset(width: 4, height: 4, channels: 3,
                                            data: [Double](repeating: 0.5, count: 48)).toPNGData())
        try png.write(to: dir.appendingPathComponent(name))
    }

    private func message(_ body: () throws -> Void) -> String? {
        do { try body(); return nil } catch let VisionError.invalidInput(text) { return text } catch { return "\(error)" }
    }

    @Test("A YOLO detection split is rejected instead of becoming classes 'images' and 'labels'")
    func detectionLayout() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("yolo-g068-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try writePNG(root.appendingPathComponent("images"), "0.png")
        let labels = root.appendingPathComponent("labels")
        try FileManager.default.createDirectory(at: labels, withIntermediateDirectories: true)
        try "0 0.5 0.5 0.2 0.2\n".write(to: labels.appendingPathComponent("0.txt"), atomically: true, encoding: .utf8)
        let text = message { _ = try YOLOClassificationDataset(directory: root) }
        #expect(text?.contains("YOLO detection split") == true)
    }

    @Test("A missing directory reports the read error, not 'no class subdirectories' (A-037)")
    func missingDirectory() {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("yolo-a037-\(UUID().uuidString)")
        let text = message { _ = try YOLOClassificationDataset(directory: root) }
        #expect(text?.hasPrefix("Cannot read \(root.path)") == true)
    }

    @Test("Class folders without images are named in the error")
    func emptyClassFolders() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("yolo-g068-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try writePNG(root.appendingPathComponent("happy"), "0.png")
        let notes = root.appendingPathComponent("notes")
        try FileManager.default.createDirectory(at: notes, withIntermediateDirectories: true)
        try "x".write(to: notes.appendingPathComponent("readme.txt"), atomically: true, encoding: .utf8)
        try FileManager.default.createDirectory(at: root.appendingPathComponent("sad"), withIntermediateDirectories: true)
        let text = message { _ = try YOLOClassificationDataset(directory: root) }
        #expect(text?.contains("notes, sad") == true)
        #expect(text?.contains("happy") == false)
    }

    @Test("Images in nested subfolders still count for their class")
    func nestedImages() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("yolo-g068-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try writePNG(root.appendingPathComponent("a").appendingPathComponent("batch1"), "0.png")
        try writePNG(root.appendingPathComponent("b"), "1.png")
        let dataset = try YOLOClassificationDataset(directory: root)
        #expect(dataset.classNames == ["a", "b"])
        #expect(dataset.samples.map(\.label) == [0, 1])
    }
}

@Suite("YOLO classification crops from detection splits (G-068)")
struct YOLOClassificationCropTests {
    /// A 40×20 image: red left half, blue right half (planar RGB).
    private func writeSplitImage(_ url: URL) throws {
        let (w, h) = (40, 20)
        var data = [Double](repeating: 0, count: 3 * w * h)
        for y in 0..<h { for x in 0..<w {
            let left = x < w / 2
            data[0 * w * h + y * w + x] = left ? 1 : 0
            data[2 * w * h + y * w + x] = left ? 0 : 1
        } }
        let png = try #require(ImageDataset(width: w, height: h, channels: 3, data: data).toPNGData())
        try png.write(to: url)
    }

    private func box(_ x0: Double, _ y0: Double, _ x1: Double, _ y1: Double, _ label: String) -> BoundingBox {
        BoundingBox(xMin: x0, yMin: y0, xMax: x1, yMax: y1, confidence: 1, classLabel: label)
    }

    @Test("Labeled boxes become class folders of exact, unresampled crops that reload as an image folder")
    func cropsBoxes() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("yolo-crops-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let image = root.appendingPathComponent("face.png")
        try writeSplitImage(image)
        let samples = [
            YOLODatasetSample(imageURL: image, labelURL: nil,
                              groundTruth: [box(0, 0, 0.5, 1, "red"), box(0.5, 0.25, 1, 0.75, "blue"),
                                            box(0.1, 0.1, 0.11, 0.11, "red")]),   // 0.4 × 0.2 px: skipped
            YOLODatasetSample(imageURL: root.appendingPathComponent("missing.png"), labelURL: nil, groundTruth: []),
        ]
        let output = root.appendingPathComponent("crops")
        let dataset = try YOLOClassificationDataset(croppingDetectionSamples: samples, into: output)
        #expect(dataset.classNames == ["blue", "red"])
        #expect(dataset.samples.map(\.label) == [0, 1])
        let blue = try ImageDataset.load(from: dataset.samples[0].url)
        let red = try ImageDataset.load(from: dataset.samples[1].url)
        #expect((blue.width, blue.height) == (20, 10))
        #expect((red.width, red.height) == (20, 20))
        let pixels = 20 * 10
        #expect(blue.data[2 * pixels..<3 * pixels].allSatisfy { $0 > 0.99 } && blue.data[0..<pixels].allSatisfy { $0 < 0.01 })
        #expect(red.data[0..<400].allSatisfy { $0 > 0.99 })
        let reloaded = try YOLOClassificationDataset(directory: output)
        #expect(reloaded.classNames == dataset.classNames)
        #expect(reloaded.samples.map(\.label) == dataset.samples.map(\.label))
        #expect(reloaded.samples.map(\.url.lastPathComponent) == dataset.samples.map(\.url.lastPathComponent))
    }

    @Test("Padding is clamped to the image; listed classes keep their indices and unlisted boxes are skipped")
    func paddingAndClassNames() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("yolo-crops-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let image = root.appendingPathComponent("face.png")
        try writeSplitImage(image)
        let samples = [YOLODatasetSample(imageURL: image, labelURL: nil,
                                         groundTruth: [box(0.25, 0.25, 0.5, 0.75, "red"), box(0.5, 0, 1, 1, "other")])]
        let dataset = try YOLOClassificationDataset(croppingDetectionSamples: samples,
                                                    into: root.appendingPathComponent("crops"),
                                                    classNames: ["neutral", "red"], padding: 0.5)
        #expect(dataset.classNames == ["neutral", "red"])
        #expect(dataset.samples.map(\.label) == [1])
        let crop = try ImageDataset.load(from: dataset.samples[0].url)
        #expect((crop.width, crop.height) == (20, 20))   // 10×10 box + 5 px each side, clamped vertically
    }

    @Test("Invalid settings and samples without usable boxes throw")
    func invalidInput() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("yolo-crops-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let image = root.appendingPathComponent("face.png")
        try writeSplitImage(image)
        let out = root.appendingPathComponent("crops")
        let one = [YOLODatasetSample(imageURL: image, labelURL: nil, groundTruth: [box(0, 0, 0.5, 1, "red")])]
        #expect(throws: VisionError.self) { try YOLOClassificationDataset(croppingDetectionSamples: one, into: out, padding: -1) }
        #expect(throws: VisionError.self) { try YOLOClassificationDataset(croppingDetectionSamples: one, into: out, minimumSize: 0) }
        #expect(throws: VisionError.self) { try YOLOClassificationDataset(croppingDetectionSamples: one, into: out, classNames: [".."]) }
        #expect(throws: VisionError.self) { try YOLOClassificationDataset(croppingDetectionSamples: one, into: out, minimumSize: 50) }
        #expect(throws: VisionError.self) {
            try YOLOClassificationDataset(croppingDetectionSamples: [YOLODatasetSample(imageURL: image, labelURL: nil, groundTruth: [])],
                                          into: out)
        }
        let broken = root.appendingPathComponent("broken.png")
        try Data("not an image".utf8).write(to: broken)
        #expect(throws: VisionError.self) {
            try YOLOClassificationDataset(croppingDetectionSamples: [YOLODatasetSample(imageURL: broken, labelURL: nil,
                                                                                       groundTruth: [box(0, 0, 1, 1, "red")])],
                                          into: out)
        }
    }
}

@Suite("YOLO training progress and memory (G-062, G-063)")
struct YOLOTrainingProgressTests {
    @Test("Classifier training reports every batch with running loss, throughput and memory")
    func classifierBatchProgress() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("yolo-progress-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        for (name, value) in [("a", 0.2), ("b", 0.8)] {
            let dir = root.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            for i in 0..<10 {
                let png = try #require(ImageDataset(width: 16, height: 16, channels: 3,
                                                    data: [Double](repeating: value, count: 16 * 16 * 3)).toPNGData())
                try png.write(to: dir.appendingPathComponent("\(i).png"))
            }
        }
        let dataset = try YOLOClassificationDataset(directory: root)
        let classifier = YOLOClassifier(scale: .classification(.n), classLabels: dataset.classNames, imageSize: 32)
        let configuration = YOLOClassificationTrainingConfiguration(epochs: 2, batchSize: 8, workers: 2,
                                                                    mlxCacheLimit: 64 << 20)
        let updates = LockedBatchProgress()
        _ = try await classifier.train(on: dataset, configuration: configuration, batchProgress: { updates.add($0) })
        let values = updates.values
        #expect(values.count == 2 * 3)   // 20 images, batch 8 → 3 batches per epoch
        #expect(values.map(\.batch) == [1, 2, 3, 1, 2, 3])
        #expect(values.map(\.epoch) == [1, 1, 1, 2, 2, 2])
        #expect(zip(values, values.dropFirst()).allSatisfy { $0.fractionComplete < $1.fractionComplete })
        #expect(abs(values.last!.fractionComplete - 1) < 1e-12)
        #expect(values.allSatisfy { ($0.runningLosses["loss"] ?? .nan).isFinite && $0.imagesPerSecond > 0 })
    }

    @Test("Cache scopes apply the requested limit exactly, keep the smallest while overlapping, and restore")
    func cacheScope() {
        final class FakeLimit: @unchecked Sendable {
            let lock = NSLock(); var value = 5_000; var clears = 0
        }
        let fake = FakeLimit()
        let governor = YOLOMLXCacheGovernor(store: .init(
            get: { fake.lock.withLock { fake.value } },
            set: { v in fake.lock.withLock { fake.value = v } },
            clear: { fake.lock.withLock { fake.clears += 1 } }))
        let a = YOLOMLXCacheScope(limit: 9_000, governor: governor)   // raises a lower pre-existing limit
        #expect(fake.value == 9_000)
        let b = YOLOMLXCacheScope(limit: 2_000, governor: governor)   // overlapping: smallest request wins
        #expect(fake.value == 2_000)
        let c = YOLOMLXCacheScope(limit: nil, governor: governor)
        #expect(fake.value == 2_000)
        b.end()                                                       // back to the remaining request
        #expect(fake.value == 9_000)
        a.end()                                                       // only an unbounded scope left
        #expect(fake.value == 5_000)
        c.end()
        #expect(fake.value == 5_000)
        #expect(fake.clears == 3)
    }

    @Test("Cache scopes are capped at a quarter of available memory where the system reports it")
    func cacheScopeCappedByConditions() {
        final class FakeLimit: @unchecked Sendable { let lock = NSLock(); var value = 8_000 }
        let fake = FakeLimit()
        let governor = YOLOMLXCacheGovernor(store: .init(
            get: { fake.lock.withLock { fake.value } },
            set: { v in fake.lock.withLock { fake.value = v } },
            clear: {},
            conditions: { ComputeConditions(thermalState: .nominal, isLowPowerModeEnabled: false, availableMemory: 4_000) }))
        let a = YOLOMLXCacheScope(limit: 9_000, governor: governor)   // above the cap
        #expect(fake.value == 1_000)
        let b = YOLOMLXCacheScope(limit: 500, governor: governor)     // below the cap: kept
        #expect(fake.value == 500)
        b.end()
        #expect(fake.value == 1_000)
        a.end()                                                       // restores the original, uncapped
        #expect(fake.value == 8_000)
    }
}

final class LockedBatchProgress: @unchecked Sendable {
    private let lock = NSLock()
    private var items: [YOLOTrainingBatchProgress] = []
    func add(_ p: YOLOTrainingBatchProgress) { lock.withLock { items.append(p) } }
    var values: [YOLOTrainingBatchProgress] { lock.withLock { items } }
}

final class LockedReports: @unchecked Sendable {
    private let lock = NSLock()
    private var items: [YOLOClassificationEpochReport] = []
    func add(_ r: YOLOClassificationEpochReport) { lock.withLock { items.append(r) } }
    var values: [YOLOClassificationEpochReport] { lock.withLock { items } }
}
#endif // canImport(MLX)
