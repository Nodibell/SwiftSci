#if canImport(MLX) && canImport(ImageIO) && canImport(CoreGraphics)
import CoreGraphics
import Foundation
import ImageIO
import MLX
import MLXNN
import Testing
import SwiftPreprocessing
import SwiftSafeTensors
@testable import SwiftVision

/// `YOLOXTrainer`: the dataset, multiscale resizing, weight files and a short training run.
@Suite("YOLOX trainer", .serialized)
struct YOLOXTrainerTests {

    private static func fixtures(_ name: String) throws -> SafeTensorsFile {
        let directory = try #require(Bundle.module.url(forResource: "Fixtures", withExtension: nil))
        return try SafeTensorsFile(contentsOf: directory.appendingPathComponent(name))
    }

    /// Writes a PNG of `width × height` RGB pixels.
    private static func writePNG(_ rgb: [UInt8], width: Int, height: Int, to url: URL) throws {
        var rgba = [UInt8](repeating: 255, count: width * height * 4)
        for p in 0..<(width * height) {
            rgba[p * 4] = rgb[p * 3]
            rgba[p * 4 + 1] = rgb[p * 3 + 1]
            rgba[p * 4 + 2] = rgb[p * 3 + 2]
        }
        let data = Data(rgba) as CFData
        let provider = try #require(CGDataProvider(data: data))
        let image = try #require(CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
        let destination = try #require(CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        #expect(CGImageDestinationFinalize(destination))
    }

    /// A small dataset: grey noise with red squares (class 0) and blue bars (class 1).
    private static func makeDataset(count: Int, seed: UInt64) throws -> (URL, [YOLODatasetSample]) {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("yolox-trainer-\(UUID().uuidString)")
        let images = root.appendingPathComponent("images"), labels = root.appendingPathComponent("labels")
        try FileManager.default.createDirectory(at: images, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: labels, withIntermediateDirectories: true)
        var generator = YOLODatasetSampling.Generator(seed: seed)
        for i in 0..<count {
            let (w, h) = (96, 72)
            var rgb = (0..<(w * h * 3)).map { _ in UInt8(100 + Int.random(in: 0..<40, using: &generator)) }
            var lines: [String] = []
            for object in 0..<2 {
                let classID = (i + object) % 2
                let (bw, bh) = classID == 0 ? (20, 20) : (30, 12)
                let x0 = Int.random(in: 0..<(w - bw), using: &generator), y0 = Int.random(in: 0..<(h - bh), using: &generator)
                for y in y0..<(y0 + bh) {
                    for x in x0..<(x0 + bw) {
                        let p = (y * w + x) * 3
                        (rgb[p], rgb[p + 1], rgb[p + 2]) = classID == 0 ? (220, 30, 30) : (30, 30, 220)
                    }
                }
                lines.append(String(format: "%d %.6f %.6f %.6f %.6f", classID, (Double(x0) + Double(bw) / 2) / Double(w),
                                    (Double(y0) + Double(bh) / 2) / Double(h), Double(bw) / Double(w), Double(bh) / Double(h)))
            }
            try writePNG(rgb, width: w, height: h, to: images.appendingPathComponent(String(format: "%03d.png", i)))
            try lines.joined(separator: "\n").write(to: labels.appendingPathComponent(String(format: "%03d.txt", i)),
                                                    atomically: true, encoding: .utf8)
        }
        let samples = try YOLOAnnotationParser.parseDatasetSamples(
            imagesDirectory: images, labelsDirectory: labels, classLabels: ["square", "bar"])
        return (root, samples)
    }

    @Test("Multiscale resizing matches F.interpolate(bilinear, align_corners=False)")
    func interpolate() throws {
        let file = try Self.fixtures("yolox-optimization.safetensors")
        let input = try #require(file.tensors["resize.input"])
        let batch = MLXArray(try input.floats(), input.shape)
        for (h, w) in [(48, 64), (96, 128), (32, 160)] {
            let expected = try #require(file.tensors["resize.\(h)x\(w)"])
            let actual = YOLOXTrainer.interpolate(batch, height: h, width: w)
            let difference = abs(actual - MLXArray(try expected.floats(), expected.shape)).max().item(Float.self)
            // Values span 0-255; float32 rounding of the weights leaves ~1e-5 of that.
            #expect(actual.shape == expected.shape && difference < 255 * 2e-5, "\(h)x\(w): max difference \(difference)")
        }
    }

    @Test("The dataset resizes images to fit the input and clips boxes like COCODataset")
    func dataset() throws {
        let (root, samples) = try Self.makeDataset(count: 2, seed: 3)
        defer { try? FileManager.default.removeItem(at: root) }
        let dataset = try YOLOXTrainingDataset(samples: samples, classNames: ["square", "bar"], inputSize: 64)
        let (image, labels) = try dataset.load(0)
        let r = min(64.0 / 72, 64.0 / 96)
        #expect(image.width == Int(96 * r) && image.height == Int(72 * r))
        #expect(labels.count == 2)
        for (label, box) in zip(labels, samples[0].groundTruth) {
            #expect(abs(label.x1 - box.xMin * 96 * r) < 1e-6 && abs(label.y2 - box.yMax * 72 * r) < 1e-6)
        }
        // A decoded pixel inside a red square is BGR (30, 30, 220).
        let (fullImage, _) = (try YOLOXTrainingDataset.decode(samples[0].imageURL), 0)
        let square = try #require(samples[0].groundTruth.first { $0.classLabel == "square" })
        let (cx, cy) = (Int((square.xMin + square.xMax) / 2 * 96), Int((square.yMin + square.yMax) / 2 * 72))
        let p = (cy * 96 + cx) * 3
        #expect(Array(fullImage.pixels[p..<(p + 3)]) == [30, 30, 220])

        #expect(throws: VisionError.self) {
            try YOLOXTrainingDataset(samples: samples, classNames: ["square"], inputSize: 64)
        }
    }

    @Test("Weight files round-trip and pretrained weights skip mismatched class predictions")
    func weights() throws {
        let source = YOLOXModel(configuration: .init(depth: 0.33, width: 0.0625, numClasses: 3))
        try source.loadWeights(Self.fixtures("yolox-tiny-random.weights.safetensors"))
        let file = try source.weightsFile()
        #expect(file.tensors.keys.contains("backbone.backbone.stem.conv.bn.num_batches_tracked"))
        let copy = YOLOXModel(configuration: .init(depth: 0.33, width: 0.0625, numClasses: 3))
        try copy.loadWeights(SafeTensorsFile(data: file.serialized()))
        let images = MLXRandom.uniform(low: 0, high: 255, [1, 64, 96, 3], key: MLXRandom.key(1))
        #expect(abs(source(images) - copy(images)).max().item(Float.self) < 1e-6)

        let oneClass = YOLOXModel(configuration: .init(depth: 0.33, width: 0.0625, numClasses: 1))
        oneClass.initializeBiases()
        let skipped = try oneClass.loadPretrainedWeights(file)
        #expect(skipped == ["head.cls_preds.0.bias", "head.cls_preds.0.weight", "head.cls_preds.1.bias",
                            "head.cls_preds.1.weight", "head.cls_preds.2.bias", "head.cls_preds.2.weight"])
        let stem = oneClass.parameters().flattened().first { $0.0 == "backbone.backbone.stem.conv.conv.weight" }!.1
        let sourceStem = source.parameters().flattened().first { $0.0 == "backbone.backbone.stem.conv.conv.weight" }!.1
        #expect(abs(stem - sourceStem).max().item(Float.self) == 0)
        #expect(abs(oneClass.head.clsPreds[0].bias![0].item(Float.self) - Float(-log(99.0))) < 1e-5)
    }

    @Test("Presets follow YOLOX's exps; Mosaic closes when YOLOX's trainer closes it")
    func configuration() {
        let nano = YOLOXTrainingConfiguration(size: .nano)
        #expect(nano.inputSize == 416 && nano.multiscaleRange == 10...20 && nano.mosaicScale == 0.5...1.5
                && !nano.enableMixup && nano.mosaicProbability == 0.5)
        let tiny = YOLOXTrainingConfiguration(size: .tiny)
        #expect(!tiny.enableMixup && tiny.mosaicProbability == 1)
        let s = YOLOXTrainingConfiguration(size: .s)
        #expect(s.inputSize == 640 && s.multiscaleRange == 15...25 && s.mosaicScale == 0.1...2 && s.enableMixup)
        // before_epoch: epoch + 1 == max_epoch - no_aug_epochs, so 16 epochs of 300 run without Mosaic.
        #expect(s.closingEpoch == 284)
    }

    @Test("A short run trains, evaluates, keeps the best weights and can stop early")
    func training() throws {
        let (root, samples) = try Self.makeDataset(count: 6, seed: 9)
        defer { try? FileManager.default.removeItem(at: root) }
        let model = YOLOXModel(configuration: .init(depth: 0.33, width: 0.0625, numClasses: 2))
        model.initializeBiases()
        var configuration = YOLOXTrainingConfiguration(size: .nano)
        configuration.inputSize = 64
        configuration.multiscaleRange = 2...3
        configuration.batchSize = 2
        configuration.epochs = 4
        configuration.warmupEpochs = 1
        configuration.noAugmentationEpochs = 1
        configuration.evaluationInterval = 2
        configuration.learningRatePerImage = 0.01
        let trainer = try YOLOXTrainer(model: model, classNames: ["square", "bar"], configuration: configuration)
        var reports: [YOLOXTrainingProgress] = []
        let result = try trainer.train(on: samples, validation: samples, progress: { reports.append($0) })
        #expect(result.iterations == 12 && reports.count == 12 && !result.stopped)
        #expect(reports.allSatisfy { $0.totalLoss.isFinite })
        #expect(reports[0].learningRate == 0, "warm-up starts at 0")
        #expect(reports.filter { $0.epoch >= 3 }.allSatisfy { $0.l1Loss > 0 } && reports[0].l1Loss == 0,
                "L1 from the closing epoch (epoch 3 of 4)")
        #expect(Set(reports.map(\.inputSize)).isSubset(of: [64, 96]))
        // Evaluations after epoch 2 and, once augmentation stops, every epoch.
        #expect(result.evaluations.map(\.epoch) == [2, 3, 4])
        #expect(result.best != nil)
        let detector = try trainer.detector()
        #expect(detector.inputWidth == 64)

        let stopping = try YOLOXTrainer(model: model, classNames: ["square", "bar"], configuration: configuration)
        let stopped = try stopping.train(on: samples, progress: { if $0.iteration == 2 { stopping.requestStop() } })
        #expect(stopped.stopped && stopped.iterations == 2)
    }

    @Test("The buffer cache limit is capped at a quarter of available memory and lowered as it shrinks")
    func cacheLimitFollowsAvailableMemory() throws {
        let (root, samples) = try Self.makeDataset(count: 4, seed: 3)
        defer { try? FileManager.default.removeItem(at: root) }
        let model = YOLOXModel(configuration: .init(depth: 0.33, width: 0.0625, numClasses: 2))
        var configuration = YOLOXTrainingConfiguration(size: .nano)
        configuration.inputSize = 64
        configuration.multiscaleRange = nil
        configuration.batchSize = 2
        configuration.epochs = 2
        configuration.warmupEpochs = 1
        configuration.noAugmentationEpochs = 0
        configuration.evaluationInterval = 0
        let trainer = try YOLOXTrainer(model: model, classNames: ["square", "bar"], configuration: configuration)
        final class Available: @unchecked Sendable { let lock = NSLock(); var bytes = 400 << 20 }
        let available = Available()
        trainer.conditionsProvider = {
            ComputeConditions(thermalState: .nominal, isLowPowerModeEnabled: false,
                              availableMemory: available.lock.withLock { available.bytes })
        }
        let before = Memory.cacheLimit
        var limits: [Int] = []
        _ = try trainer.train(on: samples) { progress in
            limits.append(Memory.cacheLimit)
            if progress.iteration == 2 { available.lock.withLock { available.bytes = 200 << 20 } }
        }
        #expect(limits.first == 100 << 20, "4 GiB configured, capped at a quarter of 400 MiB")
        #expect(limits.last == 50 << 20, "lowered once available memory halves")
        #expect(Memory.cacheLimit == before)
    }

    @Test("Concurrent train() enforces single-flight exclusion and requestStop() cancels cleanly from another task")
    func concurrentSingleFlightAndStop() async throws {
        let (root, samples) = try Self.makeDataset(count: 4, seed: 11)
        defer { try? FileManager.default.removeItem(at: root) }

        let model = YOLOXModel(configuration: .init(depth: 0.33, width: 0.0625, numClasses: 2))
        model.initializeBiases()
        var configuration = YOLOXTrainingConfiguration(size: .nano)
        configuration.inputSize = 64
        configuration.multiscaleRange = nil
        configuration.batchSize = 2
        configuration.epochs = 10
        configuration.warmupEpochs = 1
        configuration.noAugmentationEpochs = 0
        configuration.evaluationInterval = 0
        let trainer = try YOLOXTrainer(model: model, classNames: ["square", "bar"], configuration: configuration)

        let started = DispatchSemaphore(value: 0)
        final class SignalFlag: @unchecked Sendable {
            private let lock = NSLock()
            private var fired = false
            func fireOnce(_ semaphore: DispatchSemaphore) {
                let shouldSignal = lock.withLock {
                    guard !fired else { return false }
                    fired = true
                    return true
                }
                if shouldSignal { semaphore.signal() }
            }
        }
        let flag = SignalFlag()

        let activeTraining = Task.detached {
            try trainer.train(on: samples, progress: { _ in
                flag.fireOnce(started)
            })
        }

        // Wait until activeTraining enters the iteration loop so isTraining == true is guaranteed.
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            DispatchQueue.global().async {
                started.wait()
                continuation.resume()
            }
        }

        let concurrentRejection = Task.detached {
            try trainer.train(on: samples)
        }
        await #expect(throws: VisionError.self) {
            _ = try await concurrentRejection.value
        }

        trainer.requestStop()
        let result = try await activeTraining.value
        #expect(result.stopped)
        #expect(result.iterations >= 1 && result.iterations < 20)

        // Single-flight flag resets on completion, so the same trainer accepts a follow-up run.
        let followUp = try trainer.train(on: samples, progress: { progress in
            if progress.iteration == 1 { trainer.requestStop() }
        })
        #expect(followUp.stopped && followUp.iterations == 1)
    }
}
#endif
