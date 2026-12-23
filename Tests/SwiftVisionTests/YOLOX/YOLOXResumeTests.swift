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

@Suite("YOLOX resumable training", .serialized)
struct YOLOXResumeTests {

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

    private static func makeDataset(count: Int, seed: UInt64) throws -> (URL, [YOLODatasetSample]) {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("yolox-resume-\(UUID().uuidString)")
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

    private static func makeTinyModel(copying source: YOLOXModel? = nil) throws -> YOLOXModel {
        let model = YOLOXModel(configuration: .init(depth: 0.33, width: 0.0625, numClasses: 2))
        if let source {
            try model.loadWeights(source.weightsFile())
        } else {
            model.initializeBiases()
        }
        return model
    }

    @Test("Stop-and-resume produces parity with uninterrupted training")
    func stopAndResumeParity() throws {
        // Run on MLX's CPU device so floating-point reductions in Conv2d backward are deterministic
        // (Metal GPU atomic reductions introduce ~1e-5 ULP jitter that can flip discrete SimOTA assignments).
        try Device.withDefaultDevice(.cpu) {
            try runStopAndResumeParity()
        }
    }

    private func runStopAndResumeParity() throws {
        let (root, samples) = try Self.makeDataset(count: 4, seed: 17)
        defer { try? FileManager.default.removeItem(at: root) }
        let checkpoints = root.appendingPathComponent("checkpoints")

        let base = try Self.makeTinyModel()
        let modelA = try Self.makeTinyModel(copying: base)
        let modelB = try Self.makeTinyModel(copying: base)

        var configA = YOLOXTrainingConfiguration(size: .nano)
        configA.inputSize = 64
        configA.multiscaleRange = 2...3
        configA.batchSize = 2
        configA.epochs = 4
        configA.warmupEpochs = 1
        configA.noAugmentationEpochs = 1
        configA.evaluationInterval = 2
        configA.learningRatePerImage = 0.01 / 64
        configA.seed = 42

        // Uninterrupted 4-epoch reference run.
        let trainerA = try YOLOXTrainer(model: modelA, classNames: ["square", "bar"], configuration: configA)
        var progressA: [YOLOXTrainingProgress] = []
        let resultA = try trainerA.train(on: samples, validation: samples, progress: { progressA.append($0) })
        #expect(resultA.iterations == 8)
        #expect(!resultA.stopped)

        // Interrupted run: stop cleanly after epoch 2 completes and writes last.training.safetensors.
        var configB = configA
        configB.checkpointDirectory = checkpoints
        configB.checkpointPeriod = 2
        let trainerB = try YOLOXTrainer(model: modelB, classNames: ["square", "bar"], configuration: configB)
        var progressB: [YOLOXTrainingProgress] = []
        let resultB = try trainerB.train(on: samples, validation: samples, progress: { report in
            progressB.append(report)
            if report.epoch == 2 && report.iteration == report.iterationsPerEpoch {
                trainerB.requestStop()
            }
        })
        for (a, b) in zip(progressA.prefix(4), progressB) {
            #expect(abs(a.totalLoss - b.totalLoss) < 1e-4, "pre-stop mismatch epoch \(a.epoch) iter \(a.iteration)")
        }
        #expect(resultB.stopped)
        #expect(resultB.iterations == 4)
        let trainingURL = try #require(resultB.trainingCheckpoint)
        let files = Set(try FileManager.default.contentsOfDirectory(atPath: checkpoints.path))
        #expect(files == ["last.safetensors", "best.safetensors", "epoch_2.safetensors", "last.training.safetensors"])

        // Resume on a fresh model instance for the remaining epochs 3 and 4.
        let modelC = try Self.makeTinyModel()
        var configC = configB
        configC.resumeFrom = trainingURL
        let trainerC = try YOLOXTrainer(model: modelC, classNames: ["square", "bar"], configuration: configC)
        var progressC: [YOLOXTrainingProgress] = []
        let resultC = try trainerC.train(on: samples, validation: samples, progress: { progressC.append($0) })
        #expect(!resultC.stopped)
        #expect(resultC.iterations == 4)
        #expect(progressC.map(\.epoch) == [3, 3, 4, 4])

        // Learning rates, losses, and input sizes at epochs 3-4 match uninterrupted run A.
        let tailA = Array(progressA.suffix(4))
        for (a, c) in zip(tailA, progressC) {
            #expect(a.epoch == c.epoch)
            #expect(a.iteration == c.iteration)
            #expect(a.inputSize == c.inputSize)
            #expect(abs(a.learningRate - c.learningRate) < 1e-12)
            #expect(abs(a.totalLoss - c.totalLoss) < 1e-4)
            #expect(abs(a.l1Loss - c.l1Loss) < 1e-4)
        }

        // Final averaged weights match within tight numerical tolerance (< 1e-4).
        let weightsA = Dictionary(uniqueKeysWithValues: trainerA.trainedModel(best: false).parameters().flattened())
        let weightsC = Dictionary(uniqueKeysWithValues: trainerC.trainedModel(best: false).parameters().flattened())
        for (key, aVal) in weightsA {
            let cVal = try #require(weightsC[key])
            let diff = abs(aVal - cVal).max().item(Float.self)
            #expect(diff < 1e-4, "weight mismatch for \(key): \(diff)")
        }
        #expect(resultC.evaluations.map(\.epoch) == [3, 4])
        #expect(abs(resultA.evaluations.last!.metrics.map50_95 - resultC.evaluations.last!.metrics.map50_95) < 1e-4)
    }

    @Test("Completed run returns 0 epochs when resumed at target epochs, and writes best without validation")
    func completedAndNoValidationCheckpoints() throws {
        let (root, samples) = try Self.makeDataset(count: 4, seed: 23)
        defer { try? FileManager.default.removeItem(at: root) }
        let checkpoints = root.appendingPathComponent("checkpoints")

        let model = try Self.makeTinyModel()
        var config = YOLOXTrainingConfiguration(size: .nano)
        config.inputSize = 64
        config.multiscaleRange = nil
        config.batchSize = 2
        config.epochs = 2
        config.warmupEpochs = 0
        config.noAugmentationEpochs = 0
        config.evaluationInterval = 0
        config.checkpointDirectory = checkpoints

        let trainer = try YOLOXTrainer(model: model, classNames: ["square", "bar"], configuration: config)
        let first = try trainer.train(on: samples)
        #expect(first.iterations == 4)
        let trainingURL = try #require(first.trainingCheckpoint)
        #expect(FileManager.default.fileExists(atPath: checkpoints.appendingPathComponent("best.safetensors").path))
        #expect(FileManager.default.fileExists(atPath: checkpoints.appendingPathComponent("last.safetensors").path))

        // Resuming with epochs <= completedEpoch runs 0 additional epochs cleanly.
        let model2 = try Self.makeTinyModel()
        config.resumeFrom = trainingURL
        let trainer2 = try YOLOXTrainer(model: model2, classNames: ["square", "bar"], configuration: config)
        var resumedProgress: [YOLOXTrainingProgress] = []
        let noop = try trainer2.train(on: samples, progress: { resumedProgress.append($0) })
        #expect(noop.iterations == 0 && resumedProgress.isEmpty && !noop.stopped)

        // Extending to 4 epochs runs epochs [3, 4].
        config.epochs = 4
        let trainer3 = try YOLOXTrainer(model: try Self.makeTinyModel(), classNames: ["square", "bar"], configuration: config)
        let extended = try trainer3.train(on: samples, progress: { resumedProgress.append($0) })
        #expect(extended.iterations == 4)
        #expect(Set(resumedProgress.map(\.epoch)) == [3, 4])
    }

    @Test("Resuming rejects corrupt or mismatched training checkpoints")
    func rejectsInvalidCheckpoints() throws {
        let (root, samples) = try Self.makeDataset(count: 4, seed: 31)
        defer { try? FileManager.default.removeItem(at: root) }
        let checkpoints = root.appendingPathComponent("checkpoints")

        let model = try Self.makeTinyModel()
        var config = YOLOXTrainingConfiguration(size: .nano)
        config.inputSize = 64
        config.multiscaleRange = nil
        config.batchSize = 2
        config.epochs = 1
        config.warmupEpochs = 0
        config.noAugmentationEpochs = 0
        config.evaluationInterval = 0
        config.checkpointDirectory = checkpoints
        let result = try YOLOXTrainer(model: model, classNames: ["square", "bar"], configuration: config).train(on: samples)
        let trainingURL = try #require(result.trainingCheckpoint)
        let inferenceURL = try #require(result.lastCheckpoint)

        // Inference checkpoint (not a training checkpoint) is rejected.
        var badFormatConfig = config
        badFormatConfig.epochs = 2
        badFormatConfig.resumeFrom = inferenceURL
        let badFormatTrainer = try YOLOXTrainer(model: try Self.makeTinyModel(), classNames: ["square", "bar"],
                                                configuration: badFormatConfig)
        #expect(throws: VisionError.self) { _ = try badFormatTrainer.train(on: samples) }

        // Wrong class count is rejected.
        var resumeConfig = config
        resumeConfig.epochs = 2
        resumeConfig.resumeFrom = trainingURL
        let wrongClasses = YOLOXModel(configuration: .init(depth: 0.33, width: 0.0625, numClasses: 3))
        let wrongClassTrainer = try YOLOXTrainer(model: wrongClasses, classNames: ["a", "b", "c"],
                                                 configuration: resumeConfig)
        #expect(throws: VisionError.self) { _ = try wrongClassTrainer.train(on: samples) }

        // Wrong model size is rejected.
        let wrongSize = YOLOXModel(configuration: .init(size: .tiny, numClasses: 2))
        let wrongSizeTrainer = try YOLOXTrainer(model: wrongSize, classNames: ["square", "bar"],
                                                configuration: resumeConfig)
        #expect(throws: VisionError.self) { _ = try wrongSizeTrainer.train(on: samples) }

        // Corrupt file is rejected.
        let corruptURL = root.appendingPathComponent("corrupt.training.safetensors")
        try Data("not a safetensors file".utf8).write(to: corruptURL)
        var corruptConfig = resumeConfig
        corruptConfig.resumeFrom = corruptURL
        let corruptTrainer = try YOLOXTrainer(model: try Self.makeTinyModel(), classNames: ["square", "bar"],
                                              configuration: corruptConfig)
        #expect(throws: VisionError.self) { _ = try corruptTrainer.train(on: samples) }
    }
}
#endif
