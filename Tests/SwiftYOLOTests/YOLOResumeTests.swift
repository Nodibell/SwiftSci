#if canImport(MLX)
import Foundation
import MLX
import MLXNN
import Testing
@testable import SwiftVision
@testable import SwiftYOLO

@Suite("YOLO resumable training")
struct YOLOResumeTests {

    private func makeDetectionDataset(_ root: URL, count: Int, seed: UInt64) throws -> [YOLODatasetSample] {
        let images = root.appendingPathComponent("images"), labels = root.appendingPathComponent("labels")
        try FileManager.default.createDirectory(at: images, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: labels, withIntermediateDirectories: true)
        var random = YOLORandom(seed: seed)
        for i in 0..<count {
            let w = 64, h = 64
            var pixels = [Double](repeating: 0.5, count: 3 * w * h)
            let s = Int(random.uniform(16...24)), x0 = Int(random.uniform(2...Double(w - s - 2))), y0 = Int(random.uniform(2...Double(h - s - 2)))
            for y in y0..<(y0 + s) {
                for x in x0..<(x0 + s) {
                    pixels[y * w + x] = 1
                    pixels[w * h + y * w + x] = 0
                    pixels[2 * w * h + y * w + x] = 0
                }
            }
            let png = try #require(ImageDataset(width: w, height: h, channels: 3, data: pixels).toPNGData())
            try png.write(to: images.appendingPathComponent("\(i).png"))
            let line = String(format: "0 %.6f %.6f %.6f %.6f",
                              (Double(x0) + Double(s) / 2) / Double(w),
                              (Double(y0) + Double(s) / 2) / Double(h),
                              Double(s) / Double(w),
                              Double(s) / Double(h))
            try line.write(to: labels.appendingPathComponent("\(i).txt"), atomically: true, encoding: .utf8)
        }
        return try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: images, labelsDirectory: labels,
                                                            classLabels: ["square"])
    }

    private func makeClassificationSplit(_ root: URL, count: Int, seed: UInt64) throws {
        var random = YOLORandom(seed: seed)
        for (name, rgb) in [("blue", [0.1, 0.2, 0.9]), ("red", [0.9, 0.15, 0.1])] {
            let dir = root.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            for i in 0..<count {
                let (w, h) = (24, 24)
                var data = [Double]()
                for c in 0..<3 { data += (0..<(w * h)).map { _ in min(1, max(0, rgb[c] + random.uniform(-0.1...0.1))) } }
                let png = try #require(ImageDataset(width: w, height: h, channels: 3, data: data).toPNGData())
                try png.write(to: dir.appendingPathComponent("\(i).png"))
            }
        }
    }

    @Test("YOLODetector stop-and-resume matches uninterrupted training across optimizer, EMA, and LR schedule")
    func detectorStopAndResumeParity() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("yolo-det-resume-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let train = try makeDetectionDataset(root.appendingPathComponent("train"), count: 6, seed: 1)
        let val = try makeDetectionDataset(root.appendingPathComponent("val"), count: 2, seed: 2)
        let checkpoints = root.appendingPathComponent("checkpoints")
        let initWeights = root.appendingPathComponent("init.safetensors")

        let detA = YOLODetector(scale: .detection(.n), classLabels: ["square"], imageSize: 64)
        try await detA.saveWeights(to: initWeights)
        let detB = YOLODetector(scale: .detection(.n), classLabels: ["square"], imageSize: 64)
        try await detB.loadSafeTensorsWeights(contentsOf: initWeights)

        var opt = YOLOOptimizationSettings(optimizer: .adamW, learningRate: 0.002, nominalBatchSize: 8)
        opt.warmupEpochs = 1
        var aug = YOLODetectionAugmentation()
        aug.closeMosaicEpochs = 1

        let configA = YOLODetectionTrainingConfiguration(
            epochs: 4, batchSize: 4, imageSize: 64, optimization: opt, augmentation: aug,
            seed: 77, workers: 2)
        let reportA = try await detA.train(on: train, validation: val, configuration: configA)
        #expect(reportA.epochs.map(\.epoch) == [1, 2, 3, 4])

        var configB = configA
        configB.checkpointDirectory = checkpoints
        configB.checkpointPeriod = 2
        await #expect(throws: CancellationError.self) {
            _ = try await detB.train(on: train, validation: val, configuration: configB, progress: { epochReport in
                if epochReport.epoch == 2 {
                    withUnsafeCurrentTask { $0?.cancel() }
                }
            })
        }
        let trainingURL = checkpoints.appendingPathComponent("last.training.safetensors")
        #expect(FileManager.default.fileExists(atPath: trainingURL.path))
        #expect(FileManager.default.fileExists(atPath: checkpoints.appendingPathComponent("epoch_2.safetensors").path))

        // Resume from epoch 2 on a fresh YOLODetector with different initial weights.
        let detC = YOLODetector(scale: .detection(.n), classLabels: ["square"], imageSize: 64)
        var configC = configB
        configC.resumeFrom = trainingURL
        let reportC = try await detC.train(on: train, validation: val, configuration: configC)
        #expect(reportC.epochs.map(\.epoch) == [3, 4])
        #expect(reportC.trainingCheckpoint == trainingURL)

        for (a, c) in zip(reportA.epochs.suffix(2), reportC.epochs) {
            #expect(a.epoch == c.epoch)
            #expect(abs(a.learningRate - c.learningRate) < 1e-12)
            #expect(abs(a.boxLoss - c.boxLoss) < 1e-4)
            #expect(abs(a.classificationLoss - c.classificationLoss) < 1e-4)
            #expect(abs(a.distributionFocalLoss - c.distributionFocalLoss) < 1e-4)
        }

        let evalA = try await detA.evaluate(on: val, imageSize: 64)
        let evalC = try await detC.evaluate(on: val, imageSize: 64)
        #expect(abs(evalA.map50_95 - evalC.map50_95) < 1e-4)
        #expect(abs(evalA.map50 - evalC.map50) < 1e-4)
        let finalAURL = root.appendingPathComponent("finalA.safetensors")
        let finalCURL = root.appendingPathComponent("finalC.safetensors")
        try await detA.saveWeights(to: finalAURL)
        try await detC.saveWeights(to: finalCURL)
        let (paramsA, _) = try MLX.loadArraysAndMetadata(url: finalAURL)
        let (paramsC, _) = try MLX.loadArraysAndMetadata(url: finalCURL)
        for (key, aVal) in paramsA {
            let cVal = try #require(paramsC[key])
            #expect(abs(aVal - cVal).max().item(Float.self) < 1e-4, "weight mismatch for \(key)")
        }
    }

    @Test("YOLOClassifier stop-and-resume matches uninterrupted SGD run and handles errors")
    func classifierResumeAndValidation() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("yolo-cls-resume-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try makeClassificationSplit(root.appendingPathComponent("train"), count: 4, seed: 3)
        try makeClassificationSplit(root.appendingPathComponent("val"), count: 2, seed: 4)
        let train = try YOLOClassificationDataset(directory: root.appendingPathComponent("train"))
        let val = try YOLOClassificationDataset(directory: root.appendingPathComponent("val"))
        let checkpoints = root.appendingPathComponent("checkpoints")
        let initWeights = root.appendingPathComponent("cls-init.safetensors")

        let clsA = YOLOClassifier(scale: .classification(.n), classLabels: train.classNames, imageSize: 32)
        try await clsA.saveWeights(to: initWeights)
        let clsB = YOLOClassifier(scale: .classification(.n), classLabels: train.classNames, imageSize: 32)
        try await clsB.loadWeights(contentsOf: initWeights)

        var opt = YOLOOptimizationSettings(optimizer: .sgd, learningRate: 0.01, cosineSchedule: true, nominalBatchSize: 4)
        opt.warmupEpochs = 1
        var aug = YOLOClassificationAugmentation()
        aug.hue = 0

        let configA = YOLOClassificationTrainingConfiguration(
            epochs: 4, batchSize: 4, optimization: opt, augmentation: aug, seed: 55, workers: 2)
        let reportA = try await clsA.train(on: train, validation: val, configuration: configA)
        #expect(reportA.epochs.map(\.epoch) == [1, 2, 3, 4])

        var configB = configA
        configB.checkpointDirectory = checkpoints
        await #expect(throws: CancellationError.self) {
            _ = try await clsB.train(on: train, validation: val, configuration: configB, progress: { epochReport in
                if epochReport.epoch == 2 {
                    withUnsafeCurrentTask { $0?.cancel() }
                }
            })
        }
        let trainingURL = checkpoints.appendingPathComponent("last.training.safetensors")
        #expect(FileManager.default.fileExists(atPath: trainingURL.path))

        let clsC = YOLOClassifier(scale: .classification(.n), classLabels: train.classNames, imageSize: 32)
        var configC = configB
        configC.resumeFrom = trainingURL
        let reportC = try await clsC.train(on: train, validation: val, configuration: configC)
        #expect(reportC.epochs.map(\.epoch) == [3, 4])
        #expect(reportC.trainingCheckpoint == trainingURL)

        for (a, c) in zip(reportA.epochs.suffix(2), reportC.epochs) {
            #expect(abs(a.learningRate - c.learningRate) < 1e-12)
            #expect(abs(a.trainingLoss - c.trainingLoss) < 1e-4)
        }
        let sampleImage = try ImageDataset.load(from: val.samples[0].url)
        let probsA = try await clsA.probabilities(image: sampleImage)
        let probsC = try await clsC.probabilities(image: sampleImage)
        for (pa, pc) in zip(probsA, probsC) {
            #expect(abs(pa - pc) < 1e-4)
        }

        // Completed run (epochs <= completedEpoch) returns cleanly with 0 epochs run.
        var doneConfig = configC
        doneConfig.epochs = 4
        doneConfig.resumeFrom = trainingURL
        let clsDone = YOLOClassifier(scale: .classification(.n), classLabels: train.classNames, imageSize: 32)
        let doneReport = try await clsDone.train(on: train, validation: val, configuration: doneConfig)
        #expect(doneReport.epochs.isEmpty)

        // Mismatched task/size/optimizer/corrupt file rejects cleanly.
        let wrongSize = YOLOClassifier(scale: .classification(.s), classLabels: train.classNames, imageSize: 32)
        await #expect(throws: VisionError.self) { _ = try await wrongSize.train(on: train, configuration: configC) }

        let wrongDet = YOLODetector(scale: .detection(.n), classLabels: train.classNames, imageSize: 32)
        await #expect(throws: VisionError.self) {
            _ = try await wrongDet.train(
                on: try makeDetectionDataset(root.appendingPathComponent("det"), count: 2, seed: 9),
                configuration: YOLODetectionTrainingConfiguration(epochs: 4, batchSize: 2, imageSize: 32, resumeFrom: trainingURL))
        }

        var badOptConfig = configC
        badOptConfig.optimization.optimizer = .adamW
        await #expect(throws: VisionError.self) { _ = try await clsDone.train(on: train, configuration: badOptConfig) }
    }
}
#endif
