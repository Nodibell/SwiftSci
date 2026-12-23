// SPDX-License-Identifier: AGPL-3.0-only
// Part of SwiftSci's YOLO implementation: a Swift/MLX port of Ultralytics YOLO
// (https://github.com/ultralytics/ultralytics, Copyright Ultralytics, AGPL-3.0).
// Unlike the rest of SwiftSci (MIT), this file is licensed under the GNU AGPL-3.0.
// See NOTICE and LICENSE-AGPL-3.0.

// SwiftYOLO runs on MLX; without it the module is empty.
#if canImport(MLX)
import Foundation
import MLX
import MLXNN
import SwiftVision

/// Labeled images for YOLO classification training or evaluation.
public struct YOLOClassificationDataset: Sendable, Equatable {
    /// One labeled image file.
    public struct Sample: Sendable, Hashable {
        /// Image file location.
        public let url: URL
        /// Class index into ``YOLOClassificationDataset/classNames``.
        public let label: Int

        /// Creates a sample.
        public init(url: URL, label: Int) {
            self.url = url
            self.label = label
        }
    }

    /// Class names in label order.
    public let classNames: [String]
    /// Labeled image files.
    public let samples: [Sample]

    /// Image file extensions recognized by ``init(directory:)``.
    public static let imageExtensions: Set<String> = ["jpg", "jpeg", "png", "bmp", "tif", "tiff", "heic", "webp"]

    /// Creates a dataset from explicit samples.
    /// - Throws: `VisionError.invalidInput` if there are no classes or a label is out of range.
    public init(classNames: [String], samples: [Sample]) throws {
        guard !classNames.isEmpty else { throw VisionError.invalidInput("A classification dataset needs at least one class") }
        if let bad = samples.first(where: { !classNames.indices.contains($0.label) }) {
            throw VisionError.invalidInput("Label \(bad.label) of \(bad.url.lastPathComponent) is outside 0..<\(classNames.count)")
        }
        self.classNames = classNames
        self.samples = samples
    }

    /// Loads an image-folder split (`<directory>/<class name>/<image>`), the layout Ultralytics and torchvision use.
    ///
    /// Class names are the subdirectory names sorted alphabetically; files are sorted by path. Every class
    /// subdirectory must contain at least one image (searched recursively), as torchvision's `ImageFolder` requires.
    /// - Throws: `VisionError.invalidInput` if the directory cannot be read (the message carries the file-system
    ///   reason), has no class subdirectories, if a class subdirectory has
    ///   no images, or if the directory is a YOLO detection split (`images/` and `labels/`) rather than an image folder.
    public init(directory: URL) throws {
        let (names, samples) = try SecurityScopedFileAccess.withAccess(to: directory) { () throws -> ([String], [Sample]) in
            let fm = FileManager.default
            let entries: [URL]
            do {
                entries = try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.isDirectoryKey],
                                                     options: [.skipsHiddenFiles])
            } catch {
                throw VisionError.invalidInput("Cannot read \(directory.path): \(error.localizedDescription)")
            }
            let classDirs = entries.filter { (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true }
                .sorted { $0.lastPathComponent < $1.lastPathComponent }
            guard !classDirs.isEmpty else {
                throw VisionError.invalidInput("No class subdirectories in \(directory.path)")
            }
            let names = classDirs.map(\.lastPathComponent)
            if Set(names) == ["images", "labels"] {
                throw VisionError.invalidInput(
                    "\(directory.path) is a YOLO detection split (images/ and labels/), not a classification image folder "
                    + "(<class name>/<image>). Train a YOLODetector on [YOLODatasetSample], or crop the labeled boxes into class "
                    + "folders with YOLOClassificationDataset(croppingDetectionSamples:into:).")
            }
            var samples: [Sample] = []
            var empty: [String] = []
            for (label, dir) in classDirs.enumerated() {
                let files = (fm.enumerator(at: dir, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])?
                    .compactMap { $0 as? URL } ?? [])
                    .filter { Self.imageExtensions.contains($0.pathExtension.lowercased()) }
                    .sorted { $0.path < $1.path }
                if files.isEmpty { empty.append(dir.lastPathComponent) }
                samples += files.map { Sample(url: $0, label: label) }
            }
            guard empty.isEmpty else {
                throw VisionError.invalidInput(
                    "Class folder\(empty.count == 1 ? "" : "s") \(empty.joined(separator: ", ")) in \(directory.path) "
                    + "contain\(empty.count == 1 ? "s" : "") no images (\(Self.imageExtensions.sorted().joined(separator: ", ")))")
            }
            return (names, samples)
        }
        try self.init(classNames: names, samples: samples)
    }
}

/// Settings for ``YOLOClassifier/train(on:validation:configuration:progress:batchProgress:)``.
public struct YOLOClassificationTrainingConfiguration: Sendable, Equatable, Codable {
    /// Number of passes over the training set.
    public var epochs: Int
    /// Images per forward/backward pass.
    public var batchSize: Int
    /// Optimizer, schedule, warmup and EMA settings.
    public var optimization: YOLOOptimizationSettings
    /// Training-time augmentation.
    public var augmentation: YOLOClassificationAugmentation
    /// Seed for shuffling and augmentation.
    public var seed: UInt64
    /// Training batches used to re-estimate BatchNorm statistics when the weights came from a fused export.
    public var calibrationBatches: Int
    /// Images decoded and augmented concurrently.
    public var workers: Int
    /// MLX buffer-cache limit, in bytes, applied while training and validating (default 1 GiB; `nil` keeps the current
    /// limit). It is applied exactly, so it can also raise a lower limit set earlier in the process. Without a bound MLX
    /// keeps freed buffers up to the device memory limit. MLX trims the cache when it next allocates, so the cache can
    /// briefly exceed the limit by the buffers freed since (about 10 % in one YOLOv8n, 640 px, batch 16 epoch). The previous limit is restored and the cache is cleared when
    /// training ends.
    public var mlxCacheLimit: Int?
    /// Folder for training checkpoints (`nil`: none): `last.safetensors` after every epoch, `best.safetensors` whenever
    /// the validation fitness improves, and `epoch_<N>.safetensors` every ``checkpointPeriod`` epochs. Checkpoints hold
    /// the evaluated (EMA) weights and reopen with ``YOLOClassifier/load(contentsOf:)``.
    public var checkpointDirectory: URL?
    /// Also save `epoch_<N>.safetensors` every this many epochs (Ultralytics `save_period`); `nil` saves none.
    public var checkpointPeriod: Int?
    /// URL of a `*.training.safetensors` checkpoint written by ``YOLOClassifier/train(on:validation:configuration:progress:batchProgress:)``
    /// to resume training from.
    public var resumeFrom: URL?

    /// Creates a configuration; defaults follow Ultralytics `yolo classify train` (batch 16).
    public init(epochs: Int = 10, batchSize: Int = 16, optimization: YOLOOptimizationSettings = .init(),
                augmentation: YOLOClassificationAugmentation = .init(), seed: UInt64 = 0, calibrationBatches: Int = 8,
                workers: Int = max(1, ProcessInfo.processInfo.activeProcessorCount - 2),
                mlxCacheLimit: Int? = 1 << 30, checkpointDirectory: URL? = nil, checkpointPeriod: Int? = nil,
                resumeFrom: URL? = nil) {
        self.epochs = epochs
        self.batchSize = batchSize
        self.optimization = optimization
        self.augmentation = augmentation
        self.seed = seed
        self.calibrationBatches = calibrationBatches
        self.workers = workers
        self.mlxCacheLimit = mlxCacheLimit
        self.checkpointDirectory = checkpointDirectory
        self.checkpointPeriod = checkpointPeriod
        self.resumeFrom = resumeFrom
    }
}

/// Classification metrics on a labeled dataset.
public struct YOLOClassificationEvaluation: Sendable, Equatable, Codable {
    /// Mean cross-entropy loss.
    public let loss: Double
    /// Fraction of images whose most likely class is correct.
    public let top1Accuracy: Double
    /// Fraction of images whose class is among the five most likely (1 when there are at most five classes).
    public let top5Accuracy: Double
    /// Number of evaluated images.
    public let count: Int
}

/// Metrics after one training epoch.
public struct YOLOClassificationEpochReport: Sendable, Equatable, Codable {
    /// Epoch number, starting at 1.
    public let epoch: Int
    /// Mean training loss over the epoch.
    public let trainingLoss: Double
    /// Validation metrics of the (EMA) weights after the epoch, when a validation set was given.
    public let validation: YOLOClassificationEvaluation?
    /// Learning rate of the weight group at the end of the epoch.
    public let learningRate: Double
    /// Wall-clock duration in seconds.
    public let seconds: Double
    /// Whether this epoch became the kept (best) epoch.
    public let isBest: Bool
    /// `epoch_<N>.safetensors` written for this epoch, when
    /// ``YOLOClassificationTrainingConfiguration/checkpointPeriod`` selected it.
    public let checkpoint: URL?
}

/// Outcome of a training run.
public struct YOLOClassificationTrainingReport: Sendable, Equatable, Codable {
    /// Per-epoch metrics.
    public let epochs: [YOLOClassificationEpochReport]
    /// Epoch whose weights the classifier keeps: the best validation fitness (mean of top-1 and top-5), or the last
    /// epoch without validation data.
    public let selectedEpoch: Int
    /// Optimizer actually used (``YOLOOptimizerKind/auto`` resolved).
    public let optimizer: YOLOOptimizerKind
    /// Initial learning rate actually used.
    public let learningRate: Double
    /// `best.safetensors` in the checkpoint folder, when one was configured.
    public let bestCheckpoint: URL?
    /// `last.safetensors` in the checkpoint folder, when one was configured.
    public let lastCheckpoint: URL?
    /// `last.training.safetensors` in the checkpoint folder, when one was configured.
    public let trainingCheckpoint: URL?
}

/// A decoded, preprocessed batch in planar layout.
struct YOLOClassificationBatch: Sendable {
    let pixels: [Float]
    let labels: [Int32]
    var count: Int { labels.count }

    /// NHWC images and integer labels.
    func arrays(size: Int) -> (MLXArray, MLXArray) {
        (MLXArray(pixels, [count, 3, size, size]).transposed(0, 2, 3, 1), MLXArray(labels))
    }

    /// Decodes `indices` concurrently, augmenting each image with its own deterministic random stream.
    static func load(_ dataset: YOLOClassificationDataset, indices: ArraySlice<Int>, size: Int,
                     augmentation: YOLOClassificationAugmentation?, seed: UInt64, epoch: Int,
                     workers: Int) async throws -> YOLOClassificationBatch {
        let items = Array(indices)
        let planeSize = 3 * size * size
        let decoded = try await withThrowingTaskGroup(of: (Int, [Float]).self) { group in
            var results = [[Float]](repeating: [], count: items.count)
            var next = 0
            func submit(_ position: Int) {
                let sample = dataset.samples[items[position]]
                group.addTask {
                    let image = try ImageDataset.load(from: sample.url)
                    if let augmentation {
                        var random = YOLORandom(seed, UInt64(epoch), UInt64(items[position]))
                        return (position, augmentation.apply(image, size: size, random: &random))
                    }
                    return (position, YOLOClassificationPreprocessor(size: size).planes(image: image))
                }
            }
            while next < min(max(1, workers), items.count) { submit(next); next += 1 }
            while let (position, pixels) = try await group.next() {
                results[position] = pixels
                if next < items.count { submit(next); next += 1 }
            }
            return results
        }
        var pixels = [Float]()
        pixels.reserveCapacity(items.count * planeSize)
        for image in decoded { pixels += image }
        return YOLOClassificationBatch(pixels: pixels, labels: items.map { Int32(dataset.samples[$0].label) })
    }
}

extension YOLOClassifier {

    /// Computes loss and top-1/top-5 accuracy on a labeled dataset with validation preprocessing.
    ///
    /// MLX's buffer cache is bounded by `mlxCacheLimit` during the call (1 GiB by default; `nil` keeps the current
    /// limit; inside training, validation follows the training run's limit) and cleared afterwards.
    /// - Throws: `VisionError.invalidInput` if the dataset is empty or its class count differs from the model's.
    public func evaluate(on dataset: YOLOClassificationDataset, batchSize: Int = 32,
                         workers: Int = max(1, ProcessInfo.processInfo.activeProcessorCount - 2),
                         mlxCacheLimit: Int? = 1 << 30) async throws
        -> YOLOClassificationEvaluation {
        try checkCompatible(dataset)
        let cache = YOLOMLXCacheScope(limit: isTraining ? nil : mlxCacheLimit)
        defer { cache.end() }
        model.train(false)
        let size = preprocessor.size
        var lossSum = 0.0, top1 = 0, top5 = 0
        let order = Array(dataset.samples.indices)
        for start in stride(from: 0, to: order.count, by: max(1, batchSize)) {
            try Task.checkCancellation()
            let batch = try await YOLOClassificationBatch.load(
                dataset, indices: order[start..<min(start + batchSize, order.count)], size: size,
                augmentation: nil, seed: 0, epoch: 0, workers: workers)
            let (x, y) = batch.arrays(size: size)
            let logits = model(x)
            let loss = crossEntropy(logits: logits, targets: y, reduction: .sum)
            let k = min(5, model.numClasses)
            let ranked = argSort(-logits, axis: -1)[0..., ..<k]
            let hits = ranked .== y.expandedDimensions(axis: -1)
            let first = hits[0..., 0].asType(.int32).sum(), any = hits.any(axis: -1).asType(.int32).sum()
            MLX.eval(loss, first, any)
            lossSum += Double(loss.item(Float.self))
            top1 += Int(first.item(Int32.self))
            top5 += Int(any.item(Int32.self))
        }
        let n = Double(order.count)
        return YOLOClassificationEvaluation(loss: lossSum / n, top1Accuracy: Double(top1) / n,
                                            top5Accuracy: Double(top5) / n, count: order.count)
    }

    /// Fine-tunes (or trains) the classifier natively on MLX, following the Ultralytics training recipe: nominal-batch
    /// gradient accumulation, warmup, linear or cosine decay, parameter groups without decay for biases and
    /// BatchNorm weights, gradient clipping and an exponential moving average of the weights.
    ///
    /// Typical transfer learning: create the classifier with the dataset's class names, load pretrained weights with
    /// ``loadPretrainedWeights(contentsOf:)`` (the classification layer is re-initialized when class counts differ),
    /// then train. When the weights came from a fused ONNX export, BatchNorm statistics are re-estimated on the first
    /// training batches so training starts from the same function.
    ///
    /// The classifier keeps the weights of the best validation epoch (or the last epoch) and the training-set class
    /// names. Do not run inference on the same classifier while it trains. MLX's buffer cache is bounded by
    /// ``YOLOClassificationTrainingConfiguration/mlxCacheLimit`` and cleared when training ends.
    /// - Parameters:
    ///   - training: Training images; its class count must equal the model's.
    ///   - validation: Optional validation images evaluated after every epoch.
    ///   - configuration: Epochs, batch size, optimization and augmentation.
    ///   - progress: Called after every epoch (an unlabeled trailing closure binds here).
    ///   - batchProgress: Called after every training batch (running loss, throughput, memory).
    ///     It runs synchronously on the training task, so keep it fast (for example, hand the value to the main
    ///     actor) — a slow callback slows training.
    /// - Throws: `VisionError.invalidInput` for incompatible datasets or settings, `CancellationError` when the task is
    ///   cancelled, and image decoding errors.
    public func train(on training: YOLOClassificationDataset, validation: YOLOClassificationDataset? = nil,
                      configuration: YOLOClassificationTrainingConfiguration = .init(),
                      progress: (@Sendable (YOLOClassificationEpochReport) -> Void)? = nil,
                      batchProgress: (@Sendable (YOLOTrainingBatchProgress) -> Void)? = nil) async throws
        -> YOLOClassificationTrainingReport {
        try checkCompatible(training)
        let cache = YOLOMLXCacheScope(limit: configuration.mlxCacheLimit)
        isTraining = true
        defer {
            isTraining = false
            cache.end()
        }
        if let validation { try checkCompatible(validation) }
        guard configuration.epochs > 0, configuration.batchSize > 0 else {
            throw VisionError.invalidInput("epochs and batchSize must be positive")
        }
        let size = preprocessor.size
        let epochs = configuration.epochs, batchSize = configuration.batchSize
        let n = training.samples.count
        let batches = (n + batchSize - 1) / batchSize
        let settings = configuration.optimization
        let resolved = YOLOResolvedOptimization(settings: settings, datasetSize: n, batchSize: batchSize,
                                                batchesPerEpoch: batches, epochs: epochs,
                                                classCount: training.classNames.count)
        adoptClassLabels(training.classNames)

        if configuration.resumeFrom == nil && !fusedBatchNormBlocks.isEmpty {
            try await calibrateFusedBatchNorm(on: training, configuration: configuration)
        }

        let optimizer = YOLOOptimizer(kind: resolved.kind)
        var ema = settings.exponentialMovingAverage
            ? YOLOModelEMA(parameters: Dictionary(uniqueKeysWithValues: model.parameters().flattened())) : nil
        let lossAndGradient = valueAndGrad(model: model) { (m: YOLOClassificationModel, x: MLXArray, y: MLXArray) -> MLXArray in
            crossEntropy(logits: m(x), targets: y, reduction: .mean)
        }

        var reports: [YOLOClassificationEpochReport] = []
        var best: (fitness: Double, epoch: Int, weights: [String: MLXArray])?
        var finished = false
        let initialWeights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        defer {
            if !finished {
                // Cancelled or failed: keep the best epoch completed so far, or the starting weights (G-064).
                model.update(parameters: ModuleParameters.unflattened(best?.weights ?? initialWeights))
                model.train(false)
            }
        }
        let checkpointFolder = configuration.checkpointDirectory
        if let checkpointFolder {
            do {
                try SecurityScopedFileAccess.withWriteAccess(to: checkpointFolder) {
                    try FileManager.default.createDirectory(at: checkpointFolder, withIntermediateDirectories: true)
                }
            } catch {
                throw VisionError.invalidInput("Cannot create checkpoint folder \(checkpointFolder.path): \(error.localizedDescription)")
            }
        }
        var accumulated: [String: MLXArray]?
        var lastStep = -1
        var accumulate = resolved.accumulate
        var momentum = resolved.momentum
        let warmup = resolved.warmupIterations
        var groupRates: [YOLOParameterGroup: Double] = [:]
        var effectiveSeed = configuration.seed
        var startEpoch = 0
        var fallbackSelectedEpoch = epochs

        if let resumeURL = configuration.resumeFrom {
            let modelShapes = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
            let trainableShapes = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened().map { ($0.0, $0.1.shape) })
            let restored = try YOLOTrainingCheckpoint.load(
                from: resumeURL,
                expectedTask: .classify,
                expectedScale: scale,
                expectedNumClasses: model.numClasses,
                expectedOptimizerKind: resolved.kind,
                modelShapes: modelShapes,
                trainableShapes: trainableShapes,
                loadSiblingBest: { bestURL in try self.readCheckpoint(bestURL).parameters }
            )
            model.update(parameters: ModuleParameters.unflattened(restored.modelParameters))
            MLX.eval(model.parameters().flattened().map(\.1))
            clearFusedBatchNorm()
            if settings.exponentialMovingAverage {
                if let emaParams = restored.emaParameters {
                    ema = YOLOModelEMA(shadow: emaParams, updates: restored.emaUpdates)
                } else {
                    ema = YOLOModelEMA(parameters: restored.modelParameters)
                }
            } else {
                ema = nil
            }
            optimizer.restoreState(first: restored.optimizerFirst, second: restored.optimizerSecond,
                                   steps: restored.optimizerSteps)
            accumulated = restored.accumulated
            lastStep = restored.rngState.lastStep
            accumulate = restored.rngState.accumulate
            momentum = restored.rngState.momentum
            effectiveSeed = restored.rngState.seed
            startEpoch = restored.completedEpoch
            fallbackSelectedEpoch = restored.bestEpoch
            let hasValidation = validation != nil
            if restored.rngState.hasValidationBest == hasValidation {
                best = (restored.bestFitness, restored.bestEpoch, restored.bestWeights)
            } else if !hasValidation {
                best = (Double(max(0, restored.completedEpoch - 1)), restored.bestEpoch, restored.bestWeights)
            }
        }

        for epoch in startEpoch..<epochs {
            try Task.checkCancellation()
            let started = Date()
            model.train(true)
            var random = YOLORandom(effectiveSeed, UInt64(epoch), 0x5348_5546)
            var order = Array(0..<n)
            order.shuffle(using: &random)
            let scheduled = resolved.learningRate * yoloLearningRateFactor(
                epoch: epoch, epochs: epochs, finalFraction: settings.finalLearningRateFraction,
                cosine: settings.cosineSchedule)
            groupRates = [.decayed: scheduled, .normalization: scheduled, .bias: scheduled]

            func loadBatch(_ index: Int) -> Task<YOLOClassificationBatch, any Error> {
                let slice = order[(index * batchSize)..<min((index + 1) * batchSize, n)]
                return Task.detached { [augmentation = configuration.augmentation, seed = effectiveSeed,
                                        workers = configuration.workers] in
                    try await YOLOClassificationBatch.load(training, indices: slice, size: size,
                                                           augmentation: augmentation, seed: seed, epoch: epoch,
                                                           workers: workers)
                }
            }
            var pending = loadBatch(0)
            var lossSum = 0.0
            var seen = 0
            for index in 0..<batches {
                let batch = try await pending.value
                if index + 1 < batches { pending = loadBatch(index + 1) }
                if Task.isCancelled { pending.cancel(); throw CancellationError() }

                let iteration = index + batches * epoch
                if warmup > 0 && iteration <= warmup {
                    let t = Double(iteration)
                    accumulate = max(1, Int(yoloInterpolate(t, from: 0, to: Double(warmup), 1,
                                                            Double(resolved.accumulate)).rounded()))
                    groupRates[.bias] = yoloInterpolate(t, from: 0, to: Double(warmup), resolved.warmupBiasLearningRate, scheduled)
                    let ramp = yoloInterpolate(t, from: 0, to: Double(warmup), 0, scheduled)
                    groupRates[.decayed] = ramp
                    groupRates[.normalization] = ramp
                    if resolved.kind == .sgd {
                        momentum = yoloInterpolate(t, from: 0, to: Double(warmup), settings.warmupMomentum, resolved.momentum)
                    }
                }

                let (x, y) = batch.arrays(size: size)
                let (loss, gradients) = lossAndGradient(model, x, y)
                let flat = Dictionary(uniqueKeysWithValues: gradients.flattened())
                if let previous = accumulated {
                    accumulated = previous.merging(flat) { $0 + $1 }
                } else {
                    accumulated = flat
                }
                MLX.eval([loss] + Array(accumulated!.values) + model.parameters().flattened().map(\.1))
                lossSum += Double(loss.item(Float.self)) * Double(batch.count)
                seen += batch.count
                if let batchProgress {
                    let elapsed = Date().timeIntervalSince(started)
                    batchProgress(YOLOTrainingBatchProgress(
                        epoch: epoch + 1, epochs: epochs, batch: index + 1, batchesPerEpoch: batches,
                        runningLosses: ["loss": lossSum / Double(seen)],
                        imagesPerSecond: elapsed > 0 ? Double(seen) / elapsed : 0,
                        learningRate: groupRates[.decayed] ?? scheduled, elapsedSeconds: elapsed,
                        activeMemoryBytes: Memory.activeMemory, cacheMemoryBytes: Memory.cacheMemory))
                }

                if iteration - lastStep >= accumulate, let gradientsToApply = accumulated {
                    let clipped = yoloClipGradients(gradientsToApply, maxNorm: settings.gradientClipNorm)
                    let current = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened())
                    let updated = optimizer.step(parameters: current, gradients: clipped, learningRates: groupRates,
                                                 momentum: momentum, weightDecay: resolved.weightDecay)
                    model.update(parameters: ModuleParameters.unflattened(updated))
                    MLX.eval(Array(updated.values) + optimizer.state)
                    accumulated = nil
                    lastStep = iteration
                    ema?.update(from: Dictionary(uniqueKeysWithValues: model.parameters().flattened()))
                }
            }

            // Validate and checkpoint the EMA weights, as Ultralytics does.
            let trainingWeights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
            let evaluatedWeights = ema?.shadow ?? trainingWeights
            model.update(parameters: ModuleParameters.unflattened(evaluatedWeights))
            var metrics: YOLOClassificationEvaluation?
            if let validation {
                metrics = try await evaluate(on: validation, batchSize: batchSize * 2, workers: configuration.workers)
            }
            model.update(parameters: ModuleParameters.unflattened(trainingWeights))

            let fitness = metrics.map { ($0.top1Accuracy + $0.top5Accuracy) / 2 } ?? Double(epoch)
            let improved = best == nil || fitness >= best!.fitness
            if improved { best = (fitness, epoch + 1, evaluatedWeights) }
            var epochCheckpoint: URL?
            if let checkpointFolder {
                try writeCheckpoint(evaluatedWeights, epoch: epoch + 1, to: checkpointFolder.appendingPathComponent("last.safetensors"))
                if improved {
                    try writeCheckpoint(evaluatedWeights, epoch: epoch + 1, to: checkpointFolder.appendingPathComponent("best.safetensors"))
                }
                if let period = configuration.checkpointPeriod, period > 0, (epoch + 1) % period == 0 {
                    let url = checkpointFolder.appendingPathComponent("epoch_\(epoch + 1).safetensors")
                    try writeCheckpoint(evaluatedWeights, epoch: epoch + 1, to: url)
                    epochCheckpoint = url
                }
                let trainingURL = checkpointFolder.appendingPathComponent(YOLOTrainingCheckpoint.filename)
                try YOLOTrainingCheckpoint.write(
                    YOLOTrainingCheckpoint.Snapshot(
                        task: .classify,
                        scale: scale,
                        numClasses: model.numClasses,
                        modelParameters: trainingWeights,
                        emaParameters: ema?.shadow,
                        emaUpdates: ema?.updates ?? 0,
                        optimizer: optimizer,
                        accumulated: accumulated,
                        completedEpoch: epoch + 1,
                        globalStep: (epoch + 1) * batches,
                        bestFitness: best?.fitness ?? fitness,
                        bestEpoch: best?.epoch ?? (epoch + 1),
                        rngState: YOLOTrainingCheckpoint.RNGState(
                            seed: effectiveSeed,
                            lastStep: lastStep,
                            accumulate: accumulate,
                            momentum: momentum,
                            hasValidationBest: validation != nil
                        )
                    ),
                    to: trainingURL
                )
            }
            let report = YOLOClassificationEpochReport(
                epoch: epoch + 1, trainingLoss: lossSum / Double(n), validation: metrics,
                learningRate: groupRates[.decayed] ?? scheduled, seconds: Date().timeIntervalSince(started),
                isBest: improved, checkpoint: epochCheckpoint)
            reports.append(report)
            progress?(report)
        }

        finished = true
        if let best { model.update(parameters: ModuleParameters.unflattened(best.weights)) }
        model.train(false)
        return YOLOClassificationTrainingReport(
            epochs: reports,
            selectedEpoch: best?.epoch ?? fallbackSelectedEpoch,
            optimizer: resolved.kind,
            learningRate: resolved.learningRate,
            bestCheckpoint: checkpointFolder?.appendingPathComponent("best.safetensors"),
            lastCheckpoint: checkpointFolder?.appendingPathComponent("last.safetensors"),
            trainingCheckpoint: checkpointFolder?.appendingPathComponent(YOLOTrainingCheckpoint.filename)
        )
    }

    /// Re-estimates the BatchNorm layers folded from a fused export (see `ConvBlock.unfuseBatchNorm`).
    func calibrateFusedBatchNorm(on training: YOLOClassificationDataset,
                                 configuration: YOLOClassificationTrainingConfiguration) async throws {
        let calibration = YOLOBatchNormCalibration()
        let blocks = model.namedModules().compactMap { name, module -> ConvBlock? in
            guard let block = module as? ConvBlock, fusedBatchNormBlocks.contains(name) else { return nil }
            return block
        }
        blocks.forEach { $0.calibration = calibration }
        defer { blocks.forEach { $0.calibration = nil } }
        model.train(false)
        var random = YOLORandom(configuration.seed, 0xCA11_B8A7)
        var order = Array(training.samples.indices)
        order.shuffle(using: &random)
        let count = min(order.count, max(1, configuration.calibrationBatches) * configuration.batchSize)
        for start in stride(from: 0, to: count, by: configuration.batchSize) {
            let batch = try await YOLOClassificationBatch.load(
                training, indices: order[start..<min(start + configuration.batchSize, count)],
                size: preprocessor.size, augmentation: configuration.augmentation, seed: configuration.seed ^ 0xCA11,
                epoch: 0, workers: configuration.workers)
            MLX.eval(model(batch.arrays(size: preprocessor.size).0))
        }
        for block in blocks {
            if let stats = calibration.statistics(for: block) {
                block.unfuseBatchNorm(mean: stats.mean, variance: stats.variance)
            }
        }
        MLX.eval(model.parameters().flattened().map(\.1))
        clearFusedBatchNorm()
    }

    func checkCompatible(_ dataset: YOLOClassificationDataset) throws {
        guard !dataset.samples.isEmpty else { throw VisionError.invalidInput("The classification dataset is empty") }
        guard dataset.classNames.count == model.numClasses else {
            throw VisionError.invalidInput("Dataset has \(dataset.classNames.count) classes but the classifier has "
                                           + "\(model.numClasses); create the classifier with the dataset's class names")
        }
    }
}
#endif // canImport(MLX)
