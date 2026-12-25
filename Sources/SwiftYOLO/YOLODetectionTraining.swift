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

/// Settings for ``YOLODetector/train(on:validation:configuration:progress:batchProgress:)``.
public struct YOLODetectionTrainingConfiguration: Sendable, Equatable, Codable {
    /// Number of passes over the training set.
    public var epochs: Int
    /// Images per forward/backward pass.
    public var batchSize: Int
    /// Square training and validation input size in pixels (multiple of 32).
    public var imageSize: Int
    /// Optimizer, schedule, warmup and EMA settings.
    public var optimization: YOLOOptimizationSettings
    /// Training-time augmentation.
    public var augmentation: YOLODetectionAugmentation
    /// Loss weights.
    public var lossGains: YOLODetectionLossGains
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
    /// Confidence threshold of validation predictions (Ultralytics `val` uses 0.001).
    public var validationConfidence: Double
    /// NMS IoU threshold of validation predictions (Ultralytics `val` uses 0.7).
    public var validationIoU: Double
    /// Maximum detections per validation image.
    public var maxDetections: Int
    /// Folder for training checkpoints (`nil`: none): `last.safetensors` after every epoch, `best.safetensors` whenever
    /// the validation fitness improves, and `epoch_<N>.safetensors` every ``checkpointPeriod`` epochs. Checkpoints hold
    /// the evaluated (EMA) weights and reopen with ``YOLODetector/load(contentsOf:confidenceThreshold:iouThreshold:)``.
    public var checkpointDirectory: URL?
    /// Also save `epoch_<N>.safetensors` every this many epochs (Ultralytics `save_period`); `nil` saves none.
    public var checkpointPeriod: Int?
    /// URL of a `*.training.safetensors` checkpoint written by ``YOLODetector/train(on:validation:configuration:progress:batchProgress:)``
    /// to resume training from.
    public var resumeFrom: URL?

    /// Creates a configuration; defaults follow Ultralytics `yolo detect train`.
    public init(epochs: Int = 100, batchSize: Int = 16, imageSize: Int = 640,
                optimization: YOLOOptimizationSettings = .init(), augmentation: YOLODetectionAugmentation = .init(),
                lossGains: YOLODetectionLossGains = .init(), seed: UInt64 = 0, calibrationBatches: Int = 8,
                workers: Int = max(1, ProcessInfo.processInfo.activeProcessorCount - 2),
                mlxCacheLimit: Int? = 1 << 30,
                validationConfidence: Double = 0.001, validationIoU: Double = 0.7, maxDetections: Int = 300,
                checkpointDirectory: URL? = nil, checkpointPeriod: Int? = nil, resumeFrom: URL? = nil) {
        self.epochs = epochs
        self.batchSize = batchSize
        self.imageSize = imageSize
        self.optimization = optimization
        self.augmentation = augmentation
        self.lossGains = lossGains
        self.seed = seed
        self.calibrationBatches = calibrationBatches
        self.workers = workers
        self.mlxCacheLimit = mlxCacheLimit
        self.validationConfidence = validationConfidence
        self.validationIoU = validationIoU
        self.maxDetections = maxDetections
        self.checkpointDirectory = checkpointDirectory
        self.checkpointPeriod = checkpointPeriod
        self.resumeFrom = resumeFrom
    }
}

/// Metrics after one detection training epoch.
public struct YOLODetectionEpochReport: Sendable, Equatable, Codable {
    /// Epoch number, starting at 1.
    public let epoch: Int
    /// Mean CIoU box loss (gain applied).
    public let boxLoss: Double
    /// Mean classification loss (gain applied).
    public let classificationLoss: Double
    /// Mean distribution focal loss (gain applied).
    public let distributionFocalLoss: Double
    /// Validation metrics of the (EMA) weights after the epoch, when validation samples were given.
    public let validation: DetectionMetrics?
    /// Learning rate of the weight group at the end of the epoch.
    public let learningRate: Double
    /// Wall-clock duration in seconds.
    public let seconds: Double
    /// Whether this epoch became the kept (best) epoch.
    public let isBest: Bool
    /// `epoch_<N>.safetensors` written for this epoch, when ``YOLODetectionTrainingConfiguration/checkpointPeriod``
    /// selected it.
    public let checkpoint: URL?
}

/// Outcome of a detection training run.
public struct YOLODetectionTrainingReport: Sendable, Equatable, Codable {
    /// Per-epoch metrics.
    public let epochs: [YOLODetectionEpochReport]
    /// Epoch whose weights the detector keeps: best validation fitness (`0.1·mAP@50 + 0.9·mAP@50:95`), or the last
    /// epoch without validation samples.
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

/// The detector's backbone, neck and head as one trainable module (sharing the detector's layers).
final class YOLODetectionNetwork: Module {
    @ModuleInfo var backbone: YOLOBackbone
    @ModuleInfo var neck: YOLONeck
    @ModuleInfo var head: YOLOHead

    init(backbone: YOLOBackbone, neck: YOLONeck, head: YOLOHead) {
        self.backbone = backbone
        self.neck = neck
        self.head = head
        super.init()
        // The DFL projection 0…regMax−1 is a constant, not a weight: keep it out of gradients and weight decay.
        head.freeze(recursive: false, keys: ["dflProj"])
    }

    /// Box distribution logits `[B, A, 4·regMax]` and class logits `[B, A, C]` over all anchors.
    func raw(_ x: MLXArray) -> (MLXArray, MLXArray) {
        let outputs = head.rawOutputs(neck(backbone(x)))
        let b = x.dim(0)
        let dist = concatenated(outputs.map { $0.distribution.reshaped(b, -1, 4 * head.regMax) }, axis: 1)
        let logits = concatenated(outputs.map { $0.logits.reshaped(b, -1, head.numClasses) }, axis: 1)
        return (dist, logits)
    }
}

/// A preprocessed detection batch in planar layout with padded targets.
struct YOLODetectionBatch: Sendable {
    let size: Int
    let pixels: [Float]
    let boxes: [[[Float]]]
    let classes: [[Int]]
    /// Letterbox placement `(left, top, width, height)` of each image (validation only).
    let placements: [(Int, Int, Int, Int)]
    var count: Int { boxes.count }

    func images() -> MLXArray {
        MLXArray(pixels, [count, 3, size, size]).transposed(0, 2, 3, 1)
    }

    /// `[B, G]` labels, `[B, G, 4]` boxes and `[B, G]` mask, with `G ≥ 1`.
    func targets() -> (MLXArray, MLXArray, MLXArray) {
        let g = max(1, boxes.map(\.count).max() ?? 0)
        var labels = [Int32](), flat = [Float](), mask = [Float]()
        for (imageBoxes, imageClasses) in zip(boxes, classes) {
            for i in 0..<g {
                if i < imageBoxes.count {
                    labels.append(Int32(imageClasses[i])); flat += imageBoxes[i]; mask.append(1)
                } else {
                    labels.append(0); flat += [0, 0, 0, 0]; mask.append(0)
                }
            }
        }
        return (MLXArray(labels, [count, g]), MLXArray(flat, [count, g, 4]), MLXArray(mask, [count, g]))
    }

    static func load(_ samples: [YOLODatasetSample], indices: ArraySlice<Int>, classIndex: [String: Int], size: Int,
                     augmentation: YOLODetectionAugmentation?, mosaic: Bool, seed: UInt64, epoch: Int,
                     workers: Int) async throws -> YOLODetectionBatch {
        let items = Array(indices)
        let images = try await withThrowingTaskGroup(of: (Int, YOLODetectionImage, (Int, Int, Int, Int)).self) { group in
            var results = [(YOLODetectionImage, (Int, Int, Int, Int))?](repeating: nil, count: items.count)
            var next = 0
            func submit(_ position: Int) {
                let index = items[position]
                group.addTask {
                    let first = try YOLODetectionImage.load(samples[index], classIndex: classIndex, size: size)
                    guard let augmentation else {
                        let boxed = first.letterboxed(size: size)
                        let left = Int((Double(size - first.width) / 2 - 0.1).rounded())
                        let top = Int((Double(size - first.height) / 2 - 0.1).rounded())
                        return (position, boxed, (left, top, first.width, first.height))
                    }
                    var random = YOLORandom(seed, UInt64(epoch), UInt64(index))
                    var parts = [first]
                    if mosaic && random.chance(augmentation.mosaic) {
                        for _ in 0..<3 {
                            let other = Int(random.next() % UInt64(samples.count))
                            parts.append(try YOLODetectionImage.load(samples[other], classIndex: classIndex, size: size))
                        }
                    }
                    return (position, augmentation.apply(parts, size: size, random: &random), (0, 0, size, size))
                }
            }
            while next < min(max(1, workers), items.count) { submit(next); next += 1 }
            while let (position, image, placement) = try await group.next() {
                results[position] = (image, placement)
                if next < items.count { submit(next); next += 1 }
            }
            return results.map { $0! }
        }
        var pixels = [Float]()
        pixels.reserveCapacity(items.count * 3 * size * size)
        for (image, _) in images { pixels += image.pixels }
        return YOLODetectionBatch(size: size, pixels: pixels, boxes: images.map(\.0.boxes),
                                  classes: images.map(\.0.classes), placements: images.map(\.1))
    }
}

extension YOLODetector {

    var network: YOLODetectionNetwork { YOLODetectionNetwork(backbone: backbone, neck: neck, head: head) }

    func setTraining(_ training: Bool) {
        backbone.train(training)
        neck.train(training)
        head.train(training)
    }

    /// Computes mAP@50, mAP@50:95, precision and recall on labeled samples, with Ultralytics validation settings
    /// (letterboxed input, low confidence threshold, NMS at IoU 0.7, at most 300 detections per image). MLX's buffer
    /// cache is bounded by `mlxCacheLimit` during the call (1 GiB by default; `nil` keeps the current limit; inside
    /// training, validation follows the training run's limit) and cleared afterwards.
    /// - Throws: `VisionError.invalidInput` for an empty sample list, and image decoding errors.
    public func evaluate(on samples: [YOLODatasetSample], imageSize: Int? = nil, batchSize: Int = 16,
                         confidenceThreshold: Double = 0.001, iouThreshold: Double = 0.7, maxDetections: Int = 300,
                         workers: Int = max(1, ProcessInfo.processInfo.activeProcessorCount - 2),
                         mlxCacheLimit: Int? = 1 << 30) async throws
        -> DetectionMetrics {
        guard !samples.isEmpty else { throw VisionError.invalidInput("No validation samples") }
        let imageSize = imageSize.map(Self.validImageSize) ?? self.imageSize
        let cache = YOLOMLXCacheScope(limit: isTraining ? nil : mlxCacheLimit)
        defer { cache.end() }
        setTraining(false)
        let classIndex = Dictionary(classLabels.enumerated().map { ($1, $0) }, uniquingKeysWith: { a, _ in a })
        var predictions: [[BoundingBox]] = []
        for start in stride(from: 0, to: samples.count, by: max(1, batchSize)) {
            try Task.checkCancellation()
            let batch = try await YOLODetectionBatch.load(
                samples, indices: Array(samples.indices)[start..<min(start + batchSize, samples.count)],
                classIndex: classIndex, size: imageSize, augmentation: nil, mosaic: false, seed: 0, epoch: 0,
                workers: workers)
            let out = head(neck(backbone(batch.images())))
            MLX.eval(out.boxes, out.scores)
            let boxes = out.boxes.asArray(Float.self), scores = out.scores.asArray(Float.self)
            let anchors = out.boxes.dim(1), c = head.numClasses
            for i in 0..<batch.count {
                let (left, top, w, h) = batch.placements[i]
                var candidates: [(Float, Int, Int)] = []
                for a in 0..<anchors {
                    let base = (i * anchors + a) * c
                    var best: Float = 0, cls = 0
                    for k in 0..<c where scores[base + k] > best { best = scores[base + k]; cls = k }
                    if Double(best) >= confidenceThreshold { candidates.append((best, a, cls)) }
                }
                candidates.sort { $0.0 > $1.0 }
                let kept = candidates.prefix(3000).compactMap { score, a, cls -> BoundingBox? in
                    let o = (i * anchors + a) * 4
                    let x1 = min(1, max(0, (Double(boxes[o]) - Double(left)) / Double(w)))
                    let y1 = min(1, max(0, (Double(boxes[o + 1]) - Double(top)) / Double(h)))
                    let x2 = min(1, max(0, (Double(boxes[o + 2]) - Double(left)) / Double(w)))
                    let y2 = min(1, max(0, (Double(boxes[o + 3]) - Double(top)) / Double(h)))
                    guard x2 > x1, y2 > y1 else { return nil }
                    return BoundingBox(xMin: x1, yMin: y1, xMax: x2, yMax: y2, confidence: Double(score),
                                       classLabel: classLabels[cls])
                }
                let filtered = NonMaximumSuppression.filter(boxes: Array(kept), iouThreshold: iouThreshold,
                                                            scoreThreshold: 0)
                predictions.append(Array(filtered.sorted { $0.confidence > $1.confidence }.prefix(maxDetections)))
            }
        }
        return try ObjectDetectionEvaluator.evaluate(predictions: predictions, groundTruths: samples.map(\.groundTruth))
    }

    /// Trains or fine-tunes the detector natively on MLX with the Ultralytics YOLOv8 recipe: task-aligned assignment
    /// with CIoU, distribution focal and BCE losses; mosaic, random affine, HSV and flip augmentation (mosaic off for
    /// the last epochs); nominal-batch accumulation, warmup, linear or cosine decay, parameter groups, gradient
    /// clipping and an exponential moving average of the weights.
    ///
    /// Create the detector with the dataset's `classLabels`, load pretrained weights with
    /// ``loadPretrainedWeights(contentsOf:)`` (class layers are re-initialized when the class count differs), then
    /// train. Weights from a fused ONNX export are trainable: their BatchNorm layers are re-estimated first. The
    /// detector keeps the weights of the best validation epoch (or the last one). Do not detect while it trains.
    /// - Parameters:
    ///   - training: Training samples, e.g. from `YOLOAnnotationParser.parseDatasetSamples(...)`. Boxes whose class is
    ///     not in ``classLabels`` are ignored.
    ///   - validation: Optional validation samples evaluated after every epoch.
    ///   - configuration: Epochs, batch and image size, optimization, augmentation and loss gains. MLX's buffer cache
    ///     is bounded by ``YOLODetectionTrainingConfiguration/mlxCacheLimit`` and cleared when training ends.
    ///   - progress: Called after every epoch (an unlabeled trailing closure binds here).
    ///   - batchProgress: Called after every training batch (running losses, throughput, memory).
    ///     It runs synchronously on the training task, so keep it fast (for example, hand the value to the main
    ///     actor) — a slow callback slows training.
    /// - Throws: `VisionError.invalidInput` for invalid settings, `CancellationError`, and image decoding errors.
    public func train(on training: [YOLODatasetSample], validation: [YOLODatasetSample]? = nil,
                      configuration: YOLODetectionTrainingConfiguration = .init(),
                      progress: (@Sendable (YOLODetectionEpochReport) -> Void)? = nil,
                      batchProgress: (@Sendable (YOLOTrainingBatchProgress) -> Void)? = nil) async throws
        -> YOLODetectionTrainingReport {
        let cache = YOLOMLXCacheScope(limit: configuration.mlxCacheLimit)
        isTraining = true
        defer {
            isTraining = false
            cache.end()
        }
        let epochs = configuration.epochs, batchSize = configuration.batchSize, size = configuration.imageSize
        guard !training.isEmpty else { throw VisionError.invalidInput("No training samples") }
        guard epochs > 0, batchSize > 0, size > 0, size % 32 == 0 else {
            throw VisionError.invalidInput("epochs and batchSize must be positive and imageSize a multiple of 32")
        }
        let classIndex = Dictionary(classLabels.enumerated().map { ($1, $0) }, uniquingKeysWith: { a, _ in a })
        let n = training.count
        let batches = (n + batchSize - 1) / batchSize
        let settings = configuration.optimization
        let resolved = YOLOResolvedOptimization(settings: settings, datasetSize: n, batchSize: batchSize,
                                                batchesPerEpoch: batches, epochs: epochs, classCount: classLabels.count)
        let network = self.network
        let (anchors, strides) = yoloAnchors(imageSize: size)
        var lossFunction = YOLODetectionLoss(numClasses: head.numClasses, regMax: head.regMax)
        lossFunction.gains = configuration.lossGains
        let criterion = lossFunction

        if configuration.resumeFrom == nil && !fusedBatchNormBlocks.isEmpty {
            try await calibrateFusedBatchNorm(network: network, samples: training, classIndex: classIndex,
                                              configuration: configuration)
        }

        let optimizer = YOLOOptimizer(kind: resolved.kind)
        var ema = settings.exponentialMovingAverage
            ? YOLOModelEMA(parameters: Dictionary(uniqueKeysWithValues: network.parameters().flattened())) : nil
        let lossAndGradient = valueAndGrad(model: network) { (m: YOLODetectionNetwork, arrays: [MLXArray]) -> [MLXArray] in
            let (dist, logits) = m.raw(arrays[0])
            let out = criterion(distributions: dist, logits: logits, anchors: anchors, strides: strides,
                                gtLabels: arrays[1], gtBoxes: arrays[2], gtMask: arrays[3])
            return [out.total, out.box, out.classification, out.distributionFocal]
        }

        var reports: [YOLODetectionEpochReport] = []
        var best: (fitness: Double, epoch: Int, weights: [String: MLXArray])?
        var finished = false
        let initialWeights = Dictionary(uniqueKeysWithValues: network.parameters().flattened())
        defer {
            if !finished {
                // Cancelled or failed: keep the best epoch completed so far, or the starting weights (G-064).
                if let best {
                    network.update(parameters: ModuleParameters.unflattened(best.weights))
                    setImageSize(size)
                } else {
                    network.update(parameters: ModuleParameters.unflattened(initialWeights))
                }
                setTraining(false)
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
            let modelShapes = Dictionary(uniqueKeysWithValues: network.parameters().flattened().map { ($0.0, $0.1.shape) })
            let trainableShapes = Dictionary(uniqueKeysWithValues: network.trainableParameters().flattened().map { ($0.0, $0.1.shape) })
            let restored = try YOLOTrainingCheckpoint.load(
                from: resumeURL,
                expectedTask: .detect,
                expectedScale: scale,
                expectedNumClasses: head.numClasses,
                expectedOptimizerKind: resolved.kind,
                modelShapes: modelShapes,
                trainableShapes: trainableShapes,
                loadSiblingBest: { bestURL in try self.readCheckpoint(bestURL).parameters }
            )
            network.update(parameters: ModuleParameters.unflattened(restored.modelParameters))
            MLX.eval(network.parameters().flattened().map(\.1))
            fusedBatchNormBlocks = []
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
            let hasValidation = !(validation?.isEmpty ?? true)
            if restored.rngState.hasValidationBest == hasValidation {
                best = (restored.bestFitness, restored.bestEpoch, restored.bestWeights)
            } else if !hasValidation {
                best = (Double(max(0, restored.completedEpoch - 1)), restored.bestEpoch, restored.bestWeights)
            }
        }

        for epoch in startEpoch..<epochs {
            try Task.checkCancellation()
            let started = Date()
            setTraining(true)
            let mosaic = epoch < epochs - configuration.augmentation.closeMosaicEpochs
            var random = YOLORandom(effectiveSeed, UInt64(epoch), 0x4445_5443)
            var order = Array(0..<n)
            order.shuffle(using: &random)
            let scheduled = resolved.learningRate * yoloLearningRateFactor(
                epoch: epoch, epochs: epochs, finalFraction: settings.finalLearningRateFraction,
                cosine: settings.cosineSchedule)
            groupRates = [.decayed: scheduled, .normalization: scheduled, .bias: scheduled]

            func loadBatch(_ index: Int) -> Task<YOLODetectionBatch, any Error> {
                let slice = order[(index * batchSize)..<min((index + 1) * batchSize, n)]
                return Task.detached { [augmentation = configuration.augmentation, seed = effectiveSeed,
                                        workers = configuration.workers] in
                    try await YOLODetectionBatch.load(training, indices: slice, classIndex: classIndex, size: size,
                                                      augmentation: augmentation, mosaic: mosaic, seed: seed,
                                                      epoch: epoch, workers: workers)
                }
            }
            var pending = loadBatch(0)
            var sums = [0.0, 0.0, 0.0]
            var seen = 0
            for index in 0..<batches {
                let batch = try await pending.value
                if index + 1 < batches { pending = loadBatch(index + 1) }
                if Task.isCancelled { pending.cancel(); throw CancellationError() }

                let iteration = index + batches * epoch
                if warmup > 0 && iteration <= warmup {
                    let t = Double(iteration), end = Double(warmup)
                    accumulate = max(1, Int(yoloInterpolate(t, from: 0, to: end, 1, Double(resolved.accumulate)).rounded()))
                    groupRates[.bias] = yoloInterpolate(t, from: 0, to: end, resolved.warmupBiasLearningRate, scheduled)
                    let ramp = yoloInterpolate(t, from: 0, to: end, 0, scheduled)
                    groupRates[.decayed] = ramp
                    groupRates[.normalization] = ramp
                    if resolved.kind == .sgd {
                        momentum = yoloInterpolate(t, from: 0, to: end, settings.warmupMomentum, resolved.momentum)
                    }
                }

                let (labels, boxes, mask) = batch.targets()
                let (values, gradients) = lossAndGradient(network, [batch.images(), labels, boxes, mask])
                let flat = Dictionary(uniqueKeysWithValues: gradients.flattened())
                accumulated = accumulated.map { $0.merging(flat) { $0 + $1 } } ?? flat
                MLX.eval(values + Array(accumulated!.values) + network.parameters().flattened().map(\.1))
                for k in 0..<3 { sums[k] += Double(values[k + 1].item(Float.self)) }
                seen += batch.count
                if let batchProgress {
                    let elapsed = Date().timeIntervalSince(started), done = Double(index + 1)
                    batchProgress(YOLOTrainingBatchProgress(
                        epoch: epoch + 1, epochs: epochs, batch: index + 1, batchesPerEpoch: batches,
                        runningLosses: ["box": sums[0] / done, "cls": sums[1] / done, "dfl": sums[2] / done],
                        imagesPerSecond: elapsed > 0 ? Double(seen) / elapsed : 0,
                        learningRate: groupRates[.decayed] ?? scheduled, elapsedSeconds: elapsed,
                        activeMemoryBytes: Memory.activeMemory, cacheMemoryBytes: Memory.cacheMemory))
                }

                if iteration - lastStep >= accumulate, let gradientsToApply = accumulated {
                    let clipped = yoloClipGradients(gradientsToApply, maxNorm: settings.gradientClipNorm)
                    let current = Dictionary(uniqueKeysWithValues: network.trainableParameters().flattened())
                    let updated = optimizer.step(parameters: current, gradients: clipped, learningRates: groupRates,
                                                 momentum: momentum, weightDecay: resolved.weightDecay)
                    network.update(parameters: ModuleParameters.unflattened(updated))
                    MLX.eval(Array(updated.values) + optimizer.state)
                    accumulated = nil
                    lastStep = iteration
                    ema?.update(from: Dictionary(uniqueKeysWithValues: network.parameters().flattened()))
                }
            }

            let trainingWeights = Dictionary(uniqueKeysWithValues: network.parameters().flattened())
            let evaluatedWeights = ema?.shadow ?? trainingWeights
            var metrics: DetectionMetrics?
            if let validation, !validation.isEmpty {
                network.update(parameters: ModuleParameters.unflattened(evaluatedWeights))
                metrics = try await evaluate(on: validation, imageSize: size, batchSize: batchSize * 2,
                                             confidenceThreshold: configuration.validationConfidence,
                                             iouThreshold: configuration.validationIoU,
                                             maxDetections: configuration.maxDetections, workers: configuration.workers)
                network.update(parameters: ModuleParameters.unflattened(trainingWeights))
            }
            let fitness = metrics.map { 0.1 * $0.map50 + 0.9 * $0.map50_95 } ?? Double(epoch)
            let improved = best == nil || fitness >= best!.fitness
            if improved { best = (fitness, epoch + 1, evaluatedWeights) }
            var epochCheckpoint: URL?
            if let checkpointFolder {
                try writeCheckpoint(evaluatedWeights, imageSize: size, epoch: epoch + 1,
                                    to: checkpointFolder.appendingPathComponent("last.safetensors"))
                if improved {
                    try writeCheckpoint(evaluatedWeights, imageSize: size, epoch: epoch + 1,
                                        to: checkpointFolder.appendingPathComponent("best.safetensors"))
                }
                if let period = configuration.checkpointPeriod, period > 0, (epoch + 1) % period == 0 {
                    let url = checkpointFolder.appendingPathComponent("epoch_\(epoch + 1).safetensors")
                    try writeCheckpoint(evaluatedWeights, imageSize: size, epoch: epoch + 1, to: url)
                    epochCheckpoint = url
                }
                let trainingURL = checkpointFolder.appendingPathComponent(YOLOTrainingCheckpoint.filename)
                try YOLOTrainingCheckpoint.write(
                    YOLOTrainingCheckpoint.Snapshot(
                        task: .detect,
                        scale: scale,
                        numClasses: head.numClasses,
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
                            hasValidationBest: !(validation?.isEmpty ?? true)
                        )
                    ),
                    to: trainingURL
                )
            }
            let report = YOLODetectionEpochReport(
                epoch: epoch + 1, boxLoss: sums[0] / Double(batches), classificationLoss: sums[1] / Double(batches),
                distributionFocalLoss: sums[2] / Double(batches), validation: metrics,
                learningRate: groupRates[.decayed] ?? scheduled, seconds: Date().timeIntervalSince(started),
                isBest: improved, checkpoint: epochCheckpoint)
            reports.append(report)
            progress?(report)
        }

        finished = true
        if let best { network.update(parameters: ModuleParameters.unflattened(best.weights)) }
        setTraining(false)
        setImageSize(size)   // detect at the size the model was trained at (G-060)
        return YOLODetectionTrainingReport(
            epochs: reports,
            selectedEpoch: best?.epoch ?? fallbackSelectedEpoch,
            optimizer: resolved.kind,
            learningRate: resolved.learningRate,
            bestCheckpoint: checkpointFolder?.appendingPathComponent("best.safetensors"),
            lastCheckpoint: checkpointFolder?.appendingPathComponent("last.safetensors"),
            trainingCheckpoint: checkpointFolder?.appendingPathComponent(YOLOTrainingCheckpoint.filename)
        )
    }

    /// Re-estimates BatchNorm layers folded from a fused export (see `ConvBlock.unfuseBatchNorm`).
    func calibrateFusedBatchNorm(network: YOLODetectionNetwork, samples: [YOLODatasetSample], classIndex: [String: Int],
                                 configuration: YOLODetectionTrainingConfiguration) async throws {
        let calibration = YOLOBatchNormCalibration()
        let blocks = network.namedModules().compactMap { name, module -> ConvBlock? in
            guard let block = module as? ConvBlock, fusedBatchNormBlocks.contains(name) else { return nil }
            return block
        }
        blocks.forEach { $0.calibration = calibration }
        defer { blocks.forEach { $0.calibration = nil } }
        setTraining(false)
        var random = YOLORandom(configuration.seed, 0xCA11_B8A7)
        var order = Array(samples.indices)
        order.shuffle(using: &random)
        let count = min(order.count, max(1, configuration.calibrationBatches) * configuration.batchSize)
        for start in stride(from: 0, to: count, by: configuration.batchSize) {
            let batch = try await YOLODetectionBatch.load(
                samples, indices: order[start..<min(start + configuration.batchSize, count)], classIndex: classIndex,
                size: configuration.imageSize, augmentation: configuration.augmentation, mosaic: true,
                seed: configuration.seed ^ 0xCA11, epoch: 0, workers: configuration.workers)
            let (dist, logits) = network.raw(batch.images())
            MLX.eval(dist, logits)
        }
        for block in blocks {
            if let stats = calibration.statistics(for: block) {
                block.unfuseBatchNorm(mean: stats.mean, variance: stats.variance)
            }
        }
        MLX.eval(network.parameters().flattened().map(\.1))
        fusedBatchNormBlocks = []
    }

    static let checkpointFormat = "swiftsci-yolov8-det"

    /// Saves all weights, the model size and the class names as SafeTensors, readable by
    /// ``loadSafeTensorsWeights(contentsOf:)`` and ``loadPretrainedWeights(contentsOf:)``.
    public func saveWeights(to url: URL) throws {
        try writeCheckpoint(Dictionary(uniqueKeysWithValues: network.parameters().flattened()), imageSize: imageSize,
                            epoch: nil, to: url)
    }

    /// Writes `weights` (network parameter paths) with the model description as SafeTensors.
    func writeCheckpoint(_ weights: [String: MLXArray], imageSize: Int, epoch: Int?, to url: URL) throws {
        var metadata = ["format": Self.checkpointFormat, "size": scale.size.rawValue, "imgsz": String(imageSize),
                        "architecture": scale.architecture.rawValue]
        if let data = try? JSONEncoder().encode(classLabels), let json = String(data: data, encoding: .utf8) {
            metadata["names"] = json
        }
        if let epoch { metadata["epoch"] = String(epoch) }
        if !fusedBatchNormBlocks.isEmpty { metadata["fused_batchnorm"] = fusedBatchNormBlocks.sorted().joined(separator: ",") }
        try SecurityScopedFileAccess.withWriteAccess(to: url) {
            try MLX.save(arrays: weights, metadata: metadata, url: url)
        }
    }

    /// Loads SafeTensors weights written by ``saveWeights(to:)``, or an Ultralytics state dict converted with
    /// `Benchmarks/Python/yolo_checkpoint_to_safetensors.py`, replacing every parameter.
    /// - Throws: `VisionError.invalidInput` if the file cannot be read or does not fit this detector exactly.
    public func loadSafeTensorsWeights(contentsOf url: URL) throws {
        var checkpoint = try readCheckpoint(url)
        if let width = YOLOHead.classBranchWidth(in: checkpoint.parameters, prefix: "head."), width != head.classBranchWidth {
            head.rebuildClassBranch(hiddenWidth: width)
            checkpoint = try readCheckpoint(url)
        }
        let current = Dictionary(uniqueKeysWithValues: network.parameters().flattened())
        let missing = current.keys.filter { checkpoint.parameters[$0] == nil && !$0.hasSuffix("dflProj") }.sorted()
        let unknown = checkpoint.parameters.keys.filter { current[$0] == nil }.sorted()
        let mismatched = checkpoint.parameters.compactMap { key, value -> String? in
            guard let existing = current[key], existing.shape != value.shape else { return nil }
            return "\(key): expected \(existing.shape), got \(value.shape)"
        }.sorted()
        guard missing.isEmpty, unknown.isEmpty, mismatched.isEmpty else {
            throw VisionError.invalidInput("\(scale.displayName) detector weights do not fit with \(head.numClasses) classes: "
                                           + "missing \(missing.prefix(3)), unknown \(unknown.prefix(3)), mismatched \(mismatched.prefix(3))")
        }
        network.update(parameters: ModuleParameters.unflattened(checkpoint.parameters))
        MLX.eval(network.parameters().flattened().map(\.1))
        fusedBatchNormBlocks = checkpoint.fused
    }

    /// Loads pretrained weights for transfer learning (`.onnx` or `.safetensors`): tensors whose name and shape match
    /// are copied; the rest keep their initialization — typically the final class convolutions when the class count
    /// differs from the checkpoint's.
    /// - Returns: The transfer summary.
    /// - Throws: `VisionError.invalidInput` if the backbone or neck does not match (wrong model size).
    @discardableResult
    public func loadPretrainedWeights(contentsOf url: URL) throws -> YOLOWeightTransfer {
        var checkpoint = try readCheckpoint(url)
        // Like Ultralytics, keep the checkpoint's class-branch width so its hidden layers transfer.
        if let width = YOLOHead.classBranchWidth(in: checkpoint.parameters, prefix: "head."), width != head.classBranchWidth {
            head.rebuildClassBranch(hiddenWidth: width)
            checkpoint = try readCheckpoint(url)
        }
        let current = Dictionary(uniqueKeysWithValues: network.parameters().flattened())
        let matching = checkpoint.parameters.filter { current[$0.key]?.shape == $0.value.shape }
        let required = current.keys.filter { $0.hasPrefix("backbone.") || $0.hasPrefix("neck.") }
        let missing = required.filter { matching[$0] == nil }.sorted()
        guard missing.isEmpty else {
            throw VisionError.invalidInput("Pretrained weights do not fit \(scale.displayName): \(missing.count) backbone/neck "
                                           + "tensors missing or mis-shaped (e.g. \(missing.prefix(3).joined(separator: ", ")))")
        }
        network.update(parameters: ModuleParameters.unflattened(matching))
        MLX.eval(network.parameters().flattened().map(\.1))
        fusedBatchNormBlocks = checkpoint.fused
        return YOLOWeightTransfer(transferred: matching.count,
                                  reinitialized: current.keys.filter { matching[$0] == nil && !$0.hasSuffix("dflProj") }.sorted())
    }

    /// Parameters keyed by network path (`backbone.…`, `neck.…`, `head.…`) and fused BatchNorm blocks.
    private func readCheckpoint(_ url: URL) throws -> (parameters: [String: MLXArray], fused: Set<String>) {
        let current = Dictionary(uniqueKeysWithValues: network.parameters().flattened())
        func mapped(_ weights: [String: MLXArray]) -> ([String: MLXArray], Set<String>) {
            let loader = YOLOWeightLoader(weights: weights)
            let raw: [String: MLXArray] = [
                ("backbone", backbone.weightParameters(from: loader, prefix: "model")),
                ("neck", neck.weightParameters(from: loader, prefix: "model")),
                ("head", head.weightParameters(from: loader, prefix: headPrefix)),
            ].reduce(into: [:]) { result, component in
                for (key, value) in component.1 { result["\(component.0).\(key)"] = value }
            }
            return (Self.foldingFusedConvBias(raw, into: current), YOLOClassifier.fusedBlocks(raw, current: current))
        }
        switch url.pathExtension.lowercased() {
        case "onnx":
            guard let data = try? SecurityScopedFileAccess.readData(from: url, options: .mappedIfSafe) else {
                throw VisionError.invalidInput("Failed to read YOLOv8 weights at \(url.path)")
            }
            return mapped(ONNXWeightReader.parse(data: data).mapValues { $0.ndim == 4 ? $0.transposed(0, 2, 3, 1) : $0 })
        case "safetensors":
            let arrays: [String: MLXArray], metadata: [String: String]
            do {
                (arrays, metadata) = try SecurityScopedFileAccess.withAccess(to: url) {
                    try MLX.loadArraysAndMetadata(url: url)
                }
            } catch {
                throw VisionError.invalidInput("Failed to read YOLOv8 weights at \(url.path): \(error.localizedDescription)")
            }
            if metadata["format"] == Self.checkpointFormat {
                return (arrays, Set((metadata["fused_batchnorm"] ?? "").split(separator: ",").map(String.init)))
            }
            let (params, fused) = mapped(arrays.mapValues { $0.ndim == 4 ? $0.transposed(0, 2, 3, 1) : $0 })
            // Ultralytics detection models use BatchNorm epsilon 1e-3, like `ConvBlock`, unless recorded otherwise.
            let epsilon = metadata["bn_eps"].flatMap(Float.init) ?? YOLOWeightLoader.convBlockBatchNormEpsilon
            return (YOLOWeightLoader.adjustingBatchNormEpsilon(params, from: epsilon), fused)
        default:
            throw VisionError.invalidInput("Unsupported YOLOv8 weight file '.\(url.pathExtension)': use .onnx or .safetensors.")
        }
    }
}
#endif // canImport(MLX)
