// SPDX-License-Identifier: Apache-2.0
// Ported from YOLOX (Megvii), Apache-2.0: yolox/core/trainer.py (train_one_iter, before_epoch,
// after_iter), yolox/exp/yolox_base.py (defaults, random_resize, preprocess),
// exps/default/yolox_{nano,tiny}.py (small-model settings), yolox/data/datasets/coco.py
// (load_anno_from_ids, load_resized_img), yolox/data/samplers.py (InfiniteSampler) and
// yolox/utils/checkpoint.py (load_ckpt)
// https://github.com/Megvii-BaseDetection/YOLOX/tree/6ddff4824372906469a7fae2dc3206c7aa4bbaee
// Copyright (c) Megvii Inc. All rights reserved.
// Changed for SwiftSci: translated from PyTorch to Swift/MLX for one device; reads YOLO-format
// datasets instead of COCO JSON; images are decoded with ImageIO instead of OpenCV.
// See NOTICE and LICENSE-APACHE-2.0.

import Foundation
import SwiftDataFrame

/// Settings for ``YOLOXTrainer``. The defaults are YOLOX's (`yolox_base.Exp`);
/// ``init(size:)`` adds YOLOX's own changes for Nano and Tiny.
public struct YOLOXTrainingConfiguration: Sendable, Equatable {
    /// Training epochs (YOLOX: 300).
    public var epochs = 300
    /// Images per iteration.
    public var batchSize = 16
    /// Side of the square training and evaluation input, a multiple of 32.
    public var inputSize = 640
    /// Multiscale training: every 10 iterations the batch is resized to `32 × n` pixels for a
    /// random `n` in this range; `nil` keeps ``inputSize``.
    public var multiscaleRange: ClosedRange<Int>? = 15...25
    /// Epochs of quadratic learning-rate warm-up (YOLOX: 5).
    public var warmupEpochs = 5
    /// Final epochs without Mosaic and MixUp, with the L1 loss and a constant minimum rate (YOLOX: 15).
    public var noAugmentationEpochs = 15
    /// Minimum learning rate as a fraction of the peak (YOLOX: 0.05).
    public var minimumLearningRateRatio = 0.05
    /// Peak learning rate per image in the batch (YOLOX: 0.01 / 64).
    public var learningRatePerImage = 0.01 / 64
    /// SGD momentum (YOLOX: 0.9, Nesterov).
    public var momentum = 0.9
    /// Weight decay on convolution weights (YOLOX: 5e-4).
    public var weightDecay = 5e-4
    /// Decay of the weight average that is evaluated and kept; `nil` keeps the raw weights.
    public var emaDecay: Double? = 0.9998
    /// Evaluate every this many epochs (every epoch once augmentation stops). 0 disables evaluation.
    public var evaluationInterval = 10
    /// Probability of a Mosaic sample (YOLOX: 1.0; Nano: 0.5).
    public var mosaicProbability = 1.0
    /// Whether MixUp is used on Mosaic samples (YOLOX: yes; Nano and Tiny: no).
    public var enableMixup = true
    /// Probability of MixUp on a Mosaic sample.
    public var mixupProbability = 1.0
    /// Probability of the HSV jitter.
    public var hsvProbability = 1.0
    /// Probability of a horizontal flip.
    public var flipProbability = 0.5
    /// Largest rotation of the random affine transform, in degrees.
    public var degrees = 10.0
    /// Largest translation, as a fraction of the input size.
    public var translate = 0.1
    /// Scale range of the random affine transform on Mosaic samples (YOLOX: 0.1...2; Nano and Tiny: 0.5...1.5).
    public var mosaicScale: ClosedRange<Double> = 0.1...2
    /// Scale range of the MixUp image.
    public var mixupScale: ClosedRange<Double> = 0.5...1.5
    /// Largest shear, in degrees.
    public var shear = 2.0
    /// Seed for shuffling, augmentation and multiscale sizes.
    public var seed: UInt64 = 0
    /// Folder for training checkpoints (`nil`: none). When set, after each epoch writes
    /// `last.safetensors` (evaluated EMA or raw weights), `best.safetensors` (when validation
    /// mAP improves, or after the first epoch when validation is empty), `epoch_<N>.safetensors`
    /// every ``checkpointPeriod`` epochs, and `last.training.safetensors` (full resumable
    /// training state).
    public var checkpointDirectory: URL? = nil
    /// Also save `epoch_<N>.safetensors` every this many epochs (`nil` saves none).
    public var checkpointPeriod: Int? = nil
    /// URL of a `*.training.safetensors` checkpoint written by ``YOLOXTrainer`` to resume from.
    public var resumeFrom: URL? = nil
    /// Most bytes MLX keeps in its buffer cache while training; the previous limit is restored
    /// afterwards. Multiscale sizes leave buffers that rarely fit again: an unbounded cache grows
    /// to many gigabytes and slows the step, while clearing it every step costs time in the
    /// kernel. 4 GiB is about 12% faster than clearing at 416 px with multiscale. `nil` keeps
    /// MLX's limit.
    ///
    /// On iOS and visionOS the applied limit is at most a quarter of the memory the app can still
    /// allocate (``ComputeConditions/recommendedBufferCacheLimit``), checked before every iteration
    /// and only ever lowered. On an iPhone 15 Pro, 4 GiB (or MLX's own limit) got the app terminated
    /// at 416 px with batch 8; a quarter of available memory trained at the same speed.
    public var bufferCacheLimit: Int? = 4 << 30

    /// YOLOX's defaults for YOLOX-S and larger.
    public init() {}

    /// YOLOX's settings for a model size: the defaults, plus a 416 input, a 320–640 multiscale
    /// range, a smaller Mosaic scale and no MixUp for Nano and Tiny, and half the Mosaic
    /// samples for Nano.
    public init(size: YOLOXModelSize) {
        switch size {
        case .nano, .tiny:
            inputSize = 416
            multiscaleRange = 10...20
            mosaicScale = 0.5...1.5
            enableMixup = false
            if size == .nano { mosaicProbability = 0.5 }
        default:
            break
        }
    }

    var augmentationSettings: YOLOXAugmentationSettings {
        var settings = YOLOXAugmentationSettings()
        settings.mosaicProbability = mosaicProbability
        settings.mixupProbability = mixupProbability
        settings.hsvProbability = hsvProbability
        settings.flipProbability = flipProbability
        settings.degrees = degrees
        settings.translate = translate
        settings.mosaicScale = (mosaicScale.lowerBound, mosaicScale.upperBound)
        settings.enableMixup = enableMixup
        settings.mixupScale = (mixupScale.lowerBound, mixupScale.upperBound)
        settings.shear = shear
        return settings
    }

    /// The epoch (0-based) from which Mosaic and MixUp stop and the L1 loss starts. YOLOX's
    /// trainer switches when `epoch + 1 == epochs − noAugmentationEpochs`.
    var closingEpoch: Int { max(epochs - noAugmentationEpochs - 1, 0) }

    /// Validates all structural, numeric, probability, and scale range configuration parameters.
    /// - Throws: `VisionError.invalidInput` if any parameter is non-finite or out of range.
    public func validate() throws {
        guard inputSize > 0, inputSize % 32 == 0, epochs > 0, batchSize > 0,
              warmupEpochs >= 0, noAugmentationEpochs >= 0, evaluationInterval >= 0,
              multiscaleRange.map({ $0.lowerBound > 0 && $0.lowerBound <= $0.upperBound }) ?? true else {
            throw VisionError.invalidInput(
                "YOLOXTrainer: the input size must be a positive multiple of 32, epochs and batch size positive, "
                    + "and the multiscale range positive.")
        }
        guard learningRatePerImage.isFinite, learningRatePerImage > 0 else {
            throw VisionError.invalidInput("YOLOXTrainingConfiguration: learningRatePerImage must be finite and > 0.")
        }
        guard minimumLearningRateRatio.isFinite, minimumLearningRateRatio >= 0, minimumLearningRateRatio <= 1 else {
            throw VisionError.invalidInput("YOLOXTrainingConfiguration: minimumLearningRateRatio must be finite and in [0, 1].")
        }
        guard momentum.isFinite, momentum >= 0, momentum < 1 else {
            throw VisionError.invalidInput("YOLOXTrainingConfiguration: momentum must be finite and in [0, 1).")
        }
        guard weightDecay.isFinite, weightDecay >= 0 else {
            throw VisionError.invalidInput("YOLOXTrainingConfiguration: weightDecay must be finite and >= 0.")
        }
        if let emaDecay {
            guard emaDecay.isFinite, emaDecay >= 0, emaDecay < 1 else {
                throw VisionError.invalidInput("YOLOXTrainingConfiguration: emaDecay must be finite and in [0, 1).")
            }
        }
        for (name, p) in [
            ("mosaicProbability", mosaicProbability),
            ("mixupProbability", mixupProbability),
            ("hsvProbability", hsvProbability),
            ("flipProbability", flipProbability),
        ] {
            guard p.isFinite, p >= 0, p <= 1 else {
                throw VisionError.invalidInput("YOLOXTrainingConfiguration: \(name) must be finite and in [0, 1].")
            }
        }
        for (name, v) in [("degrees", degrees), ("translate", translate), ("shear", shear)] {
            guard v.isFinite, v >= 0 else {
                throw VisionError.invalidInput("YOLOXTrainingConfiguration: \(name) must be finite and >= 0.")
            }
        }
        for (name, range) in [("mosaicScale", mosaicScale), ("mixupScale", mixupScale)] {
            guard range.lowerBound.isFinite, range.upperBound.isFinite,
                  range.lowerBound > 0, range.lowerBound <= range.upperBound else {
                throw VisionError.invalidInput("YOLOXTrainingConfiguration: \(name) bounds must be finite, > 0, and ordered.")
            }
        }
    }
}

/// One training iteration, reported to ``YOLOXTrainer/train(on:validation:progress:evaluated:)``.
public struct YOLOXTrainingProgress: Sendable {
    /// Epoch, from 1.
    public let epoch: Int
    /// Iteration within the epoch, from 1.
    public let iteration: Int
    /// Iterations per epoch.
    public let iterationsPerEpoch: Int
    /// Learning rate used for this iteration.
    public let learningRate: Double
    /// Side of the input after multiscale resizing.
    public let inputSize: Int
    /// The total loss.
    public let totalLoss: Float
    /// 5 × the IoU loss.
    public let iouLoss: Float
    /// The objectness loss.
    public let objectnessLoss: Float
    /// The classification loss.
    public let classificationLoss: Float
    /// The L1 loss (0 until augmentation stops).
    public let l1Loss: Float
    /// Seconds this iteration took.
    public let seconds: Double
    /// Of ``seconds``, the time spent waiting for the batch to be augmented.
    public let dataSeconds: Double
}

/// An evaluation of the averaged weights on the validation samples.
public struct YOLOXEvaluationReport: Sendable {
    /// Epoch after which it ran, from 1.
    public let epoch: Int
    /// Detection metrics with YOLOX's evaluation settings (confidence 0.01, NMS 0.65).
    public let metrics: DetectionMetrics
    /// Whether it is the best mAP@50:95 so far.
    public let isBest: Bool
}

/// What a training run did.
public struct YOLOXTrainingResult: Sendable {
    /// Iterations run.
    public let iterations: Int
    /// Every evaluation, in order.
    public let evaluations: [YOLOXEvaluationReport]
    /// The best evaluation, if any ran.
    public var best: YOLOXEvaluationReport? { evaluations.last(where: \.isBest) }
    /// `true` if ``YOLOXTrainer/requestStop()`` ended the run early.
    public let stopped: Bool
    /// `last.safetensors` in ``YOLOXTrainingConfiguration/checkpointDirectory``, when configured.
    public let lastCheckpoint: URL?
    /// `best.safetensors` in ``YOLOXTrainingConfiguration/checkpointDirectory``, when configured.
    public let bestCheckpoint: URL?
    /// `last.training.safetensors` in ``YOLOXTrainingConfiguration/checkpointDirectory``, when configured.
    public let trainingCheckpoint: URL?

    /// Creates a training result.
    public init(iterations: Int, evaluations: [YOLOXEvaluationReport], stopped: Bool,
                lastCheckpoint: URL? = nil, bestCheckpoint: URL? = nil, trainingCheckpoint: URL? = nil) {
        self.iterations = iterations
        self.evaluations = evaluations
        self.stopped = stopped
        self.lastCheckpoint = lastCheckpoint
        self.bestCheckpoint = bestCheckpoint
        self.trainingCheckpoint = trainingCheckpoint
    }
}

#if canImport(MLX) && canImport(ImageIO) && canImport(CoreGraphics)
import CoreGraphics
import ImageIO
import MLX
import MLXNN
import SwiftPreprocessing
import SwiftSafeTensors

extension YOLOXModel {
    /// Loads pretrained weights where they fit, as YOLOX's `load_ckpt` does for fine-tuning:
    /// parameters that are missing from the file or have another shape (such as the class
    /// predictions of a model with a different number of classes) keep their current values.
    /// - Returns: The names of the parameters that were not loaded.
    @discardableResult
    public func loadPretrainedWeights(_ file: SafeTensorsFile) throws -> [String] {
        var loaded: [(String, MLXArray)] = []
        var skipped: [String] = []
        for (name, target) in parameters().flattened() {
            guard let tensor = file.tensors[name] else {
                skipped.append(name)
                continue
            }
            let values: [Float]
            do {
                values = try tensor.floats()
            } catch {
                throw YOLOXError.unsupportedWeightType(name: name, dtype: tensor.dtype.rawValue)
            }
            var array = MLXArray(values, tensor.shape)
            if tensor.shape.count == 4 { array = array.transposed(0, 2, 3, 1) }
            guard array.shape == target.shape else {
                skipped.append(name)
                continue
            }
            loaded.append((name, array))
        }
        update(parameters: ModuleParameters.unflattened(loaded))
        eval(self)
        return skipped.sorted()
    }

    /// The weights in the official YOLOX state-dict layout (PyTorch names, `[out, in, kh, kw]`
    /// kernels, float32, with `num_batches_tracked` counters), which ``loadWeights(_:)``,
    /// ``YOLOXDetector`` and PyTorch YOLOX all read.
    public func weightsFile() throws -> SafeTensorsFile {
        try makeWeightsFile(metadata: ["format": "pt", "producer": "SwiftSci YOLOXTrainer"])
    }

    /// Writes ``weightsFile()`` to `url`.
    public func saveWeights(to url: URL) throws {
        try weightsFile().write(to: url)
    }
}

/// A YOLO-format dataset as YOLOX's `COCODataset` serves it: images resized to fit the
/// input (`load_resized_img`) and boxes in those pixels.
// SAFETY: All stored properties (imageURLs, boxes, inputSize) are immutable after init.
final class YOLOXTrainingDataset: @unchecked Sendable {
    let imageURLs: [URL]
    /// Normalized `(x1, y1, x2, y2, class)` per image.
    let boxes: [[(Double, Double, Double, Double, Int)]]
    let inputSize: Int

    init(samples: [YOLODatasetSample], classNames: [String], inputSize: Int) throws {
        let index = Dictionary(uniqueKeysWithValues: classNames.enumerated().map { ($1, $0) })
        imageURLs = samples.map(\.imageURL)
        boxes = try samples.map { sample in
            try sample.groundTruth.map { box in
                guard let classID = index[box.classLabel] else {
                    throw VisionError.invalidInput(
                        "YOLOXTrainer: class '\(box.classLabel)' in \(sample.imageURL.lastPathComponent) is not one of "
                            + "the model's classes \(classNames).")
                }
                return (box.xMin, box.yMin, box.xMax, box.yMax, classID)
            }
        }
        self.inputSize = inputSize
    }

    var count: Int { imageURLs.count }

    /// Decodes an image file to 8-bit BGR.
    static func decode(_ url: URL) throws -> YOLOXImage {
        guard let image = SecurityScopedFileAccess.withAccess(to: url, {
            guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil as CGImage? }
            return CGImageSourceCreateImageAtIndex(source, 0, nil)
        }) else {
            throw VisionError.invalidInput("YOLOXTrainer: could not decode \(url.path).")
        }
        let (w, h) = (image.width, image.height)
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let drawn = rgba.withUnsafeMutableBytes { buffer -> Bool in
            guard let context = CGContext(
                data: buffer.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
            else { return false }
            context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard drawn, w > 0, h > 0 else {
            throw VisionError.invalidInput("YOLOXTrainer: could not draw \(url.path).")
        }
        var bgr = [UInt8](repeating: 0, count: w * h * 3)
        for p in 0..<(w * h) {
            bgr[p * 3] = rgba[p * 4 + 2]
            bgr[p * 3 + 1] = rgba[p * 4 + 1]
            bgr[p * 3 + 2] = rgba[p * 4]
        }
        return YOLOXImage(width: w, height: h, pixels: bgr)
    }

    /// `pull_item`: the image resized by `min(input / height, input / width)` and its boxes,
    /// clipped to the image as `load_anno_from_ids` does, in the resized pixels.
    func load(_ index: Int) throws -> (YOLOXImage, [YOLOXLabel]) {
        let image = try Self.decode(imageURLs[index])
        let (w, h) = (Double(image.width), Double(image.height))
        let r = min(Double(inputSize) / h, Double(inputSize) / w)
        let resized = YOLOXAugmentation.resize(image, width: Int(w * r), height: Int(h * r))
        let labels = boxes[index].compactMap { box -> YOLOXLabel? in
            let x1 = max(0, box.0 * w), y1 = max(0, box.1 * h)
            let x2 = min(w, max(x1, box.2 * w)), y2 = min(h, max(y1, box.3 * h))
            guard x2 > x1, y2 > y1 else { return nil }
            return YOLOXLabel(x1: x1 * r, y1: y1 * r, x2: x2 * r, y2: y2 * r, classID: Double(box.4))
        }
        return (resized, labels)
    }
}

/// A batch prepared on the CPU.
struct YOLOXBatch {
    var pixels: [UInt8] = []
    var targets: [[YOLOXTarget]] = []
    var error: (any Error)?
}

/// Holds the prefetched batch; the trainer reads it only after the prefetch group finishes.
// SAFETY: Written by the prefetch DispatchGroup task before group.wait() and read on the trainer thread after wait.
final class YOLOXBatchSlot: @unchecked Sendable {
    var batch: YOLOXBatch?
}

/// Builds augmented batches, one sample per thread.
// SAFETY: All stored properties are immutable; per-iteration results are merged under a local NSLock-guarded Results box.
final class YOLOXBatchPreparer: @unchecked Sendable {
    let dataset: YOLOXTrainingDataset
    let configuration: YOLOXTrainingConfiguration
    let settings: YOLOXAugmentationSettings
    let iterationsPerEpoch: Int
    let seed: UInt64

    init(dataset: YOLOXTrainingDataset, configuration: YOLOXTrainingConfiguration, iterationsPerEpoch: Int,
         seed: UInt64? = nil) {
        self.dataset = dataset
        self.configuration = configuration
        self.settings = configuration.augmentationSettings
        self.iterationsPerEpoch = iterationsPerEpoch
        self.seed = seed ?? configuration.seed
    }

    // SAFETY: Mutable images, targets, and failure are guarded by lock (NSLock).
    private final class Results: @unchecked Sendable {
        let lock = NSLock()
        var images: [YOLOXImage?]
        var targets: [[YOLOXTarget]]
        var failure: (any Error)?
        init(count: Int) {
            images = Array(repeating: nil, count: count)
            targets = Array(repeating: [], count: count)
        }
    }

    /// The samples of one iteration. Each sample has its own generator, seeded by the
    /// iteration and position, so a run is reproducible whatever the thread timing.
    func prepare(iteration: Int, indices: [Int]) -> YOLOXBatch {
        let c = configuration
        let mosaic = iteration / iterationsPerEpoch < c.closingEpoch
        let results = Results(count: indices.count)
        let baseSeed = seed
        DispatchQueue.concurrentPerform(iterations: indices.count) { k in
            var random = YOLOXGeneratorSource(generator: YOLODatasetSampling.Generator(
                seed: baseSeed ^ (UInt64(iteration) &* 0x9E37_79B9_7F4A_7C15) ^ (UInt64(k) &* 0xD1B5_4A32_D192_ED03)))
            let (image, targets) = YOLOXAugmentation.sample(
                index: indices[k], count: dataset.count, inputWidth: c.inputSize, inputHeight: c.inputSize,
                mosaic: mosaic, settings: settings,
                load: { index in
                    do {
                        return try self.dataset.load(index)
                    } catch {
                        results.lock.withLock { results.failure = results.failure ?? error }
                        // A stand-in box ends MixUp's search for a labelled sample; the batch
                        // reports the error and is not trained on.
                        return (YOLOXImage(width: c.inputSize, height: c.inputSize, fill: 114),
                                [YOLOXLabel(x1: 0, y1: 0, x2: 2, y2: 2, classID: 0)])
                    }
                }, using: &random)
            results.lock.withLock {
                results.images[k] = image
                results.targets[k] = targets
            }
        }
        var batch = YOLOXBatch(targets: results.targets, error: results.failure)
        batch.pixels.reserveCapacity(indices.count * c.inputSize * c.inputSize * 3)
        for image in results.images { batch.pixels += image?.pixels ?? [] }
        return batch
    }
}

/// Fine-tunes or trains a ``YOLOXModel`` with YOLOX's recipe on a YOLO-format dataset.
///
/// One iteration is YOLOX's `train_one_iter`: a batch of augmented samples (Mosaic, random
/// affine, MixUp, HSV, flip), multiscale resizing every 10 iterations, the ``YOLOXLoss``, an
/// SGD step (``YOLOXOptimizer``) at the rate of ``YOLOXLearningRateSchedule``, and an update
/// of the weight average (``YOLOXModelEMA``). For the last
/// ``YOLOXTrainingConfiguration/noAugmentationEpochs`` epochs Mosaic and MixUp stop and the
/// L1 loss starts. The averaged weights are evaluated on the validation samples.
///
/// ```swift
/// let model = YOLOXModel(configuration: .init(size: .nano, numClasses: 1))
/// model.initializeBiases()
/// try model.loadPretrainedWeights(SafeTensorsFile(contentsOf: cocoWeightsURL))
/// var configuration = YOLOXTrainingConfiguration(size: .nano)
/// configuration.epochs = 30
/// let trainer = try YOLOXTrainer(model: model, classNames: ["car"], configuration: configuration)
/// let result = try trainer.train(on: split.train, validation: split.validation)
/// let detector = try trainer.detector()
/// ```
///
/// Augmentation runs on the CPU, one batch ahead of the GPU. Images are read from disk for
/// every sample, as YOLOX does without caching.
// SAFETY: stopRequested is guarded by stopLock (NSLock); isTraining, ema, bestParameters, and conditionsProvider are guarded by stateLock (NSLock) in short non-reentrant critical sections with single-flight exclusion in train().
public final class YOLOXTrainer: @unchecked Sendable {
    /// The network being trained (its raw weights).
    public let model: YOLOXModel
    /// Class names, in the order of the network's outputs.
    public let classNames: [String]
    /// The settings.
    public let configuration: YOLOXTrainingConfiguration

    private let stateLock = NSLock()
    private var isTraining = false
    private var ema: YOLOXModelEMA?
    private var bestParameters: [String: MLXArray]?
    private let stopLock = NSLock()
    private var stopRequested = false
    private var _conditionsProvider: @Sendable () -> ComputeConditions = { ComputeConditions.current() }
    /// Reads the device conditions that cap the cache limit (replaced in tests).
    var conditionsProvider: @Sendable () -> ComputeConditions {
        get { stateLock.withLock { _conditionsProvider } }
        set { stateLock.withLock { _conditionsProvider = newValue } }
    }

    /// Prepares training.
    /// - Throws: `VisionError.invalidInput` for mismatched class names or invalid settings.
    public init(model: YOLOXModel, classNames: [String], configuration: YOLOXTrainingConfiguration) throws {
        guard classNames.count == model.configuration.numClasses else {
            throw VisionError.invalidInput(
                "YOLOXTrainer: \(classNames.count) class names for a network with \(model.configuration.numClasses) classes.")
        }
        try configuration.validate()
        self.model = model
        self.classNames = classNames
        self.configuration = configuration
    }

    /// Asks a running ``train(on:validation:progress:evaluated:)`` to stop after the current iteration.
    public func requestStop() {
        stopLock.withLock { stopRequested = true }
    }

    private var shouldStop: Bool { stopLock.withLock { stopRequested } }

    /// Trains for ``YOLOXTrainingConfiguration/epochs`` epochs.
    /// - Parameters:
    ///   - samples: Training samples (YOLO format); at least one needs a box.
    ///   - validation: Samples for evaluation; empty skips evaluation.
    ///   - progress: Called after every iteration.
    ///   - evaluated: Called after every evaluation.
    /// - Throws: `VisionError.invalidInput` for unknown classes, no boxes or unreadable images.
    public func train(on samples: [YOLODatasetSample], validation: [YOLODatasetSample] = [],
                      progress: ((YOLOXTrainingProgress) -> Void)? = nil,
                      evaluated: ((YOLOXEvaluationReport) -> Void)? = nil) throws -> YOLOXTrainingResult {
        try stateLock.withLock {
            guard !isTraining else {
                throw VisionError.invalidInput("YOLOXTrainer: training is already in progress.")
            }
            isTraining = true
        }
        defer { stateLock.withLock { isTraining = false } }

        let c = configuration
        try c.validate()
        let dataset = try YOLOXTrainingDataset(samples: samples, classNames: classNames, inputSize: c.inputSize)
        guard dataset.boxes.contains(where: { !$0.isEmpty }) else {
            throw VisionError.invalidInput("YOLOXTrainer: no training sample has a box.")
        }
        if let checkpointFolder = c.checkpointDirectory {
            do {
                try SecurityScopedFileAccess.withWriteAccess(to: checkpointFolder) {
                    try FileManager.default.createDirectory(at: checkpointFolder, withIntermediateDirectories: true)
                }
            } catch {
                throw VisionError.invalidInput(
                    "YOLOXTrainer: cannot create checkpoint directory \(checkpointFolder.path): \(error.localizedDescription)")
            }
        }
        stopLock.withLock { stopRequested = false }
        let previousCacheLimit = Memory.cacheLimit
        let conditions = conditionsProvider
        Memory.cacheLimit = conditions().cappedBufferCacheLimit(c.bufferCacheLimit ?? previousCacheLimit)
        defer { Memory.cacheLimit = previousCacheLimit }
        let iterationsPerEpoch = (dataset.count + c.batchSize - 1) / c.batchSize
        let schedule = YOLOXLearningRateSchedule(
            baseRate: c.learningRatePerImage * Double(c.batchSize), iterationsPerEpoch: iterationsPerEpoch,
            epochs: c.epochs, warmupEpochs: c.warmupEpochs, noAugmentationEpochs: c.noAugmentationEpochs,
            minimumRateRatio: c.minimumLearningRateRatio)
        let optimizer = YOLOXOptimizer(momentum: c.momentum, weightDecay: c.weightDecay)
        model.train(true)
        var localEMA = c.emaDecay.map { YOLOXModelEMA(model: model, decay: $0) }
        var restoredBestParameters: [String: MLXArray]?
        var startEpoch = 0
        var startIteration = 0
        var bestFitness = -1.0
        var bestEpoch: Int?
        var effectiveSeed = c.seed
        var order: [Int] = []
        var permutations: UInt64 = 0
        var sizeGenerator = YOLOXGeneratorSource(generator: YOLODatasetSampling.Generator(seed: c.seed &+ 0x512e))
        var inputSize = c.inputSize

        if let resumeURL = c.resumeFrom {
            let restored = try loadTrainingState(from: resumeURL, datasetCount: dataset.count)
            model.update(parameters: ModuleParameters.unflattened(restored.modelParameters))
            eval(model)
            if let decay = c.emaDecay {
                if let emaParams = restored.emaParameters {
                    localEMA = YOLOXModelEMA(parameters: emaParams, decay: decay, updates: restored.emaUpdates)
                } else {
                    localEMA = YOLOXModelEMA(model: model, decay: decay, updates: restored.emaUpdates)
                }
            } else {
                localEMA = nil
            }
            optimizer.restoreBuffers(restored.optimizerBuffers)
            restoredBestParameters = restored.bestParameters
            startEpoch = restored.completedEpoch
            startIteration = restored.globalStep
            bestFitness = restored.bestFitness
            bestEpoch = restored.bestEpoch
            effectiveSeed = restored.rngState.seed
            order = restored.rngState.order
            permutations = restored.rngState.permutations
            sizeGenerator = YOLOXGeneratorSource(
                generator: YOLODatasetSampling.Generator(seed: restored.rngState.sizeGeneratorState))
            inputSize = restored.rngState.inputSize
        }

        stateLock.withLock {
            ema = localEMA
            bestParameters = restoredBestParameters
        }

        let lastCheckpointURL = c.checkpointDirectory?.appendingPathComponent("last.safetensors")
        let bestCheckpointURL = c.checkpointDirectory?.appendingPathComponent("best.safetensors")
        let trainingCheckpointURL = c.checkpointDirectory?.appendingPathComponent("last.training.safetensors")

        if startEpoch >= c.epochs {
            return YOLOXTrainingResult(
                iterations: 0, evaluations: [], stopped: false,
                lastCheckpoint: lastCheckpointURL, bestCheckpoint: bestCheckpointURL,
                trainingCheckpoint: trainingCheckpointURL)
        }

        // InfiniteSampler: a fresh seeded permutation each time the previous one is used up.
        func nextIndices() -> [Int] {
            var batch: [Int] = []
            while batch.count < c.batchSize {
                if order.isEmpty {
                    var generator = YOLODatasetSampling.Generator(seed: effectiveSeed &+ 0x5eed &+ permutations)
                    order = Array(0..<dataset.count).shuffled(using: &generator)
                    permutations += 1
                }
                batch.append(order.removeFirst())
            }
            return batch
        }
        let preparer = YOLOXBatchPreparer(
            dataset: dataset, configuration: c, iterationsPerEpoch: iterationsPerEpoch, seed: effectiveSeed)

        final class StepInputs { var targets: [[YOLOXTarget]] = []; var useL1 = false }
        let inputs = StepInputs()
        let step = valueAndGrad(model: model) { model, arrays in
            // Classes and the batch size are validated before training, so the loss cannot throw.
            guard let output = try? YOLOXLoss(useL1: inputs.useL1)(model: model, images: arrays[0], targets: inputs.targets)
            else { return [MLXArray(Float.nan)] }
            return [output.total, output.iou, output.objectness, output.classification, output.l1]
        }

        var evaluations: [YOLOXEvaluationReport] = []
        var evaluationInterval = c.evaluationInterval
        if startEpoch >= c.closingEpoch {
            inputs.useL1 = true
            evaluationInterval = c.evaluationInterval > 0 ? 1 : 0
        }
        let total = startIteration + (c.epochs - startEpoch) * iterationsPerEpoch
        let queue = DispatchQueue(label: "SwiftSci.YOLOXTrainer.prefetch")
        let pending = YOLOXBatchSlot()
        let group = DispatchGroup()
        defer { group.wait() }
        func prefetch(_ iteration: Int) {
            guard iteration < total else { return }
            let indices = nextIndices()
            group.enter()
            queue.async {
                pending.batch = preparer.prepare(iteration: iteration, indices: indices)
                group.leave()
            }
        }
        var iteration = startIteration
        prefetch(iteration)
        var stopped = false
        var epochEndOrder = order
        var epochEndPermutations = permutations
        epochs: for epoch in startEpoch..<c.epochs {
            if epoch >= c.closingEpoch {
                inputs.useL1 = true
                evaluationInterval = c.evaluationInterval > 0 ? 1 : 0
            }
            for inner in 0..<iterationsPerEpoch {
                if shouldStop {
                    stopped = true
                    break epochs
                }
                // Available memory shrinks as the app allocates elsewhere: lower the cap with it.
                if let lower = conditions().bufferCacheLimit(lowering: Memory.cacheLimit) { Memory.cacheLimit = lower }
                let start = Date()
                group.wait()
                let dataSeconds = Date().timeIntervalSince(start)
                guard let batch = pending.batch else { break epochs }
                pending.batch = nil
                if let error = batch.error { throw error }
                if inner == iterationsPerEpoch - 1 {
                    epochEndOrder = order
                    epochEndPermutations = permutations
                }
                prefetch(iteration + 1)

                var images = MLXArray(batch.pixels, [c.batchSize, c.inputSize, c.inputSize, 3]).asType(.float32)
                var targets = batch.targets
                if inputSize != c.inputSize {
                    images = Self.interpolate(images, height: inputSize, width: inputSize)
                    let scale = Float(inputSize) / Float(c.inputSize)
                    targets = targets.map { $0.map {
                        YOLOXTarget(classID: $0.classID, centerX: $0.centerX * scale, centerY: $0.centerY * scale,
                                    width: $0.width * scale, height: $0.height * scale)
                    } }
                }
                inputs.targets = targets
                let rate = schedule.rate(at: iteration)
                let (values, gradients) = step(model, [images])
                optimizer.learningRate = rate
                optimizer.update(model: model, gradients: gradients, evaluate: false)
                let emaValues: [MLXArray] = stateLock.withLock {
                    localEMA?.update(from: model, evaluate: false)
                    return localEMA.map { Array($0.parameters.values) } ?? []
                }
                eval(values, model, optimizer.state, emaValues)
                let losses = values.map { $0.item(Float.self) }
                progress?(YOLOXTrainingProgress(
                    epoch: epoch + 1, iteration: inner + 1, iterationsPerEpoch: iterationsPerEpoch,
                    learningRate: rate, inputSize: inputSize, totalLoss: losses[0], iouLoss: losses[1],
                    objectnessLoss: losses[2], classificationLoss: losses[3], l1Loss: losses[4],
                    seconds: Date().timeIntervalSince(start), dataSeconds: dataSeconds))

                // after_iter: a new multiscale size every 10 iterations.
                if (iteration + 1) % 10 == 0, let range = c.multiscaleRange {
                    inputSize = 32 * sizeGenerator.integer(range.lowerBound, range.upperBound)
                }
                iteration += 1
            }
            var evaluatedThisEpoch = false
            var isBest = false
            if !validation.isEmpty, evaluationInterval > 0, (epoch + 1) % evaluationInterval == 0 {
                evaluatedThisEpoch = true
                let metrics = try evaluate(validation)
                isBest = metrics.map50_95 > bestFitness
                if isBest {
                    bestFitness = metrics.map50_95
                    bestEpoch = epoch + 1
                    let snapshot = currentAveragedParameters()
                    stateLock.withLock { bestParameters = snapshot }
                }
                let report = YOLOXEvaluationReport(epoch: epoch + 1, metrics: metrics, isBest: isBest)
                evaluations.append(report)
                evaluated?(report)
            }
            if let checkpointFolder = c.checkpointDirectory {
                let evaluatedParameters = currentAveragedParameters()
                let weightsMeta = ["format": "pt", "producer": "SwiftSci YOLOXTrainer", "epoch": String(epoch + 1)]
                let weightsFile = try YOLOXModel.makeWeightsFile(
                    parameters: Array(evaluatedParameters), metadata: weightsMeta)
                try weightsFile.write(to: checkpointFolder.appendingPathComponent("last.safetensors"))
                let shouldWriteBest = evaluatedThisEpoch ? isBest : (validation.isEmpty || evaluationInterval == 0) && bestEpoch == nil
                if shouldWriteBest {
                    if !evaluatedThisEpoch && bestEpoch == nil {
                        bestEpoch = epoch + 1
                    }
                    try weightsFile.write(to: checkpointFolder.appendingPathComponent("best.safetensors"))
                }
                if let period = c.checkpointPeriod, period > 0, (epoch + 1) % period == 0 {
                    let epochURL = checkpointFolder.appendingPathComponent("epoch_\(epoch + 1).safetensors")
                    try weightsFile.write(to: epochURL)
                }
                let rngState = YOLOXTrainingRNGState(
                    seed: effectiveSeed,
                    order: epochEndOrder,
                    permutations: epochEndPermutations,
                    sizeGeneratorState: sizeGenerator.generator.state,
                    inputSize: inputSize
                )
                try saveTrainingState(
                    to: checkpointFolder.appendingPathComponent("last.training.safetensors"),
                    completedEpoch: epoch + 1,
                    globalStep: iteration,
                    ema: localEMA,
                    optimizer: optimizer,
                    bestFitness: bestFitness,
                    bestEpoch: bestEpoch,
                    rngState: rngState
                )
            }
        }
        group.wait()
        return YOLOXTrainingResult(
            iterations: iteration - startIteration,
            evaluations: evaluations,
            stopped: stopped,
            lastCheckpoint: lastCheckpointURL,
            bestCheckpoint: bestCheckpointURL,
            trainingCheckpoint: trainingCheckpointURL)
    }

    private func currentAveragedParameters() -> [String: MLXArray] {
        if let emaParams = stateLock.withLock({ ema?.parameters }) {
            return emaParams
        }
        return Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0, $1 * 1) })
    }

    /// A copy of the network with the averaged weights (the raw weights without EMA).
    /// - Parameter best: Use the weights of the best evaluation, if any ran.
    public func trainedModel(best: Bool = true) -> YOLOXModel {
        let copy = YOLOXModel(configuration: model.configuration)
        let parameters = (best ? stateLock.withLock({ bestParameters }) : nil) ?? currentAveragedParameters()
        copy.update(parameters: ModuleParameters.unflattened(parameters.map { ($0.key, $0.value) }))
        copy.train(false)
        eval(copy)
        return copy
    }

    /// A detector with the trained weights at ``YOLOXTrainingConfiguration/inputSize``.
    /// - Parameters:
    ///   - best: Use the weights of the best evaluation, if any ran.
    ///   - confidenceThreshold: Minimum `objectness × class score` for a detection.
    ///   - iouThreshold: NMS overlap threshold.
    public func detector(best: Bool = true, confidenceThreshold: Double = 0.25,
                         iouThreshold: Double = 0.45) throws -> YOLOXDetector {
        try YOLOXDetector(model: trainedModel(best: best), classNames: classNames,
                          inputWidth: configuration.inputSize, inputHeight: configuration.inputSize,
                          confidenceThreshold: confidenceThreshold, iouThreshold: iouThreshold)
    }

    private func evaluate(_ samples: [YOLODatasetSample]) throws -> DetectionMetrics {
        let detector = try detector(best: false)
        return try detector.evaluate(samples: samples, batchSize: configuration.batchSize)
    }

    // MARK: - Resumable Training Checkpoints

    private static let trainingCheckpointFormat = "swiftsci-yolox-training-v1"

    private struct YOLOXTrainingRNGState: Codable {
        let seed: UInt64
        let order: [Int]
        let permutations: UInt64
        let sizeGeneratorState: UInt64
        let inputSize: Int
    }

    private struct RestoredTrainingState {
        let modelParameters: [String: MLXArray]
        let emaParameters: [String: MLXArray]?
        let emaUpdates: Int
        let optimizerBuffers: [String: MLXArray]
        let bestParameters: [String: MLXArray]?
        let completedEpoch: Int
        let globalStep: Int
        let bestFitness: Double
        let bestEpoch: Int?
        let rngState: YOLOXTrainingRNGState
    }

    private static func modelSizeTag(_ configuration: YOLOXConfiguration) -> String {
        for size in YOLOXModelSize.allCases {
            if configuration.depth == size.depth && configuration.width == size.width
                && configuration.depthwise == size.depthwise {
                return size.rawValue
            }
        }
        return "\(configuration.depth):\(configuration.width):\(configuration.depthwise)"
    }

    private static func encodeTensors(_ arrays: [String: MLXArray], prefix: String,
                                      into tensors: inout [String: SafeTensor]) throws {
        let pairs = arrays.sorted { $0.key < $1.key }.map { ($0.key, $0.value.asType(.float32)) }
        eval(pairs.map(\.1))
        for (key, array) in pairs {
            tensors[prefix + key] = try SafeTensor(float32: array.asArray(Float.self), shape: array.shape)
        }
    }

    private static func decodeTensor(_ tensor: SafeTensor, name: String, expectedShape: [Int]) throws -> MLXArray {
        guard tensor.shape == expectedShape else {
            throw VisionError.invalidInput(
                "YOLOXTrainer: checkpoint tensor '\(name)' has shape \(tensor.shape), expected \(expectedShape).")
        }
        let values: [Float]
        do {
            values = try tensor.floats()
        } catch {
            throw VisionError.invalidInput(
                "YOLOXTrainer: checkpoint tensor '\(name)' has invalid dtype \(tensor.dtype.rawValue).")
        }
        return MLXArray(values, tensor.shape)
    }

    private func saveTrainingState(to url: URL, completedEpoch: Int, globalStep: Int, ema: YOLOXModelEMA?,
                                   optimizer: YOLOXOptimizer, bestFitness: Double, bestEpoch: Int?,
                                   rngState: YOLOXTrainingRNGState) throws {
        var tensors: [String: SafeTensor] = [:]
        let modelParams = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try Self.encodeTensors(modelParams, prefix: "model.", into: &tensors)
        if let emaParams = stateLock.withLock({ ema?.parameters }) {
            try Self.encodeTensors(emaParams, prefix: "ema.", into: &tensors)
        }
        try Self.encodeTensors(optimizer.snapshotBuffers(), prefix: "opt.", into: &tensors)

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let rngJSON = String(decoding: try encoder.encode(rngState), as: UTF8.self)
        let metadata: [String: String] = [
            "format": Self.trainingCheckpointFormat,
            "completedEpoch": String(completedEpoch),
            "globalStep": String(globalStep),
            "emaUpdates": String(stateLock.withLock { ema?.updates ?? 0 }),
            "bestFitness": String(bestFitness),
            "bestEpoch": bestEpoch.map(String.init) ?? "",
            "rngState": rngJSON,
            "modelSize": Self.modelSizeTag(model.configuration),
            "numClasses": String(model.configuration.numClasses),
        ]
        try SafeTensorsFile(tensors: tensors, metadata: metadata).write(to: url)
    }

    private func loadTrainingState(from url: URL, datasetCount: Int) throws -> RestoredTrainingState {
        let file: SafeTensorsFile
        do {
            file = try SafeTensorsFile(contentsOf: url)
        } catch {
            throw VisionError.invalidInput(
                "YOLOXTrainer: failed to read training checkpoint at \(url.path): \(error.localizedDescription)")
        }
        let meta = file.metadata
        guard meta["format"] == Self.trainingCheckpointFormat else {
            throw VisionError.invalidInput(
                "YOLOXTrainer: incompatible training checkpoint format '\(meta["format"] ?? "<missing>")'.")
        }
        let expectedSize = Self.modelSizeTag(model.configuration)
        guard meta["modelSize"] == expectedSize else {
            throw VisionError.invalidInput(
                "YOLOXTrainer: checkpoint modelSize '\(meta["modelSize"] ?? "<missing>")' does not match '\(expectedSize)'.")
        }
        let expectedClasses = String(model.configuration.numClasses)
        guard meta["numClasses"] == expectedClasses else {
            throw VisionError.invalidInput(
                "YOLOXTrainer: checkpoint numClasses '\(meta["numClasses"] ?? "<missing>")' does not match \(expectedClasses).")
        }
        guard let completedEpochStr = meta["completedEpoch"], let completedEpoch = Int(completedEpochStr), completedEpoch >= 0,
              let globalStepStr = meta["globalStep"], let globalStep = Int(globalStepStr), globalStep >= 0,
              let emaUpdatesStr = meta["emaUpdates"], let emaUpdates = Int(emaUpdatesStr), emaUpdates >= 0,
              let bestFitnessStr = meta["bestFitness"], let bestFitness = Double(bestFitnessStr), bestFitness.isFinite,
              let rngJSON = meta["rngState"], let rngData = rngJSON.data(using: .utf8),
              let rngState = try? JSONDecoder().decode(YOLOXTrainingRNGState.self, from: rngData),
              rngState.inputSize > 0, rngState.inputSize % 32 == 0,
              rngState.order.allSatisfy({ $0 >= 0 && $0 < datasetCount }) else {
            throw VisionError.invalidInput("YOLOXTrainer: corrupt or incomplete training checkpoint metadata at \(url.path).")
        }
        let bestEpoch: Int?
        if let bestEpochStr = meta["bestEpoch"], !bestEpochStr.isEmpty {
            guard let parsed = Int(bestEpochStr), parsed > 0 else {
                throw VisionError.invalidInput("YOLOXTrainer: invalid bestEpoch in training checkpoint at \(url.path).")
            }
            bestEpoch = parsed
        } else {
            bestEpoch = nil
        }

        let currentModel = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        var restoredModel: [String: MLXArray] = [:]
        restoredModel.reserveCapacity(currentModel.count)
        for (key, target) in currentModel {
            guard let tensor = file.tensors["model." + key] else {
                throw VisionError.invalidInput("YOLOXTrainer: training checkpoint is missing 'model.\(key)'.")
            }
            restoredModel[key] = try Self.decodeTensor(tensor, name: "model." + key, expectedShape: target.shape)
        }

        let hasEMA = file.tensors.keys.contains { $0.hasPrefix("ema.") }
        var restoredEMA: [String: MLXArray]?
        if hasEMA {
            var emaDict: [String: MLXArray] = [:]
            emaDict.reserveCapacity(currentModel.count)
            for (key, target) in currentModel {
                guard let tensor = file.tensors["ema." + key] else {
                    throw VisionError.invalidInput("YOLOXTrainer: training checkpoint is missing 'ema.\(key)'.")
                }
                emaDict[key] = try Self.decodeTensor(tensor, name: "ema." + key, expectedShape: target.shape)
            }
            restoredEMA = emaDict
        }

        let trainable = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened())
        var restoredOptimizer: [String: MLXArray] = [:]
        for (name, tensor) in file.tensors where name.hasPrefix("opt.") {
            let key = String(name.dropFirst("opt.".count))
            guard let target = trainable[key] else {
                throw VisionError.invalidInput("YOLOXTrainer: unexpected optimizer buffer '\(name)' in training checkpoint.")
            }
            restoredOptimizer[key] = try Self.decodeTensor(tensor, name: name, expectedShape: target.shape)
        }

        var restoredBest: [String: MLXArray]?
        if bestEpoch != nil, bestFitness >= 0 {
            let siblingBest = url.deletingLastPathComponent().appendingPathComponent("best.safetensors")
            if let bestFile = try? SafeTensorsFile(contentsOf: siblingBest) {
                let copy = YOLOXModel(configuration: model.configuration)
                if (try? copy.loadWeights(bestFile)) != nil {
                    restoredBest = Dictionary(uniqueKeysWithValues: copy.parameters().flattened())
                }
            }
        }

        return RestoredTrainingState(
            modelParameters: restoredModel,
            emaParameters: restoredEMA,
            emaUpdates: emaUpdates,
            optimizerBuffers: restoredOptimizer,
            bestParameters: restoredBest,
            completedEpoch: completedEpoch,
            globalStep: globalStep,
            bestFitness: bestFitness,
            bestEpoch: bestEpoch,
            rngState: rngState
        )
    }

    /// `F.interpolate(mode="bilinear", align_corners=False)` for NHWC batches.
    static func interpolate(_ x: MLXArray, height: Int, width: Int) -> MLXArray {
        func taps(_ input: Int, _ output: Int) -> (MLXArray, MLXArray, MLXArray) {
            let scale = Double(input) / Double(output)
            var i0: [Int32] = [], i1: [Int32] = [], lambda: [Float] = []
            for d in 0..<output {
                let source = max(scale * (Double(d) + 0.5) - 0.5, 0)
                let low = min(Int(source), input - 1)
                i0.append(Int32(low))
                i1.append(Int32(low < input - 1 ? low + 1 : low))
                lambda.append(Float(source - Double(low)))
            }
            return (MLXArray(i0), MLXArray(i1), MLXArray(lambda))
        }
        let (y0, y1, wy) = taps(x.dim(1), height)
        let (x0, x1, wx) = taps(x.dim(2), width)
        let wyb = wy.reshaped([1, height, 1, 1])
        let rows = x.take(y0, axis: 1) * (1 - wyb) + x.take(y1, axis: 1) * wyb
        let wxb = wx.reshaped([1, 1, width, 1])
        return rows.take(x0, axis: 2) * (1 - wxb) + rows.take(x1, axis: 2) * wxb
    }
}
#endif
