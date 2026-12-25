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
import SwiftPreprocessing
import SwiftSafeTensors

/// Optimizer used by YOLO training.
public enum YOLOOptimizerKind: String, Sendable, Codable, CaseIterable {
    /// Ultralytics `optimizer=auto`: AdamW with a learning rate fitted to the class count for short runs
    /// (≤ 10 000 iterations), SGD with Nesterov momentum and learning rate 0.01 otherwise.
    case auto
    /// SGD with Nesterov momentum and L2 weight decay (PyTorch `torch.optim.SGD`).
    case sgd
    /// Adam with decoupled weight decay (PyTorch `torch.optim.AdamW`).
    case adamW
}

/// Optimization hyperparameters shared by YOLO classification and detection training.
///
/// Defaults are the Ultralytics 8.4 defaults, so the same numbers give comparable runs in SwiftSci and Ultralytics.
public struct YOLOOptimizationSettings: Sendable, Equatable, Codable {
    /// Optimizer (default ``YOLOOptimizerKind/auto``).
    public var optimizer: YOLOOptimizerKind
    /// Initial learning rate `lr0` (ignored by ``YOLOOptimizerKind/auto``).
    public var learningRate: Double
    /// Final learning rate as a fraction of the initial one (`lrf`).
    public var finalLearningRateFraction: Double
    /// Cosine instead of linear learning-rate decay (`cos_lr`).
    public var cosineSchedule: Bool
    /// SGD momentum or Adam β₁ (`momentum`).
    public var momentum: Double
    /// Weight decay before nominal-batch scaling (`weight_decay`); not applied to biases and BatchNorm weights.
    public var weightDecay: Double
    /// Warmup length in epochs (`warmup_epochs`); at least the last epoch always runs without warmup.
    public var warmupEpochs: Double
    /// SGD momentum at the start of warmup (`warmup_momentum`).
    public var warmupMomentum: Double
    /// Bias learning rate at the start of warmup (`warmup_bias_lr`); ``YOLOOptimizerKind/auto`` sets it to 0.
    public var warmupBiasLearningRate: Double
    /// Nominal batch size (`nbs`): gradients are accumulated until about this many images have been seen.
    public var nominalBatchSize: Int
    /// Keeps an exponential moving average of the weights for validation and the final model.
    public var exponentialMovingAverage: Bool
    /// Maximum global gradient norm before each optimizer step.
    public var gradientClipNorm: Double

    /// Creates optimization settings; every argument defaults to the Ultralytics value.
    public init(optimizer: YOLOOptimizerKind = .auto, learningRate: Double = 0.01, finalLearningRateFraction: Double = 0.01,
                cosineSchedule: Bool = false, momentum: Double = 0.937, weightDecay: Double = 0.0005,
                warmupEpochs: Double = 3, warmupMomentum: Double = 0.8, warmupBiasLearningRate: Double = 0.1,
                nominalBatchSize: Int = 64, exponentialMovingAverage: Bool = true, gradientClipNorm: Double = 10) {
        self.optimizer = optimizer
        self.learningRate = learningRate
        self.finalLearningRateFraction = finalLearningRateFraction
        self.cosineSchedule = cosineSchedule
        self.momentum = momentum
        self.weightDecay = weightDecay
        self.warmupEpochs = warmupEpochs
        self.warmupMomentum = warmupMomentum
        self.warmupBiasLearningRate = warmupBiasLearningRate
        self.nominalBatchSize = nominalBatchSize
        self.exponentialMovingAverage = exponentialMovingAverage
        self.gradientClipNorm = gradientClipNorm
    }
}

/// Deterministic SplitMix64 generator used for shuffling and augmentation, so runs are reproducible per seed.
struct YOLORandom: RandomNumberGenerator, Sendable {
    private var state: UInt64

    init(seed: UInt64) { state = seed }

    /// Generator for one independent stream, e.g. `(seed, epoch, sample)`.
    init(_ parts: UInt64...) {
        var s: UInt64 = 0x9E37_79B9_7F4A_7C15
        for part in parts { s = (s ^ part) &* 0xBF58_476D_1CE4_E5B9; s ^= s >> 31 }
        state = s
    }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    mutating func uniform(_ range: ClosedRange<Double>) -> Double {
        range.lowerBound + (range.upperBound - range.lowerBound) * Double(next() >> 11) / Double(1 << 53)
    }

    mutating func chance(_ probability: Double) -> Bool { probability > 0 && uniform(0...1) < probability }
}

/// Resolved optimizer configuration for one run (after `auto` selection and nominal-batch scaling).
struct YOLOResolvedOptimization: Equatable {
    var kind: YOLOOptimizerKind
    var learningRate: Double
    var momentum: Double
    var weightDecay: Double
    var warmupBiasLearningRate: Double
    var accumulate: Int
    var warmupIterations: Int

    /// Mirrors `BaseTrainer._setup_train`, `build_optimizer` and `_get_warmup_iterations`.
    init(settings: YOLOOptimizationSettings, datasetSize: Int, batchSize: Int, batchesPerEpoch: Int, epochs: Int,
         classCount: Int) {
        let nbs = max(1, settings.nominalBatchSize)
        let nominalAccumulate = max(Int((Double(nbs) / Double(batchSize)).rounded()), 1)
        weightDecay = settings.weightDecay * Double(batchSize * nominalAccumulate) / Double(nbs)
        accumulate = min(nominalAccumulate, max(1, batchesPerEpoch * epochs))
        kind = settings.optimizer
        learningRate = settings.learningRate
        momentum = settings.momentum
        warmupBiasLearningRate = settings.warmupBiasLearningRate
        if kind == .auto {
            let iterations = Int((Double(datasetSize) / Double(max(batchSize, nbs))).rounded(.up)) * epochs
            if iterations > 10_000 {
                (kind, learningRate, momentum) = (.sgd, 0.01, 0.9)
            } else {
                (kind, learningRate, momentum) = (.adamW, (0.002 * 5 / Double(4 + classCount) * 1e6).rounded() / 1e6, 0.9)
            }
            warmupBiasLearningRate = 0
        }
        let warmupEpochs = min(settings.warmupEpochs, Double(max(epochs - 1, 0)))
        warmupIterations = warmupEpochs > 0 ? Int((warmupEpochs * Double(batchesPerEpoch)).rounded()) : 0
    }
}

/// Learning-rate schedule factor `lf(epoch)` (linear or one-cycle cosine), as in Ultralytics.
func yoloLearningRateFactor(epoch: Int, epochs: Int, finalFraction lrf: Double, cosine: Bool) -> Double {
    let x = Double(epoch), n = Double(max(epochs, 1))
    if cosine { return ((1 - cos(x * .pi / n)) / 2) * (lrf - 1) + 1 }
    return max(1 - x / n, 0) * (1 - lrf) + lrf
}

/// Linear interpolation clamped to the end points, like `numpy.interp` over two points.
func yoloInterpolate(_ x: Double, from x0: Double, to x1: Double, _ y0: Double, _ y1: Double) -> Double {
    guard x1 > x0 else { return y1 }
    let t = min(max((x - x0) / (x1 - x0), 0), 1)
    return y0 + (y1 - y0) * t
}

/// Ultralytics parameter groups: weights with decay, normalization weights without decay, biases without decay.
enum YOLOParameterGroup: Hashable {
    case decayed, normalization, bias

    static func of(_ key: String) -> YOLOParameterGroup {
        if key.hasSuffix("bias") { return .bias }
        if key.hasSuffix("bn.weight") { return .normalization }
        return .decayed
    }
}

/// PyTorch-equivalent SGD (Nesterov) and AdamW over flattened MLX parameters with per-group learning rates.
final class YOLOOptimizer {
    let kind: YOLOOptimizerKind
    private var first: [String: MLXArray] = [:]
    private var second: [String: MLXArray] = [:]
    private var steps = 0

    init(kind: YOLOOptimizerKind) {
        precondition(kind != .auto, "resolve .auto before creating the optimizer")
        self.kind = kind
    }

    /// Returns updated parameters. `learningRates` is per group; weight decay only applies to `.decayed`.
    func step(parameters: [String: MLXArray], gradients: [String: MLXArray],
              learningRates: [YOLOParameterGroup: Double], momentum: Double, weightDecay: Double) -> [String: MLXArray] {
        steps += 1
        var updated: [String: MLXArray] = [:]
        updated.reserveCapacity(gradients.count)
        for (key, gradient) in gradients {
            guard let p = parameters[key] else { continue }
            let group = YOLOParameterGroup.of(key)
            let lr = Float(learningRates[group] ?? 0)
            let decay = group == .decayed ? Float(weightDecay) : 0
            switch kind {
            case .sgd, .auto:
                // torch.optim.SGD(nesterov=True): d = g + wd·p; buf = μ·buf + d; p -= lr·(d + μ·buf).
                let mu = Float(momentum)
                let d = decay > 0 ? gradient + decay * p : gradient
                let buffer = first[key].map { mu * $0 + d } ?? d
                first[key] = buffer
                updated[key] = p - lr * (d + mu * buffer)
            case .adamW:
                // torch.optim.AdamW: p *= 1 − lr·wd; bias-corrected Adam step with eps 1e-8.
                let b1 = Float(momentum), b2: Float = 0.999, eps: Float = 1e-8
                let decayed = decay > 0 ? p * (1 - lr * decay) : p
                let m = (first[key].map { b1 * $0 } ?? MLXArray.zeros(like: gradient)) + (1 - b1) * gradient
                let v = (second[key].map { b2 * $0 } ?? MLXArray.zeros(like: gradient)) + (1 - b2) * gradient * gradient
                first[key] = m
                second[key] = v
                let c1 = 1 - pow(b1, Float(steps)), c2 = 1 - pow(b2, Float(steps))
                updated[key] = decayed - lr * (m / c1) / (sqrt(v / c2) + eps)
            }
        }
        return updated
    }

    /// Arrays to evaluate together with the parameters after a step.
    var state: [MLXArray] { Array(first.values) + Array(second.values) }

    /// Step count (used for AdamW bias correction).
    var stepCount: Int { steps }

    /// Snapshots internal optimizer buffers for checkpointing.
    func snapshotState() -> (first: [String: MLXArray], second: [String: MLXArray], steps: Int) {
        (first, second, steps)
    }

    /// Restores internal optimizer buffers from a checkpoint.
    func restoreState(first: [String: MLXArray], second: [String: MLXArray], steps: Int) {
        self.first = first
        self.second = second
        self.steps = steps
        eval(Array(first.values) + Array(second.values))
    }
}

/// Exponential moving average of all floating-point parameters (including BatchNorm statistics), as Ultralytics
/// `ModelEMA`: `decay = 0.9999 · (1 − exp(−updates / 2000))`.
final class YOLOModelEMA {
    private(set) var shadow: [String: MLXArray]
    private(set) var updates = 0
    let decay: Double
    let tau: Double

    init(parameters: [String: MLXArray], decay: Double = 0.9999, tau: Double = 2000) {
        shadow = parameters.mapValues { $0 + 0 }
        self.decay = decay
        self.tau = tau
    }

    init(shadow: [String: MLXArray], updates: Int, decay: Double = 0.9999, tau: Double = 2000) {
        self.shadow = shadow
        self.updates = updates
        self.decay = decay
        self.tau = tau
        eval(Array(self.shadow.values))
    }

    func update(from parameters: [String: MLXArray]) {
        updates += 1
        let d = Float(decay * (1 - exp(-Double(updates) / tau)))
        for (key, value) in parameters {
            guard let s = shadow[key] else { continue }
            shadow[key] = d * s + (1 - d) * value
        }
        MLX.eval(Array(shadow.values))
    }
}

/// Scales gradients so their global L2 norm is at most `maxNorm` (`torch.nn.utils.clip_grad_norm_`).
func yoloClipGradients(_ gradients: [String: MLXArray], maxNorm: Double) -> [String: MLXArray] {
    guard maxNorm > 0, !gradients.isEmpty else { return gradients }
    let squares = gradients.values.map { ($0 * $0).sum() }
    let total = sqrt(squares.dropFirst().reduce(squares[0], +))
    let scale = minimum(MLXArray(Float(maxNorm)) / (total + 1e-6), MLXArray(Float(1)))
    return gradients.mapValues { $0 * scale }
}

/// Collects per-channel statistics of BatchNorm inputs so BatchNorm layers folded from a fused export can be
/// "unfused" exactly before training.
final class YOLOBatchNormCalibration {
    private(set) var sums: [ObjectIdentifier: (MLXArray, MLXArray, Int)] = [:]

    func record(_ block: ConvBlock, input: MLXArray) {
        let x = input.reshaped(-1, input.dim(-1)).asType(.float32)
        let s = x.sum(axis: 0), s2 = (x * x).sum(axis: 0)
        let id = ObjectIdentifier(block)
        if let (a, b, n) = sums[id] {
            sums[id] = (a + s, b + s2, n + x.dim(0))
        } else {
            sums[id] = (s, s2, x.dim(0))
        }
        MLX.eval(sums[id]!.0, sums[id]!.1)
    }

    /// Mean and (biased) variance of the inputs recorded for `block`.
    func statistics(for block: ConvBlock) -> (mean: MLXArray, variance: MLXArray)? {
        guard let (s, s2, n) = sums[ObjectIdentifier(block)], n > 0 else { return nil }
        let mean = s / Float(n)
        return (mean, maximum(s2 / Float(n) - mean * mean, MLXArray(Float(0))))
    }
}

extension ConvBlock {
    /// Rewrites an identity BatchNorm (folded from a fused export) so that training-mode normalization starts from the
    /// same function: with input statistics μ, σ², setting `γ = √(σ² + ε)`, `β = b + μ`, running mean μ and running
    /// variance σ² leaves the evaluation-mode output `x + b` unchanged and makes the first training batches match it.
    func unfuseBatchNorm(mean: MLXArray, variance: MLXArray) {
        guard let bias = bn.bias else { return }
        let eps = bn.eps
        bn.update(parameters: ModuleParameters.unflattened([
            "weight": sqrt(variance + eps),
            "bias": bias + mean,
            "running_mean": mean,
            "running_var": variance,
        ]))
    }
}

/// Progress inside an epoch, reported after every training batch.
public struct YOLOTrainingBatchProgress: Sendable, Equatable {
    /// Current epoch, starting at 1.
    public let epoch: Int
    /// Total number of epochs.
    public let epochs: Int
    /// Batch just completed within the epoch, starting at 1.
    public let batch: Int
    /// Batches per epoch.
    public let batchesPerEpoch: Int
    /// Running mean of the epoch's training losses so far: `box`, `cls` and `dfl` for detection, `loss` for
    /// classification (gains applied, as in the epoch report).
    public let runningLosses: [String: Double]
    /// Training throughput of the epoch so far, including data loading.
    public let imagesPerSecond: Double
    /// Learning rate of the weight group for this batch.
    public let learningRate: Double
    /// Seconds since the epoch started.
    public let elapsedSeconds: Double
    /// MLX memory held by live arrays, in bytes.
    public let activeMemoryBytes: Int
    /// MLX buffer cache size, in bytes.
    public let cacheMemoryBytes: Int

    /// Fraction of the whole run completed, in `[0, 1]`.
    public var fractionComplete: Double {
        guard epochs > 0, batchesPerEpoch > 0 else { return 0 }
        return (Double(epoch - 1) + Double(batch) / Double(batchesPerEpoch)) / Double(epochs)
    }
}

/// Coordinates MLX's process-wide buffer-cache limit across overlapping YOLO training and evaluation calls.
///
/// Each active scope requests a limit (or none). While any scope requests one, the smallest requested limit is
/// applied exactly, even if it is higher than the limit set before training (for example a low limit left by LLM
/// inference). The first scope records the original limit and the last one to end restores it, so a run that finishes
/// while another is still training does not lift that run's bound.
// SAFETY: All mutable active-scope tracking state is guarded by lock (NSLock).
final class YOLOMLXCacheGovernor: @unchecked Sendable {
    /// Access to the limit being governed (MLX's `Memory` in production, a fake in tests).
    struct Store: Sendable {
        var get: @Sendable () -> Int
        var set: @Sendable (Int) -> Void
        var clear: @Sendable () -> Void
        /// The device conditions that cap every applied limit (see ``ComputeConditions/cappedBufferCacheLimit(_:)``).
        var conditions: @Sendable () -> ComputeConditions = { ComputeConditions.current() }
    }

    static let shared = YOLOMLXCacheGovernor(store: Store(
        get: { Memory.cacheLimit }, set: { Memory.cacheLimit = $0 }, clear: { Memory.clearCache() }))

    private let lock = NSLock()
    private let store: Store
    private var active: [Int: Int?] = [:]
    private var nextID = 0
    private var original = 0

    init(store: Store) { self.store = store }

    /// Registers a scope requesting `limit` bytes (`nil`: no request) and returns its token.
    func begin(limit: Int?) -> Int {
        lock.withLock {
            if active.isEmpty { original = store.get() }
            nextID += 1
            active[nextID] = limit.map { max(0, $0) }
            apply()
            return nextID
        }
    }

    /// Ends the scope with `token`, releases cached buffers and restores the original limit when no scope remains.
    func end(_ token: Int) {
        lock.withLock {
            active[token] = nil
            if active.isEmpty { store.set(original) } else { apply() }
            store.clear()
        }
    }

    /// Applies the smallest requested limit, or the original limit when no active scope requests one, capped on iOS and
    /// visionOS at a quarter of available memory.
    private func apply() {
        let requested = active.values.compactMap { $0 }
        store.set(store.conditions().cappedBufferCacheLimit(requested.min() ?? original))
    }
}

/// Bounds MLX's buffer cache for the lifetime of a training or evaluation call.
///
/// MLX keeps freed buffers in a cache that by default may grow to the device memory limit; during YOLO training that
/// reaches many gigabytes and stays allocated afterwards. Create the scope at the start of the call and call
/// ``end()`` in a `defer`: cached buffers are released and, once no other scope is active, the previous limit is
/// restored (see ``YOLOMLXCacheGovernor``).
struct YOLOMLXCacheScope {
    private let governor: YOLOMLXCacheGovernor
    private let token: Int

    /// Applies `limit` bytes for the scope (`nil` leaves the limit as it is).
    init(limit: Int?, governor: YOLOMLXCacheGovernor = .shared) {
        self.governor = governor
        token = governor.begin(limit: limit)
    }

    /// Ends the scope.
    func end() { governor.end(token) }
}

// MARK: - Resumable Training Checkpoints

/// Full training state persisted in `last.training.safetensors` for resumable YOLO detection and classification runs.
enum YOLOTrainingCheckpoint {
    static let format = "swiftsci-yolo-training-v1"
    static let filename = "last.training.safetensors"

    struct RNGState: Codable {
        let seed: UInt64
        let lastStep: Int
        let accumulate: Int
        let momentum: Double
        let hasValidationBest: Bool
    }

    struct Snapshot {
        let task: YOLOCheckpointInfo.Task
        let scale: YOLOScale
        let numClasses: Int
        let modelParameters: [String: MLXArray]
        let emaParameters: [String: MLXArray]?
        let emaUpdates: Int
        let optimizer: YOLOOptimizer
        let accumulated: [String: MLXArray]?
        let completedEpoch: Int
        let globalStep: Int
        let bestFitness: Double
        let bestEpoch: Int
        let rngState: RNGState
    }

    struct Restored {
        let modelParameters: [String: MLXArray]
        let emaParameters: [String: MLXArray]?
        let emaUpdates: Int
        let optimizerFirst: [String: MLXArray]
        let optimizerSecond: [String: MLXArray]
        let optimizerSteps: Int
        let accumulated: [String: MLXArray]?
        let bestWeights: [String: MLXArray]
        let completedEpoch: Int
        let globalStep: Int
        let bestFitness: Double
        let bestEpoch: Int
        let rngState: RNGState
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
                "YOLO training checkpoint tensor '\(name)' has shape \(tensor.shape), expected \(expectedShape).")
        }
        let values: [Float]
        do {
            values = try tensor.floats()
        } catch {
            throw VisionError.invalidInput(
                "YOLO training checkpoint tensor '\(name)' has invalid dtype \(tensor.dtype.rawValue).")
        }
        return MLXArray(values, tensor.shape)
    }

    static func write(_ snapshot: Snapshot, to url: URL) throws {
        var tensors: [String: SafeTensor] = [:]
        try encodeTensors(snapshot.modelParameters, prefix: "model.", into: &tensors)
        if let emaParams = snapshot.emaParameters {
            try encodeTensors(emaParams, prefix: "ema.", into: &tensors)
        }
        let optState = snapshot.optimizer.snapshotState()
        try encodeTensors(optState.first, prefix: "opt.first.", into: &tensors)
        try encodeTensors(optState.second, prefix: "opt.second.", into: &tensors)
        if let accumulated = snapshot.accumulated {
            try encodeTensors(accumulated, prefix: "opt.accumulated.", into: &tensors)
        }

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let rngJSON = String(decoding: try encoder.encode(snapshot.rngState), as: UTF8.self)
        let metadata: [String: String] = [
            "format": format,
            "task": snapshot.task.rawValue,
            "size": snapshot.scale.size.rawValue,
            "architecture": snapshot.scale.architecture.rawValue,
            "numClasses": String(snapshot.numClasses),
            "optimizerKind": snapshot.optimizer.kind.rawValue,
            "step": String(optState.steps),
            "emaUpdates": String(snapshot.emaUpdates),
            "completedEpoch": String(snapshot.completedEpoch),
            "globalStep": String(snapshot.globalStep),
            "bestFitness": String(snapshot.bestFitness),
            "bestEpoch": String(snapshot.bestEpoch),
            "rngState": rngJSON,
        ]
        let data = try SafeTensorsFile(tensors: tensors, metadata: metadata).serialized()
        try SecurityScopedFileAccess.writeData(data, to: url, options: .atomic)
    }

    static func load(
        from url: URL,
        expectedTask: YOLOCheckpointInfo.Task,
        expectedScale: YOLOScale,
        expectedNumClasses: Int,
        expectedOptimizerKind: YOLOOptimizerKind,
        modelShapes: [String: [Int]],
        trainableShapes: [String: [Int]],
        loadSiblingBest: ((URL) throws -> [String: MLXArray])
    ) throws -> Restored {
        let data: Data
        let file: SafeTensorsFile
        do {
            data = try SecurityScopedFileAccess.readData(from: url, options: .mappedIfSafe)
            file = try SafeTensorsFile(data: data)
        } catch {
            throw VisionError.invalidInput(
                "Failed to read YOLO training checkpoint at \(url.path): \(error.localizedDescription)")
        }
        let meta = file.metadata
        guard meta["format"] == format else {
            throw VisionError.invalidInput(
                "Incompatible YOLO training checkpoint format '\(meta["format"] ?? "<missing>")'.")
        }
        guard meta["task"] == expectedTask.rawValue else {
            throw VisionError.invalidInput(
                "YOLO training checkpoint task '\(meta["task"] ?? "<missing>")' does not match '\(expectedTask.rawValue)'.")
        }
        guard meta["size"] == expectedScale.size.rawValue else {
            throw VisionError.invalidInput(
                "YOLO training checkpoint size '\(meta["size"] ?? "<missing>")' does not match '\(expectedScale.size.rawValue)'.")
        }
        guard meta["architecture"] == expectedScale.architecture.rawValue else {
            throw VisionError.invalidInput(
                "YOLO training checkpoint architecture '\(meta["architecture"] ?? "<missing>")' does not match '\(expectedScale.architecture.rawValue)'.")
        }
        guard meta["numClasses"] == String(expectedNumClasses) else {
            throw VisionError.invalidInput(
                "YOLO training checkpoint numClasses '\(meta["numClasses"] ?? "<missing>")' does not match \(expectedNumClasses).")
        }
        guard meta["optimizerKind"] == expectedOptimizerKind.rawValue else {
            throw VisionError.invalidInput(
                "YOLO training checkpoint optimizer '\(meta["optimizerKind"] ?? "<missing>")' does not match '\(expectedOptimizerKind.rawValue)'.")
        }
        guard let stepStr = meta["step"], let steps = Int(stepStr), steps >= 0,
              let emaUpdatesStr = meta["emaUpdates"], let emaUpdates = Int(emaUpdatesStr), emaUpdates >= 0,
              let completedStr = meta["completedEpoch"], let completedEpoch = Int(completedStr), completedEpoch >= 0,
              let globalStepStr = meta["globalStep"], let globalStep = Int(globalStepStr), globalStep >= 0,
              let bestFitnessStr = meta["bestFitness"], let bestFitness = Double(bestFitnessStr), bestFitness.isFinite,
              let bestEpochStr = meta["bestEpoch"], let bestEpoch = Int(bestEpochStr), bestEpoch >= 0,
              let rngJSON = meta["rngState"], let rngData = rngJSON.data(using: .utf8),
              let rngState = try? JSONDecoder().decode(RNGState.self, from: rngData),
              rngState.accumulate > 0,
              rngState.lastStep >= -1,
              rngState.momentum.isFinite,
              rngState.momentum >= 0,
              rngState.momentum < 1 else {
            throw VisionError.invalidInput("Corrupt or incomplete YOLO training checkpoint metadata at \(url.path).")
        }

        var modelParams: [String: MLXArray] = [:]
        modelParams.reserveCapacity(modelShapes.count)
        for (key, shape) in modelShapes {
            guard let tensor = file.tensors["model." + key] else {
                throw VisionError.invalidInput("YOLO training checkpoint is missing 'model.\(key)'.")
            }
            modelParams[key] = try decodeTensor(tensor, name: "model." + key, expectedShape: shape)
        }

        let hasEMA = file.tensors.keys.contains { $0.hasPrefix("ema.") }
        var emaParams: [String: MLXArray]?
        if hasEMA {
            var dict: [String: MLXArray] = [:]
            dict.reserveCapacity(modelShapes.count)
            for (key, shape) in modelShapes {
                guard let tensor = file.tensors["ema." + key] else {
                    throw VisionError.invalidInput("YOLO training checkpoint is missing 'ema.\(key)'.")
                }
                dict[key] = try decodeTensor(tensor, name: "ema." + key, expectedShape: shape)
            }
            emaParams = dict
        }

        var optFirst: [String: MLXArray] = [:]
        var optSecond: [String: MLXArray] = [:]
        var optAccumulated: [String: MLXArray] = [:]
        for (name, tensor) in file.tensors {
            if name.hasPrefix("opt.first.") {
                let key = String(name.dropFirst("opt.first.".count))
                guard let shape = trainableShapes[key] else {
                    throw VisionError.invalidInput("Unexpected optimizer buffer '\(name)' in YOLO training checkpoint.")
                }
                optFirst[key] = try decodeTensor(tensor, name: name, expectedShape: shape)
            } else if name.hasPrefix("opt.second.") {
                let key = String(name.dropFirst("opt.second.".count))
                guard let shape = trainableShapes[key] else {
                    throw VisionError.invalidInput("Unexpected optimizer buffer '\(name)' in YOLO training checkpoint.")
                }
                optSecond[key] = try decodeTensor(tensor, name: name, expectedShape: shape)
            } else if name.hasPrefix("opt.accumulated.") {
                let key = String(name.dropFirst("opt.accumulated.".count))
                guard let shape = trainableShapes[key] else {
                    throw VisionError.invalidInput("Unexpected accumulated gradient '\(name)' in YOLO training checkpoint.")
                }
                optAccumulated[key] = try decodeTensor(tensor, name: name, expectedShape: shape)
            }
        }

        let evaluatedWeights = emaParams ?? modelParams
        var bestWeights = evaluatedWeights
        if bestEpoch != completedEpoch {
            let siblingBest = url.deletingLastPathComponent().appendingPathComponent("best.safetensors")
            if let loadedBest = try? loadSiblingBest(siblingBest) {
                bestWeights = loadedBest
            }
        }

        return Restored(
            modelParameters: modelParams,
            emaParameters: emaParams,
            emaUpdates: emaUpdates,
            optimizerFirst: optFirst,
            optimizerSecond: optSecond,
            optimizerSteps: steps,
            accumulated: optAccumulated.isEmpty ? nil : optAccumulated,
            bestWeights: bestWeights,
            completedEpoch: completedEpoch,
            globalStep: globalStep,
            bestFitness: bestFitness,
            bestEpoch: bestEpoch,
            rngState: rngState
        )
    }
}
#endif // canImport(MLX)
