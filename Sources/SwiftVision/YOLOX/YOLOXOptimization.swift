// SPDX-License-Identifier: Apache-2.0
// Ported from YOLOX (Megvii), Apache-2.0: yolox/utils/lr_scheduler.py (yolox_warm_cos_lr),
// yolox/utils/ema.py (ModelEMA), yolox/exp/yolox_base.py (get_optimizer, defaults) and
// yolox/models/yolo_head.py (initialize_biases)
// https://github.com/Megvii-BaseDetection/YOLOX/tree/6ddff4824372906469a7fae2dc3206c7aa4bbaee
// Copyright (c) Megvii Inc. All rights reserved.
// Changed for SwiftSci: translated from PyTorch to Swift/MLX; the three SGD parameter groups
// are chosen from parameter names instead of module types.
// See NOTICE and LICENSE-APACHE-2.0.

import Foundation

/// YOLOX's learning-rate schedule (`yoloxwarmcos`): a quadratic warm-up, a cosine decay,
/// then a constant minimum for the final epochs without strong augmentation.
public struct YOLOXLearningRateSchedule: Sendable, Equatable {
    /// The peak rate. YOLOX uses `0.01 / 64` per image: `0.01 × batchSize / 64`.
    public var baseRate: Double
    /// Iterations in one epoch.
    public var iterationsPerEpoch: Int
    /// Epochs in the whole run.
    public var epochs: Int
    /// Warm-up epochs (YOLOX: 5).
    public var warmupEpochs: Int
    /// Rate at the start of the warm-up (YOLOX: 0).
    public var warmupStartRate: Double
    /// Final epochs held at the minimum rate (YOLOX: 15).
    public var noAugmentationEpochs: Int
    /// Minimum rate as a fraction of ``baseRate`` (YOLOX: 0.05).
    public var minimumRateRatio: Double

    /// Creates a schedule; the defaults are YOLOX's.
    public init(baseRate: Double, iterationsPerEpoch: Int, epochs: Int, warmupEpochs: Int = 5,
                warmupStartRate: Double = 0, noAugmentationEpochs: Int = 15, minimumRateRatio: Double = 0.05) {
        self.baseRate = baseRate
        self.iterationsPerEpoch = iterationsPerEpoch
        self.epochs = epochs
        self.warmupEpochs = warmupEpochs
        self.warmupStartRate = warmupStartRate
        self.noAugmentationEpochs = noAugmentationEpochs
        self.minimumRateRatio = minimumRateRatio
    }

    /// YOLOX's peak rate for a batch size: `0.01 × batchSize / 64`.
    public static func baseRate(batchSize: Int) -> Double {
        0.01 / 64 * Double(batchSize)
    }

    /// The rate for an iteration, counted from 0 over the whole run.
    ///
    /// YOLOX's trainer starts at ``warmupStartRate`` and, after iteration `i`, sets the rate
    /// to `rate(at: i + 1)`; so iteration `i` trains with `rate(at: i)`.
    public func rate(at iteration: Int) -> Double {
        let total = Double(iterationsPerEpoch * epochs)
        let warmup = Double(iterationsPerEpoch * warmupEpochs)
        let noAugmentation = Double(iterationsPerEpoch * noAugmentationEpochs)
        let minimum = baseRate * minimumRateRatio
        let i = Double(iteration)
        if i <= warmup {
            guard warmup > 0 else { return baseRate }
            return (baseRate - warmupStartRate) * pow(i / warmup, 2) + warmupStartRate
        }
        if i >= total - noAugmentation {
            return minimum
        }
        return minimum + 0.5 * (baseRate - minimum)
            * (1 + cos(Double.pi * (i - warmup) / (total - warmup - noAugmentation)))
    }
}

#if canImport(MLX)
import MLX
import MLXNN

/// SGD with Nesterov momentum and YOLOX's parameter groups (`Exp.get_optimizer`): weight
/// decay on convolution weights only, none on BatchNorm weights or biases.
///
/// The update is PyTorch's `torch.optim.SGD(nesterov=True)`: with decay `λ` on the
/// decayed group, `g ← g + λp`, `b ← μb + g` (`b = g` on the first step),
/// `p ← p − lr (g + μb)`.
///
/// ```swift
/// let optimizer = YOLOXOptimizer()
/// let step = valueAndGrad(model: model) { model, arrays in
///     [try! loss(model: model, images: arrays[0], targets: targets).total]
/// }
/// let (_, gradients) = step(model, [images])
/// optimizer.learningRate = schedule.rate(at: iteration)
/// optimizer.update(model: model, gradients: gradients)
/// ```
public final class YOLOXOptimizer {
    /// The current learning rate; set it from a ``YOLOXLearningRateSchedule`` every iteration.
    public var learningRate: Double
    /// Momentum (YOLOX: 0.9).
    public let momentum: Double
    /// Weight decay on convolution weights (YOLOX: 5e-4).
    public let weightDecay: Double
    private var buffers: [String: MLXArray] = [:]

    /// Creates the optimizer; the defaults are YOLOX's.
    public init(learningRate: Double = 0, momentum: Double = 0.9, weightDecay: Double = 5e-4) {
        self.learningRate = learningRate
        self.momentum = momentum
        self.weightDecay = weightDecay
    }

    /// Whether a parameter is in YOLOX's decayed group: a `weight` of a module whose name
    /// does not contain `bn`.
    static func decays(_ key: String) -> Bool {
        guard key.hasSuffix(".weight") else { return false }
        return !key.dropLast(".weight".count).contains("bn")
    }

    /// One fused SGD step for a parameter: `[parameter, gradient, buffer, rate, momentum, decay]`
    /// in, `[parameter, buffer]` out (Nesterov momentum, decay added to the gradient).
    private static let step = compile(shapeless: true) { (a: [MLXArray]) -> [MLXArray] in
        let (parameter, rate, mu) = (a[0], a[3], a[4])
        let g = a[1] + a[5] * parameter
        let buffer = mu * a[2] + g
        return [parameter - rate * (g + mu * buffer), buffer]
    }

    /// Applies one step to the model's trainable parameters.
    /// - Parameters:
    ///   - model: The model the gradients belong to.
    ///   - gradients: Gradients from `valueAndGrad(model:)`.
    public func update(model: Module, gradients: ModuleParameters) {
        update(model: model, gradients: gradients, evaluate: true)
    }

    /// The momentum buffers, for evaluating them with the rest of a training step.
    var state: [MLXArray] { Array(buffers.values) }

    /// Returns a snapshot of the momentum buffers for checkpointing.
    func snapshotBuffers() -> [String: MLXArray] { buffers }

    /// Restores momentum buffers from a checkpoint.
    func restoreBuffers(_ restored: [String: MLXArray]) {
        buffers = restored
        eval(Array(buffers.values))
    }

    func update(model: Module, gradients: ModuleParameters, evaluate: Bool) {
        let parameters = Dictionary(uniqueKeysWithValues: model.trainableParameters().flattened())
        let mu = MLXArray(Float(momentum)), rate = MLXArray(Float(learningRate))
        let decay = MLXArray(Float(weightDecay)), zero = MLXArray(Float(0))
        var updated: [(String, MLXArray)] = []
        for (key, gradient) in gradients.flattened() {
            guard let parameter = parameters[key] else { continue }
            let d = weightDecay != 0 && Self.decays(key) ? decay : zero
            // The first step has no buffer: a zero buffer gives the same g.
            let buffer = buffers[key] ?? MLXArray.zeros(like: parameter)
            let result = Self.step([parameter, gradient, buffer, rate, mu, d])
            buffers[key] = result[1]
            updated.append((key, result[0]))
        }
        model.update(parameters: ModuleParameters.unflattened(updated))
        if evaluate { eval(model, Array(buffers.values)) }
    }
}

/// An exponential moving average of a model's weights and BatchNorm statistics
/// (`ModelEMA`), which YOLOX evaluates and saves instead of the raw weights.
///
/// The decay ramps up as `decay × (1 − exp(−updates / 2000))`, so early updates follow the
/// model closely.
public final class YOLOXModelEMA {
    /// The averaged parameters, flattened by key; ``apply(to:)`` loads them into a model.
    public private(set) var parameters: [String: MLXArray]
    /// Updates applied so far.
    public private(set) var updates: Int
    /// The final decay (YOLOX's trainer: 0.9998).
    public let decay: Double

    /// Starts an average from pre-loaded parameter tensors (used when resuming from a training checkpoint).
    init(parameters: [String: MLXArray], decay: Double = 0.9998, updates: Int = 0) {
        self.parameters = parameters
        self.updates = updates
        self.decay = decay
        eval(Array(self.parameters.values))
    }

    /// Starts an average at the model's current weights.
    /// - Parameters:
    ///   - model: The model being trained.
    ///   - decay: The final decay.
    ///   - updates: Updates already made, when resuming (YOLOX: iterations so far).
    public init(model: Module, decay: Double = 0.9998, updates: Int = 0) {
        parameters = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0, $1 * 1) })
        self.updates = updates
        self.decay = decay
        eval(Array(parameters.values))
    }

    /// The decay used for the given update number.
    public func decay(at update: Int) -> Double {
        decay * (1 - exp(-Double(update) / 2000))
    }

    /// `[average, value, decay]` in, `decay × average + (1 − decay) × value` out.
    private static let blend = compile(shapeless: true) { (a: [MLXArray]) -> [MLXArray] in
        [a[2] * a[0] + (1 - a[2]) * a[1]]
    }

    /// Moves the average towards the model's current weights and statistics.
    public func update(from model: Module) {
        update(from: model, evaluate: true)
    }

    func update(from model: Module, evaluate: Bool) {
        updates += 1
        let d = MLXArray(Float(decay(at: updates)))
        for (key, value) in model.parameters().flattened() {
            guard let average = parameters[key], value.dtype.isFloatingPoint else { continue }
            parameters[key] = Self.blend([average, stopGradient(value), d])[0]
        }
        if evaluate { eval(Array(parameters.values)) }
    }

    /// Loads the averaged weights into a model of the same architecture.
    public func apply(to model: Module) {
        model.update(parameters: ModuleParameters.unflattened(parameters.map { ($0.key, $0.value) }))
    }
}

extension YOLOXModel {
    /// Sets the class and objectness biases so every score starts at `prior`
    /// (`initialize_biases(1e-2)`), as YOLOX does before training from scratch.
    public func initializeBiases(prior: Double = 0.01) {
        let value = Float(-log((1 - prior) / prior))
        var updated: [(String, MLXArray)] = []
        for (name, predictions) in [("cls_preds", head.clsPreds), ("obj_preds", head.objPreds)] {
            for (index, conv) in predictions.enumerated() {
                guard let bias = conv.bias else { continue }
                updated.append(("head.\(name).\(index).bias", MLXArray.full(bias.shape, values: MLXArray(value))))
            }
        }
        update(parameters: ModuleParameters.unflattened(updated))
    }
}
#endif
