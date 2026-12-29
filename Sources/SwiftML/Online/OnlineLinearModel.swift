import Foundation
import SwiftDataFrame

/// Extensible loss specification for ``OnlineLinearModel``.
public struct OnlineLinearLoss: Sendable, Codable, Equatable, Hashable {
    /// Stable loss identifier string.
    public let rawValue: String

    /// Transition threshold used when ``rawValue`` is `"huber"`.
    public let huberDelta: Double?

    /// Creates a loss specification.
    ///
    /// - Parameters:
    ///   - rawValue: Stable loss identifier.
    ///   - huberDelta: Optional positive Huber delta parameter.
    public init(rawValue: String, huberDelta: Double? = nil) {
        self.rawValue = rawValue
        self.huberDelta = huberDelta
    }

    /// Squared-error regression loss `0.5 * (pred - target)^2`.
    public static let squaredError = OnlineLinearLoss(rawValue: "squared_error")

    /// Huber robust regression loss with transition width `delta > 0`.
    ///
    /// - Parameter delta: Transition threshold between quadratic and linear regimes (default: `1.0`).
    /// - Returns: Configured Huber loss specification.
    public static func huber(delta: Double = 1.0) -> OnlineLinearLoss {
        OnlineLinearLoss(rawValue: "huber", huberDelta: delta)
    }

    /// Binary logistic log-loss expecting targets in `{0, 1}` (or `{-1, +1}`).
    public static let logistic = OnlineLinearLoss(rawValue: "logistic")

    /// Binary hinge margin loss expecting targets in `{-1, +1}` (or `{0, 1}`, auto-mapped to `{-1, +1}`).
    public static let hinge = OnlineLinearLoss(rawValue: "hinge")
}

/// Extensible learning-rate schedule for SGD updates in ``OnlineLinearModel``.
public struct OnlineLearningRateSchedule: Sendable, Codable, Equatable, Hashable {
    /// Stable schedule identifier string.
    public let rawValue: String

    /// Base step size `eta0`.
    public let initialRate: Double

    /// Decay exponent used by inverse-scaling schedules.
    public let power: Double

    /// L2 coefficient used by optimal schedules.
    public let l2Alpha: Double

    /// Creates a learning-rate schedule.
    ///
    /// - Parameters:
    ///   - rawValue: Stable schedule identifier.
    ///   - initialRate: Initial step size.
    ///   - power: Decay exponent.
    ///   - l2Alpha: Regularization coefficient for optimal schedule.
    public init(rawValue: String, initialRate: Double, power: Double = 0.0, l2Alpha: Double = 0.0) {
        self.rawValue = rawValue
        self.initialRate = initialRate
        self.power = power
        self.l2Alpha = l2Alpha
    }

    /// Constant step size `eta`.
    ///
    /// - Parameter eta: Positive learning rate.
    /// - Returns: Constant schedule.
    public static func constant(_ eta: Double) -> OnlineLearningRateSchedule {
        OnlineLearningRateSchedule(rawValue: "constant", initialRate: eta)
    }

    /// Inverse-scaling step size `eta0 / t^power`.
    ///
    /// - Parameters:
    ///   - eta0: Initial learning rate `> 0`.
    ///   - power: Decay exponent in `(0, 1]` (default: `0.5`).
    /// - Returns: Inverse-scaling schedule.
    public static func inverseScaling(eta0: Double, power: Double = 0.5) -> OnlineLearningRateSchedule {
        OnlineLearningRateSchedule(rawValue: "inverse_scaling", initialRate: eta0, power: power)
    }

    /// Optimal convex SGD schedule `1 / (alpha * (t + t0))` where `t0 = 1`.
    ///
    /// - Parameter l2Alpha: Positive L2 regularization factor.
    /// - Returns: Optimal decay schedule.
    public static func optimal(l2Alpha: Double) -> OnlineLearningRateSchedule {
        OnlineLearningRateSchedule(rawValue: "optimal", initialRate: 1.0, power: 1.0, l2Alpha: l2Alpha)
    }

    internal func rate(atStep step: Int) -> Double {
        let t = Double(max(1, step))
        switch rawValue {
        case "constant":
            return initialRate
        case "inverse_scaling":
            return initialRate / pow(t, power)
        case "optimal":
            return 1.0 / (l2Alpha * (t + 1.0))
        default:
            return initialRate
        }
    }
}

/// Extensible parameter update rule for ``OnlineLinearModel``.
public struct OnlineLinearUpdateRule: Sendable, Codable, Equatable, Hashable {
    /// Stable update-rule identifier string.
    public let rawValue: String

    /// Aggressiveness parameter `C > 0` for Passive-Aggressive updates.
    public let aggressiveness: Double?

    /// Creates an update-rule specification.
    ///
    /// - Parameters:
    ///   - rawValue: Stable rule identifier.
    ///   - aggressiveness: Optional PA aggressiveness parameter.
    public init(rawValue: String, aggressiveness: Double? = nil) {
        self.rawValue = rawValue
        self.aggressiveness = aggressiveness
    }

    /// Standard stochastic gradient descent step.
    public static let sgd = OnlineLinearUpdateRule(rawValue: "sgd")

    /// Passive-Aggressive I update capped at `C`.
    ///
    /// - Parameter aggressiveness: Positive cap `C > 0` (default: `1.0`).
    /// - Returns: Configured PA-I update rule.
    public static func passiveAggressiveI(aggressiveness: Double = 1.0) -> OnlineLinearUpdateRule {
        OnlineLinearUpdateRule(rawValue: "pa_i", aggressiveness: aggressiveness)
    }

    /// Passive-Aggressive II update with quadratic slack penalty `1 / (2C)`.
    ///
    /// - Parameter aggressiveness: Positive penalty `C > 0` (default: `1.0`).
    /// - Returns: Configured PA-II update rule.
    public static func passiveAggressiveII(aggressiveness: Double = 1.0) -> OnlineLinearUpdateRule {
        OnlineLinearUpdateRule(rawValue: "pa_ii", aggressiveness: aggressiveness)
    }
}

/// Lightweight `O(d)` streaming linear model supporting SGD (squared, Huber, logistic, hinge)
/// and Passive-Aggressive (PA-I, PA-II) updates.
///
/// Uses branch-safe sigmoid evaluation, optional gradient-norm clipping, strict finite input
/// rejection, and candidate-first transactional updates.
public struct OnlineLinearModel: IncrementalFittable, Persistable, Sendable, Equatable {
    /// A single labeled regression or binary-classification observation.
    public typealias Observation = OnlineRegressionObservation

    private static let modelKind = "online_linear_model_v1"

    private struct PersistedPayload: Codable, Sendable, Equatable {
        let loss: OnlineLinearLoss
        let updateRule: OnlineLinearUpdateRule
        let learningRate: OnlineLearningRateSchedule
        let l2Regularization: Double
        let fitIntercept: Bool
        let maxGradientNorm: Double?
        let weights: [Double]
        let bias: Double
    }

    /// Configured loss function.
    public let loss: OnlineLinearLoss

    /// Configured parameter update rule.
    public let updateRule: OnlineLinearUpdateRule

    /// Learning-rate schedule used when ``updateRule`` is ``OnlineLinearUpdateRule/sgd``.
    public let learningRate: OnlineLearningRateSchedule

    /// L2 weight decay coefficient (`>= 0`).
    public let l2Regularization: Double

    /// Whether an intercept term is learned.
    public let fitIntercept: Bool

    /// Optional maximum L2 gradient norm applied during SGD updates.
    public let maxGradientNorm: Double?

    /// Number of input features (`0` until locked on first observation when initialized dynamically).
    public private(set) var featureCount: Int

    /// Total observations successfully incorporated.
    public private(set) var observationCount: Int

    /// Learned feature weights.
    public private(set) var weights: [Double]

    /// Learned intercept (`0.0` when ``fitIntercept`` is `false`).
    public private(set) var bias: Double

    /// Creates an ``OnlineLinearModel`` with validated hyperparameters.
    ///
    /// - Parameters:
    ///   - featureCount: Optional fixed feature width (`nil` locks on first observation).
    ///   - loss: Loss specification (default: ``OnlineLinearLoss/squaredError``).
    ///   - updateRule: Update rule (default: ``OnlineLinearUpdateRule/sgd``).
    ///   - learningRate: SGD schedule (default: `.constant(0.01)`).
    ///   - l2Regularization: Non-negative L2 penalty (default: `0.0`).
    ///   - fitIntercept: Whether to learn a bias term (default: `true`).
    ///   - maxGradientNorm: Optional positive finite gradient norm clip (default: `nil`).
    /// - Throws: ``SwiftMLError/invalidParameter(_:)`` if any parameter is invalid or non-finite.
    public init(
        featureCount: Int? = nil,
        loss: OnlineLinearLoss = .squaredError,
        updateRule: OnlineLinearUpdateRule = .sgd,
        learningRate: OnlineLearningRateSchedule = .constant(0.01),
        l2Regularization: Double = 0.0,
        fitIntercept: Bool = true,
        maxGradientNorm: Double? = nil
    ) throws {
        try Self.validateParameters(
            featureCount: featureCount,
            loss: loss,
            updateRule: updateRule,
            learningRate: learningRate,
            l2Regularization: l2Regularization,
            maxGradientNorm: maxGradientNorm
        )
        self.featureCount = featureCount ?? 0
        self.loss = loss
        self.updateRule = updateRule
        self.learningRate = learningRate
        self.l2Regularization = l2Regularization
        self.fitIntercept = fitIntercept
        self.maxGradientNorm = maxGradientNorm
        self.observationCount = 0
        self.weights = []
        self.bias = 0.0
    }

    private static func validateParameters(
        featureCount: Int?,
        loss: OnlineLinearLoss,
        updateRule: OnlineLinearUpdateRule,
        learningRate: OnlineLearningRateSchedule,
        l2Regularization: Double,
        maxGradientNorm: Double?
    ) throws {
        if let featureCount, featureCount <= 0 {
            throw SwiftMLError.invalidParameter("OnlineLinearModel featureCount must be > 0, got \(featureCount)")
        }
        switch loss.rawValue {
        case "squared_error", "logistic", "hinge":
            break
        case "huber":
            guard let delta = loss.huberDelta, delta.isFinite, delta > 0.0 else {
                throw SwiftMLError.invalidParameter("OnlineLinearModel huber loss requires finite delta > 0")
            }
        default:
            throw SwiftMLError.invalidParameter("OnlineLinearModel unsupported loss '\(loss.rawValue)'")
        }
        switch updateRule.rawValue {
        case "sgd":
            break
        case "pa_i", "pa_ii":
            guard let c = updateRule.aggressiveness, c.isFinite, c > 0.0 else {
                throw SwiftMLError.invalidParameter(
                    "OnlineLinearModel \(updateRule.rawValue) requires finite aggressiveness > 0"
                )
            }
        default:
            throw SwiftMLError.invalidParameter("OnlineLinearModel unsupported updateRule '\(updateRule.rawValue)'")
        }
        switch learningRate.rawValue {
        case "constant":
            guard learningRate.initialRate.isFinite, learningRate.initialRate > 0.0 else {
                throw SwiftMLError.invalidParameter("OnlineLinearModel constant learning rate must be finite and > 0")
            }
        case "inverse_scaling":
            guard learningRate.initialRate.isFinite, learningRate.initialRate > 0.0,
                  learningRate.power.isFinite, learningRate.power > 0.0, learningRate.power <= 1.0 else {
                throw SwiftMLError.invalidParameter(
                    "OnlineLinearModel inverse_scaling requires finite eta0 > 0 and power in (0, 1]"
                )
            }
        case "optimal":
            guard learningRate.l2Alpha.isFinite, learningRate.l2Alpha > 0.0 else {
                throw SwiftMLError.invalidParameter("OnlineLinearModel optimal schedule requires finite l2Alpha > 0")
            }
        default:
            throw SwiftMLError.invalidParameter(
                "OnlineLinearModel unsupported learningRate schedule '\(learningRate.rawValue)'"
            )
        }
        guard l2Regularization.isFinite, l2Regularization >= 0.0 else {
            throw SwiftMLError.invalidParameter("OnlineLinearModel l2Regularization must be finite and >= 0")
        }
        if let maxGradientNorm {
            guard maxGradientNorm.isFinite, maxGradientNorm > 0.0 else {
                throw SwiftMLError.invalidParameter("OnlineLinearModel maxGradientNorm must be finite and > 0")
            }
        }
    }

    private init(validatedEnvelope envelope: OnlineModelStateEnvelope<PersistedPayload>) throws {
        let p = envelope.payload
        let fCount = envelope.featureCount
        let obsCount = envelope.observationCount
        try Self.validateParameters(
            featureCount: fCount == 0 ? nil : fCount,
            loss: p.loss,
            updateRule: p.updateRule,
            learningRate: p.learningRate,
            l2Regularization: p.l2Regularization,
            maxGradientNorm: p.maxGradientNorm
        )
        if obsCount == 0 {
            guard p.weights.isEmpty, p.bias.isFinite else {
                throw SwiftMLError.invalidParameter(
                    "OnlineLinearModel: persisted state with observationCount 0 must have empty weights and finite bias"
                )
            }
        } else {
            guard fCount > 0, p.weights.count == fCount else {
                throw SwiftMLError.invalidParameter(
                    "OnlineLinearModel: persisted weights count does not match featureCount \(fCount)"
                )
            }
            try validateLinearState(weights: p.weights, bias: p.bias, context: "OnlineLinearModel")
            if !p.fitIntercept, p.bias != 0.0 {
                throw SwiftMLError.invalidParameter(
                    "OnlineLinearModel: persisted bias must be 0 when fitIntercept is false"
                )
            }
        }
        self.featureCount = fCount
        self.observationCount = obsCount
        self.loss = p.loss
        self.updateRule = p.updateRule
        self.learningRate = p.learningRate
        self.l2Regularization = p.l2Regularization
        self.fitIntercept = p.fitIntercept
        self.maxGradientNorm = p.maxGradientNorm
        self.weights = p.weights
        self.bias = p.bias
    }

    /// Incorporates one observation transactionally.
    ///
    /// - Parameter observation: Input features and finite target.
    /// - Throws: ``SwiftMLError/emptyInput``, ``SwiftMLError/dimensionMismatch(expected:got:)``,
    ///   ``SwiftMLError/invalidInput(_:)``, ``SwiftMLError/trainingFailed(_:)``, or
    ///   ``SwiftMLError/resourceLimitExceeded(resource:detail:)`` without mutating state.
    public mutating func update(_ observation: OnlineRegressionObservation) throws {
        guard !observation.features.isEmpty else {
            throw SwiftMLError.emptyInput
        }
        guard observation.features.allSatisfy(\.isFinite), observation.target.isFinite else {
            throw SwiftMLError.invalidInput("OnlineLinearModel observation features and target must be finite")
        }
        if featureCount > 0, observation.features.count != featureCount {
            throw SwiftMLError.dimensionMismatch(expected: featureCount, got: observation.features.count)
        }
        let (nextCount, overflow) = observationCount.addingReportingOverflow(1)
        guard !overflow else {
            throw SwiftMLError.resourceLimitExceeded(
                resource: .inputSize,
                detail: "OnlineLinearModel observationCount overflowed Int"
            )
        }

        let fCount = observation.features.count
        var nextWeights = observationCount == 0 ? [Double](repeating: 0.0, count: fCount) : weights
        var nextBias = observationCount == 0 ? 0.0 : bias

        var z = nextBias
        for j in 0..<fCount { z += nextWeights[j] * observation.features[j] }
        guard z.isFinite else {
            throw SwiftMLError.trainingFailed("OnlineLinearModel linear score overflowed to a non-finite value")
        }

        switch updateRule.rawValue {
        case "pa_i", "pa_ii":
            let ySigned = observation.target > 0.0 ? 1.0 : -1.0
            let marginLoss = max(0.0, 1.0 - ySigned * z)
            if marginLoss > 0.0 {
                var normSq = fitIntercept ? 1.0 : 0.0
                for x in observation.features { normSq += x * x }
                let c = updateRule.aggressiveness ?? 1.0
                let tau: Double
                if updateRule.rawValue == "pa_i" {
                    tau = min(c, marginLoss / (normSq + 1e-12))
                } else {
                    tau = marginLoss / (normSq + 0.5 / c)
                }
                for j in 0..<fCount {
                    nextWeights[j] += tau * ySigned * observation.features[j]
                }
                if fitIntercept {
                    nextBias += tau * ySigned
                }
            }

        default: // SGD
            let eta = learningRate.rate(atStep: nextCount)
            var dLoss: Double
            switch loss.rawValue {
            case "squared_error":
                dLoss = z - observation.target
            case "huber":
                let delta = loss.huberDelta ?? 1.0
                let err = z - observation.target
                if abs(err) <= delta {
                    dLoss = err
                } else {
                    dLoss = err > 0.0 ? delta : -delta
                }
            case "logistic":
                let y01 = observation.target > 0.0 ? 1.0 : 0.0
                dLoss = Self.stableSigmoid(z) - y01
            case "hinge":
                let ySigned = observation.target > 0.0 ? 1.0 : -1.0
                dLoss = (1.0 - ySigned * z) > 0.0 ? -ySigned : 0.0
            default:
                dLoss = z - observation.target
            }

            var gradW = [Double](repeating: 0.0, count: fCount)
            for j in 0..<fCount {
                gradW[j] = dLoss * observation.features[j] + l2Regularization * nextWeights[j]
            }
            var gradB = fitIntercept ? dLoss : 0.0

            if let maxNorm = maxGradientNorm {
                var normSq = gradB * gradB
                for g in gradW { normSq += g * g }
                let norm = normSq.squareRoot()
                if norm > maxNorm, norm.isFinite {
                    let scale = maxNorm / norm
                    for j in 0..<fCount { gradW[j] *= scale }
                    gradB *= scale
                }
            }

            for j in 0..<fCount {
                nextWeights[j] -= eta * gradW[j]
            }
            if fitIntercept {
                nextBias -= eta * gradB
            }
        }

        guard nextWeights.allSatisfy(\.isFinite), nextBias.isFinite else {
            throw SwiftMLError.trainingFailed("OnlineLinearModel update produced non-finite parameters")
        }

        self.featureCount = fCount
        self.observationCount = nextCount
        self.weights = nextWeights
        self.bias = nextBias
    }

    /// Convenience overload for updating with a discrete binary classification observation.
    ///
    /// Maps positive labels (`> 0`) to `1.0` and non-positive labels (`<= 0`) to `0.0` (for
    /// logistic loss) or `-1.0` (for hinge/PA losses).
    ///
    /// - Parameter observation: Input features and integer class label.
    /// - Throws: Same validation errors as ``update(_:)-4e9m7``.
    public mutating func update(_ observation: OnlineClassificationObservation) throws {
        let target: Double
        if loss.rawValue == "logistic" {
            target = observation.label > 0 ? 1.0 : 0.0
        } else {
            target = observation.label > 0 ? 1.0 : -1.0
        }
        try update(OnlineRegressionObservation(features: observation.features, target: target))
    }

    /// Returns the raw linear decision score `w·x + b`.
    ///
    /// - Parameter features: Input feature vector matching ``featureCount``.
    /// - Returns: Linear score.
    /// - Throws: ``SwiftMLError/modelNotFitted``, ``SwiftMLError/dimensionMismatch(expected:got:)``,
    ///   or ``SwiftMLError/invalidInput(_:)``.
    public func predict(_ features: [Double]) throws -> Double {
        guard observationCount > 0 else {
            throw SwiftMLError.modelNotFitted
        }
        guard features.count == featureCount else {
            throw SwiftMLError.dimensionMismatch(expected: featureCount, got: features.count)
        }
        guard features.allSatisfy(\.isFinite) else {
            throw SwiftMLError.invalidInput("OnlineLinearModel predict input must be finite")
        }
        var sum = bias
        for j in 0..<featureCount { sum += weights[j] * features[j] }
        guard sum.isFinite else {
            throw SwiftMLError.invalidInput("OnlineLinearModel prediction overflowed to a non-finite value")
        }
        return sum
    }

    /// Predicts raw linear scores for a batch of feature rows.
    ///
    /// - Parameter matrix: Row-major feature matrix.
    /// - Returns: Predicted scores.
    /// - Throws: Same errors as ``predict(_:)-7c3j``.
    public func predict(_ matrix: [[Double]]) throws -> [Double] {
        guard observationCount > 0 else {
            throw SwiftMLError.modelNotFitted
        }
        return try matrix.map { try predict($0) }
    }

    /// Computes a branch-safe logistic probability `sigmoid(w·x + b)` in `[0, 1]`.
    ///
    /// - Parameter features: Input feature vector matching ``featureCount``.
    /// - Returns: Probability for the positive class.
    /// - Throws: Same errors as ``predict(_:)-7c3j``.
    public func predictProbability(_ features: [Double]) throws -> Double {
        Self.stableSigmoid(try predict(features))
    }

    /// Predicts a binary class label (`0` or `1`) using `threshold` on probability (logistic) or sign (hinge/PA).
    ///
    /// - Parameters:
    ///   - features: Input feature vector matching ``featureCount``.
    ///   - threshold: Decision threshold for logistic probability (default: `0.5`).
    /// - Returns: Predicted binary class label (`0` or `1`).
    /// - Throws: ``SwiftMLError/invalidParameter(_:)`` if `threshold` is outside `(0, 1)`,
    ///   or prediction errors.
    public func predictClass(_ features: [Double], threshold: Double = 0.5) throws -> Int {
        guard threshold.isFinite, threshold > 0.0, threshold < 1.0 else {
            throw SwiftMLError.invalidParameter("OnlineLinearModel threshold must be finite and in (0, 1)")
        }
        if loss.rawValue == "logistic" {
            return try predictProbability(features) >= threshold ? 1 : 0
        }
        return try predict(features) >= 0.0 ? 1 : 0
    }

    /// Branch-safe logistic sigmoid that never overflows `exp` for extreme logits.
    public static func stableSigmoid(_ z: Double) -> Double {
        if z >= 0.0 {
            return 1.0 / (1.0 + exp(-z))
        } else {
            let e = exp(z)
            return e / (1.0 + e)
        }
    }

    package func encodeEnvelopeData() throws -> Data {
        let envelope = OnlineModelStateEnvelope(
            modelKind: Self.modelKind,
            featureCount: featureCount,
            observationCount: observationCount,
            payload: PersistedPayload(
                loss: loss,
                updateRule: updateRule,
                learningRate: learningRate,
                l2Regularization: l2Regularization,
                fitIntercept: fitIntercept,
                maxGradientNorm: maxGradientNorm,
                weights: weights,
                bias: bias
            )
        )
        return try OnlineModelStateEnvelope.encodeData(envelope)
    }

    package static func decodeEnvelopeData(_ data: Data) throws -> OnlineLinearModel {
        let envelope = try OnlineModelStateEnvelope<PersistedPayload>.decodeData(
            data,
            expectedModelKind: Self.modelKind
        )
        return try OnlineLinearModel(validatedEnvelope: envelope)
    }

    /// Saves this model's versioned state envelope atomically to `url`.
    ///
    /// - Parameter url: Destination file URL.
    /// - Throws: Encoding or I/O errors.
    public func save(to url: URL) async throws {
        let envelope = OnlineModelStateEnvelope(
            modelKind: Self.modelKind,
            featureCount: featureCount,
            observationCount: observationCount,
            payload: PersistedPayload(
                loss: loss,
                updateRule: updateRule,
                learningRate: learningRate,
                l2Regularization: l2Regularization,
                fitIntercept: fitIntercept,
                maxGradientNorm: maxGradientNorm,
                weights: weights,
                bias: bias
            )
        )
        try OnlineModelStateEnvelope.save(envelope, to: url)
    }

    /// Loads and validates an ``OnlineLinearModel`` from `url`.
    ///
    /// - Parameter url: Source file URL written by ``save(to:)``.
    /// - Returns: Validated model ready to predict and continue updating.
    /// - Throws: ``SwiftMLError/unsupportedFormat(_:)`` or ``SwiftMLError/invalidParameter(_:)``.
    public static func load(from url: URL) async throws -> OnlineLinearModel {
        let envelope = try OnlineModelStateEnvelope<PersistedPayload>.load(
            from: url,
            expectedModelKind: Self.modelKind
        )
        return try OnlineLinearModel(validatedEnvelope: envelope)
    }
}
