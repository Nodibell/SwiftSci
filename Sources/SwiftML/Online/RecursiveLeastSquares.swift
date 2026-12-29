import Foundation
import SwiftDataFrame

/// Streaming Recursive Least Squares (RLS) regressor with forgetting factor `lambda` and
/// Joseph-stabilized SPD covariance updates.
///
/// Tracks non-stationary linear relationships in `O(d^2)` per observation using exact closed-form
/// updates. Every ``update(_:)`` validates finiteness, computes candidate parameters and a
/// symmetrized Joseph-form covariance matrix with diagonal floor, and commits atomically only if
/// all checks pass. Deserialization validates symmetry and strict positive definiteness via
/// Cholesky factorization.
public struct RecursiveLeastSquares: IncrementalFittable, Persistable, Sendable, Equatable {
    /// A single labeled regression observation.
    public typealias Observation = OnlineRegressionObservation

    private static let modelKind = "recursive_least_squares_v1"

    private struct PersistedPayload: Codable, Sendable, Equatable {
        let forgettingFactor: Double
        let regularization: Double
        let fitIntercept: Bool
        let covarianceFloor: Double
        let covarianceCap: Double
        let weights: [Double]
        let bias: Double
        let covariance: [Double]
    }

    /// Exponential forgetting factor in `(0, 1]` (`1.0` equals exact expanding-window ridge regression).
    public let forgettingFactor: Double

    /// Initial ridge precision `alpha > 0` setting `P_0 = (1 / alpha) * I`.
    public let regularization: Double

    /// Whether an intercept term is learned alongside feature weights.
    public let fitIntercept: Bool

    /// Minimum diagonal covariance floor enforced after each update (`> 0`).
    public let covarianceFloor: Double

    /// Maximum allowed absolute covariance entry before rejecting an unstable update.
    public let covarianceCap: Double

    /// Number of input features (`0` until locked on first observation when initialized dynamically).
    public private(set) var featureCount: Int

    /// Total observations successfully incorporated.
    public private(set) var observationCount: Int

    /// Current learned feature coefficients.
    public private(set) var weights: [Double]

    /// Current learned intercept (`0.0` when ``fitIntercept`` is `false`).
    public private(set) var bias: Double

    private var covarianceFlat: [Double]

    /// Current augmented inverse-correlation (covariance) matrix as a 2D row-major array.
    public var covarianceMatrix: [[Double]] {
        let d = augmentedDimension
        guard d > 0, covarianceFlat.count == d * d else { return [] }
        return (0..<d).map { r in
            Array(covarianceFlat[(r * d)..<((r + 1) * d)])
        }
    }

    private var augmentedDimension: Int {
        featureCount == 0 ? 0 : featureCount + (fitIntercept ? 1 : 0)
    }

    /// Creates a ``RecursiveLeastSquares`` regressor with validated hyperparameters.
    ///
    /// - Parameters:
    ///   - featureCount: Optional fixed input feature width (`nil` locks on first observation).
    ///   - forgettingFactor: Exponential forgetting factor in `(0, 1]` (default: `0.99`).
    ///   - regularization: Initial ridge precision `> 0` (default: `1.0`).
    ///   - fitIntercept: Whether to include an intercept term (default: `true`).
    ///   - covarianceFloor: Minimum diagonal floor `> 0` (default: `1e-12`).
    ///   - covarianceCap: Maximum absolute covariance entry `> covarianceFloor` (default: `1e12`).
    /// - Throws: ``SwiftMLError/invalidParameter(_:)`` if any hyperparameter is invalid or non-finite.
    public init(
        featureCount: Int? = nil,
        forgettingFactor: Double = 0.99,
        regularization: Double = 1.0,
        fitIntercept: Bool = true,
        covarianceFloor: Double = 1e-12,
        covarianceCap: Double = 1e12
    ) throws {
        try Self.validateParameters(
            featureCount: featureCount,
            forgettingFactor: forgettingFactor,
            regularization: regularization,
            covarianceFloor: covarianceFloor,
            covarianceCap: covarianceCap
        )
        self.featureCount = featureCount ?? 0
        self.forgettingFactor = forgettingFactor
        self.regularization = regularization
        self.fitIntercept = fitIntercept
        self.covarianceFloor = covarianceFloor
        self.covarianceCap = covarianceCap
        self.observationCount = 0
        self.weights = []
        self.bias = 0.0
        self.covarianceFlat = []
    }

    private static func validateParameters(
        featureCount: Int?,
        forgettingFactor: Double,
        regularization: Double,
        covarianceFloor: Double,
        covarianceCap: Double
    ) throws {
        if let featureCount, featureCount <= 0 {
            throw SwiftMLError.invalidParameter("RecursiveLeastSquares featureCount must be > 0, got \(featureCount)")
        }
        guard forgettingFactor.isFinite, forgettingFactor > 0.0, forgettingFactor <= 1.0 else {
            throw SwiftMLError.invalidParameter(
                "RecursiveLeastSquares forgettingFactor must be finite and in (0, 1], got \(forgettingFactor)"
            )
        }
        guard regularization.isFinite, regularization > 0.0 else {
            throw SwiftMLError.invalidParameter(
                "RecursiveLeastSquares regularization must be finite and > 0, got \(regularization)"
            )
        }
        guard covarianceFloor.isFinite, covarianceFloor > 0.0 else {
            throw SwiftMLError.invalidParameter(
                "RecursiveLeastSquares covarianceFloor must be finite and > 0, got \(covarianceFloor)"
            )
        }
        guard covarianceCap.isFinite, covarianceCap > covarianceFloor else {
            throw SwiftMLError.invalidParameter(
                "RecursiveLeastSquares covarianceCap must be finite and > covarianceFloor, got \(covarianceCap)"
            )
        }
    }

    private init(validatedEnvelope envelope: OnlineModelStateEnvelope<PersistedPayload>) throws {
        let p = envelope.payload
        let fCount = envelope.featureCount
        let obsCount = envelope.observationCount
        try Self.validateParameters(
            featureCount: fCount == 0 ? nil : fCount,
            forgettingFactor: p.forgettingFactor,
            regularization: p.regularization,
            covarianceFloor: p.covarianceFloor,
            covarianceCap: p.covarianceCap
        )
        if obsCount == 0 {
            guard p.weights.isEmpty, p.covariance.isEmpty, p.bias.isFinite else {
                throw SwiftMLError.invalidParameter(
                    "RecursiveLeastSquares: persisted state with observationCount 0 must have empty weights/covariance and finite bias"
                )
            }
        } else {
            guard fCount > 0 else {
                throw SwiftMLError.invalidParameter(
                    "RecursiveLeastSquares: persisted featureCount must be > 0 when observationCount > 0"
                )
            }
            guard p.weights.count == fCount else {
                throw SwiftMLError.invalidParameter(
                    "RecursiveLeastSquares: persisted weights length \(p.weights.count) does not match featureCount \(fCount)"
                )
            }
            try validateLinearState(weights: p.weights, bias: p.bias, context: "RecursiveLeastSquares")
            if !p.fitIntercept, p.bias != 0.0 {
                throw SwiftMLError.invalidParameter(
                    "RecursiveLeastSquares: persisted bias must be 0 when fitIntercept is false"
                )
            }
            let d = fCount + (p.fitIntercept ? 1 : 0)
            guard OnlineMatrixValidation.isPositiveDefinite(p.covariance, size: d, strict: true) else {
                throw SwiftMLError.invalidParameter(
                    "RecursiveLeastSquares: persisted covariance matrix must be finite, symmetric, and strictly positive definite"
                )
            }
            guard p.covariance.allSatisfy({ abs($0) <= p.covarianceCap }) else {
                throw SwiftMLError.invalidParameter(
                    "RecursiveLeastSquares: persisted covariance matrix exceeds covarianceCap \(p.covarianceCap)"
                )
            }
        }

        self.featureCount = fCount
        self.observationCount = obsCount
        self.forgettingFactor = p.forgettingFactor
        self.regularization = p.regularization
        self.fitIntercept = p.fitIntercept
        self.covarianceFloor = p.covarianceFloor
        self.covarianceCap = p.covarianceCap
        self.weights = p.weights
        self.bias = p.bias
        self.covarianceFlat = p.covariance
    }

    /// Incorporates one labeled observation using a symmetrized Joseph-stabilized RLS update.
    ///
    /// - Parameter observation: Input features and finite scalar target.
    /// - Throws: ``SwiftMLError/emptyInput``, ``SwiftMLError/dimensionMismatch(expected:got:)``,
    ///   ``SwiftMLError/invalidInput(_:)``, ``SwiftMLError/trainingFailed(_:)``, or
    ///   ``SwiftMLError/resourceLimitExceeded(resource:detail:)`` without mutating state.
    public mutating func update(_ observation: OnlineRegressionObservation) throws {
        guard !observation.features.isEmpty else {
            throw SwiftMLError.emptyInput
        }
        guard observation.features.allSatisfy(\.isFinite), observation.target.isFinite else {
            throw SwiftMLError.invalidInput(
                "RecursiveLeastSquares observation features and target must be finite (NaN and Infinity are not allowed)"
            )
        }
        if featureCount > 0, observation.features.count != featureCount {
            throw SwiftMLError.dimensionMismatch(expected: featureCount, got: observation.features.count)
        }
        let (nextCount, countOverflow) = observationCount.addingReportingOverflow(1)
        guard !countOverflow else {
            throw SwiftMLError.resourceLimitExceeded(
                resource: .inputSize,
                detail: "RecursiveLeastSquares observationCount overflowed Int"
            )
        }

        let fCount = observation.features.count
        let d = fCount + (fitIntercept ? 1 : 0)
        var xAug = observation.features
        if fitIntercept { xAug.append(1.0) }

        var curW: [Double]
        var curP: [Double]
        if observationCount == 0 {
            curW = [Double](repeating: 0.0, count: d)
            let pInit = 1.0 / regularization
            guard pInit.isFinite, pInit <= covarianceCap else {
                throw SwiftMLError.invalidParameter(
                    "RecursiveLeastSquares initial covariance 1/regularization (\(pInit)) exceeds covarianceCap \(covarianceCap)"
                )
            }
            curP = [Double](repeating: 0.0, count: d * d)
            for i in 0..<d { curP[i * d + i] = pInit }
        } else {
            curW = weights
            if fitIntercept { curW.append(bias) }
            curP = covarianceFlat
        }

        // Px = P * xAug
        var px = [Double](repeating: 0.0, count: d)
        for i in 0..<d {
            var s = 0.0
            let row = i * d
            for j in 0..<d { s += curP[row + j] * xAug[j] }
            px[i] = s
        }

        // denom = lambda + xAug^T * P * xAug
        var quad = 0.0
        for i in 0..<d { quad += xAug[i] * px[i] }
        let denom = forgettingFactor + quad
        guard denom.isFinite, denom > covarianceFloor else {
            throw SwiftMLError.trainingFailed(
                "RecursiveLeastSquares gain denominator became unstable or non-positive (\(denom))"
            )
        }

        // k = Px / denom
        var k = [Double](repeating: 0.0, count: d)
        for i in 0..<d { k[i] = px[i] / denom }

        // prediction error and updated weights
        var pred = 0.0
        for i in 0..<d { pred += curW[i] * xAug[i] }
        let err = observation.target - pred
        var nextW = [Double](repeating: 0.0, count: d)
        for i in 0..<d {
            let val = curW[i] + k[i] * err
            guard val.isFinite else {
                throw SwiftMLError.trainingFailed("RecursiveLeastSquares weight update became non-finite")
            }
            nextW[i] = val
        }

        // Joseph-stabilized update: P_new = (1 / lambda) * (A * P * A^T + lambda * k * k^T), A = I - k * xAug^T
        var aMat = [Double](repeating: 0.0, count: d * d)
        for i in 0..<d {
            for j in 0..<d {
                aMat[i * d + j] = (i == j ? 1.0 : 0.0) - k[i] * xAug[j]
            }
        }
        var ap = [Double](repeating: 0.0, count: d * d)
        for i in 0..<d {
            for j in 0..<d {
                var s = 0.0
                for r in 0..<d { s += aMat[i * d + r] * curP[r * d + j] }
                ap[i * d + j] = s
            }
        }
        let invLambda = 1.0 / forgettingFactor
        var rawP = [Double](repeating: 0.0, count: d * d)
        for i in 0..<d {
            for j in 0..<d {
                var s = 0.0
                for r in 0..<d { s += ap[i * d + r] * aMat[j * d + r] }
                rawP[i * d + j] = invLambda * s + k[i] * k[j]
            }
        }

        // Explicit symmetrization + diagonal floor + finiteness/cap check
        var nextP = [Double](repeating: 0.0, count: d * d)
        for i in 0..<d {
            for j in i..<d {
                var sym = 0.5 * (rawP[i * d + j] + rawP[j * d + i])
                if i == j { sym = max(sym, covarianceFloor) }
                guard sym.isFinite, abs(sym) <= covarianceCap else {
                    throw SwiftMLError.trainingFailed(
                        "RecursiveLeastSquares covariance became non-finite or exceeded cap (\(sym))"
                    )
                }
                nextP[i * d + j] = sym
                nextP[j * d + i] = sym
            }
        }

        self.featureCount = fCount
        self.observationCount = nextCount
        self.weights = Array(nextW.prefix(fCount))
        self.bias = fitIntercept ? nextW[fCount] : 0.0
        self.covarianceFlat = nextP
    }

    /// Predicts a scalar target for a single feature vector.
    ///
    /// - Parameter features: Input feature vector matching ``featureCount``.
    /// - Returns: Predicted scalar value.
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
            throw SwiftMLError.invalidInput("RecursiveLeastSquares predict input must be finite")
        }
        var sum = bias
        for j in 0..<featureCount { sum += weights[j] * features[j] }
        guard sum.isFinite else {
            throw SwiftMLError.invalidInput("RecursiveLeastSquares prediction overflowed to a non-finite value")
        }
        return sum
    }

    /// Predicts scalar targets for a batch of feature rows.
    ///
    /// - Parameter matrix: Row-major feature matrix.
    /// - Returns: Predicted scalar targets.
    /// - Throws: ``SwiftMLError/modelNotFitted``, ``SwiftMLError/dimensionMismatch(expected:got:)``,
    ///   or ``SwiftMLError/invalidInput(_:)``.
    public func predict(_ matrix: [[Double]]) throws -> [Double] {
        guard observationCount > 0 else {
            throw SwiftMLError.modelNotFitted
        }
        return try matrix.map { try predict($0) }
    }

    package func encodeEnvelopeData() throws -> Data {
        let envelope = OnlineModelStateEnvelope(
            modelKind: Self.modelKind,
            featureCount: featureCount,
            observationCount: observationCount,
            payload: PersistedPayload(
                forgettingFactor: forgettingFactor,
                regularization: regularization,
                fitIntercept: fitIntercept,
                covarianceFloor: covarianceFloor,
                covarianceCap: covarianceCap,
                weights: weights,
                bias: bias,
                covariance: covarianceFlat
            )
        )
        return try OnlineModelStateEnvelope.encodeData(envelope)
    }

    package static func decodeEnvelopeData(_ data: Data) throws -> RecursiveLeastSquares {
        let envelope = try OnlineModelStateEnvelope<PersistedPayload>.decodeData(
            data,
            expectedModelKind: Self.modelKind
        )
        return try RecursiveLeastSquares(validatedEnvelope: envelope)
    }

    /// Saves this regressor's versioned state envelope atomically to `url`.
    ///
    /// - Parameter url: Destination file URL.
    /// - Throws: Encoding or I/O errors.
    public func save(to url: URL) async throws {
        let envelope = OnlineModelStateEnvelope(
            modelKind: Self.modelKind,
            featureCount: featureCount,
            observationCount: observationCount,
            payload: PersistedPayload(
                forgettingFactor: forgettingFactor,
                regularization: regularization,
                fitIntercept: fitIntercept,
                covarianceFloor: covarianceFloor,
                covarianceCap: covarianceCap,
                weights: weights,
                bias: bias,
                covariance: covarianceFlat
            )
        )
        try OnlineModelStateEnvelope.save(envelope, to: url)
    }

    /// Loads and validates a ``RecursiveLeastSquares`` regressor from `url`.
    ///
    /// Rejects non-symmetric or non-SPD covariance matrices via Cholesky factorization.
    ///
    /// - Parameter url: Source file URL written by ``save(to:)``.
    /// - Returns: Validated regressor ready to predict and continue updating.
    /// - Throws: ``SwiftMLError/unsupportedFormat(_:)`` or ``SwiftMLError/invalidParameter(_:)``.
    public static func load(from url: URL) async throws -> RecursiveLeastSquares {
        let envelope = try OnlineModelStateEnvelope<PersistedPayload>.load(
            from: url,
            expectedModelKind: Self.modelKind
        )
        return try RecursiveLeastSquares(validatedEnvelope: envelope)
    }
}
