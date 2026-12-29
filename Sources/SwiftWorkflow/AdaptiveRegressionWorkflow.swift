import Foundation
import SwiftDataFrame
import SwiftPreprocessing
import SwiftML
import SwiftOptimize

/// End-to-end adaptive streaming regression workflow composing ``OnlineStandardScaler``,
/// ``RecursiveLeastSquares``, ``ADWINDetector``, ``DriftPolicy``, and ``PrequentialEvaluator``.
///
/// Each observation is processed in strict prequential (test-then-train) order:
/// features are scaled using the current baseline, predicted before training, scored with
/// absolute residual into ``ADWINDetector``, adapted according to ``driftPolicy``, and evaluated
/// into ``PrequentialEvaluator``. Conforms to ``IncrementalFittable`` and ``Persistable`` so it
/// plugs directly into ``AdaptationSession``.
public struct AdaptiveRegressionWorkflow: IncrementalFittable, Persistable, Sendable, Equatable {
    /// A single labeled regression observation.
    public typealias Observation = OnlineRegressionObservation

    private static let modelKind = "adaptive_regression_workflow_v1"

    /// Diagnostic snapshot returned by ``step(_:)``.
    public struct StepResult: Sendable, Equatable {
        /// Prediction produced before incorporating the observation (`nil` before the first update).
        public let prediction: Double?
        /// Absolute residual `|prediction - target|` (`nil` before the first update).
        public let residual: Double?
        /// Drift status emitted by the underlying ``ADWINDetector`` on this step.
        public let driftStatus: DriftStatus
        /// Updated prequential evaluation metrics.
        public let metrics: PrequentialMetrics
    }

    private struct PersistedPayload: Codable, Sendable, Equatable {
        let forgettingFactor: Double
        let regularization: Double
        let driftDelta: Double
        let driftWarningDelta: Double?
        let driftClock: Int
        let driftPolicy: DriftPolicy
        let scalerData: Data
        let regressorData: Data
        let shadowRegressorData: Data?
        let detectorData: Data
        let driftCount: Int
        let evaluator: PrequentialEvaluator
    }

    /// RLS forgetting factor in `(0, 1]`.
    public let forgettingFactor: Double

    /// Initial RLS ridge precision `> 0`.
    public let regularization: Double

    /// ADWIN drift confidence parameter in `(0, 1)`.
    public let driftDelta: Double

    /// Optional ADWIN warning confidence parameter in `(driftDelta, 1)`.
    public let driftWarningDelta: Double?

    /// ADWIN cut-check interval in observations.
    public let driftClock: Int

    /// Adaptation policy applied on warning and drift events.
    public let driftPolicy: DriftPolicy

    /// Number of input features (`0` until the first observation).
    public var featureCount: Int { regressor.featureCount }

    /// Total number of observations successfully incorporated.
    public private(set) var observationCount: Int

    /// Cumulative number of confirmed drift events handled.
    public private(set) var driftCount: Int

    /// Current prequential evaluation metrics snapshot.
    public var metrics: PrequentialMetrics { evaluator.snapshot() }

    private var scaler: OnlineStandardScaler
    private var regressor: RecursiveLeastSquares
    private var shadowRegressor: RecursiveLeastSquares?
    private var detector: ADWINDetector
    private var evaluator: PrequentialEvaluator

    /// Creates an ``AdaptiveRegressionWorkflow``.
    ///
    /// - Parameters:
    ///   - forgettingFactor: RLS forgetting factor in `(0, 1]` (default: `0.98`).
    ///   - regularization: Initial RLS ridge precision `> 0` (default: `1.0`).
    ///   - driftDelta: ADWIN drift confidence in `(0, 1)` (default: `0.002`).
    ///   - driftWarningDelta: Optional ADWIN warning confidence in `(driftDelta, 1)` (default: `nil`).
    ///   - driftClock: ADWIN check interval `>= 1` (default: `16`).
    ///   - driftPolicy: Adaptation policy (default: ``DriftPolicy/resetOnDrift``).
    ///   - evaluationWindow: Sliding window length for ``PrequentialEvaluator`` (default: `200`).
    /// - Throws: ``SwiftMLError/invalidParameter(_:)`` if any parameter is invalid.
    public init(
        forgettingFactor: Double = 0.98,
        regularization: Double = 1.0,
        driftDelta: Double = 0.002,
        driftWarningDelta: Double? = nil,
        driftClock: Int = 16,
        driftPolicy: DriftPolicy = .resetOnDrift,
        evaluationWindow: Int = 200
    ) throws {
        self.scaler = try OnlineStandardScaler()
        self.regressor = try RecursiveLeastSquares(
            forgettingFactor: forgettingFactor,
            regularization: regularization
        )
        self.shadowRegressor = nil
        self.detector = try ADWINDetector(
            delta: driftDelta,
            warningDelta: driftWarningDelta,
            maxBuckets: 5,
            clock: driftClock
        )
        self.evaluator = try PrequentialEvaluator(windowSize: evaluationWindow, regressionLoss: .absoluteError)
        self.forgettingFactor = forgettingFactor
        self.regularization = regularization
        self.driftDelta = driftDelta
        self.driftWarningDelta = driftWarningDelta
        self.driftClock = driftClock
        self.driftPolicy = driftPolicy
        self.observationCount = 0
        self.driftCount = 0
    }

    private init(validatedEnvelope envelope: OnlineModelStateEnvelope<PersistedPayload>) throws {
        let p = envelope.payload
        guard p.driftCount >= 0 else {
            throw SwiftMLError.invalidParameter("AdaptiveRegressionWorkflow persisted driftCount must be >= 0")
        }
        let decodedScaler = try OnlineStandardScaler.decodeEnvelopeData(p.scalerData)
        let decodedRegressor = try RecursiveLeastSquares.decodeEnvelopeData(p.regressorData)
        let decodedShadow = try p.shadowRegressorData.map { try RecursiveLeastSquares.decodeEnvelopeData($0) }
        let decodedDetector = try ADWINDetector.decodeEnvelopeData(p.detectorData)

        self.forgettingFactor = p.forgettingFactor
        self.regularization = p.regularization
        self.driftDelta = p.driftDelta
        self.driftWarningDelta = p.driftWarningDelta
        self.driftClock = p.driftClock
        self.driftPolicy = p.driftPolicy
        self.scaler = decodedScaler
        self.regressor = decodedRegressor
        self.shadowRegressor = decodedShadow
        self.detector = decodedDetector
        self.evaluator = p.evaluator
        self.observationCount = envelope.observationCount
        self.driftCount = p.driftCount
    }

    /// Processes one regression observation in strict prequential order and commits atomically.
    ///
    /// - Parameter observation: Input feature vector and finite scalar target.
    /// - Returns: ``StepResult`` containing pre-update prediction, residual, drift status, and metrics.
    /// - Throws: ``SwiftMLError/emptyInput``, ``SwiftMLError/dimensionMismatch(expected:got:)``,
    ///   ``SwiftMLError/invalidInput(_:)``, or numerical errors without partially mutating state.
    @discardableResult
    public mutating func step(_ observation: OnlineRegressionObservation) throws -> StepResult {
        guard !observation.features.isEmpty else {
            throw SwiftMLError.emptyInput
        }
        guard observation.features.allSatisfy(\.isFinite), observation.target.isFinite else {
            throw SwiftMLError.invalidInput("AdaptiveRegressionWorkflow observation must contain only finite values")
        }

        var nextScaler = scaler
        var nextRegressor = regressor
        var nextShadow = shadowRegressor
        var nextDetector = detector
        var nextEvaluator = evaluator
        var nextDriftCount = driftCount

        var prediction: Double? = nil
        var residual: Double? = nil
        var status: DriftStatus = .stable

        if nextRegressor.observationCount > 0 {
            let scaledForPredict = try nextScaler.transform(observation.features)
            let pred = try nextRegressor.predict(scaledForPredict)
            let absErr = abs(pred - observation.target)
            guard absErr.isFinite else {
                throw SwiftMLError.invalidInput("AdaptiveRegressionWorkflow residual overflowed to non-finite value")
            }
            prediction = pred
            residual = absErr
            _ = try nextEvaluator.recordRegression(predicted: pred, actual: observation.target)
            status = try nextDetector.update(absErr)
        }

        try nextScaler.update(observation.features)
        let scaledObs = OnlineRegressionObservation(
            features: try nextScaler.transform(observation.features),
            target: observation.target
        )

        switch driftPolicy {
        case .notifyOnly:
            if status == .drift { nextDriftCount += 1 }
            try nextRegressor.update(scaledObs)
        case .resetOnDrift:
            if status == .drift {
                nextDriftCount += 1
                nextRegressor = try RecursiveLeastSquares(
                    forgettingFactor: forgettingFactor,
                    regularization: regularization
                )
                nextDetector.reset()
            }
            try nextRegressor.update(scaledObs)
        case .shadowReplace:
            switch status {
            case .stable:
                nextShadow = nil
                try nextRegressor.update(scaledObs)
            case .warning:
                var candidate = try nextShadow ?? RecursiveLeastSquares(
                    forgettingFactor: forgettingFactor,
                    regularization: regularization
                )
                try nextRegressor.update(scaledObs)
                try candidate.update(scaledObs)
                nextShadow = candidate
            case .drift:
                nextDriftCount += 1
                var promoted = try nextShadow ?? RecursiveLeastSquares(
                    forgettingFactor: forgettingFactor,
                    regularization: regularization
                )
                nextShadow = nil
                nextDetector.reset()
                try promoted.update(scaledObs)
                nextRegressor = promoted
            }
        default:
            if status == .drift { nextDriftCount += 1 }
            try nextRegressor.update(scaledObs)
        }

        self.scaler = nextScaler
        self.regressor = nextRegressor
        self.shadowRegressor = nextShadow
        self.detector = nextDetector
        self.evaluator = nextEvaluator
        self.driftCount = nextDriftCount
        self.observationCount += 1

        return StepResult(
            prediction: prediction,
            residual: residual,
            driftStatus: status,
            metrics: nextEvaluator.snapshot()
        )
    }

    /// Incorporates one observation transactionally (delegates to ``step(_:)``).
    ///
    /// - Parameter observation: Input features and finite scalar target.
    /// - Throws: Same errors as ``step(_:)``.
    public mutating func update(_ observation: OnlineRegressionObservation) throws {
        _ = try step(observation)
    }

    /// Predicts a scalar target for raw (unscaled) features without mutating workflow state.
    ///
    /// - Parameter features: Raw input feature vector matching ``featureCount``.
    /// - Returns: Predicted scalar target.
    /// - Throws: ``SwiftMLError/modelNotFitted``, ``SwiftMLError/dimensionMismatch(expected:got:)``,
    ///   or ``SwiftMLError/invalidInput(_:)``.
    public func predict(_ features: [Double]) throws -> Double {
        guard observationCount > 0, regressor.observationCount > 0 else {
            throw SwiftMLError.modelNotFitted
        }
        let scaled = try scaler.transform(features)
        return try regressor.predict(scaled)
    }

    /// Saves this workflow's versioned state envelope atomically to `url`.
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
                driftDelta: driftDelta,
                driftWarningDelta: driftWarningDelta,
                driftClock: driftClock,
                driftPolicy: driftPolicy,
                scalerData: try scaler.encodeEnvelopeData(),
                regressorData: try regressor.encodeEnvelopeData(),
                shadowRegressorData: try shadowRegressor?.encodeEnvelopeData(),
                detectorData: try detector.encodeEnvelopeData(),
                driftCount: driftCount,
                evaluator: evaluator
            )
        )
        try OnlineModelStateEnvelope.save(envelope, to: url)
    }

    /// Loads and validates an ``AdaptiveRegressionWorkflow`` from `url`.
    ///
    /// Re-runs full nested validation on ``OnlineStandardScaler``, ``RecursiveLeastSquares``
    /// (Cholesky SPD check), and ``ADWINDetector``.
    ///
    /// - Parameter url: Source file URL written by ``save(to:)``.
    /// - Returns: Validated workflow ready to continue streaming updates.
    /// - Throws: ``SwiftMLError/unsupportedFormat(_:)`` or ``SwiftMLError/invalidParameter(_:)``.
    public static func load(from url: URL) async throws -> AdaptiveRegressionWorkflow {
        let envelope = try OnlineModelStateEnvelope<PersistedPayload>.load(
            from: url,
            expectedModelKind: Self.modelKind
        )
        return try AdaptiveRegressionWorkflow(validatedEnvelope: envelope)
    }
}
