import Foundation
import SwiftDataFrame
import SwiftPreprocessing
import SwiftML
import SwiftOptimize

/// Extensible classifier backend selector for ``AdaptiveClassificationWorkflow``.
public struct AdaptiveClassifierBackend: Sendable, Codable, Equatable, Hashable {
    /// Stable backend identifier string.
    public let rawValue: String

    /// Creates a backend identifier.
    ///
    /// - Parameter rawValue: Stable identifier string.
    public init(rawValue: String) {
        self.rawValue = rawValue
    }

    /// Incremental ``HoeffdingTreeClassifier`` (handles non-linear splits and multiclass labels).
    public static let hoeffdingTree = AdaptiveClassifierBackend(rawValue: "hoeffding_tree")

    /// Standardized binary ``OnlineLinearModel`` with logistic loss and SGD updates.
    public static let onlineLogistic = AdaptiveClassifierBackend(rawValue: "online_logistic")

    /// Standardized binary ``OnlineLinearModel`` with hinge loss and Passive-Aggressive II updates.
    public static let passiveAggressive = AdaptiveClassifierBackend(rawValue: "passive_aggressive")
}

/// End-to-end adaptive streaming classification workflow composing optional ``OnlineStandardScaler``
/// (for linear/PA backends), a selectable streaming classifier, ``ADWINDetector``, ``DriftPolicy``,
/// and ``PrequentialEvaluator`` (accuracy and sliding-window Cohen's Kappa).
///
/// Conforms to ``IncrementalFittable`` and ``Persistable`` so it plugs directly into ``AdaptationSession``.
public struct AdaptiveClassificationWorkflow: IncrementalFittable, Persistable, Sendable, Equatable {
    /// A single labeled classification observation.
    public typealias Observation = OnlineClassificationObservation

    private static let modelKind = "adaptive_classification_workflow_v1"

    /// Diagnostic snapshot returned by ``step(_:)``.
    public struct StepResult: Sendable, Equatable {
        /// Pre-update predicted class label (`nil` before the first observation).
        public let predictedLabel: Int?
        /// Pre-update class probabilities (`nil` before the first observation).
        public let probabilities: [Int: Double]?
        /// Whether the pre-update prediction matched the observed label (`nil` before the first observation).
        public let wasCorrect: Bool?
        /// Drift status emitted by the underlying ``ADWINDetector``.
        public let driftStatus: DriftStatus
        /// Updated prequential evaluation metrics including accuracy and Cohen's Kappa.
        public let metrics: PrequentialMetrics
    }

    private enum LearnerState: Sendable, Equatable {
        case tree(HoeffdingTreeClassifier)
        case linear(OnlineLinearModel)

        var observationCount: Int {
            switch self {
            case .tree(let model): model.observationCount
            case .linear(let model): model.observationCount
            }
        }

        var featureCount: Int {
            switch self {
            case .tree(let model): model.featureCount
            case .linear(let model): model.featureCount
            }
        }

        mutating func update(_ obs: OnlineClassificationObservation) throws {
            switch self {
            case .tree(var model):
                try model.update(obs)
                self = .tree(model)
            case .linear(var model):
                try model.update(obs)
                self = .linear(model)
            }
        }

        func predict(_ features: [Double]) throws -> Int {
            switch self {
            case .tree(let model): try model.predict(features)
            case .linear(let model): try model.predictClass(features)
            }
        }

        func predictProba(_ features: [Double]) throws -> [Int: Double] {
            switch self {
            case .tree(let model):
                return try model.predictProba(features)
            case .linear(let model):
                let p1 = try model.predictProbability(features)
                return [0: 1.0 - p1, 1: p1]
            }
        }

        func encodeData() throws -> Data {
            switch self {
            case .tree(let model): try model.encodeEnvelopeData()
            case .linear(let model): try model.encodeEnvelopeData()
            }
        }

        static func decodeData(_ data: Data, backend: AdaptiveClassifierBackend) throws -> LearnerState {
            switch backend {
            case .hoeffdingTree:
                return .tree(try HoeffdingTreeClassifier.decodeEnvelopeData(data))
            case .onlineLogistic, .passiveAggressive:
                return .linear(try OnlineLinearModel.decodeEnvelopeData(data))
            default:
                throw SwiftMLError.invalidParameter(
                    "AdaptiveClassificationWorkflow unsupported backend '\(backend.rawValue)'"
                )
            }
        }
    }

    private struct PersistedPayload: Codable, Sendable, Equatable {
        let backend: AdaptiveClassifierBackend
        let driftDelta: Double
        let driftWarningDelta: Double?
        let driftClock: Int
        let driftPolicy: DriftPolicy
        let learningRate: Double
        let scalerData: Data
        let learnerData: Data
        let shadowLearnerData: Data?
        let detectorData: Data
        let driftCount: Int
        let evaluator: PrequentialEvaluator
    }

    /// Selected streaming classifier backend.
    public let backend: AdaptiveClassifierBackend

    /// ADWIN drift confidence parameter in `(0, 1)`.
    public let driftDelta: Double

    /// Optional ADWIN warning confidence parameter.
    public let driftWarningDelta: Double?

    /// ADWIN cut-check interval in observations.
    public let driftClock: Int

    /// Adaptation policy applied on warning and drift events.
    public let driftPolicy: DriftPolicy

    /// Learning rate used by ``AdaptiveClassifierBackend/onlineLogistic``.
    public let learningRate: Double

    /// Number of input features (`0` until the first observation).
    public var featureCount: Int { learner.featureCount }

    /// Total observations successfully incorporated.
    public private(set) var observationCount: Int

    /// Cumulative confirmed drift events handled.
    public private(set) var driftCount: Int

    /// Current prequential evaluation metrics snapshot.
    public var metrics: PrequentialMetrics { evaluator.snapshot() }

    private var scaler: OnlineStandardScaler
    private var learner: LearnerState
    private var shadowLearner: LearnerState?
    private var detector: ADWINDetector
    private var evaluator: PrequentialEvaluator

    /// Creates an ``AdaptiveClassificationWorkflow``.
    ///
    /// - Parameters:
    ///   - backend: Streaming classifier backend (default: ``AdaptiveClassifierBackend/hoeffdingTree``).
    ///   - learningRate: Step size for ``AdaptiveClassifierBackend/onlineLogistic`` (default: `0.2`).
    ///   - driftDelta: ADWIN drift confidence in `(0, 1)` (default: `0.002`).
    ///   - driftWarningDelta: Optional ADWIN warning confidence (default: `nil`).
    ///   - driftClock: ADWIN check interval `>= 1` (default: `16`).
    ///   - driftPolicy: Adaptation policy (default: ``DriftPolicy/resetOnDrift``).
    ///   - evaluationWindow: Sliding window length for accuracy and Cohen's Kappa (default: `200`).
    /// - Throws: ``SwiftMLError/invalidParameter(_:)`` if any parameter is invalid.
    public init(
        backend: AdaptiveClassifierBackend = .hoeffdingTree,
        learningRate: Double = 0.2,
        driftDelta: Double = 0.002,
        driftWarningDelta: Double? = nil,
        driftClock: Int = 16,
        driftPolicy: DriftPolicy = .resetOnDrift,
        evaluationWindow: Int = 200
    ) throws {
        guard learningRate.isFinite, learningRate > 0.0 else {
            throw SwiftMLError.invalidParameter("AdaptiveClassificationWorkflow learningRate must be finite and > 0")
        }
        self.backend = backend
        self.learningRate = learningRate
        self.driftDelta = driftDelta
        self.driftWarningDelta = driftWarningDelta
        self.driftClock = driftClock
        self.driftPolicy = driftPolicy
        self.scaler = try OnlineStandardScaler()
        self.learner = try Self.makeFreshLearner(backend: backend, learningRate: learningRate)
        self.shadowLearner = nil
        self.detector = try ADWINDetector(
            delta: driftDelta,
            warningDelta: driftWarningDelta,
            maxBuckets: 5,
            clock: driftClock
        )
        self.evaluator = try PrequentialEvaluator(windowSize: evaluationWindow)
        self.observationCount = 0
        self.driftCount = 0
    }

    private static func makeFreshLearner(
        backend: AdaptiveClassifierBackend,
        learningRate: Double
    ) throws -> LearnerState {
        switch backend {
        case .hoeffdingTree:
            return .tree(try HoeffdingTreeClassifier(delta: 1e-3, tieThreshold: 0.05, gracePeriod: 30))
        case .onlineLogistic:
            return .linear(try OnlineLinearModel(
                loss: .logistic,
                updateRule: .sgd,
                learningRate: .inverseScaling(eta0: learningRate, power: 0.2),
                l2Regularization: 1e-4
            ))
        case .passiveAggressive:
            return .linear(try OnlineLinearModel(
                loss: .hinge,
                updateRule: .passiveAggressiveII(aggressiveness: 1.0)
            ))
        default:
            throw SwiftMLError.invalidParameter(
                "AdaptiveClassificationWorkflow unsupported backend '\(backend.rawValue)'"
            )
        }
    }

    private init(validatedEnvelope envelope: OnlineModelStateEnvelope<PersistedPayload>) throws {
        let p = envelope.payload
        guard p.driftCount >= 0 else {
            throw SwiftMLError.invalidParameter("AdaptiveClassificationWorkflow persisted driftCount must be >= 0")
        }
        self.backend = p.backend
        self.driftDelta = p.driftDelta
        self.driftWarningDelta = p.driftWarningDelta
        self.driftClock = p.driftClock
        self.driftPolicy = p.driftPolicy
        self.learningRate = p.learningRate
        self.scaler = try OnlineStandardScaler.decodeEnvelopeData(p.scalerData)
        self.learner = try LearnerState.decodeData(p.learnerData, backend: p.backend)
        self.shadowLearner = try p.shadowLearnerData.map { try LearnerState.decodeData($0, backend: p.backend) }
        self.detector = try ADWINDetector.decodeEnvelopeData(p.detectorData)
        self.evaluator = p.evaluator
        self.observationCount = envelope.observationCount
        self.driftCount = p.driftCount
    }

    /// Processes one classification observation in strict prequential order and commits atomically.
    ///
    /// - Parameter observation: Input features and discrete class label.
    /// - Returns: ``StepResult`` containing prediction, probabilities, correctness, drift status, and metrics.
    /// - Throws: Validation errors without mutating internal state.
    @discardableResult
    public mutating func step(_ observation: OnlineClassificationObservation) throws -> StepResult {
        guard !observation.features.isEmpty else {
            throw SwiftMLError.emptyInput
        }
        guard observation.features.allSatisfy(\.isFinite) else {
            throw SwiftMLError.invalidInput("AdaptiveClassificationWorkflow observation features must be finite")
        }

        let usesScaler = backend != .hoeffdingTree
        var nextScaler = scaler
        var nextLearner = learner
        var nextShadow = shadowLearner
        var nextDetector = detector
        var nextEvaluator = evaluator
        var nextDriftCount = driftCount

        var predictedLabel: Int? = nil
        var probabilities: [Int: Double]? = nil
        var wasCorrect: Bool? = nil
        var status: DriftStatus = .stable

        if nextLearner.observationCount > 0 {
            let inputForPredict = usesScaler ? try nextScaler.transform(observation.features) : observation.features
            let pred = try nextLearner.predict(inputForPredict)
            let proba = try nextLearner.predictProba(inputForPredict)
            let correct = pred == observation.label
            predictedLabel = pred
            probabilities = proba
            wasCorrect = correct
            _ = try nextEvaluator.recordClassification(predicted: pred, actual: observation.label)
            status = try nextDetector.update(correct ? 0.0 : 1.0)
        }

        let formattedObs: OnlineClassificationObservation
        if usesScaler {
            try nextScaler.update(observation.features)
            formattedObs = OnlineClassificationObservation(
                features: try nextScaler.transform(observation.features),
                label: observation.label
            )
        } else {
            formattedObs = observation
        }

        switch driftPolicy {
        case .notifyOnly:
            if status == .drift { nextDriftCount += 1 }
            try nextLearner.update(formattedObs)
        case .resetOnDrift:
            if status == .drift {
                nextDriftCount += 1
                nextLearner = try Self.makeFreshLearner(backend: backend, learningRate: learningRate)
                nextDetector.reset()
            }
            try nextLearner.update(formattedObs)
        case .shadowReplace:
            switch status {
            case .stable:
                nextShadow = nil
                try nextLearner.update(formattedObs)
            case .warning:
                var candidate = try nextShadow ?? Self.makeFreshLearner(backend: backend, learningRate: learningRate)
                try nextLearner.update(formattedObs)
                try candidate.update(formattedObs)
                nextShadow = candidate
            case .drift:
                nextDriftCount += 1
                var promoted = try nextShadow ?? Self.makeFreshLearner(backend: backend, learningRate: learningRate)
                nextShadow = nil
                nextDetector.reset()
                try promoted.update(formattedObs)
                nextLearner = promoted
            }
        default:
            if status == .drift { nextDriftCount += 1 }
            try nextLearner.update(formattedObs)
        }

        self.scaler = nextScaler
        self.learner = nextLearner
        self.shadowLearner = nextShadow
        self.detector = nextDetector
        self.evaluator = nextEvaluator
        self.driftCount = nextDriftCount
        self.observationCount += 1

        return StepResult(
            predictedLabel: predictedLabel,
            probabilities: probabilities,
            wasCorrect: wasCorrect,
            driftStatus: status,
            metrics: nextEvaluator.snapshot()
        )
    }

    /// Incorporates one observation transactionally (delegates to ``step(_:)``).
    ///
    /// - Parameter observation: Input features and class label.
    /// - Throws: Same errors as ``step(_:)``.
    public mutating func update(_ observation: OnlineClassificationObservation) throws {
        _ = try step(observation)
    }

    /// Predicts a class label for raw features without mutating workflow state.
    ///
    /// - Parameter features: Input feature vector matching ``featureCount``.
    /// - Returns: Predicted class label.
    /// - Throws: ``SwiftMLError/modelNotFitted``, ``SwiftMLError/dimensionMismatch(expected:got:)``,
    ///   or ``SwiftMLError/invalidInput(_:)``.
    public func predict(_ features: [Double]) throws -> Int {
        guard observationCount > 0, learner.observationCount > 0 else {
            throw SwiftMLError.modelNotFitted
        }
        let prepared = backend == .hoeffdingTree ? features : try scaler.transform(features)
        return try learner.predict(prepared)
    }

    /// Returns class probabilities for raw features without mutating workflow state.
    ///
    /// - Parameter features: Input feature vector matching ``featureCount``.
    /// - Returns: Dictionary mapping class labels to probabilities.
    /// - Throws: Same errors as ``predict(_:)``.
    public func predictProba(_ features: [Double]) throws -> [Int: Double] {
        guard observationCount > 0, learner.observationCount > 0 else {
            throw SwiftMLError.modelNotFitted
        }
        let prepared = backend == .hoeffdingTree ? features : try scaler.transform(features)
        return try learner.predictProba(prepared)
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
                backend: backend,
                driftDelta: driftDelta,
                driftWarningDelta: driftWarningDelta,
                driftClock: driftClock,
                driftPolicy: driftPolicy,
                learningRate: learningRate,
                scalerData: try scaler.encodeEnvelopeData(),
                learnerData: try learner.encodeData(),
                shadowLearnerData: try shadowLearner?.encodeData(),
                detectorData: try detector.encodeEnvelopeData(),
                driftCount: driftCount,
                evaluator: evaluator
            )
        )
        try OnlineModelStateEnvelope.save(envelope, to: url)
    }

    /// Loads and validates an ``AdaptiveClassificationWorkflow`` from `url`.
    ///
    /// Re-runs full nested validation on scaler, classifier (`validateFlatTree` for Hoeffding trees),
    /// and ``ADWINDetector``.
    ///
    /// - Parameter url: Source file URL written by ``save(to:)``.
    /// - Returns: Validated workflow ready to continue streaming updates.
    /// - Throws: ``SwiftMLError/unsupportedFormat(_:)`` or ``SwiftMLError/invalidParameter(_:)``.
    public static func load(from url: URL) async throws -> AdaptiveClassificationWorkflow {
        let envelope = try OnlineModelStateEnvelope<PersistedPayload>.load(
            from: url,
            expectedModelKind: Self.modelKind
        )
        return try AdaptiveClassificationWorkflow(validatedEnvelope: envelope)
    }
}
