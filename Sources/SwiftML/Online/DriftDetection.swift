import Foundation
import SwiftDataFrame

/// Discrete drift classification emitted by a ``DriftDetector`` after each observation.
public enum DriftStatus: String, Sendable, Codable, Equatable {
    /// Stream statistics are consistent with recent history.
    case stable
    /// Elevated divergence below the drift threshold (useful for pre-warming a shadow learner).
    case warning
    /// Statistically significant distribution shift detected.
    case drift
}

/// Pure value-type state machine monitoring a finite scalar stream (typically model error or residual).
///
/// Conforming detectors **never auto-reset** upon emitting ``DriftStatus/drift`` so callers can
/// inspect statistics, log alerts, or coordinate recovery before explicitly calling ``reset()``.
public protocol DriftDetector: Sendable, Codable, Equatable {
    /// Number of scalar observations processed since initialization or the last ``reset()``.
    var observationCount: Int { get }

    /// Most recently computed drift status.
    var status: DriftStatus { get }

    /// Incorporates a single finite scalar measurement transactionally.
    ///
    /// - Parameter value: Scalar measurement (for example, `0`/`1` error or squared residual).
    ///   Must be finite; `NaN` or `±Infinity` throws ``SwiftMLError/invalidInput(_:)`` without
    ///   mutating detector state.
    /// - Returns: Updated ``DriftStatus``.
    /// - Throws: ``SwiftMLError/invalidInput(_:)`` if `value` is not finite.
    @discardableResult
    mutating func update(_ value: Double) throws -> DriftStatus

    /// Resets accumulated window and statistic state back to initial configuration.
    mutating func reset()
}

/// Extensible response policy applied by ``DriftAwareLearner`` when warning or drift occurs.
///
/// Modeled as a `struct` rather than a closed `enum` so future minor releases can introduce
/// policies without breaking exhaustive switches.
public struct DriftPolicy: Sendable, Codable, Equatable, Hashable {
    /// Stable string identifier for the policy.
    public let rawValue: String

    /// Creates a policy wrapper from a raw identifier string.
    ///
    /// - Parameter rawValue: Stable policy identifier.
    public init(rawValue: String) {
        self.rawValue = rawValue
    }

    /// Emit ``DriftStatus/drift`` and continue updating the active model without resetting it.
    public static let notifyOnly = DriftPolicy(rawValue: "notify_only")

    /// Replace the active model with a fresh instance and reset the detector upon ``DriftStatus/drift``.
    public static let resetOnDrift = DriftPolicy(rawValue: "reset_on_drift")

    /// Train a shadow model while in ``DriftStatus/warning`` and promote it to active on ``DriftStatus/drift``.
    public static let shadowReplace = DriftPolicy(rawValue: "shadow_replace")
}

/// Opt-in policy wrapper composing an ``IncrementalFittable`` model with a ``DriftDetector``.
///
/// Evaluates each observation in strict prequential (test-then-train) order and applies ``policy``
/// transactionally: if `errorMetric`, detector update, or model update throws, neither the active
/// model, shadow model, detector, nor ``driftCount`` is partially mutated.
public struct DriftAwareLearner<
    Model: IncrementalFittable,
    Detector: DriftDetector
>: Sendable {
    /// Currently active online model.
    public private(set) var model: Model

    /// Candidate replacement model trained during ``DriftStatus/warning`` when using ``DriftPolicy/shadowReplace``.
    public private(set) var shadowModel: Model?

    /// Underlying drift detector state machine.
    public private(set) var detector: Detector

    /// Response policy applied on warning and drift events.
    public let policy: DriftPolicy

    /// Cumulative number of confirmed drift events handled since initialization.
    public private(set) var driftCount: Int

    private let makeFreshModel: @Sendable () -> Model

    /// Creates a drift-aware learner composing `initialModel` and `detector`.
    ///
    /// - Parameters:
    ///   - initialModel: Starting online learner.
    ///   - detector: Pure drift detector monitoring prediction error.
    ///   - policy: Adaptation policy applied on warnings and drifts (default: ``DriftPolicy/shadowReplace``).
    ///   - makeFreshModel: Sendable factory producing a clean replacement model when resetting or shadowing.
    public init(
        initialModel: Model,
        detector: Detector,
        policy: DriftPolicy = .shadowReplace,
        makeFreshModel: @escaping @Sendable () -> Model
    ) {
        self.model = initialModel
        self.shadowModel = nil
        self.detector = detector
        self.policy = policy
        self.driftCount = 0
        self.makeFreshModel = makeFreshModel
    }

    /// Processes one observation in prequential test-then-train order and applies ``policy`` transactionally.
    ///
    /// - Parameters:
    ///   - observation: Incoming labeled or unlabeled observation.
    ///   - errorMetric: Closure scoring `observation` against the current active model before updating it.
    ///     Must return a finite scalar error.
    /// - Returns: The ``DriftStatus`` emitted for this observation.
    /// - Throws: ``SwiftMLError/invalidInput(_:)`` if `errorMetric` returns a non-finite value,
    ///   or any error thrown by `errorMetric`, `detector.update(_:)`, or `model.update(_:)`.
    @discardableResult
    public mutating func update(
        _ observation: Model.Observation,
        errorMetric: (Model, Model.Observation) throws -> Double
    ) throws -> DriftStatus {
        let error = try errorMetric(model, observation)
        guard error.isFinite else {
            throw SwiftMLError.invalidInput(
                "DriftAwareLearner errorMetric must return a finite value, got \(error)"
            )
        }

        var nextDetector = detector
        var nextModel = model
        var nextShadow = shadowModel
        var nextDriftCount = driftCount

        let detectedStatus = try nextDetector.update(error)

        switch policy {
        case .notifyOnly:
            if detectedStatus == .drift {
                nextDriftCount += 1
            }
            try nextModel.update(observation)

        case .resetOnDrift:
            if detectedStatus == .drift {
                nextDriftCount += 1
                nextModel = makeFreshModel()
                nextDetector.reset()
            }
            try nextModel.update(observation)

        case .shadowReplace:
            switch detectedStatus {
            case .stable:
                nextShadow = nil
                try nextModel.update(observation)
            case .warning:
                var candidate = nextShadow ?? makeFreshModel()
                try nextModel.update(observation)
                try candidate.update(observation)
                nextShadow = candidate
            case .drift:
                nextDriftCount += 1
                var promoted = nextShadow ?? makeFreshModel()
                nextShadow = nil
                nextDetector.reset()
                try promoted.update(observation)
                nextModel = promoted
            }

        default:
            if detectedStatus == .drift {
                nextDriftCount += 1
            }
            try nextModel.update(observation)
        }

        self.detector = nextDetector
        self.model = nextModel
        self.shadowModel = nextShadow
        self.driftCount = nextDriftCount
        return detectedStatus
    }
}
