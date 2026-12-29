import Foundation
import SwiftDataFrame
import SwiftPreprocessing
import SwiftML

/// End-to-end streaming anomaly and regime-shift detection workflow composing
/// ``OnlineStandardScaler`` and ``PageHinkleyDetector``.
///
/// Computes each observation's max-absolute z-score **before** updating the baseline scaler
/// (preventing self-contamination). Isolated spikes can be excluded from the baseline when
/// ``excludeAnomaliesFromBaseline`` is `true`, while sustained shifts trigger
/// ``DriftStatus/drift`` via ``PageHinkleyDetector``. Conforms to ``IncrementalFittable``
/// and ``Persistable`` so it plugs directly into ``AdaptationSession``.
public struct StreamingAnomalyWorkflow: IncrementalFittable, Persistable, Sendable, Equatable {
    /// A single dense telemetry feature vector.
    public typealias Observation = [Double]

    private static let modelKind = "streaming_anomaly_workflow_v1"

    /// Diagnostic snapshot returned by ``step(_:)``.
    public struct StepResult: Sendable, Equatable {
        /// Maximum absolute standardized z-score across features (`0.0` during initial observation).
        public let anomalyScore: Double
        /// `true` once warmup has completed and ``anomalyScore`` exceeds ``zScoreThreshold``.
        public let isAnomaly: Bool
        /// Drift status emitted by ``PageHinkleyDetector`` for the anomaly score stream.
        public let driftStatus: DriftStatus
        /// Total observations processed (including excluded anomalies).
        public let observationCount: Int
    }

    private struct PersistedPayload: Codable, Sendable, Equatable {
        let zScoreThreshold: Double
        let minWarmupSamples: Int
        let excludeAnomaliesFromBaseline: Bool
        let driftDelta: Double
        let driftLambda: Double
        let scalerData: Data
        let detectorData: Data
        let anomalyCount: Int
        let driftCount: Int
    }

    /// Z-score threshold above which post-warmup observations are flagged as anomalies.
    public let zScoreThreshold: Double

    /// Minimum baseline samples required before flagging anomalies (`>= 2`).
    public let minWarmupSamples: Int

    /// When `true`, isolated post-warmup anomalies do not contaminate the running baseline scaler.
    public let excludeAnomaliesFromBaseline: Bool

    /// Magnitude tolerance forwarded to ``PageHinkleyDetector``.
    public let driftDelta: Double

    /// Drift threshold forwarded to ``PageHinkleyDetector``.
    public let driftLambda: Double

    /// Number of tracked features (`0` until the first observation).
    public var featureCount: Int { scaler.featureCount }

    /// Total observations processed by the workflow.
    public private(set) var observationCount: Int

    /// Total observations flagged as anomalies.
    public private(set) var anomalyCount: Int

    /// Cumulative regime-shift drift detections emitted by ``PageHinkleyDetector``.
    public private(set) var driftCount: Int

    private var scaler: OnlineStandardScaler
    private var detector: PageHinkleyDetector

    /// Creates a ``StreamingAnomalyWorkflow``.
    ///
    /// - Parameters:
    ///   - zScoreThreshold: Positive finite z-score anomaly cutoff (default: `3.5`).
    ///   - minWarmupSamples: Minimum observations before flagging anomalies (`>= 2`, default: `20`).
    ///   - excludeAnomaliesFromBaseline: Skip baseline updates for isolated anomalies (default: `true`).
    ///   - driftDelta: Page-Hinkley magnitude allowance `>= 0` (default: `0.05`).
    ///   - driftLambda: Page-Hinkley drift threshold `> 0` (default: `25.0`).
    /// - Throws: ``SwiftMLError/invalidParameter(_:)`` if any parameter is invalid.
    public init(
        zScoreThreshold: Double = 3.5,
        minWarmupSamples: Int = 20,
        excludeAnomaliesFromBaseline: Bool = true,
        driftDelta: Double = 0.05,
        driftLambda: Double = 25.0
    ) throws {
        guard zScoreThreshold.isFinite, zScoreThreshold > 0.0 else {
            throw SwiftMLError.invalidParameter("StreamingAnomalyWorkflow zScoreThreshold must be finite and > 0")
        }
        guard minWarmupSamples >= 2 else {
            throw SwiftMLError.invalidParameter("StreamingAnomalyWorkflow minWarmupSamples must be >= 2")
        }
        self.zScoreThreshold = zScoreThreshold
        self.minWarmupSamples = minWarmupSamples
        self.excludeAnomaliesFromBaseline = excludeAnomaliesFromBaseline
        self.driftDelta = driftDelta
        self.driftLambda = driftLambda
        self.scaler = try OnlineStandardScaler()
        self.detector = try PageHinkleyDetector(delta: driftDelta, lambda: driftLambda, minInstances: minWarmupSamples)
        self.observationCount = 0
        self.anomalyCount = 0
        self.driftCount = 0
    }

    private init(validatedEnvelope envelope: OnlineModelStateEnvelope<PersistedPayload>) throws {
        let p = envelope.payload
        guard p.zScoreThreshold.isFinite, p.zScoreThreshold > 0.0,
              p.minWarmupSamples >= 2, p.anomalyCount >= 0, p.driftCount >= 0 else {
            throw SwiftMLError.invalidParameter("StreamingAnomalyWorkflow persisted parameters or counts are invalid")
        }
        self.zScoreThreshold = p.zScoreThreshold
        self.minWarmupSamples = p.minWarmupSamples
        self.excludeAnomaliesFromBaseline = p.excludeAnomaliesFromBaseline
        self.driftDelta = p.driftDelta
        self.driftLambda = p.driftLambda
        self.scaler = try OnlineStandardScaler.decodeEnvelopeData(p.scalerData)
        self.detector = try PageHinkleyDetector.decodeEnvelopeData(p.detectorData)
        self.observationCount = envelope.observationCount
        self.anomalyCount = p.anomalyCount
        self.driftCount = p.driftCount
    }

    /// Scores one telemetry vector against the current baseline and updates state transactionally.
    ///
    /// - Parameter observation: Finite telemetry feature vector.
    /// - Returns: ``StepResult`` with anomaly score, boolean flag, drift status, and observation count.
    /// - Throws: ``SwiftMLError/emptyInput``, ``SwiftMLError/dimensionMismatch(expected:got:)``,
    ///   or ``SwiftMLError/invalidInput(_:)`` without mutating state.
    @discardableResult
    public mutating func step(_ observation: [Double]) throws -> StepResult {
        guard !observation.isEmpty else {
            throw SwiftMLError.emptyInput
        }
        guard observation.allSatisfy(\.isFinite) else {
            throw SwiftMLError.invalidInput("StreamingAnomalyWorkflow observation must contain only finite values")
        }

        var nextScaler = scaler
        var nextDetector = detector
        var nextAnomalyCount = anomalyCount
        var nextDriftCount = driftCount

        var anomalyScore = 0.0
        var isAnomaly = false
        var status: DriftStatus = .stable

        if nextScaler.observationCount >= 1 {
            let zScores = try nextScaler.transform(observation)
            anomalyScore = zScores.map { abs($0) }.max() ?? 0.0
            guard anomalyScore.isFinite else {
                throw SwiftMLError.invalidInput("StreamingAnomalyWorkflow score overflowed to a non-finite value")
            }
            if nextScaler.observationCount >= minWarmupSamples {
                isAnomaly = anomalyScore > zScoreThreshold
                if isAnomaly { nextAnomalyCount += 1 }
                status = try nextDetector.update(anomalyScore)
                if status == .drift { nextDriftCount += 1 }
            }
        }

        if !excludeAnomaliesFromBaseline || !isAnomaly || status == .drift {
            try nextScaler.update(observation)
        }

        self.scaler = nextScaler
        self.detector = nextDetector
        self.anomalyCount = nextAnomalyCount
        self.driftCount = nextDriftCount
        self.observationCount += 1

        return StepResult(
            anomalyScore: anomalyScore,
            isAnomaly: isAnomaly,
            driftStatus: status,
            observationCount: self.observationCount
        )
    }

    /// Incorporates one observation transactionally (delegates to ``step(_:)``).
    ///
    /// - Parameter observation: Finite telemetry feature vector.
    /// - Throws: Same errors as ``step(_:)``.
    public mutating func update(_ observation: [Double]) throws {
        _ = try step(observation)
    }

    /// Computes the max-absolute z-score anomaly score without mutating workflow state.
    ///
    /// - Parameter features: Telemetry feature vector matching ``featureCount``.
    /// - Returns: Non-negative anomaly score.
    /// - Throws: ``SwiftMLError/modelNotFitted``, ``SwiftMLError/dimensionMismatch(expected:got:)``,
    ///   or ``SwiftMLError/invalidInput(_:)``.
    public func score(_ features: [Double]) throws -> Double {
        guard scaler.observationCount > 0 else {
            throw SwiftMLError.modelNotFitted
        }
        let zScores = try scaler.transform(features)
        return zScores.map { abs($0) }.max() ?? 0.0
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
                zScoreThreshold: zScoreThreshold,
                minWarmupSamples: minWarmupSamples,
                excludeAnomaliesFromBaseline: excludeAnomaliesFromBaseline,
                driftDelta: driftDelta,
                driftLambda: driftLambda,
                scalerData: try scaler.encodeEnvelopeData(),
                detectorData: try detector.encodeEnvelopeData(),
                anomalyCount: anomalyCount,
                driftCount: driftCount
            )
        )
        try OnlineModelStateEnvelope.save(envelope, to: url)
    }

    /// Loads and validates a ``StreamingAnomalyWorkflow`` from `url`.
    ///
    /// - Parameter url: Source file URL written by ``save(to:)``.
    /// - Returns: Validated workflow ready to continue monitoring telemetry.
    /// - Throws: ``SwiftMLError/unsupportedFormat(_:)`` or ``SwiftMLError/invalidParameter(_:)``.
    public static func load(from url: URL) async throws -> StreamingAnomalyWorkflow {
        let envelope = try OnlineModelStateEnvelope<PersistedPayload>.load(
            from: url,
            expectedModelKind: Self.modelKind
        )
        return try StreamingAnomalyWorkflow(validatedEnvelope: envelope)
    }
}
