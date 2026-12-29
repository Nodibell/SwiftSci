import Foundation
import SwiftDataFrame

/// Page-Hinkley sequential change-point detector for upward shifts in a scalar error stream.
///
/// Implements the standard recurrence:
/// `mean_t = mean_{t-1} + (x_t - mean_{t-1}) / t`,
/// `m_t = alpha * m_{t-1} + (x_t - mean_t - delta)`,
/// `M_t = min(M_{t-1}, m_t)`, `PH_t = m_t - M_t`.
///
/// Never auto-resets when ``DriftStatus/drift`` is emitted so callers retain full control over
/// logging and recovery before calling ``reset()``.
public struct PageHinkleyDetector: DriftDetector, Persistable, Sendable, Equatable {
    private static let modelKind = "page_hinkley_detector_v1"

    private struct PersistedPayload: Codable, Sendable, Equatable {
        let delta: Double
        let lambda: Double
        let warningLambda: Double
        let minInstances: Int
        let alpha: Double
        let runningMean: Double
        let cumulativeSum: Double
        let minimumCumulativeSum: Double
        let status: DriftStatus
    }

    /// Magnitude tolerance subtracted from centered observations (`>= 0`).
    public let delta: Double

    /// Drift detection threshold (`> 0`).
    public let lambda: Double

    /// Warning threshold (`0 < warningLambda <= lambda`).
    public let warningLambda: Double

    /// Minimum number of observations processed before warning or drift can fire (`>= 1`).
    public let minInstances: Int

    /// Exponential forgetting factor applied to the cumulative sum (`0 < alpha <= 1`).
    public let alpha: Double

    /// Number of scalar observations processed since initialization or the last ``reset()``.
    public private(set) var observationCount: Int

    /// Current running mean of observed values.
    public private(set) var runningMean: Double

    /// Current cumulative Page-Hinkley sum `m_t`.
    public private(set) var cumulativeSum: Double

    /// Running minimum `M_t` of ``cumulativeSum``.
    public private(set) var minimumCumulativeSum: Double

    /// Most recently computed drift status.
    public private(set) var status: DriftStatus

    /// Current Page-Hinkley test statistic `m_t - M_t`.
    public var statistic: Double {
        cumulativeSum - minimumCumulativeSum
    }

    /// Creates a ``PageHinkleyDetector`` with validated parameters.
    ///
    /// - Parameters:
    ///   - delta: Magnitude allowance (`>= 0`, default: `0.005`).
    ///   - lambda: Drift threshold (`> 0`, default: `50.0`).
    ///   - warningLambda: Optional warning threshold in `(0, lambda]` (default: `0.7 * lambda`).
    ///   - minInstances: Minimum observations before signaling warning/drift (`>= 1`, default: `30`).
    ///   - alpha: Forgetting factor in `(0, 1]` (default: `1.0`).
    /// - Throws: ``SwiftMLError/invalidParameter(_:)`` if any parameter is invalid or non-finite.
    public init(
        delta: Double = 0.005,
        lambda: Double = 50.0,
        warningLambda: Double? = nil,
        minInstances: Int = 30,
        alpha: Double = 1.0
    ) throws {
        let resolvedWarning = warningLambda ?? (0.7 * lambda)
        try Self.validateParameters(
            delta: delta,
            lambda: lambda,
            warningLambda: resolvedWarning,
            minInstances: minInstances,
            alpha: alpha
        )
        self.delta = delta
        self.lambda = lambda
        self.warningLambda = resolvedWarning
        self.minInstances = minInstances
        self.alpha = alpha
        self.observationCount = 0
        self.runningMean = 0.0
        self.cumulativeSum = 0.0
        self.minimumCumulativeSum = 0.0
        self.status = .stable
    }

    private static func validateParameters(
        delta: Double,
        lambda: Double,
        warningLambda: Double,
        minInstances: Int,
        alpha: Double
    ) throws {
        guard delta.isFinite, delta >= 0.0 else {
            throw SwiftMLError.invalidParameter("PageHinkleyDetector delta must be finite and >= 0, got \(delta)")
        }
        guard lambda.isFinite, lambda > 0.0 else {
            throw SwiftMLError.invalidParameter("PageHinkleyDetector lambda must be finite and > 0, got \(lambda)")
        }
        guard warningLambda.isFinite, warningLambda > 0.0, warningLambda <= lambda else {
            throw SwiftMLError.invalidParameter(
                "PageHinkleyDetector warningLambda must be finite and in (0, lambda], got \(warningLambda)"
            )
        }
        guard minInstances >= 1 else {
            throw SwiftMLError.invalidParameter("PageHinkleyDetector minInstances must be >= 1, got \(minInstances)")
        }
        guard alpha.isFinite, alpha > 0.0, alpha <= 1.0 else {
            throw SwiftMLError.invalidParameter("PageHinkleyDetector alpha must be finite and in (0, 1], got \(alpha)")
        }
    }

    private init(validatedPayload p: PersistedPayload, observationCount: Int) throws {
        try Self.validateParameters(
            delta: p.delta,
            lambda: p.lambda,
            warningLambda: p.warningLambda,
            minInstances: p.minInstances,
            alpha: p.alpha
        )
        guard observationCount >= 0 else {
            throw SwiftMLError.invalidParameter(
                "PageHinkleyDetector persisted observationCount must be >= 0, got \(observationCount)"
            )
        }
        guard p.runningMean.isFinite, p.cumulativeSum.isFinite, p.minimumCumulativeSum.isFinite else {
            throw SwiftMLError.invalidParameter(
                "PageHinkleyDetector persisted running statistics must be finite"
            )
        }
        guard p.minimumCumulativeSum <= p.cumulativeSum else {
            throw SwiftMLError.invalidParameter(
                "PageHinkleyDetector persisted minimumCumulativeSum must be <= cumulativeSum"
            )
        }
        self.delta = p.delta
        self.lambda = p.lambda
        self.warningLambda = p.warningLambda
        self.minInstances = p.minInstances
        self.alpha = p.alpha
        self.observationCount = observationCount
        self.runningMean = p.runningMean
        self.cumulativeSum = p.cumulativeSum
        self.minimumCumulativeSum = p.minimumCumulativeSum
        self.status = p.status
    }

    /// Incorporates one finite scalar observation into the Page-Hinkley recurrence.
    ///
    /// - Parameter value: Finite scalar measurement.
    /// - Returns: Updated ``DriftStatus``.
    /// - Throws: ``SwiftMLError/invalidInput(_:)`` if `value` is not finite or statistics overflow,
    ///   or ``SwiftMLError/resourceLimitExceeded(resource:detail:)`` if `observationCount` overflows.
    @discardableResult
    public mutating func update(_ value: Double) throws -> DriftStatus {
        guard value.isFinite else {
            throw SwiftMLError.invalidInput(
                "PageHinkleyDetector value must be finite (NaN and Infinity are not allowed), got \(value)"
            )
        }
        let (nextCount, overflow) = observationCount.addingReportingOverflow(1)
        guard !overflow else {
            throw SwiftMLError.resourceLimitExceeded(
                resource: .inputSize,
                detail: "PageHinkleyDetector observationCount overflowed Int"
            )
        }

        let nextMean = runningMean + (value - runningMean) / Double(nextCount)
        let nextSum = alpha * cumulativeSum + (value - nextMean - delta)
        guard nextMean.isFinite, nextSum.isFinite else {
            throw SwiftMLError.invalidInput("PageHinkleyDetector update overflowed to a non-finite statistic")
        }
        let nextMin = min(minimumCumulativeSum, nextSum)
        let ph = nextSum - nextMin
        guard ph.isFinite else {
            throw SwiftMLError.invalidInput("PageHinkleyDetector statistic overflowed to a non-finite value")
        }

        let nextStatus: DriftStatus
        if nextCount >= minInstances {
            if ph > lambda {
                nextStatus = .drift
            } else if ph > warningLambda {
                nextStatus = .warning
            } else {
                nextStatus = .stable
            }
        } else {
            nextStatus = .stable
        }

        self.observationCount = nextCount
        self.runningMean = nextMean
        self.cumulativeSum = nextSum
        self.minimumCumulativeSum = nextMin
        self.status = nextStatus
        return nextStatus
    }

    /// Clears running mean, cumulative sums, observation count, and status back to initial values.
    public mutating func reset() {
        self.observationCount = 0
        self.runningMean = 0.0
        self.cumulativeSum = 0.0
        self.minimumCumulativeSum = 0.0
        self.status = .stable
    }

    private enum CodingKeys: String, CodingKey {
        case delta, lambda, warningLambda, minInstances, alpha
        case observationCount, runningMean, cumulativeSum, minimumCumulativeSum, status
    }

    /// Encodes the detector state and hyperparameters to a coder.
    ///
    /// - Parameter encoder: Target encoder.
    /// - Throws: Encoding errors.
    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(delta, forKey: .delta)
        try container.encode(lambda, forKey: .lambda)
        try container.encode(warningLambda, forKey: .warningLambda)
        try container.encode(minInstances, forKey: .minInstances)
        try container.encode(alpha, forKey: .alpha)
        try container.encode(observationCount, forKey: .observationCount)
        try container.encode(runningMean, forKey: .runningMean)
        try container.encode(cumulativeSum, forKey: .cumulativeSum)
        try container.encode(minimumCumulativeSum, forKey: .minimumCumulativeSum)
        try container.encode(status, forKey: .status)
    }

    /// Decodes and validates a ``PageHinkleyDetector`` from a coder.
    ///
    /// - Parameter decoder: Source decoder.
    /// - Throws: ``SwiftMLError/invalidParameter(_:)`` if parameters or statistics are invalid.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let payload = PersistedPayload(
            delta: try container.decode(Double.self, forKey: .delta),
            lambda: try container.decode(Double.self, forKey: .lambda),
            warningLambda: try container.decode(Double.self, forKey: .warningLambda),
            minInstances: try container.decode(Int.self, forKey: .minInstances),
            alpha: try container.decode(Double.self, forKey: .alpha),
            runningMean: try container.decode(Double.self, forKey: .runningMean),
            cumulativeSum: try container.decode(Double.self, forKey: .cumulativeSum),
            minimumCumulativeSum: try container.decode(Double.self, forKey: .minimumCumulativeSum),
            status: try container.decode(DriftStatus.self, forKey: .status)
        )
        let count = try container.decode(Int.self, forKey: .observationCount)
        try self.init(validatedPayload: payload, observationCount: count)
    }

    package func encodeEnvelopeData() throws -> Data {
        let envelope = OnlineModelStateEnvelope(
            modelKind: Self.modelKind,
            featureCount: 0,
            observationCount: observationCount,
            payload: PersistedPayload(
                delta: delta,
                lambda: lambda,
                warningLambda: warningLambda,
                minInstances: minInstances,
                alpha: alpha,
                runningMean: runningMean,
                cumulativeSum: cumulativeSum,
                minimumCumulativeSum: minimumCumulativeSum,
                status: status
            )
        )
        return try OnlineModelStateEnvelope.encodeData(envelope)
    }

    package static func decodeEnvelopeData(_ data: Data) throws -> PageHinkleyDetector {
        let envelope = try OnlineModelStateEnvelope<PersistedPayload>.decodeData(
            data,
            expectedModelKind: Self.modelKind
        )
        return try PageHinkleyDetector(
            validatedPayload: envelope.payload,
            observationCount: envelope.observationCount
        )
    }

    /// Saves this detector's versioned state envelope atomically to `url`.
    ///
    /// - Parameter url: Destination file URL.
    /// - Throws: Encoding or I/O errors.
    public func save(to url: URL) async throws {
        let envelope = OnlineModelStateEnvelope(
            modelKind: Self.modelKind,
            featureCount: 0,
            observationCount: observationCount,
            payload: PersistedPayload(
                delta: delta,
                lambda: lambda,
                warningLambda: warningLambda,
                minInstances: minInstances,
                alpha: alpha,
                runningMean: runningMean,
                cumulativeSum: cumulativeSum,
                minimumCumulativeSum: minimumCumulativeSum,
                status: status
            )
        )
        try OnlineModelStateEnvelope.save(envelope, to: url)
    }

    /// Loads and validates a ``PageHinkleyDetector`` from `url`.
    ///
    /// - Parameter url: Source file URL written by ``save(to:)``.
    /// - Returns: Validated detector ready to continue monitoring without resetting.
    /// - Throws: ``SwiftMLError/unsupportedFormat(_:)`` or ``SwiftMLError/invalidParameter(_:)``.
    public static func load(from url: URL) async throws -> PageHinkleyDetector {
        let envelope = try OnlineModelStateEnvelope<PersistedPayload>.load(
            from: url,
            expectedModelKind: Self.modelKind
        )
        return try PageHinkleyDetector(
            validatedPayload: envelope.payload,
            observationCount: envelope.observationCount
        )
    }
}
