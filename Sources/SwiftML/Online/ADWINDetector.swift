import Foundation
import SwiftDataFrame

/// Adaptive Windowing (ADWIN) drift detector backed by an exponential histogram.
///
/// Tracks scalar error streams in `O(M log W)` memory using variance-aware Bernstein cut bounds
/// (Bifet & Gavaldà, 2007). When drift is confirmed, obsolete tail buckets are trimmed from the
/// adaptive window and ``status`` becomes ``DriftStatus/drift``; the detector **never** calls
/// ``reset()`` automatically so callers retain full control over recovery and telemetry.
public struct ADWINDetector: DriftDetector, Persistable, Sendable, Equatable {
    private static let modelKind = "adwin_detector_v1"

    private struct Bucket: Codable, Sendable, Equatable {
        var total: Double
        var variance: Double
        var width: Int
    }

    private struct PersistedPayload: Codable, Sendable, Equatable {
        let delta: Double
        let warningDelta: Double?
        let maxBuckets: Int
        let clock: Int
        let minWindowLength: Int
        let minSubWindowLength: Int
        let buckets: [[Bucket]]
        let status: DriftStatus
    }

    /// Confidence parameter controlling false-positive drift rate (`0 < delta < 1`).
    public let delta: Double

    /// Optional looser confidence parameter (`delta < warningDelta < 1`) used to emit ``DriftStatus/warning``.
    public let warningDelta: Double?

    /// Maximum number of buckets retained per exponential-histogram level (`>= 2`).
    public let maxBuckets: Int

    /// Number of observations between drift-cut checks (`>= 1`).
    public let clock: Int

    /// Minimum total window length required before checking cuts (`>= 2`).
    public let minWindowLength: Int

    /// Minimum length required on each side of a candidate split (`>= 1`).
    public let minSubWindowLength: Int

    /// Total scalar observations processed since initialization or the last ``reset()``.
    public private(set) var observationCount: Int

    /// Most recently emitted drift status.
    public private(set) var status: DriftStatus

    /// Current number of observations retained inside the adaptive window.
    public private(set) var windowWidth: Int

    private var totalSum: Double
    private var totalVariance: Double
    private var buckets: [[Bucket]] // buckets[level], ordered oldest-first within each level

    /// Mean of observations currently retained in the adaptive window (`0.0` when empty).
    public var windowMean: Double {
        guard windowWidth > 0 else { return 0.0 }
        return totalSum / Double(windowWidth)
    }

    /// Population variance of observations currently retained in the adaptive window (`0.0` when empty).
    public var windowVariance: Double {
        guard windowWidth > 0 else { return 0.0 }
        return max(0.0, totalVariance / Double(windowWidth))
    }

    /// Creates an ``ADWINDetector`` with validated parameters.
    ///
    /// - Parameters:
    ///   - delta: Drift confidence parameter in `(0, 1)` (default: `0.002`).
    ///   - warningDelta: Optional warning confidence in `(delta, 1)` (default: `nil`).
    ///   - maxBuckets: Maximum buckets per exponential-histogram level (`>= 2`, default: `5`).
    ///   - clock: Cut-check interval in observations (`>= 1`, default: `32`).
    ///   - minWindowLength: Minimum total window width before checking cuts (`>= 2`, default: `10`).
    ///   - minSubWindowLength: Minimum width of each candidate sub-window (`>= 1`, default: `5`).
    /// - Throws: ``SwiftMLError/invalidParameter(_:)`` if any parameter is out of range or non-finite.
    public init(
        delta: Double = 0.002,
        warningDelta: Double? = nil,
        maxBuckets: Int = 5,
        clock: Int = 32,
        minWindowLength: Int = 10,
        minSubWindowLength: Int = 5
    ) throws {
        try Self.validateParameters(
            delta: delta,
            warningDelta: warningDelta,
            maxBuckets: maxBuckets,
            clock: clock,
            minWindowLength: minWindowLength,
            minSubWindowLength: minSubWindowLength
        )
        self.delta = delta
        self.warningDelta = warningDelta
        self.maxBuckets = maxBuckets
        self.clock = clock
        self.minWindowLength = minWindowLength
        self.minSubWindowLength = minSubWindowLength
        self.observationCount = 0
        self.status = .stable
        self.windowWidth = 0
        self.totalSum = 0.0
        self.totalVariance = 0.0
        self.buckets = []
    }

    private static func validateParameters(
        delta: Double,
        warningDelta: Double?,
        maxBuckets: Int,
        clock: Int,
        minWindowLength: Int,
        minSubWindowLength: Int
    ) throws {
        guard delta.isFinite, delta > 0.0, delta < 1.0 else {
            throw SwiftMLError.invalidParameter("ADWINDetector delta must be finite and in (0, 1), got \(delta)")
        }
        if let warningDelta {
            guard warningDelta.isFinite, warningDelta > delta, warningDelta < 1.0 else {
                throw SwiftMLError.invalidParameter(
                    "ADWINDetector warningDelta must be finite and in (delta, 1), got \(warningDelta)"
                )
            }
        }
        guard maxBuckets >= 2 else {
            throw SwiftMLError.invalidParameter("ADWINDetector maxBuckets must be >= 2, got \(maxBuckets)")
        }
        guard clock >= 1 else {
            throw SwiftMLError.invalidParameter("ADWINDetector clock must be >= 1, got \(clock)")
        }
        guard minWindowLength >= 2 else {
            throw SwiftMLError.invalidParameter("ADWINDetector minWindowLength must be >= 2, got \(minWindowLength)")
        }
        guard minSubWindowLength >= 1 else {
            throw SwiftMLError.invalidParameter("ADWINDetector minSubWindowLength must be >= 1, got \(minSubWindowLength)")
        }
    }

    /// Incorporates one finite scalar error value into the adaptive window.
    ///
    /// - Parameter value: Finite scalar measurement.
    /// - Returns: Updated ``DriftStatus``.
    /// - Throws: ``SwiftMLError/invalidInput(_:)`` if `value` is `NaN` or `±Infinity`, or
    ///   ``SwiftMLError/resourceLimitExceeded(resource:detail:)`` if `observationCount` overflows.
    @discardableResult
    public mutating func update(_ value: Double) throws -> DriftStatus {
        guard value.isFinite else {
            throw SwiftMLError.invalidInput(
                "ADWINDetector value must be finite (NaN and Infinity are not allowed), got \(value)"
            )
        }
        let (nextObsCount, overflow) = observationCount.addingReportingOverflow(1)
        guard !overflow else {
            throw SwiftMLError.resourceLimitExceeded(
                resource: .inputSize,
                detail: "ADWINDetector observationCount overflowed Int"
            )
        }

        // Work on a local copy so failed arithmetic never partially mutates self.
        var next = self
        next.observationCount = nextObsCount
        try next.insertBucket(total: value, variance: 0.0, width: 1)
        next.compressBuckets()

        if nextObsCount % clock == 0, next.windowWidth >= minWindowLength {
            var drifted = false
            while next.windowWidth >= minWindowLength, next.hasSignificantCut(delta: delta) {
                drifted = true
                next.dropOldestBucket()
                next.recomputeTotals()
            }
            if drifted {
                next.status = .drift
            } else if let warningDelta, next.hasSignificantCut(delta: warningDelta) {
                next.status = .warning
            } else {
                next.status = .stable
            }
        } else {
            next.status = .stable
        }

        self = next
        return status
    }

    /// Clears all histogram buckets and resets ``observationCount``, ``windowWidth``, and ``status``.
    public mutating func reset() {
        self.observationCount = 0
        self.status = .stable
        self.windowWidth = 0
        self.totalSum = 0.0
        self.totalVariance = 0.0
        self.buckets = []
    }

    private mutating func insertBucket(total: Double, variance: Double, width: Int) throws {
        if buckets.isEmpty {
            buckets.append([])
        }
        buckets[0].append(Bucket(total: total, variance: variance, width: width))
        let merged = Self.mergeStatistics(
            totalA: totalSum, varianceA: totalVariance, widthA: windowWidth,
            totalB: total, varianceB: variance, widthB: width
        )
        guard merged.total.isFinite, merged.variance.isFinite else {
            throw SwiftMLError.invalidInput("ADWINDetector statistics overflowed to a non-finite value")
        }
        self.totalSum = merged.total
        self.totalVariance = merged.variance
        self.windowWidth += width
    }

    private mutating func compressBuckets() {
        var level = 0
        while level < buckets.count {
            if buckets[level].count > maxBuckets {
                let oldest = buckets[level].removeFirst()
                let secondOldest = buckets[level].removeFirst()
                let mergedStats = Self.mergeStatistics(
                    totalA: oldest.total, varianceA: oldest.variance, widthA: oldest.width,
                    totalB: secondOldest.total, varianceB: secondOldest.variance, widthB: secondOldest.width
                )
                let merged = Bucket(
                    total: mergedStats.total,
                    variance: mergedStats.variance,
                    width: oldest.width + secondOldest.width
                )
                if level + 1 >= buckets.count {
                    buckets.append([])
                }
                buckets[level + 1].append(merged)
            }
            level += 1
        }
    }

    private mutating func dropOldestBucket() {
        for level in stride(from: buckets.count - 1, through: 0, by: -1) {
            if !buckets[level].isEmpty {
                buckets[level].removeFirst()
                break
            }
        }
        while let last = buckets.last, last.isEmpty {
            buckets.removeLast()
        }
    }

    private mutating func recomputeTotals() {
        var width = 0
        var sum = 0.0
        var variance = 0.0
        for level in stride(from: buckets.count - 1, through: 0, by: -1) {
            for bucket in buckets[level] {
                let merged = Self.mergeStatistics(
                    totalA: sum, varianceA: variance, widthA: width,
                    totalB: bucket.total, varianceB: bucket.variance, widthB: bucket.width
                )
                width += bucket.width
                sum = merged.total
                variance = merged.variance
            }
        }
        self.windowWidth = width
        self.totalSum = sum
        self.totalVariance = variance
    }

    private func hasSignificantCut(delta activeDelta: Double) -> Bool {
        let w = windowWidth
        guard w >= minWindowLength else { return false }
        let popVariance = max(0.0, totalVariance / Double(w))
        var n0 = 0
        var n1 = w
        var sum0 = 0.0
        var sum1 = totalSum

        for level in stride(from: buckets.count - 1, through: 0, by: -1) {
            for bucket in buckets[level] {
                n0 += bucket.width
                n1 -= bucket.width
                sum0 += bucket.total
                sum1 -= bucket.total
                if n0 >= minSubWindowLength && n1 >= minSubWindowLength {
                    let mean0 = sum0 / Double(n0)
                    let mean1 = sum1 / Double(n1)
                    let bound = Self.cutBound(
                        n0: n0,
                        n1: n1,
                        windowWidth: w,
                        variance: popVariance,
                        delta: activeDelta
                    )
                    if abs(mean0 - mean1) >= bound {
                        return true
                    }
                }
            }
        }
        return false
    }

    private static func cutBound(
        n0: Int,
        n1: Int,
        windowWidth: Int,
        variance: Double,
        delta: Double
    ) -> Double {
        let dn0 = Double(n0)
        let dn1 = Double(n1)
        let m = 1.0 / (1.0 / dn0 + 1.0 / dn1)
        let deltaPrime = delta / max(1.0, log(Double(windowWidth)))
        let lnTerm = log(2.0 / deltaPrime)
        let varianceTerm = (2.0 / m) * max(0.0, variance) * lnTerm
        let rangeTerm = (2.0 / (3.0 * m)) * lnTerm
        return varianceTerm.squareRoot() + rangeTerm
    }

    private static func mergeStatistics(
        totalA: Double,
        varianceA: Double,
        widthA: Int,
        totalB: Double,
        varianceB: Double,
        widthB: Int
    ) -> (total: Double, variance: Double) {
        if widthA == 0 { return (totalB, max(0.0, varianceB)) }
        if widthB == 0 { return (totalA, max(0.0, varianceA)) }
        let dA = Double(widthA)
        let dB = Double(widthB)
        let meanA = totalA / dA
        let meanB = totalB / dB
        let diff = meanB - meanA
        let mergedVariance = max(0.0, varianceA + varianceB + diff * diff * (dA * dB) / (dA + dB))
        return (totalA + totalB, mergedVariance)
    }

    private enum CodingKeys: String, CodingKey {
        case delta, warningDelta, maxBuckets, clock, minWindowLength, minSubWindowLength
        case observationCount, status, buckets
    }

    /// Encodes the detector state and hyperparameters to a coder.
    ///
    /// - Parameter encoder: Target encoder.
    /// - Throws: Encoding errors.
    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(delta, forKey: .delta)
        try container.encodeIfPresent(warningDelta, forKey: .warningDelta)
        try container.encode(maxBuckets, forKey: .maxBuckets)
        try container.encode(clock, forKey: .clock)
        try container.encode(minWindowLength, forKey: .minWindowLength)
        try container.encode(minSubWindowLength, forKey: .minSubWindowLength)
        try container.encode(observationCount, forKey: .observationCount)
        try container.encode(status, forKey: .status)
        try container.encode(buckets, forKey: .buckets)
    }

    /// Decodes and validates an ``ADWINDetector`` from a coder.
    ///
    /// - Parameter decoder: Source decoder.
    /// - Throws: ``SwiftMLError/invalidParameter(_:)`` if parameters or buckets are malformed.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let delta = try container.decode(Double.self, forKey: .delta)
        let warningDelta = try container.decodeIfPresent(Double.self, forKey: .warningDelta)
        let maxBuckets = try container.decode(Int.self, forKey: .maxBuckets)
        let clock = try container.decode(Int.self, forKey: .clock)
        let minWindowLength = try container.decode(Int.self, forKey: .minWindowLength)
        let minSubWindowLength = try container.decode(Int.self, forKey: .minSubWindowLength)
        let obsCount = try container.decode(Int.self, forKey: .observationCount)
        let status = try container.decode(DriftStatus.self, forKey: .status)
        let buckets = try container.decode([[Bucket]].self, forKey: .buckets)
        try self.init(
            delta: delta,
            warningDelta: warningDelta,
            maxBuckets: maxBuckets,
            clock: clock,
            minWindowLength: minWindowLength,
            minSubWindowLength: minSubWindowLength,
            observationCount: obsCount,
            status: status,
            buckets: buckets
        )
    }

    private init(
        delta: Double,
        warningDelta: Double?,
        maxBuckets: Int,
        clock: Int,
        minWindowLength: Int,
        minSubWindowLength: Int,
        observationCount: Int,
        status: DriftStatus,
        buckets: [[Bucket]]
    ) throws {
        try Self.validateParameters(
            delta: delta,
            warningDelta: warningDelta,
            maxBuckets: maxBuckets,
            clock: clock,
            minWindowLength: minWindowLength,
            minSubWindowLength: minSubWindowLength
        )
        guard observationCount >= 0 else {
            throw SwiftMLError.invalidParameter(
                "ADWINDetector persisted observationCount must be >= 0, got \(observationCount)"
            )
        }
        var totalWidth = 0
        for (level, row) in buckets.enumerated() {
            guard level < Int.bitWidth - 1 else {
                throw SwiftMLError.invalidParameter("ADWINDetector persisted bucket level \(level) overflows Int width")
            }
            let expectedWidth = 1 << level
            guard row.count <= maxBuckets else {
                throw SwiftMLError.invalidParameter(
                    "ADWINDetector persisted level \(level) has \(row.count) buckets, exceeding maxBuckets \(maxBuckets)"
                )
            }
            for bucket in row {
                guard bucket.width == expectedWidth else {
                    throw SwiftMLError.invalidParameter(
                        "ADWINDetector persisted bucket width \(bucket.width) does not match level \(level) expected \(expectedWidth)"
                    )
                }
                guard bucket.total.isFinite, bucket.variance.isFinite, bucket.variance >= 0.0 else {
                    throw SwiftMLError.invalidParameter(
                        "ADWINDetector persisted bucket statistics must be finite with non-negative variance"
                    )
                }
                let (nextWidth, overflow) = totalWidth.addingReportingOverflow(bucket.width)
                guard !overflow else {
                    throw SwiftMLError.invalidParameter("ADWINDetector persisted windowWidth overflows Int")
                }
                totalWidth = nextWidth
            }
        }
        guard totalWidth <= observationCount else {
            throw SwiftMLError.invalidParameter(
                "ADWINDetector persisted windowWidth \(totalWidth) exceeds observationCount \(observationCount)"
            )
        }

        self.delta = delta
        self.warningDelta = warningDelta
        self.maxBuckets = maxBuckets
        self.clock = clock
        self.minWindowLength = minWindowLength
        self.minSubWindowLength = minSubWindowLength
        self.observationCount = observationCount
        self.status = status
        self.buckets = buckets
        self.windowWidth = 0
        self.totalSum = 0.0
        self.totalVariance = 0.0
        self.recomputeTotals()
    }

    package func encodeEnvelopeData() throws -> Data {
        let envelope = OnlineModelStateEnvelope(
            modelKind: Self.modelKind,
            featureCount: 0,
            observationCount: observationCount,
            payload: PersistedPayload(
                delta: delta,
                warningDelta: warningDelta,
                maxBuckets: maxBuckets,
                clock: clock,
                minWindowLength: minWindowLength,
                minSubWindowLength: minSubWindowLength,
                buckets: buckets,
                status: status
            )
        )
        return try OnlineModelStateEnvelope.encodeData(envelope)
    }

    package static func decodeEnvelopeData(_ data: Data) throws -> ADWINDetector {
        let envelope = try OnlineModelStateEnvelope<PersistedPayload>.decodeData(
            data,
            expectedModelKind: Self.modelKind
        )
        let p = envelope.payload
        return try ADWINDetector(
            delta: p.delta,
            warningDelta: p.warningDelta,
            maxBuckets: p.maxBuckets,
            clock: p.clock,
            minWindowLength: p.minWindowLength,
            minSubWindowLength: p.minSubWindowLength,
            observationCount: envelope.observationCount,
            status: p.status,
            buckets: p.buckets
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
                warningDelta: warningDelta,
                maxBuckets: maxBuckets,
                clock: clock,
                minWindowLength: minWindowLength,
                minSubWindowLength: minSubWindowLength,
                buckets: buckets,
                status: status
            )
        )
        try OnlineModelStateEnvelope.save(envelope, to: url)
    }

    /// Loads and validates an ``ADWINDetector`` from `url`.
    ///
    /// - Parameter url: Source file URL written by ``save(to:)``.
    /// - Returns: Validated detector ready to continue monitoring without resetting.
    /// - Throws: ``SwiftMLError/unsupportedFormat(_:)`` or ``SwiftMLError/invalidParameter(_:)``.
    public static func load(from url: URL) async throws -> ADWINDetector {
        let envelope = try OnlineModelStateEnvelope<PersistedPayload>.load(
            from: url,
            expectedModelKind: Self.modelKind
        )
        let p = envelope.payload
        return try ADWINDetector(
            delta: p.delta,
            warningDelta: p.warningDelta,
            maxBuckets: p.maxBuckets,
            clock: p.clock,
            minWindowLength: p.minWindowLength,
            minSubWindowLength: p.minSubWindowLength,
            observationCount: envelope.observationCount,
            status: p.status,
            buckets: p.buckets
        )
    }
}
