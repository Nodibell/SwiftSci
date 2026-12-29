import Foundation
import SwiftDataFrame

/// Streaming z-score standardizer powered by Welford's online algorithm and Chan's parallel merge.
///
/// Updates running means and sums of squared deviations (`M2`) one observation at a time in
/// `O(d)` time and `O(d)` memory with zero floating-point catastrophic cancellation.
/// Matches ``StandardScaler``'s strict non-finite input policy (rejecting `NaN` and `±Infinity`
/// with ``SwiftMLError/invalidInput(_:)``) and constant-variance scale floor (`< 1e-12 -> 1.0`).
public struct OnlineStandardScaler: IncrementalFittable, Persistable, Sendable, Equatable {
    /// A single dense feature row accepted by ``update(_:)``.
    public typealias Observation = [Double]

    private static let modelKind = "online_standard_scaler_v1"
    private static let constantStdFloor = 1e-12

    private struct PersistedPayload: Codable, Sendable, Equatable {
        let means: [Double]
        let m2: [Double]
    }

    /// Number of input features tracked (`0` until the first observation when initialized dynamically).
    public private(set) var featureCount: Int

    /// Total number of observations successfully incorporated.
    public private(set) var observationCount: Int

    /// Current running mean for each feature.
    public private(set) var means: [Double]

    private var m2: [Double]

    /// Population variance (`M2 / n`) for each feature, or empty when no observations have been seen.
    public var variances: [Double] {
        guard observationCount > 0 else { return [] }
        let n = Double(observationCount)
        return m2.map { max(0.0, $0 / n) }
    }

    /// Effective population standard deviation for each feature, or empty before the first observation.
    ///
    /// Features with standard deviation below `1e-12` (including single-observation streams) report
    /// `1.0` to match ``StandardScaler`` and prevent division by zero.
    public var standardDeviations: [Double] {
        guard observationCount > 0 else { return [] }
        let n = Double(observationCount)
        return m2.map { sumSq in
            let sd = max(0.0, sumSq / n).squareRoot()
            return sd < Self.constantStdFloor ? 1.0 : sd
        }
    }

    /// Creates an empty ``OnlineStandardScaler``.
    ///
    /// - Parameter featureCount: Optional fixed feature width. Pass `nil` to lock onto the width
    ///   of the first observation passed to ``update(_:)``.
    /// - Throws: ``SwiftMLError/invalidParameter(_:)`` if `featureCount` is provided and `<= 0`.
    public init(featureCount: Int? = nil) throws {
        if let featureCount {
            guard featureCount > 0 else {
                throw SwiftMLError.invalidParameter("OnlineStandardScaler featureCount must be > 0, got \(featureCount)")
            }
            self.featureCount = featureCount
        } else {
            self.featureCount = 0
        }
        self.observationCount = 0
        self.means = []
        self.m2 = []
    }

    private init(validatedEnvelope envelope: OnlineModelStateEnvelope<PersistedPayload>) throws {
        let count = envelope.featureCount
        let n = envelope.observationCount
        let loadedMeans = envelope.payload.means
        let loadedM2 = envelope.payload.m2

        if n == 0 {
            guard loadedMeans.isEmpty, loadedM2.isEmpty else {
                throw SwiftMLError.invalidParameter(
                    "OnlineStandardScaler: persisted state with observationCount 0 must have empty means and m2"
                )
            }
        } else {
            guard count > 0 else {
                throw SwiftMLError.invalidParameter(
                    "OnlineStandardScaler: persisted featureCount must be > 0 when observationCount > 0"
                )
            }
            guard loadedMeans.count == count, loadedM2.count == count else {
                throw SwiftMLError.invalidParameter(
                    "OnlineStandardScaler: persisted statistics length does not match featureCount \(count)"
                )
            }
            guard loadedMeans.allSatisfy(\.isFinite), loadedM2.allSatisfy({ $0.isFinite && $0 >= 0.0 }) else {
                throw SwiftMLError.invalidParameter(
                    "OnlineStandardScaler: persisted means must be finite and m2 values must be finite and >= 0"
                )
            }
        }

        self.featureCount = count
        self.observationCount = n
        self.means = loadedMeans
        self.m2 = loadedM2
    }

    /// Incorporates a single finite observation using Welford's online update.
    ///
    /// - Parameter observation: Feature vector matching ``featureCount`` (or establishing it on the first call).
    /// - Throws: ``SwiftMLError/emptyInput``, ``SwiftMLError/dimensionMismatch(expected:got:)``,
    ///   ``SwiftMLError/invalidInput(_:)``, or ``SwiftMLError/resourceLimitExceeded(resource:detail:)``
    ///   without mutating any internal state.
    public mutating func update(_ observation: [Double]) throws {
        guard !observation.isEmpty else {
            throw SwiftMLError.emptyInput
        }
        guard observation.allSatisfy(\.isFinite) else {
            throw SwiftMLError.invalidInput(
                "OnlineStandardScaler observation must contain only finite values (NaN and Infinity are not allowed)"
            )
        }
        if featureCount == 0 {
            // Lock feature width only after all validation succeeds.
        } else if observation.count != featureCount {
            throw SwiftMLError.dimensionMismatch(expected: featureCount, got: observation.count)
        }
        let (nextCount, countOverflow) = observationCount.addingReportingOverflow(1)
        guard !countOverflow else {
            throw SwiftMLError.resourceLimitExceeded(
                resource: .inputSize,
                detail: "OnlineStandardScaler observationCount overflowed Int"
            )
        }

        let width = observation.count
        var nextMeans = observationCount == 0 ? [Double](repeating: 0.0, count: width) : means
        var nextM2 = observationCount == 0 ? [Double](repeating: 0.0, count: width) : m2
        let n = Double(nextCount)

        for j in 0..<width {
            let x = observation[j]
            if observationCount == 0 {
                nextMeans[j] = x
                nextM2[j] = 0.0
            } else {
                let delta = x - nextMeans[j]
                let updatedMean = nextMeans[j] + delta / n
                let delta2 = x - updatedMean
                let updatedM2 = max(0.0, nextM2[j] + delta * delta2)
                guard updatedMean.isFinite, updatedM2.isFinite else {
                    throw SwiftMLError.invalidInput(
                        "OnlineStandardScaler update overflowed to a non-finite statistic at feature \(j)"
                    )
                }
                nextMeans[j] = updatedMean
                nextM2[j] = updatedM2
            }
        }

        self.featureCount = width
        self.observationCount = nextCount
        self.means = nextMeans
        self.m2 = nextM2
    }

    /// Merges statistics from another ``OnlineStandardScaler`` using Chan's parallel formula.
    ///
    /// - Parameter other: Another scaler tracking the same feature space.
    /// - Throws: ``SwiftMLError/dimensionMismatch(expected:got:)``,
    ///   ``SwiftMLError/resourceLimitExceeded(resource:detail:)``, or ``SwiftMLError/invalidInput(_:)``
    ///   without mutating `self`.
    public mutating func merge(_ other: OnlineStandardScaler) throws {
        guard other.observationCount > 0 else {
            if featureCount == 0, other.featureCount > 0 {
                featureCount = other.featureCount
            } else if featureCount > 0, other.featureCount > 0, featureCount != other.featureCount {
                throw SwiftMLError.dimensionMismatch(expected: featureCount, got: other.featureCount)
            }
            return
        }
        if observationCount == 0 {
            if featureCount > 0, featureCount != other.featureCount {
                throw SwiftMLError.dimensionMismatch(expected: featureCount, got: other.featureCount)
            }
            self = other
            return
        }
        guard featureCount == other.featureCount else {
            throw SwiftMLError.dimensionMismatch(expected: featureCount, got: other.featureCount)
        }
        let (totalCount, overflow) = observationCount.addingReportingOverflow(other.observationCount)
        guard !overflow else {
            throw SwiftMLError.resourceLimitExceeded(
                resource: .inputSize,
                detail: "OnlineStandardScaler merge observationCount overflowed Int"
            )
        }

        let nA = Double(observationCount)
        let nB = Double(other.observationCount)
        let nTotal = Double(totalCount)
        let weightAB = (nA * nB) / nTotal
        var nextMeans = [Double](repeating: 0.0, count: featureCount)
        var nextM2 = [Double](repeating: 0.0, count: featureCount)

        for j in 0..<featureCount {
            let delta = other.means[j] - means[j]
            let mergedMean = means[j] + delta * (nB / nTotal)
            let mergedM2 = max(0.0, m2[j] + other.m2[j] + delta * delta * weightAB)
            guard mergedMean.isFinite, mergedM2.isFinite else {
                throw SwiftMLError.invalidInput(
                    "OnlineStandardScaler merge overflowed to a non-finite statistic at feature \(j)"
                )
            }
            nextMeans[j] = mergedMean
            nextM2[j] = mergedM2
        }

        self.observationCount = totalCount
        self.means = nextMeans
        self.m2 = nextM2
    }

    /// Standardizes a single feature vector using current running statistics.
    ///
    /// - Parameter vector: Feature vector matching ``featureCount``.
    /// - Returns: Standardized feature vector `(x - mean) / std`.
    /// - Throws: ``SwiftMLError/modelNotFitted``, ``SwiftMLError/dimensionMismatch(expected:got:)``,
    ///   or ``SwiftMLError/invalidInput(_:)``.
    public func transform(_ vector: [Double]) throws -> [Double] {
        guard observationCount > 0 else {
            throw SwiftMLError.modelNotFitted
        }
        guard vector.count == featureCount else {
            throw SwiftMLError.dimensionMismatch(expected: featureCount, got: vector.count)
        }
        guard vector.allSatisfy(\.isFinite) else {
            throw SwiftMLError.invalidInput(
                "OnlineStandardScaler input must contain only finite values (NaN and Infinity are not allowed)"
            )
        }
        let stds = standardDeviations
        var out = [Double](repeating: 0.0, count: featureCount)
        for j in 0..<featureCount {
            out[j] = (vector[j] - means[j]) / stds[j]
        }
        return out
    }

    /// Standardizes a batch of feature rows using current running statistics.
    ///
    /// - Parameter matrix: Row-major feature matrix.
    /// - Returns: Standardized row-major feature matrix.
    /// - Throws: ``SwiftMLError/modelNotFitted``, ``SwiftMLError/dimensionMismatch(expected:got:)``,
    ///   or ``SwiftMLError/invalidInput(_:)``.
    public func transform(_ matrix: [[Double]]) throws -> [[Double]] {
        guard observationCount > 0 else {
            throw SwiftMLError.modelNotFitted
        }
        return try matrix.map { try transform($0) }
    }

    /// Maps a standardized vector back to the original feature scale.
    ///
    /// - Parameter vector: Standardized feature vector matching ``featureCount``.
    /// - Returns: Original-scale feature vector `z * std + mean`.
    /// - Throws: ``SwiftMLError/modelNotFitted``, ``SwiftMLError/dimensionMismatch(expected:got:)``,
    ///   or ``SwiftMLError/invalidInput(_:)``.
    public func inverseTransform(_ vector: [Double]) throws -> [Double] {
        guard observationCount > 0 else {
            throw SwiftMLError.modelNotFitted
        }
        guard vector.count == featureCount else {
            throw SwiftMLError.dimensionMismatch(expected: featureCount, got: vector.count)
        }
        guard vector.allSatisfy(\.isFinite) else {
            throw SwiftMLError.invalidInput(
                "OnlineStandardScaler input must contain only finite values (NaN and Infinity are not allowed)"
            )
        }
        let stds = standardDeviations
        var out = [Double](repeating: 0.0, count: featureCount)
        for j in 0..<featureCount {
            out[j] = vector[j] * stds[j] + means[j]
        }
        return out
    }

    package func encodeEnvelopeData() throws -> Data {
        let envelope = OnlineModelStateEnvelope(
            modelKind: Self.modelKind,
            featureCount: featureCount,
            observationCount: observationCount,
            payload: PersistedPayload(means: means, m2: m2)
        )
        return try OnlineModelStateEnvelope.encodeData(envelope)
    }

    package static func decodeEnvelopeData(_ data: Data) throws -> OnlineStandardScaler {
        let envelope = try OnlineModelStateEnvelope<PersistedPayload>.decodeData(
            data,
            expectedModelKind: Self.modelKind
        )
        return try OnlineStandardScaler(validatedEnvelope: envelope)
    }

    /// Saves this scaler's versioned state envelope atomically to `url`.
    ///
    /// - Parameter url: Destination file URL.
    /// - Throws: Encoding or I/O errors.
    public func save(to url: URL) async throws {
        let envelope = OnlineModelStateEnvelope(
            modelKind: Self.modelKind,
            featureCount: featureCount,
            observationCount: observationCount,
            payload: PersistedPayload(means: means, m2: m2)
        )
        try OnlineModelStateEnvelope.save(envelope, to: url)
    }

    /// Restores and validates an ``OnlineStandardScaler`` from `url`.
    ///
    /// - Parameter url: Source file URL written by ``save(to:)``.
    /// - Returns: Validated scaler ready to continue updating or transforming.
    /// - Throws: ``SwiftMLError/unsupportedFormat(_:)`` or ``SwiftMLError/invalidParameter(_:)``.
    public static func load(from url: URL) async throws -> OnlineStandardScaler {
        let envelope = try OnlineModelStateEnvelope<PersistedPayload>.load(
            from: url,
            expectedModelKind: Self.modelKind
        )
        return try OnlineStandardScaler(validatedEnvelope: envelope)
    }
}
