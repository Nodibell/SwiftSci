import Foundation

/// A model that updates its learned state incrementally from individual observations.
///
/// Value-type learners (`struct`) implement ``update(_:)`` as a synchronous `mutating` method
/// for zero-overhead tight loops. Reference or actor learners may provide an actor-isolated
/// `async` wrapper or be hosted inside an adaptation session actor.
///
/// Contextual bandits (planned for `4.2.0`) intentionally do not conform to this protocol because
/// their interaction loop is `(context) -> action -> reward` rather than passive observation updates.
public protocol IncrementalFittable: Sendable {
    /// A single labeled or unlabeled observation accepted by ``update(_:)``.
    associatedtype Observation: Sendable

    /// Total number of observations successfully incorporated into the model state.
    ///
    /// Implementations must leave this count unchanged if ``update(_:)`` throws.
    var observationCount: Int { get }

    /// Incorporates a single observation into the model state transactionally.
    ///
    /// Non-finite numeric inputs (`NaN`, `±Infinity`) must be rejected with
    /// ``SwiftMLError/invalidInput(_:)`` before mutating any internal state.
    ///
    /// - Parameter observation: Single input observation.
    /// - Throws: ``SwiftMLError/invalidInput(_:)``, ``SwiftMLError/dimensionMismatch(expected:got:)``,
    ///   or a domain-specific error without partially mutating model state.
    mutating func update(_ observation: Observation) throws
}

public extension IncrementalFittable {
    /// Updates the model sequentially over a synchronous sequence of observations.
    ///
    /// If an element fails validation, updating stops immediately; ``observationCount`` reflects
    /// the observations incorporated before the failing element.
    ///
    /// - Parameter observations: Sequence of observations to incorporate in order.
    /// - Throws: Any error thrown by ``update(_:)``.
    mutating func update<S: Sequence>(contentsOf observations: S) throws where S.Element == Observation {
        for observation in observations {
            try update(observation)
        }
    }

    /// Updates the model over a sequence of observations, checking cooperative task
    /// cancellation between observations.
    ///
    /// Cancellation mid-sequence stops after the last completed observation;
    /// ``observationCount`` reflects exact progress.
    ///
    /// - Parameter observations: Sequence of observations to incorporate in order.
    /// - Throws: `CancellationError` if the current task is cancelled, or any error thrown by ``update(_:)``.
    mutating func updateBatch<S: Sequence>(_ observations: S) async throws where S.Element == Observation {
        for observation in observations {
            try Task.checkCancellation()
            try update(observation)
        }
    }
}

/// Versioned, self-describing persistence envelope for `4.1.0` online models and drift detectors.
///
/// Wraps model-specific payloads with schema version, stable model identifier, expected feature
/// width, observation count, and optional PRNG state so ``Persistable/load(from:)`` can reject
/// incompatible or tampered checkpoints before constructing a live instance.
public struct OnlineModelStateEnvelope<Payload: Codable & Sendable>: Codable, Sendable {
    /// Monotonic schema version (`1` for SwiftSci `4.1.0`).
    public static var currentSchemaVersion: Int { 1 }

    /// Schema version stored in this envelope.
    public let schemaVersion: Int

    /// Stable model identifier (for example, `"online_standard_scaler_v1"` or `"adwin_detector_v1"`).
    public let modelKind: String

    /// Expected input feature width (`0` for scalar-only detectors such as ADWIN or Page-Hinkley).
    public let featureCount: Int

    /// Exact number of observations incorporated into ``payload``.
    public let observationCount: Int

    /// Optional deterministic PRNG state for models using stochastic tie-breaking or subsampling.
    public let rngState: UInt64?

    /// Model-specific parameters and sufficient statistics.
    public let payload: Payload

    /// Creates a versioned persistence envelope.
    ///
    /// - Parameters:
    ///   - schemaVersion: Envelope schema version (defaults to ``currentSchemaVersion``).
    ///   - modelKind: Stable model type identifier.
    ///   - featureCount: Expected input feature count (`0` for scalar streams).
    ///   - observationCount: Total observations incorporated into `payload`.
    ///   - rngState: Optional deterministic PRNG state.
    ///   - payload: Model-specific persisted state.
    public init(
        schemaVersion: Int = Self.currentSchemaVersion,
        modelKind: String,
        featureCount: Int,
        observationCount: Int,
        rngState: UInt64? = nil,
        payload: Payload
    ) {
        self.schemaVersion = schemaVersion
        self.modelKind = modelKind
        self.featureCount = featureCount
        self.observationCount = observationCount
        self.rngState = rngState
        self.payload = payload
    }
}

extension OnlineModelStateEnvelope: Equatable where Payload: Equatable {}

package extension OnlineModelStateEnvelope {
    /// Encodes an envelope to deterministic `.sortedKeys` JSON bytes, enforcing `maxBytes` when provided.
    static func encodeData(_ envelope: Self, maxBytes: Int? = nil) throws -> Data {
        if let maxBytes, maxBytes <= 0 {
            throw SwiftMLError.invalidParameter("maxBytes must be > 0, got \(maxBytes)")
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(envelope)
        if let maxBytes, data.count > maxBytes {
            throw SwiftMLError.resourceLimitExceeded(
                resource: .modelSize,
                detail: "\(envelope.modelKind) serialized state is \(data.count) bytes, exceeding maxBytes \(maxBytes)"
            )
        }
        return data
    }

    /// Decodes and header-validates an envelope from in-memory JSON bytes.
    static func decodeData(_ data: Data, expectedModelKind: String, maxBytes: Int? = nil) throws -> Self {
        if let maxBytes, maxBytes <= 0 {
            throw SwiftMLError.invalidParameter("maxBytes must be > 0, got \(maxBytes)")
        }
        if let maxBytes, data.count > maxBytes {
            throw SwiftMLError.resourceLimitExceeded(
                resource: .modelSize,
                detail: "\(expectedModelKind) checkpoint data is \(data.count) bytes, exceeding maxBytes \(maxBytes)"
            )
        }
        let envelope: Self
        do {
            envelope = try JSONDecoder().decode(Self.self, from: data)
        } catch {
            throw SwiftMLError.unsupportedFormat(
                "Unable to decode \(expectedModelKind) state envelope: \(error.localizedDescription)"
            )
        }
        guard envelope.schemaVersion == Self.currentSchemaVersion else {
            throw SwiftMLError.unsupportedFormat(
                "\(expectedModelKind): unsupported schemaVersion \(envelope.schemaVersion) (expected \(Self.currentSchemaVersion))"
            )
        }
        guard envelope.modelKind == expectedModelKind else {
            throw SwiftMLError.unsupportedFormat(
                "Expected modelKind '\(expectedModelKind)', got '\(envelope.modelKind)'"
            )
        }
        guard envelope.featureCount >= 0 else {
            throw SwiftMLError.invalidParameter(
                "\(expectedModelKind): persisted featureCount must be >= 0, got \(envelope.featureCount)"
            )
        }
        guard envelope.observationCount >= 0 else {
            throw SwiftMLError.invalidParameter(
                "\(expectedModelKind): persisted observationCount must be >= 0, got \(envelope.observationCount)"
            )
        }
        return envelope
    }

    /// Encodes and writes an envelope atomically through ``SecurityScopedFileAccess``.
    ///
    /// - Parameters:
    ///   - envelope: Envelope to serialize.
    ///   - url: Destination file URL.
    ///   - maxBytes: Optional serialized byte budget.
    /// - Throws: ``SwiftMLError/resourceLimitExceeded(resource:detail:)`` if `maxBytes` is exceeded,
    ///   or an encoding/I/O error.
    static func save(_ envelope: Self, to url: URL, maxBytes: Int? = nil) throws {
        let data = try encodeData(envelope, maxBytes: maxBytes)
        try SecurityScopedFileAccess.writeData(data, to: url, options: .atomic)
    }

    /// Reads, decodes, and validates an envelope header from `url` through ``SecurityScopedFileAccess``.
    ///
    /// - Parameters:
    ///   - url: Source file URL.
    ///   - expectedModelKind: Required ``modelKind`` string.
    ///   - maxBytes: Optional maximum file size in bytes.
    /// - Returns: Decoded and header-validated envelope.
    /// - Throws: ``SwiftMLError/unsupportedFormat(_:)``, ``SwiftMLError/invalidParameter(_:)``,
    ///   or ``SwiftMLError/resourceLimitExceeded(resource:detail:)``.
    static func load(from url: URL, expectedModelKind: String, maxBytes: Int? = nil) throws -> Self {
        let data = try SecurityScopedFileAccess.readData(from: url)
        return try decodeData(data, expectedModelKind: expectedModelKind, maxBytes: maxBytes)
    }
}
