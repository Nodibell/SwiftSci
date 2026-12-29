import Foundation
import SwiftDataFrame

/// Configuration controlling checkpoint cadence, debouncing, and serialized size limits
/// for ``AdaptationSession``.
public struct AdaptationSessionConfiguration: Sendable, Equatable {
    /// Default configuration: autosave every `50` updates, `5.0 s` debounce, `32 MiB` cap.
    public static let `default` = AdaptationSessionConfiguration(
        uncheckedAutosaveEveryUpdates: 50,
        autosaveDebounceSeconds: 5.0,
        maxStateBytes: 32 * 1024 * 1024
    )

    /// Minimum number of unsaved updates required before triggering an automatic checkpoint.
    /// Set to `nil` to disable automatic saving (manual ``AdaptationSession/save()`` or ``AdaptationSession/flush()`` only).
    public let autosaveEveryUpdates: Int?

    /// Minimum elapsed seconds between automatic checkpoints.
    public let autosaveDebounceSeconds: TimeInterval

    /// Hard upper bound on serialized checkpoint size in bytes to guard on-device storage.
    public let maxStateBytes: Int

    private init(
        uncheckedAutosaveEveryUpdates: Int?,
        autosaveDebounceSeconds: TimeInterval,
        maxStateBytes: Int
    ) {
        self.autosaveEveryUpdates = uncheckedAutosaveEveryUpdates
        self.autosaveDebounceSeconds = autosaveDebounceSeconds
        self.maxStateBytes = maxStateBytes
    }

    /// Creates a validated ``AdaptationSessionConfiguration``.
    ///
    /// - Parameters:
    ///   - autosaveEveryUpdates: Updates between autosaves (`>= 1` or `nil` to disable; default: `50`).
    ///   - autosaveDebounceSeconds: Minimum seconds between autosaves (`>= 0`, finite; default: `5.0`).
    ///   - maxStateBytes: Maximum checkpoint size in bytes (`>= 1`; default: `32 MiB`).
    /// - Throws: ``SwiftMLError/invalidParameter(_:)`` if any parameter is out of range.
    public init(
        autosaveEveryUpdates: Int? = 50,
        autosaveDebounceSeconds: TimeInterval = 5.0,
        maxStateBytes: Int = 32 * 1024 * 1024
    ) throws {
        if let autosaveEveryUpdates, autosaveEveryUpdates < 1 {
            throw SwiftMLError.invalidParameter(
                "AdaptationSessionConfiguration autosaveEveryUpdates must be >= 1, got \(autosaveEveryUpdates)"
            )
        }
        guard autosaveDebounceSeconds.isFinite, autosaveDebounceSeconds >= 0.0 else {
            throw SwiftMLError.invalidParameter(
                "AdaptationSessionConfiguration autosaveDebounceSeconds must be finite and >= 0, got \(autosaveDebounceSeconds)"
            )
        }
        guard maxStateBytes >= 1 else {
            throw SwiftMLError.invalidParameter(
                "AdaptationSessionConfiguration maxStateBytes must be >= 1, got \(maxStateBytes)"
            )
        }
        self.autosaveEveryUpdates = autosaveEveryUpdates
        self.autosaveDebounceSeconds = autosaveDebounceSeconds
        self.maxStateBytes = maxStateBytes
    }
}

/// Single-writer actor serializing on-device `predict`, `update`, and atomic `save` operations
/// for one adaptation stream.
///
/// Snapshot-before-await discipline ensures concurrent updates arriving while a checkpoint is
/// being written cannot tear serialized state, and monotonic generation counters prevent a slower
/// save from overwriting a newer committed checkpoint or clearing newly arrived ``unsavedUpdates``.
///
/// User identity, multi-device CloudKit synchronization, encryption-at-rest keys, and retention
/// policies remain the responsibility of the host application.
public actor AdaptationSession<Model: IncrementalFittable & Persistable> {
    /// Destination file URL used for loading and atomically persisting model checkpoints.
    public let checkpointURL: URL

    /// Active checkpointing and resource-limit configuration.
    public let configuration: AdaptationSessionConfiguration

    /// Current live adaptive model state.
    public private(set) var model: Model

    /// `true` if ``model`` was restored from an existing checkpoint at ``checkpointURL``.
    public private(set) var loadedFromCheckpoint: Bool

    /// Number of successful updates applied since the last committed checkpoint save.
    public private(set) var unsavedUpdates: Int = 0

    /// Timestamp of the most recently committed checkpoint save, if any.
    public private(set) var lastSavedAt: Date?

    private var updateGeneration: Int = 0
    private var lastSavedGeneration: Int = 0

    /// Opens an existing checkpoint at `checkpointURL` if present, or initializes with `defaultModel`.
    ///
    /// If a checkpoint file already exists on disk but is oversized, corrupted, or fails model
    /// validation, this initializer throws instead of silently falling back to `defaultModel`.
    ///
    /// - Parameters:
    ///   - checkpointURL: File URL for the session's persistent checkpoint.
    ///   - configuration: Autosave and byte-budget settings (default: ``AdaptationSessionConfiguration/default``).
    ///   - defaultModel: Sendable factory invoked only when no checkpoint file exists yet.
    /// - Throws: ``SwiftMLError/resourceLimitExceeded(resource:detail:)`` or any error thrown by `Model.load(from:)`.
    public init(
        checkpointURL: URL,
        configuration: AdaptationSessionConfiguration = .default,
        defaultModel: @Sendable () -> Model
    ) async throws {
        self.checkpointURL = checkpointURL
        self.configuration = configuration

        let fileExists = SecurityScopedFileAccess.withAccess(to: checkpointURL) {
            FileManager.default.fileExists(atPath: checkpointURL.path)
        }
        if fileExists {
            let fileSize = SecurityScopedFileAccess.withAccess(to: checkpointURL) { () -> Int? in
                guard let attrs = try? FileManager.default.attributesOfItem(atPath: checkpointURL.path),
                      let size = attrs[.size] as? NSNumber else {
                    return nil
                }
                return size.intValue
            }
            if let fileSize, fileSize > configuration.maxStateBytes {
                throw SwiftMLError.resourceLimitExceeded(
                    resource: .modelSize,
                    detail: "Checkpoint at \(checkpointURL.lastPathComponent) is \(fileSize) bytes, exceeding maxStateBytes \(configuration.maxStateBytes)"
                )
            }
            self.model = try await Model.load(from: checkpointURL)
            self.loadedFromCheckpoint = true
            self.lastSavedAt = Date()
        } else {
            self.model = defaultModel()
            self.loadedFromCheckpoint = false
            self.lastSavedAt = nil
        }
    }

    /// Executes a read-only inference closure isolated to this actor without mutating ``model``.
    ///
    /// - Parameter body: Closure receiving the current immutable model value.
    /// - Returns: Value produced by `body`.
    /// - Throws: Any error thrown by `body`.
    public func predict<Output: Sendable>(
        _ body: @Sendable (Model) throws -> Output
    ) throws -> Output {
        try body(model)
    }

    /// Incorporates one observation transactionally and triggers debounced autosave if configured.
    ///
    /// Mutates ``model`` synchronously before any `await` suspension point.
    ///
    /// - Parameter observation: Single observation accepted by `Model`.
    /// - Throws: `CancellationError` if cancelled before updating, any error from `Model.update(_:)`,
    ///   or an autosave error if a triggered save fails.
    public func update(_ observation: Model.Observation) async throws {
        try Task.checkCancellation()
        try model.update(observation)
        updateGeneration += 1
        unsavedUpdates = max(0, updateGeneration - lastSavedGeneration)
        if shouldAutosave(now: Date()) {
            try await save()
        }
    }

    /// Incorporates a sequence of observations with cooperative cancellation between elements,
    /// then triggers debounced autosave once if due.
    ///
    /// - Parameter observations: Sequence of observations to apply in order.
    /// - Throws: `CancellationError`, model validation errors, or autosave errors.
    public func updateBatch<S: Sequence>(
        _ observations: S
    ) async throws where S.Element == Model.Observation {
        for observation in observations {
            try Task.checkCancellation()
            try model.update(observation)
            updateGeneration += 1
            unsavedUpdates = max(0, updateGeneration - lastSavedGeneration)
        }
        if shouldAutosave(now: Date()) {
            try await save()
        }
    }

    /// Atomically persists a snapshot of ``model`` to ``checkpointURL`` after verifying ``AdaptationSessionConfiguration/maxStateBytes``.
    ///
    /// Serializes into an isolated temporary staging file first so a byte-budget failure or
    /// encoding error never corrupts the previously committed checkpoint on disk or clears ``unsavedUpdates``.
    ///
    /// - Throws: ``SwiftMLError/resourceLimitExceeded(resource:detail:)`` or serialization/I/O errors.
    public func save() async throws {
        let snapshot = model
        let snapshotGeneration = updateGeneration
        let stagingURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftsci-session-\(UUID().uuidString).tmp")
        defer { try? FileManager.default.removeItem(at: stagingURL) }

        try await snapshot.save(to: stagingURL)
        let data = try Data(contentsOf: stagingURL)
        guard data.count <= configuration.maxStateBytes else {
            throw SwiftMLError.resourceLimitExceeded(
                resource: .modelSize,
                detail: "Serialized model state is \(data.count) bytes, exceeding maxStateBytes \(configuration.maxStateBytes)"
            )
        }

        // Prevent a slower earlier snapshot from overwriting a newer committed checkpoint.
        if snapshotGeneration < lastSavedGeneration {
            return
        }
        try SecurityScopedFileAccess.writeData(data, to: checkpointURL, options: .atomic)
        lastSavedGeneration = max(lastSavedGeneration, snapshotGeneration)
        unsavedUpdates = max(0, updateGeneration - lastSavedGeneration)
        lastSavedAt = Date()
    }

    /// Saves the checkpoint if there are unsaved updates or if no checkpoint file exists yet.
    ///
    /// - Throws: Any error thrown by ``save()``.
    public func flush() async throws {
        let exists = SecurityScopedFileAccess.withAccess(to: checkpointURL) {
            FileManager.default.fileExists(atPath: checkpointURL.path)
        }
        if unsavedUpdates > 0 || !exists {
            try await save()
        }
    }

    /// Replaces the live model with a fresh instance and resets unsaved-update accounting.
    ///
    /// Does not delete the existing checkpoint on disk until ``save()`` or ``flush()`` is called.
    ///
    /// - Parameter newModel: Replacement model instance.
    public func reset(to newModel: Model) {
        self.model = newModel
        self.updateGeneration += 1
        self.unsavedUpdates = max(0, updateGeneration - lastSavedGeneration)
    }

    private func shouldAutosave(now: Date) -> Bool {
        guard let every = configuration.autosaveEveryUpdates, unsavedUpdates >= every else {
            return false
        }
        let elapsed = now.timeIntervalSince(lastSavedAt ?? .distantPast)
        return elapsed >= configuration.autosaveDebounceSeconds
    }
}
