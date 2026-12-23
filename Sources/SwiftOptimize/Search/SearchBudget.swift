import Foundation

// MARK: - SearchBudget

/// Execution budget and concurrency policy for hyperparameter search.
public struct SearchBudget: Sendable, Equatable {
    /// Optional cap on the number of hyperparameter trials to evaluate.
    public var maxTrials: Int?
    /// Optional soft wall-clock duration budget for the search.
    public var maxDuration: Duration?
    /// Maximum number of trials to evaluate concurrently.
    public var maxConcurrency: Int
    /// When `true`, caps effective concurrency to `1` under `.serious`/`.critical` thermal state or Low Power Mode.
    public var respectComputeConditions: Bool

    /// Creates a hyperparameter search budget.
    /// - Parameters:
    ///   - maxTrials: Optional maximum number of trials to run (must be positive if set).
    ///   - maxDuration: Optional soft wall-clock duration cap.
    ///   - maxConcurrency: Maximum concurrent trials (defaults to `max(1, min(4, ProcessInfo.processInfo.activeProcessorCount))`).
    ///   - respectComputeConditions: Whether to throttle concurrency to `1` when thermally constrained or in Low Power Mode.
    public init(
        maxTrials: Int? = nil,
        maxDuration: Duration? = nil,
        maxConcurrency: Int = max(1, min(4, ProcessInfo.processInfo.activeProcessorCount)),
        respectComputeConditions: Bool = true
    ) {
        self.maxTrials = maxTrials
        self.maxDuration = maxDuration
        self.maxConcurrency = maxConcurrency
        self.respectComputeConditions = respectComputeConditions
    }

    /// Resolves the effective concurrency under the current device thermal and power state.
    public var effectiveConcurrency: Int {
        let info = ProcessInfo.processInfo
        return effectiveConcurrency(
            thermalState: info.thermalState,
            isLowPowerModeEnabled: info.isLowPowerModeEnabled
        )
    }

    /// Resolves the effective concurrency for explicit thermal and Low Power Mode conditions.
    /// - Parameters:
    ///   - thermalState: System thermal state.
    ///   - isLowPowerModeEnabled: Whether Low Power Mode is active.
    /// - Returns: Bounded concurrency level (`>= 1`, capped to `1` when constrained and ``respectComputeConditions`` is `true`).
    public func effectiveConcurrency(
        thermalState: ProcessInfo.ThermalState,
        isLowPowerModeEnabled: Bool
    ) -> Int {
        let base = max(1, maxConcurrency)
        guard respectComputeConditions else { return base }
        if isLowPowerModeEnabled || thermalState == .serious || thermalState == .critical {
            return 1
        }
        return base
    }
}

// MARK: - SearchTerminationReason

/// Extensible reason describing why a hyperparameter search stopped.
public struct SearchTerminationReason: Sendable, Equatable, Hashable, CustomStringConvertible {
    /// Stable string identifier for the termination reason.
    public let rawValue: String

    /// Textual representation of the termination reason.
    public var description: String { rawValue }

    internal init(rawValue: String) {
        self.rawValue = rawValue
    }

    /// All planned trials finished without hitting budget caps or cancellation.
    public static let completed = SearchTerminationReason(rawValue: "completed")
    /// Stopped because ``SearchBudget/maxTrials`` capped the search before evaluating all requested points.
    public static let trialLimitReached = SearchTerminationReason(rawValue: "trialLimitReached")
    /// Stopped because ``SearchBudget/maxDuration`` elapsed before all trials ran.
    public static let timeLimitReached = SearchTerminationReason(rawValue: "timeLimitReached")
    /// Stopped early due to cooperative `Task` cancellation after completing at least one trial.
    public static let cancelled = SearchTerminationReason(rawValue: "cancelled")
}
