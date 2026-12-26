import Foundation

// MARK: - HyperparameterTrialResult

/// Cross-validated evaluation metrics for a single hyperparameter configuration.
public struct HyperparameterTrialResult: Sendable, Equatable {
    /// Deterministic zero-based index assigned to the trial before concurrent scheduling.
    public let trialIndex: Int
    /// Hyperparameter point evaluated in this trial.
    public let point: ParameterPoint
    /// Arithmetic mean of ``foldScores``.
    public let meanScore: Double
    /// Population standard deviation of ``foldScores``.
    public let stdScore: Double
    /// Per-fold metric scores returned by the evaluator closure.
    public let foldScores: [Double]
    /// Wall-clock duration spent evaluating this trial, in seconds.
    public let durationSeconds: Double

    /// Creates a trial evaluation result.
    /// - Parameters:
    ///   - trialIndex: Zero-based trial index.
    ///   - point: Evaluated hyperparameter point.
    ///   - meanScore: Mean of `foldScores`.
    ///   - stdScore: Population standard deviation of `foldScores`.
    ///   - foldScores: Individual fold scores.
    ///   - durationSeconds: Wall-clock duration of the trial in seconds.
    public init(
        trialIndex: Int,
        point: ParameterPoint,
        meanScore: Double,
        stdScore: Double,
        foldScores: [Double],
        durationSeconds: Double
    ) {
        self.trialIndex = trialIndex
        self.point = point
        self.meanScore = meanScore
        self.stdScore = stdScore
        self.foldScores = foldScores
        self.durationSeconds = durationSeconds
    }
}

// MARK: - HyperparameterSearchResult

/// Aggregated result of a ``HyperparameterSearch`` run.
public struct HyperparameterSearchResult: Sendable, Equatable {
    /// Highest-scoring hyperparameter configuration (tie-broken by earliest `trialIndex`).
    public let bestPoint: ParameterPoint
    /// Mean score achieved by ``bestPoint``.
    public let bestScore: Double
    /// Completed trial results sorted descending by `meanScore`, tie-broken by ascending `trialIndex`.
    public let trials: [HyperparameterTrialResult]
    /// Reason the search stopped.
    public let terminationReason: SearchTerminationReason
    /// Total elapsed wall-clock time for the search, in seconds.
    public let elapsedSeconds: Double

    /// Creates a hyperparameter search result.
    /// - Parameters:
    ///   - bestPoint: Best-scoring hyperparameter point.
    ///   - bestScore: Mean score of `bestPoint`.
    ///   - trials: Sorted trial results.
    ///   - terminationReason: Reason the search ended.
    ///   - elapsedSeconds: Total elapsed wall-clock seconds.
    public init(
        bestPoint: ParameterPoint,
        bestScore: Double,
        trials: [HyperparameterTrialResult],
        terminationReason: SearchTerminationReason,
        elapsedSeconds: Double
    ) {
        self.bestPoint = bestPoint
        self.bestScore = bestScore
        self.trials = trials
        self.terminationReason = terminationReason
        self.elapsedSeconds = elapsedSeconds
    }
}

// MARK: - HyperparameterSearch

/// Generic, bounded-concurrency hyperparameter search engine over a ``ParameterSpace``.
///
/// Evaluates candidate ``ParameterPoint`` configurations with user-supplied cross-validation closures,
/// respecting ``SearchBudget`` trial limits, wall-clock duration caps, thermal/Low Power Mode throttling,
/// and cooperative `Task` cancellation while maintaining deterministic result ordering.
public struct HyperparameterSearch: Sendable {

    /// Runs deterministic grid search over all combinations in `space`.
    /// - Parameters:
    ///   - space: Validated hyperparameter space.
    ///   - budget: Trial, duration, concurrency, and thermal budget.
    ///   - evaluator: Async closure returning per-fold evaluation scores (higher is better) for a candidate point.
    /// - Returns: ``HyperparameterSearchResult`` sorted best-first with deterministic `trialIndex` tie-breaking.
    /// - Throws: ``ValidationError/invalidParameter(_:)`` for invalid spaces, budgets, or empty/non-finite scores;
    ///   `CancellationError` if cancelled before any trial completes; or errors thrown by `evaluator`.
    public static func gridSearch(
        space: ParameterSpace,
        budget: SearchBudget = SearchBudget(),
        evaluator: @Sendable @escaping (ParameterPoint) async throws -> [Double]
    ) async throws -> HyperparameterSearchResult {
        try validateBudget(budget)
        let probeLimit: Int?
        if let maxTrials = budget.maxTrials {
            let (plusOne, overflow) = maxTrials.addingReportingOverflow(1)
            probeLimit = overflow ? maxTrials : plusOne
        } else {
            probeLimit = nil
        }
        let probePoints = try space.gridPoints(limit: probeLimit)
        guard !probePoints.isEmpty else {
            throw ValidationError.invalidParameter("ParameterSpace produced no grid points to evaluate.")
        }

        let points: [ParameterPoint]
        if let maxTrials = budget.maxTrials, probePoints.count > maxTrials {
            points = Array(probePoints.prefix(maxTrials))
        } else {
            points = probePoints
        }
        return try await runSearch(
            points: points,
            totalRequested: probePoints.count,
            budget: budget,
            evaluator: evaluator
        )
    }

    /// Runs deterministic seeded random search over `space`.
    /// - Parameters:
    ///   - space: Validated hyperparameter space.
    ///   - iterations: Number of random points to sample before applying `budget.maxTrials` (must be `>= 1`).
    ///   - seed: 64-bit PRNG seed for deterministic sampling (default: `42`).
    ///   - budget: Trial, duration, concurrency, and thermal budget.
    ///   - evaluator: Async closure returning per-fold evaluation scores (higher is better) for a candidate point.
    /// - Returns: ``HyperparameterSearchResult`` sorted best-first with deterministic `trialIndex` tie-breaking.
    /// - Throws: ``ValidationError/invalidParameter(_:)`` for invalid spaces, iterations, budgets, or empty/non-finite scores;
    ///   `CancellationError` if cancelled before any trial completes; or errors thrown by `evaluator`.
    public static func randomSearch(
        space: ParameterSpace,
        iterations: Int = 20,
        seed: UInt64 = 42,
        budget: SearchBudget = SearchBudget(),
        evaluator: @Sendable @escaping (ParameterPoint) async throws -> [Double]
    ) async throws -> HyperparameterSearchResult {
        guard iterations > 0 else {
            throw ValidationError.invalidParameter("iterations must be positive, got \(iterations).")
        }
        try validateBudget(budget)

        let effectiveIterations = budget.maxTrials.map { min($0, iterations) } ?? iterations
        let points = try space.samplePoints(count: effectiveIterations, seed: seed)
        return try await runSearch(
            points: points,
            totalRequested: iterations,
            budget: budget,
            evaluator: evaluator
        )
    }

    // MARK: - Shared Bounded-Concurrency Execution Engine

    internal static func validateBudget(_ budget: SearchBudget) throws {
        if let maxTrials = budget.maxTrials {
            guard maxTrials > 0 else {
                throw ValidationError.invalidParameter("SearchBudget.maxTrials must be positive, got \(maxTrials).")
            }
        }
    }

    private static func runSearch(
        points: [ParameterPoint],
        totalRequested: Int,
        budget: SearchBudget,
        evaluator: @Sendable @escaping (ParameterPoint) async throws -> [Double]
    ) async throws -> HyperparameterSearchResult {
        let execution = try await executeTrials(
            trialCount: points.count,
            totalRequested: totalRequested,
            budget: budget
        ) { index in
            let point = points[index]
            let scores = try await evaluator(point)
            return (foldScores: scores, payload: point)
        }

        let trials = execution.trials.map { item in
            HyperparameterTrialResult(
                trialIndex: item.trialIndex,
                point: item.payload,
                meanScore: item.meanScore,
                stdScore: item.stdScore,
                foldScores: item.foldScores,
                durationSeconds: item.durationSeconds
            )
        }
        guard let best = trials.first else {
            throw ValidationError.invalidParameter("No hyperparameter trials completed.")
        }
        return HyperparameterSearchResult(
            bestPoint: best.point,
            bestScore: best.meanScore,
            trials: trials,
            terminationReason: execution.terminationReason,
            elapsedSeconds: execution.elapsedSeconds
        )
    }

    internal struct ExecutedTrial<Payload: Sendable>: Sendable {
        let trialIndex: Int
        let foldScores: [Double]
        let meanScore: Double
        let stdScore: Double
        let durationSeconds: Double
        let payload: Payload
    }

    internal struct ExecutionSummary<Payload: Sendable>: Sendable {
        let trials: [ExecutedTrial<Payload>]
        let terminationReason: SearchTerminationReason
        let elapsedSeconds: Double
    }

    private enum TrialOutcome<Payload: Sendable>: Sendable {
        case success(ExecutedTrial<Payload>)
        case cancelled
        case failure(any Error)
    }

    /// Executes `trialCount` indexed trials with bounded concurrency, deadline tracking,
    /// deterministic ordering, and cooperative cancellation.
    internal static func executeTrials<Payload: Sendable>(
        trialCount: Int,
        totalRequested: Int,
        budget: SearchBudget,
        indexOffset: Int = 0,
        deadline overrideDeadline: ContinuousClock.Instant? = nil,
        evaluate: @Sendable @escaping (Int) async throws -> (foldScores: [Double], payload: Payload)
    ) async throws -> ExecutionSummary<Payload> {
        try Task.checkCancellation()
        guard trialCount > 0 else {
            throw ValidationError.invalidParameter("Trial count must be positive, got \(trialCount).")
        }

        let clock = ContinuousClock()
        let startInstant = clock.now
        let deadline: ContinuousClock.Instant? = overrideDeadline ?? budget.maxDuration.map { startInstant.advanced(by: $0) }
        let concurrency = budget.effectiveConcurrency

        // When deadline has already expired (e.g. Duration.zero), launch only 1 initial trial
        // so at least one trial runs while still honouring the time limit immediately afterward.
        let deadlineAlreadyExpired = deadline.map { clock.now >= $0 } ?? false
        let initialBatch = deadlineAlreadyExpired ? 1 : min(concurrency, trialCount)

        var completed: [ExecutedTrial<Payload>] = []
        var sawCancellation = false
        var hitTimeLimit = deadlineAlreadyExpired
        var firstFailure: (any Error)? = nil

        await withTaskGroup(of: TrialOutcome<Payload>.self) { group in
            func enqueueTrial(_ index: Int) {
                group.addTask {
                    if Task.isCancelled {
                        return .cancelled
                    }
                    let trialStart = clock.now
                    do {
                        let (foldScores, payload) = try await evaluate(index)
                        guard !foldScores.isEmpty else {
                            return .failure(ValidationError.invalidParameter("Trial \(indexOffset + index) returned empty foldScores."))
                        }
                        guard foldScores.allSatisfy(\.isFinite) else {
                            return .failure(ValidationError.invalidParameter("Trial \(indexOffset + index) returned non-finite fold score."))
                        }
                        let mean = foldScores.reduce(0.0, +) / Double(foldScores.count)
                        let variance = foldScores.reduce(0.0) { $0 + ($1 - mean) * ($1 - mean) } / Double(foldScores.count)
                        let elapsed = Self.seconds(from: trialStart.duration(to: clock.now))
                        return .success(ExecutedTrial(
                            trialIndex: indexOffset + index,
                            foldScores: foldScores,
                            meanScore: mean,
                            stdScore: sqrt(variance),
                            durationSeconds: elapsed,
                            payload: payload
                        ))
                    } catch is CancellationError {
                        return .cancelled
                    } catch {
                        return .failure(error)
                    }
                }
            }

            var nextIndex = 0
            while nextIndex < initialBatch {
                if Task.isCancelled {
                    sawCancellation = true
                    break
                }
                enqueueTrial(nextIndex)
                nextIndex += 1
            }

            while let outcome = await group.next() {
                switch outcome {
                case .success(let trial):
                    completed.append(trial)
                case .cancelled:
                    sawCancellation = true
                case .failure(let error):
                    if firstFailure == nil {
                        firstFailure = error
                    }
                    group.cancelAll()
                }

                if firstFailure != nil {
                    continue
                }
                if Task.isCancelled || sawCancellation {
                    sawCancellation = true
                    group.cancelAll()
                    continue
                }
                if let deadline, clock.now >= deadline {
                    hitTimeLimit = true
                    continue
                }
                if nextIndex < trialCount {
                    enqueueTrial(nextIndex)
                    nextIndex += 1
                }
            }
        }

        if let firstFailure {
            throw firstFailure
        }

        if completed.isEmpty {
            if sawCancellation || Task.isCancelled {
                throw CancellationError()
            }
            throw ValidationError.invalidParameter("No hyperparameter trials completed.")
        }

        completed.sort { lhs, rhs in
            if lhs.meanScore != rhs.meanScore {
                return lhs.meanScore > rhs.meanScore
            }
            return lhs.trialIndex < rhs.trialIndex
        }

        let terminationReason: SearchTerminationReason
        if sawCancellation || Task.isCancelled {
            terminationReason = .cancelled
        } else if hitTimeLimit {
            terminationReason = .timeLimitReached
        } else if trialCount < totalRequested {
            terminationReason = .trialLimitReached
        } else {
            terminationReason = .completed
        }

        let totalElapsed = seconds(from: startInstant.duration(to: clock.now))
        return ExecutionSummary(
            trials: completed,
            terminationReason: terminationReason,
            elapsedSeconds: totalElapsed
        )
    }

    internal static func seconds(from duration: Duration) -> Double {
        let components = duration.components
        return Double(components.seconds) + Double(components.attoseconds) * 1e-18
    }
}
