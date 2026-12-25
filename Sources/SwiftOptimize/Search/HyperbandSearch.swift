import Foundation

// MARK: - MultiFidelityTrialResult

/// Cross-validated evaluation metrics for a single multi-fidelity hyperparameter trial at a given resource budget.
public struct MultiFidelityTrialResult: Sendable, Equatable {
    /// Deterministic zero-based global trial index assigned across all rungs and brackets.
    public let trialIndex: Int
    /// Hyperparameter configuration evaluated in this trial.
    public let point: ParameterPoint
    /// Resource fidelity level (for example epochs, trees, or subsample scale) passed to the evaluator.
    public let resource: Int
    /// Zero-based bracket index (`s` in Hyperband, or `0` for standalone Successive Halving).
    public let bracket: Int
    /// Zero-based rung index within `bracket`.
    public let rung: Int
    /// Arithmetic mean of ``foldScores``.
    public let meanScore: Double
    /// Population standard deviation of ``foldScores``.
    public let stdScore: Double
    /// Per-fold metric scores returned by the evaluator closure.
    public let foldScores: [Double]
    /// Wall-clock duration spent evaluating this trial, in seconds.
    public let durationSeconds: Double

    /// Creates a multi-fidelity trial evaluation result.
    /// - Parameters:
    ///   - trialIndex: Zero-based global trial index.
    ///   - point: Evaluated hyperparameter configuration.
    ///   - resource: Resource fidelity level used in this evaluation.
    ///   - bracket: Hyperband bracket index.
    ///   - rung: Rung index within `bracket`.
    ///   - meanScore: Mean of `foldScores`.
    ///   - stdScore: Population standard deviation of `foldScores`.
    ///   - foldScores: Individual fold scores.
    ///   - durationSeconds: Wall-clock duration of the trial in seconds.
    public init(
        trialIndex: Int,
        point: ParameterPoint,
        resource: Int,
        bracket: Int,
        rung: Int,
        meanScore: Double,
        stdScore: Double,
        foldScores: [Double],
        durationSeconds: Double
    ) {
        self.trialIndex = trialIndex
        self.point = point
        self.resource = resource
        self.bracket = bracket
        self.rung = rung
        self.meanScore = meanScore
        self.stdScore = stdScore
        self.foldScores = foldScores
        self.durationSeconds = durationSeconds
    }

    /// Converts this multi-fidelity record to a standard ``HyperparameterTrialResult``.
    public var trialResult: HyperparameterTrialResult {
        HyperparameterTrialResult(
            trialIndex: trialIndex,
            point: point,
            meanScore: meanScore,
            stdScore: stdScore,
            foldScores: foldScores,
            durationSeconds: durationSeconds
        )
    }
}

// MARK: - HyperparameterSearch + Successive Halving & Hyperband

extension HyperparameterSearch {

    /// Runs deterministic Successive Halving over `space` from `minResource` up to `maxResource`.
    ///
    /// Samples `initialCandidates` configurations deterministically with `seed` at `minResource`, promotes
    /// the top `max(1, Int(floor(Double(n) / Double(reductionFactor))))` configurations at each rung, and
    /// scales resource by `reductionFactor` up to `maxResource`.
    ///
    /// - Parameters:
    ///   - space: Validated hyperparameter space.
    ///   - initialCandidates: Number of configurations in the initial rung (must be `>= 1`, default: `9`).
    ///   - minResource: Minimum resource fidelity level (must be `>= 1`, default: `1`).
    ///   - maxResource: Maximum resource fidelity level (must be `>= minResource`, default: `9`).
    ///   - reductionFactor: Halving divisor `eta` between successive rungs (must be `>= 2`, default: `3`).
    ///   - seed: 64-bit PRNG seed for deterministic configuration sampling (default: `42`).
    ///   - budget: Trial, duration, concurrency, and thermal budget.
    ///   - evaluator: Async closure receiving `(point, resource)` and returning per-fold scores (higher is better).
    /// - Returns: ``HyperparameterSearchResult`` whose `bestPoint` is the highest-scoring configuration at the
    ///   highest achieved fidelity level, with trials ordered by descending resource, descending `meanScore`,
    ///   and ascending `trialIndex`.
    /// - Throws: ``ValidationError/invalidParameter(_:)`` for invalid spaces, resource parameters, budgets,
    ///   or empty/non-finite scores; `CancellationError` if cancelled before any trial completes; or errors thrown by `evaluator`.
    public static func successiveHalving(
        space: ParameterSpace,
        initialCandidates: Int = 9,
        minResource: Int = 1,
        maxResource: Int = 9,
        reductionFactor: Int = 3,
        seed: UInt64 = 42,
        budget: SearchBudget = SearchBudget(),
        evaluator: @Sendable @escaping (ParameterPoint, Int) async throws -> [Double]
    ) async throws -> HyperparameterSearchResult {
        try await runSuccessiveHalving(
            space: space,
            initialCandidates: initialCandidates,
            minResource: minResource,
            maxResource: maxResource,
            reductionFactor: reductionFactor,
            seed: seed,
            budget: budget,
            evaluator: evaluator
        ).result
    }

    /// Runs deterministic Li et al. (2018) Hyperband over `space` across brackets `s = s_max ... 0`.
    ///
    /// Executes successive-halving brackets trading off initial configuration count against starting resource
    /// fidelity up to `maxResource`, while sharing ``SearchBudget`` limits and cooperative cancellation across
    /// all brackets and rungs.
    ///
    /// - Parameters:
    ///   - space: Validated hyperparameter space.
    ///   - minResource: Minimum resource fidelity level (must be `>= 1`, default: `1`).
    ///   - maxResource: Maximum resource fidelity level (must be `>= minResource`, default: `9`).
    ///   - reductionFactor: Halving divisor `eta` between successive rungs (must be `>= 2`, default: `3`).
    ///   - seed: 64-bit PRNG seed for deterministic per-bracket sampling (default: `42`).
    ///   - budget: Trial, duration, concurrency, and thermal budget.
    ///   - evaluator: Async closure receiving `(point, resource)` and returning per-fold scores (higher is better).
    /// - Returns: ``HyperparameterSearchResult`` whose `bestPoint` is the highest-scoring configuration at the
    ///   highest achieved fidelity level, with trials ordered by descending resource, descending `meanScore`,
    ///   and ascending `trialIndex`.
    /// - Throws: ``ValidationError/invalidParameter(_:)`` for invalid spaces, resource parameters, budgets,
    ///   or empty/non-finite scores; `CancellationError` if cancelled before any trial completes; or errors thrown by `evaluator`.
    public static func hyperband(
        space: ParameterSpace,
        minResource: Int = 1,
        maxResource: Int = 9,
        reductionFactor: Int = 3,
        seed: UInt64 = 42,
        budget: SearchBudget = SearchBudget(),
        evaluator: @Sendable @escaping (ParameterPoint, Int) async throws -> [Double]
    ) async throws -> HyperparameterSearchResult {
        try await runHyperband(
            space: space,
            minResource: minResource,
            maxResource: maxResource,
            reductionFactor: reductionFactor,
            seed: seed,
            budget: budget,
            evaluator: evaluator
        ).result
    }

    // MARK: - Internal Multi-Fidelity Drivers

    internal static func runSuccessiveHalving(
        space: ParameterSpace,
        initialCandidates: Int,
        minResource: Int,
        maxResource: Int,
        reductionFactor: Int,
        seed: UInt64,
        budget: SearchBudget,
        evaluator: @Sendable @escaping (ParameterPoint, Int) async throws -> [Double]
    ) async throws -> (result: HyperparameterSearchResult, multiFidelityTrials: [MultiFidelityTrialResult]) {
        try Task.checkCancellation()
        try space.validate()
        guard initialCandidates >= 1 else {
            throw ValidationError.invalidParameter("initialCandidates must be >= 1, got \(initialCandidates).")
        }
        try validateMultiFidelityParameters(
            minResource: minResource,
            maxResource: maxResource,
            reductionFactor: reductionFactor,
            budget: budget
        )

        var resources: [Int] = []
        var r = minResource
        while true {
            resources.append(r)
            if r >= maxResource { break }
            let nextR = r.multipliedReportingOverflow(by: reductionFactor)
            r = nextR.overflow ? maxResource : min(maxResource, nextR.partialValue)
        }

        let schedule = [MultiFidelityBracketSchedule(
            bracket: 0,
            plannedInitialCount: initialCandidates,
            sampleSeed: seed,
            rungResources: resources
        )]
        return try await executeMultiFidelitySchedule(
            space: space,
            schedule: schedule,
            reductionFactor: reductionFactor,
            budget: budget,
            evaluator: evaluator
        )
    }

    internal static func runHyperband(
        space: ParameterSpace,
        minResource: Int,
        maxResource: Int,
        reductionFactor: Int,
        seed: UInt64,
        budget: SearchBudget,
        evaluator: @Sendable @escaping (ParameterPoint, Int) async throws -> [Double]
    ) async throws -> (result: HyperparameterSearchResult, multiFidelityTrials: [MultiFidelityTrialResult]) {
        try Task.checkCancellation()
        try space.validate()
        try validateMultiFidelityParameters(
            minResource: minResource,
            maxResource: maxResource,
            reductionFactor: reductionFactor,
            budget: budget
        )

        var sMax = 0
        var power = 1
        let ratio = maxResource / minResource
        while true {
            let next = power.multipliedReportingOverflow(by: reductionFactor)
            if next.overflow || next.partialValue > ratio { break }
            power = next.partialValue
            sMax += 1
        }

        var schedule: [MultiFidelityBracketSchedule] = []
        schedule.reserveCapacity(sMax + 1)

        for s in stride(from: sMax, through: 0, by: -1) {
            let etaPowS = pow(Double(reductionFactor), Double(s))
            let rawN0 = ceil((Double(sMax + 1) / Double(s + 1)) * etaPowS)
            let n0: Int
            if rawN0.isFinite && rawN0 < Double(Int.max) {
                n0 = max(1, Int(rawN0))
            } else {
                n0 = Int.max
            }
            let bracketSeed = seed &+ UInt64(s + 1) &* 0x9E37_79B9_7F4A_7C15

            var rungResources: [Int] = []
            rungResources.reserveCapacity(s + 1)
            for i in 0...s {
                if i == s {
                    rungResources.append(maxResource)
                } else {
                    let denom = pow(Double(reductionFactor), Double(s - i))
                    let scaled = max(minResource, min(maxResource, Int((Double(maxResource) / denom).rounded())))
                    let prev = rungResources.last ?? minResource
                    rungResources.append(max(prev, scaled))
                }
            }

            schedule.append(
                MultiFidelityBracketSchedule(
                    bracket: s,
                    plannedInitialCount: n0,
                    sampleSeed: bracketSeed,
                    rungResources: rungResources
                )
            )
        }

        return try await executeMultiFidelitySchedule(
            space: space,
            schedule: schedule,
            reductionFactor: reductionFactor,
            budget: budget,
            evaluator: evaluator
        )
    }

    private struct MultiFidelityBracketSchedule: Sendable {
        let bracket: Int
        let plannedInitialCount: Int
        let sampleSeed: UInt64
        let rungResources: [Int]
    }

    private static func validateMultiFidelityParameters(
        minResource: Int,
        maxResource: Int,
        reductionFactor: Int,
        budget: SearchBudget
    ) throws {
        guard minResource >= 1 else {
            throw ValidationError.invalidParameter("minResource must be >= 1, got \(minResource).")
        }
        guard maxResource >= minResource else {
            throw ValidationError.invalidParameter(
                "maxResource (\(maxResource)) must be >= minResource (\(minResource))."
            )
        }
        guard reductionFactor >= 2 else {
            throw ValidationError.invalidParameter("reductionFactor must be >= 2, got \(reductionFactor).")
        }
        try validateBudget(budget)
    }

    private static func executeMultiFidelitySchedule(
        space: ParameterSpace,
        schedule: [MultiFidelityBracketSchedule],
        reductionFactor: Int,
        budget: SearchBudget,
        evaluator: @Sendable @escaping (ParameterPoint, Int) async throws -> [Double]
    ) async throws -> (result: HyperparameterSearchResult, multiFidelityTrials: [MultiFidelityTrialResult]) {
        let clock = ContinuousClock()
        let startInstant = clock.now
        let deadline: ContinuousClock.Instant? = budget.maxDuration.map { startInstant.advanced(by: $0) }

        var allTrials: [MultiFidelityTrialResult] = []
        var nextTrialIndex = 0
        var sawCancellation = false
        var hitTimeLimit = false
        var hitTrialLimit = false

        bracketLoop: for bracketSpec in schedule {
            let initialSampleCount: Int
            if let maxTrials = budget.maxTrials {
                let remaining = maxTrials - allTrials.count
                if remaining <= 0 {
                    hitTrialLimit = true
                    break bracketLoop
                }
                if remaining < bracketSpec.plannedInitialCount {
                    hitTrialLimit = true
                    initialSampleCount = remaining
                } else {
                    initialSampleCount = bracketSpec.plannedInitialCount
                }
            } else {
                initialSampleCount = bracketSpec.plannedInitialCount
            }
            var activeCandidates = try space.samplePoints(count: initialSampleCount, seed: bracketSpec.sampleSeed)
            for (rungIndex, resource) in bracketSpec.rungResources.enumerated() {
                if Task.isCancelled {
                    sawCancellation = true
                    break bracketLoop
                }
                if let deadline, clock.now >= deadline, !allTrials.isEmpty {
                    hitTimeLimit = true
                    break bracketLoop
                }

                let plannedCount = activeCandidates.count
                let allowedCount: Int
                if let maxTrials = budget.maxTrials {
                    let remaining = maxTrials - allTrials.count
                    if remaining <= 0 {
                        hitTrialLimit = true
                        break bracketLoop
                    }
                    if remaining < plannedCount {
                        hitTrialLimit = true
                        allowedCount = remaining
                    } else {
                        allowedCount = plannedCount
                    }
                } else {
                    allowedCount = plannedCount
                }

                let rungPoints = Array(activeCandidates.prefix(allowedCount))
                let summary: ExecutionSummary<ParameterPoint>
                do {
                    summary = try await executeTrials(
                        trialCount: rungPoints.count,
                        totalRequested: plannedCount,
                        budget: budget,
                        indexOffset: nextTrialIndex,
                        deadline: deadline
                    ) { index in
                        let point = rungPoints[index]
                        let scores = try await evaluator(point, resource)
                        return (foldScores: scores, payload: point)
                    }
                } catch is CancellationError {
                    if allTrials.isEmpty {
                        throw CancellationError()
                    }
                    sawCancellation = true
                    break bracketLoop
                }

                nextTrialIndex += rungPoints.count

                let rungResults = summary.trials.map { item in
                    MultiFidelityTrialResult(
                        trialIndex: item.trialIndex,
                        point: item.payload,
                        resource: resource,
                        bracket: bracketSpec.bracket,
                        rung: rungIndex,
                        meanScore: item.meanScore,
                        stdScore: item.stdScore,
                        foldScores: item.foldScores,
                        durationSeconds: item.durationSeconds
                    )
                }
                allTrials.append(contentsOf: rungResults)

                if summary.terminationReason == .cancelled || Task.isCancelled {
                    sawCancellation = true
                    break bracketLoop
                }
                if summary.terminationReason == .timeLimitReached {
                    hitTimeLimit = true
                    break bracketLoop
                }
                if allowedCount < plannedCount {
                    hitTrialLimit = true
                    break bracketLoop
                }

                if rungIndex + 1 < bracketSpec.rungResources.count {
                    let keepCount = max(1, Int(floor(Double(rungResults.count) / Double(reductionFactor))))
                    activeCandidates = Array(rungResults.prefix(keepCount).map(\.point))
                }
            }
        }

        if allTrials.isEmpty {
            if sawCancellation || Task.isCancelled {
                throw CancellationError()
            }
            throw ValidationError.invalidParameter("No hyperparameter trials completed.")
        }

        allTrials.sort { lhs, rhs in
            if lhs.resource != rhs.resource {
                return lhs.resource > rhs.resource
            }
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
        } else if hitTrialLimit {
            terminationReason = .trialLimitReached
        } else {
            terminationReason = .completed
        }

        let totalElapsed = seconds(from: startInstant.duration(to: clock.now))
        let standardTrials = allTrials.map(\.trialResult)
        let result = HyperparameterSearchResult(
            bestPoint: allTrials[0].point,
            bestScore: allTrials[0].meanScore,
            trials: standardTrials,
            terminationReason: terminationReason,
            elapsedSeconds: totalElapsed
        )
        return (result: result, multiFidelityTrials: allTrials)
    }
}
