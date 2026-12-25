import Foundation

// MARK: - AutoMLCandidateFactory

/// Extensible domain-adapter protocol allowing arbitrary ML domains (such as time-series forecasting,
/// clustering, NLP, or vision) to plug candidate models directly into SwiftSci's AutoML search engine.
public protocol AutoMLCandidateFactory: Sendable {
    /// Human-readable candidate family name displayed in ``AutoMLDomainLeaderboardEntry``.
    var name: String { get }

    /// Hyperparameter search space explored for this candidate family.
    var parameterSpace: ParameterSpace { get }

    /// Evaluates a concrete hyperparameter configuration and returns per-fold scores (higher is better).
    /// - Parameters:
    ///   - point: Concrete hyperparameter assignment drawn from ``parameterSpace``.
    ///   - resource: Optional fidelity budget provided by multi-fidelity strategies (such as `.hyperband`),
    ///     or `nil` for single-fidelity strategies (`.gridSearch`, `.randomSearch`, `.bayesian`).
    /// - Returns: Non-empty array of finite evaluation scores (one per validation fold or split).
    /// - Throws: `CancellationError` if cancelled, or any domain-specific evaluation error.
    func evaluate(point: ParameterPoint, resource: Int?) async throws -> [Double]
}

// MARK: - AutoMLDomainLeaderboardEntry

/// Ranked evaluation result returned by ``AutoML/searchDomain(candidates:strategy:iterations:seed:budget:)``.
public struct AutoMLDomainLeaderboardEntry: Sendable, Equatable {
    /// Candidate family name from ``AutoMLCandidateFactory/name``.
    public let name: String
    /// Stringified hyperparameter values used in this trial.
    public let parameters: [String: String]
    /// Exact typed hyperparameter point evaluated in this trial.
    public let point: ParameterPoint
    /// Arithmetic mean of ``foldScores`` (ranking key, higher is better).
    public let meanScore: Double
    /// Population standard deviation of ``foldScores``.
    public let stdScore: Double
    /// Per-fold scores returned by ``AutoMLCandidateFactory/evaluate(point:resource:)``.
    public let foldScores: [Double]
    /// Resource fidelity level used in this evaluation (`nil` for single-fidelity strategies).
    public let resource: Int?
    /// Wall-clock duration spent evaluating this trial, in seconds.
    public let fitDuration: TimeInterval

    /// Human-readable label combining ``name`` and sorted ``parameters``.
    public var displayName: String {
        guard !parameters.isEmpty else { return name }
        let params = parameters.keys.sorted().map { "\($0): \(parameters[$0]!)" }.joined(separator: ", ")
        return "\(name) (\(params))"
    }

    /// Creates a domain leaderboard entry.
    /// - Parameters:
    ///   - name: Candidate family name.
    ///   - parameters: Stringified hyperparameter assignments.
    ///   - point: Typed hyperparameter point.
    ///   - meanScore: Mean of `foldScores`.
    ///   - stdScore: Population standard deviation of `foldScores`.
    ///   - foldScores: Individual fold evaluation scores.
    ///   - resource: Fidelity resource level, or `nil` for full-fidelity evaluations.
    ///   - fitDuration: Wall-clock evaluation time in seconds.
    public init(
        name: String,
        parameters: [String: String],
        point: ParameterPoint,
        meanScore: Double,
        stdScore: Double,
        foldScores: [Double],
        resource: Int?,
        fitDuration: TimeInterval
    ) {
        self.name = name
        self.parameters = parameters
        self.point = point
        self.meanScore = meanScore
        self.stdScore = stdScore
        self.foldScores = foldScores
        self.resource = resource
        self.fitDuration = fitDuration
    }
}

// MARK: - AutoML + Extensible Domain Search

extension AutoML {

    /// Searches across arbitrary ``AutoMLCandidateFactory`` domain adapters using SwiftSci's unified
    /// grid, random, Bayesian, or Hyperband hyperparameter search engine.
    ///
    /// - Parameters:
    ///   - candidates: Non-empty array of domain-specific candidate factories.
    ///   - strategy: Search strategy (`.gridSearch`, `.randomSearch`, `.bayesian`, `.hyperband`, or `.modelSelection`).
    ///   - iterations: Number of trials per candidate factory for `.randomSearch` and `.bayesian` (default: `10`).
    ///   - seed: 64-bit PRNG seed for deterministic sampling and acquisition tie-breaking (default: `42`).
    ///   - budget: Trial, duration, concurrency, and thermal budget (default: `SearchBudget()`).
    /// - Returns: Leaderboard entries sorted best-first (for `.hyperband`, highest `resource` first, then
    ///   descending `meanScore`, ascending `stdScore`, and deterministic evaluation order).
    /// - Throws: ``AutoMLError`` if `candidates` is empty, parameters are invalid, or all candidates fail;
    ///   ``ValidationError`` if a candidate's ``AutoMLCandidateFactory/parameterSpace`` is invalid;
    ///   or `CancellationError` if cancelled before any trial completes.
    public static func searchDomain(
        candidates: [any AutoMLCandidateFactory],
        strategy: AutoMLStrategy,
        iterations: Int = 10,
        seed: UInt64 = 42,
        budget: SearchBudget = SearchBudget()
    ) async throws -> [AutoMLDomainLeaderboardEntry] {
        try Task.checkCancellation()
        guard !candidates.isEmpty else {
            throw AutoMLError.invalidInput("searchDomain requires at least one AutoMLCandidateFactory.")
        }
        if let maxTrials = budget.maxTrials, maxTrials <= 0 {
            throw AutoMLError.invalidInput("budget.maxTrials must be at least 1, got \(maxTrials)")
        }
        if (strategy == .randomSearch || strategy == .bayesian), iterations <= 0 {
            throw AutoMLError.invalidInput("iterations must be at least 1, got \(iterations)")
        }
        for candidate in candidates {
            try candidate.parameterSpace.validate()
        }

        struct DomainEvaluated: Sendable {
            let entry: AutoMLDomainLeaderboardEntry
            let order: Int
        }

        var evaluated: [DomainEvaluated] = []
        var failures: [AutoMLCandidateFailure] = []

        if strategy == .gridSearch || strategy == .randomSearch || strategy == .modelSelection {
            struct ScheduledDomainTrial: Sendable {
                let factoryIndex: Int
                let point: ParameterPoint
            }

            var perFactory: [[ScheduledDomainTrial]] = []
            perFactory.reserveCapacity(candidates.count)
            for (factoryIndex, factory) in candidates.enumerated() {
                let points: [ParameterPoint]
                if strategy == .modelSelection {
                    points = try factory.parameterSpace.gridPoints(limit: 1)
                } else if strategy == .gridSearch {
                    points = try factory.parameterSpace.gridPoints(limit: budget.maxTrials)
                } else {
                    let factorySeed = seed &+ UInt64(factoryIndex + 1) &* 0x9E37_79B9_7F4A_7C15
                    points = try factory.parameterSpace.samplePoints(count: iterations, seed: factorySeed)
                }
                perFactory.append(points.map { ScheduledDomainTrial(factoryIndex: factoryIndex, point: $0) })
            }

            let maxCount = perFactory.map(\.count).max() ?? 0
            var interleaved: [ScheduledDomainTrial] = []
            interleaved.reserveCapacity(perFactory.reduce(0) { $0 + $1.count })
            for idx in 0..<maxCount {
                for list in perFactory where idx < list.count {
                    interleaved.append(list[idx])
                }
            }

            let scheduled = interleaved
            let cappedCount = budget.maxTrials.map { min($0, scheduled.count) } ?? scheduled.count
            enum DomainOutcome: Sendable {
                case succeeded(factoryName: String, point: ParameterPoint)
                case failed(name: String, reason: String)
            }

            let summary = try await HyperparameterSearch.executeTrials(
                trialCount: cappedCount,
                totalRequested: scheduled.count,
                budget: budget
            ) { index in
                let trial = scheduled[index]
                let factory = candidates[trial.factoryIndex]
                do {
                    let scores = try await factory.evaluate(point: trial.point, resource: nil)
                    guard !scores.isEmpty, scores.allSatisfy(\.isFinite) else {
                        throw AutoMLError.invalidInput("Candidate '\(factory.name)' returned empty or non-finite scores.")
                    }
                    return (
                        foldScores: scores,
                        payload: DomainOutcome.succeeded(factoryName: factory.name, point: trial.point)
                    )
                } catch is CancellationError {
                    throw CancellationError()
                } catch {
                    return (
                        foldScores: [0.0],
                        payload: DomainOutcome.failed(
                            name: "\(factory.name) (\(trial.point.description))",
                            reason: error.localizedDescription
                        )
                    )
                }
            }

            try Task.checkCancellation()
            for trial in summary.trials {
                switch trial.payload {
                case .succeeded(let factoryName, let point):
                    let entry = AutoMLDomainLeaderboardEntry(
                        name: factoryName,
                        parameters: point.stringDictionary,
                        point: point,
                        meanScore: trial.meanScore,
                        stdScore: trial.stdScore,
                        foldScores: trial.foldScores,
                        resource: nil,
                        fitDuration: trial.durationSeconds
                    )
                    evaluated.append(DomainEvaluated(entry: entry, order: trial.trialIndex))
                case .failed(let name, let reason):
                    failures.append(AutoMLCandidateFailure(name: name, reason: reason))
                }
            }
        } else if strategy == .bayesian || strategy == .hyperband {
            let clock = ContinuousClock()
            let searchStart = clock.now
            let searchDeadline = budget.maxDuration.map { searchStart.advanced(by: $0) }
            var remainingTrials = budget.maxTrials
            var globalOrderOffset = 0

            let maxResource = 9
            let minResource = 1
            let reductionFactor = 3

            for (factoryIndex, factory) in candidates.enumerated() {
                if Task.isCancelled {
                    if evaluated.isEmpty && failures.isEmpty {
                        throw CancellationError()
                    }
                    break
                }
                if let searchDeadline, clock.now >= searchDeadline, !evaluated.isEmpty || !failures.isEmpty {
                    break
                }
                if let rem = remainingTrials, rem <= 0 {
                    break
                }

                let factoriesLeft = candidates.count - factoryIndex
                let factoryMaxTrials = remainingTrials.map { max(1, ($0 + factoriesLeft - 1) / factoriesLeft) }
                let remainingDuration: Duration? = searchDeadline.map { deadlineInstant in
                    let now = clock.now
                    return now >= deadlineInstant ? .zero : now.duration(to: deadlineInstant)
                }
                var factoryBudget = budget
                factoryBudget.maxTrials = factoryMaxTrials
                factoryBudget.maxDuration = remainingDuration

                let factorySeed = seed &+ UInt64(factoryIndex + 1) &* 0x9E37_79B9_7F4A_7C15
                let collector = DomainEvaluationCollector()

                if strategy == .bayesian {
                    let initialRandom = min(3, max(1, iterations / 2))
                    let result = try await HyperparameterSearch.bayesianSearch(
                        space: factory.parameterSpace,
                        iterations: iterations,
                        initialRandomTrials: initialRandom,
                        acquisition: .expectedImprovement,
                        seed: factorySeed,
                        budget: factoryBudget
                    ) { point in
                        let trialStart = clock.now
                        do {
                            let scores = try await factory.evaluate(point: point, resource: nil)
                            guard !scores.isEmpty, scores.allSatisfy(\.isFinite) else {
                                throw AutoMLError.invalidInput("Candidate '\(factory.name)' returned empty or non-finite scores.")
                            }
                            let elapsed = HyperparameterSearch.seconds(from: trialStart.duration(to: clock.now))
                            collector.recordSuccess(point: point, resource: 1, duration: elapsed)
                            return scores
                        } catch is CancellationError {
                            throw CancellationError()
                        } catch {
                            collector.recordFailure(
                                point: point,
                                resource: 1,
                                name: "\(factory.name) (\(point.description))",
                                reason: error.localizedDescription
                            )
                            return [-1.0]
                        }
                    }

                    var seenPoints: Set<ParameterPoint> = []
                    for trial in result.trials {
                        guard seenPoints.insert(trial.point).inserted else { continue }
                        guard let outcome = collector.outcome(point: trial.point, resource: 1) else { continue }
                        switch outcome {
                        case .succeeded(let duration):
                            let entry = AutoMLDomainLeaderboardEntry(
                                name: factory.name,
                                parameters: trial.point.stringDictionary,
                                point: trial.point,
                                meanScore: trial.meanScore,
                                stdScore: trial.stdScore,
                                foldScores: trial.foldScores,
                                resource: nil,
                                fitDuration: duration
                            )
                            evaluated.append(DomainEvaluated(entry: entry, order: globalOrderOffset + trial.trialIndex))
                        case .failed(let name, let reason):
                            failures.append(AutoMLCandidateFailure(name: name, reason: reason))
                        }
                    }

                    globalOrderOffset += result.trials.count
                    if let rem = remainingTrials {
                        remainingTrials = max(0, rem - result.trials.count)
                    }
                    if result.terminationReason == .cancelled || result.terminationReason == .timeLimitReached {
                        break
                    }
                } else {
                    let hb = try await HyperparameterSearch.runHyperband(
                        space: factory.parameterSpace,
                        minResource: minResource,
                        maxResource: maxResource,
                        reductionFactor: reductionFactor,
                        seed: factorySeed,
                        budget: factoryBudget
                    ) { point, resource in
                        let trialStart = clock.now
                        do {
                            let scores = try await factory.evaluate(point: point, resource: resource)
                            guard !scores.isEmpty, scores.allSatisfy(\.isFinite) else {
                                throw AutoMLError.invalidInput("Candidate '\(factory.name)' returned empty or non-finite scores.")
                            }
                            let elapsed = HyperparameterSearch.seconds(from: trialStart.duration(to: clock.now))
                            collector.recordSuccess(point: point, resource: resource, duration: elapsed)
                            return scores
                        } catch is CancellationError {
                            throw CancellationError()
                        } catch {
                            collector.recordFailure(
                                point: point,
                                resource: resource,
                                name: "\(factory.name) (\(point.description))",
                                reason: error.localizedDescription
                            )
                            return [-1.0]
                        }
                    }

                    var seenPoints: Set<ParameterPoint> = []
                    for trial in hb.multiFidelityTrials {
                        guard seenPoints.insert(trial.point).inserted else { continue }
                        guard let outcome = collector.outcome(point: trial.point, resource: trial.resource) else { continue }
                        switch outcome {
                        case .succeeded(let duration):
                            let entry = AutoMLDomainLeaderboardEntry(
                                name: factory.name,
                                parameters: trial.point.stringDictionary,
                                point: trial.point,
                                meanScore: trial.meanScore,
                                stdScore: trial.stdScore,
                                foldScores: trial.foldScores,
                                resource: trial.resource,
                                fitDuration: duration
                            )
                            evaluated.append(DomainEvaluated(entry: entry, order: globalOrderOffset + trial.trialIndex))
                        case .failed(let name, let reason):
                            failures.append(AutoMLCandidateFailure(name: name, reason: reason))
                        }
                    }

                    globalOrderOffset += hb.multiFidelityTrials.count
                    if let rem = remainingTrials {
                        remainingTrials = max(0, rem - hb.multiFidelityTrials.count)
                    }
                    if hb.result.terminationReason == .cancelled || hb.result.terminationReason == .timeLimitReached {
                        break
                    }
                }
            }
        } else {
            throw AutoMLError.invalidInput("Unsupported AutoMLStrategy '\(strategy.rawValue)' for searchDomain.")
        }

        evaluated.sort { a, b in
            if strategy == .hyperband {
                let resA = a.entry.resource ?? 0
                let resB = b.entry.resource ?? 0
                if resA != resB { return resA > resB }
            }
            if a.entry.meanScore != b.entry.meanScore { return a.entry.meanScore > b.entry.meanScore }
            if a.entry.stdScore != b.entry.stdScore { return a.entry.stdScore < b.entry.stdScore }
            return a.order < b.order
        }

        guard !evaluated.isEmpty else {
            throw AutoMLError.allCandidatesFailed(failures)
        }
        return evaluated.map(\.entry)
    }
}

private final class DomainEvaluationCollector: @unchecked Sendable {
    // SAFETY: All mutable state in `outcomes` is synchronized exclusively via `lock`.
    struct Key: Hashable, Sendable {
        let point: ParameterPoint
        let resource: Int
    }

    enum Outcome: Sendable {
        case succeeded(duration: Double)
        case failed(name: String, reason: String)
    }

    private let lock = NSLock()
    private var outcomes: [Key: Outcome] = [:]

    func recordSuccess(point: ParameterPoint, resource: Int, duration: Double) {
        lock.withLock {
            outcomes[Key(point: point, resource: resource)] = .succeeded(duration: duration)
        }
    }

    func recordFailure(point: ParameterPoint, resource: Int, name: String, reason: String) {
        lock.withLock {
            outcomes[Key(point: point, resource: resource)] = .failed(name: name, reason: reason)
        }
    }

    func outcome(point: ParameterPoint, resource: Int) -> Outcome? {
        lock.withLock {
            outcomes[Key(point: point, resource: resource)]
        }
    }
}
