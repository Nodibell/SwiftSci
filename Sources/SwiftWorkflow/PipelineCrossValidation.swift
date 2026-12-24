import Foundation
import SwiftDataFrame
import SwiftML
import SwiftOptimize

/// A named candidate model whose factory returns a **new, unfitted** instance on every call.
///
/// Wrap preprocessing and the estimator together, for example in a `ClassificationPipeline` or
/// `RegressionPipeline`, so preprocessing is refit inside each cross-validation fold.
public struct PipelineCandidate<Model>: Sendable {
    /// Display name used in reports.
    public let name: String
    /// Creates a fresh unfitted model. Called once per fold and once for the final refit.
    public let make: @Sendable () throws -> Model

    /// Creates a candidate.
    /// - Parameters:
    ///   - name: Display name used in reports.
    ///   - make: Factory returning a new, unfitted model on every call.
    public init(name: String, make: @escaping @Sendable () throws -> Model) {
        self.name = name
        self.make = make
    }
}

/// Classification score computed on each validation fold. Higher is better for every case.
public enum ClassificationScore: String, Sendable, CaseIterable {
    /// Fraction of correctly predicted labels.
    case accuracy
    /// Mean per-class recall, robust to class imbalance.
    case balancedAccuracy
    /// Unweighted mean of per-class F1 scores over labels present in the fold.
    case macroF1
}

/// Regression score computed on each validation fold.
public enum RegressionScore: String, Sendable, CaseIterable {
    /// Root mean squared error (lower is better).
    case rmse
    /// Mean absolute error (lower is better).
    case mae
    /// Coefficient of determination (higher is better).
    case r2

    /// `true` when larger values indicate a better model.
    public var higherIsBetter: Bool { self == .r2 }
}

/// Cross-validated result for one candidate.
public struct CandidateReport: Sendable, Equatable {
    /// Candidate name.
    public let name: String
    /// Score on each validation fold, in fold order.
    public let foldScores: [Double]
    /// Mean of `foldScores`.
    public let meanScore: Double
    /// Sample standard deviation of `foldScores` (`0` for a single fold).
    public let standardDeviation: Double

    /// Creates a report from fold scores.
    /// - Parameters:
    ///   - name: Candidate name.
    ///   - foldScores: Score on each validation fold.
    public init(name: String, foldScores: [Double]) {
        self.name = name
        self.foldScores = foldScores
        let n = Double(foldScores.count)
        let mean = foldScores.isEmpty ? .nan : foldScores.reduce(0, +) / n
        self.meanScore = mean
        self.standardDeviation = foldScores.count < 2 ? 0
            : (foldScores.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / (n - 1)).squareRoot()
    }
}

/// Progress of a cross-validation run: completed fold fits out of the total.
public struct CrossValidationProgress: Sendable, Equatable {
    /// Candidate currently being evaluated.
    public let candidate: String
    /// Fold fits completed so far across all candidates.
    public let completed: Int
    /// Total fold fits in the run (`candidates × folds`).
    public let total: Int
}

/// Leakage-safe k-fold model selection over prepared supervised data.
///
/// Every fold builds a fresh model from the candidate factory, fits it on the training rows only, and scores it on
/// the held-out rows, so preprocessing inside a pipeline never sees validation rows. Folds are deterministic for a
/// given `seed`; classification folds are stratified by label. Candidates and folds run sequentially, the task is
/// checked for cancellation before every fit, and `progress` is called after every fold.
public enum PipelineCrossValidation {

    /// Cross-validates classification candidates and returns reports sorted best-first (ties keep input order).
    /// - Parameters:
    ///   - candidates: Candidates to evaluate; names must be unique.
    ///   - data: Observations with integer-valued class targets.
    ///   - folds: Number of folds, at least 2 and at most the row count.
    ///   - seed: Seed for the fold assignment.
    ///   - scoring: Score computed on each validation fold.
    ///   - progress: Optional callback after every completed fold.
    /// - Throws: `SwiftMLError.invalidParameter` for invalid settings, `CancellationError` when cancelled, and any
    ///   error thrown by a candidate factory or estimator.
    /// - Returns: One report per candidate, best mean score first.
    public static func evaluate(
        classifiers candidates: [PipelineCandidate<any ClassifierEstimator>],
        data: PreparedSupervisedBatch,
        folds: Int = 5,
        seed: UInt64 = 42,
        scoring: ClassificationScore = .accuracy,
        progress: (@Sendable (CrossValidationProgress) -> Void)? = nil
    ) async throws -> [CandidateReport] {
        let labels = try data.targets.map { value -> Int in
            guard value.isFinite, let intValue = Int(exactly: value) else {
                throw SwiftMLError.invalidParameter("Classification targets must be integer-valued and fit in Int, got \(value)")
            }
            return intValue
        }
        let assignment = try FoldAssignment.stratified(labels: labels, folds: folds, seed: seed)
        try validate(candidates.map(\.name))
        var reports: [CandidateReport] = []
        var completed = 0
        for candidate in candidates {
            var scores: [Double] = []
            for fold in 0..<folds {
                try Task.checkCancellation()
                let (train, test) = try assignment.split(data, fold: fold)
                let model = try candidate.make()
                try await model.fit(train)
                let predicted = try await model.predict(features: test.features)
                let truth = try test.targets.map { value -> Int in
                    guard value.isFinite, let intValue = Int(exactly: value) else {
                        throw SwiftMLError.invalidParameter("Classification targets must be integer-valued and fit in Int, got \(value)")
                    }
                    return intValue
                }
                scores.append(score(scoring, truth: truth, predicted: predicted))
                completed += 1
                progress?(CrossValidationProgress(candidate: candidate.name, completed: completed,
                                                  total: candidates.count * folds))
            }
            reports.append(CandidateReport(name: candidate.name, foldScores: scores))
        }
        return rank(reports, higherIsBetter: true)
    }

    /// Cross-validates regression candidates and returns reports sorted best-first (ties keep input order).
    /// - Parameters:
    ///   - candidates: Candidates to evaluate; names must be unique.
    ///   - data: Observations with finite targets.
    ///   - folds: Number of folds, at least 2 and at most the row count.
    ///   - seed: Seed for the fold assignment.
    ///   - scoring: Score computed on each validation fold.
    ///   - progress: Optional callback after every completed fold.
    /// - Throws: `SwiftMLError.invalidParameter` for invalid settings, `CancellationError` when cancelled, and any
    ///   error thrown by a candidate factory or estimator.
    /// - Returns: One report per candidate, best mean score first (lowest for `.rmse` / `.mae`).
    public static func evaluate(
        regressors candidates: [PipelineCandidate<any RegressorEstimator>],
        data: PreparedSupervisedBatch,
        folds: Int = 5,
        seed: UInt64 = 42,
        scoring: RegressionScore = .rmse,
        progress: (@Sendable (CrossValidationProgress) -> Void)? = nil
    ) async throws -> [CandidateReport] {
        let assignment = try FoldAssignment.shuffled(count: data.features.rowCount, folds: folds, seed: seed)
        try validate(candidates.map(\.name))
        var reports: [CandidateReport] = []
        var completed = 0
        for candidate in candidates {
            var scores: [Double] = []
            for fold in 0..<folds {
                try Task.checkCancellation()
                let (train, test) = try assignment.split(data, fold: fold)
                let model = try candidate.make()
                try await model.fit(train)
                let predicted = try await model.predict(features: test.features)
                scores.append(score(scoring, truth: test.targets, predicted: predicted))
                completed += 1
                progress?(CrossValidationProgress(candidate: candidate.name, completed: completed,
                                                  total: candidates.count * folds))
            }
            reports.append(CandidateReport(name: candidate.name, foldScores: scores))
        }
        return rank(reports, higherIsBetter: scoring.higherIsBetter)
    }

    // MARK: - Internals

    private static func validate(_ names: [String]) throws {
        guard !names.isEmpty else { throw SwiftMLError.invalidParameter("At least one candidate is required") }
        guard Set(names).count == names.count else {
            throw SwiftMLError.invalidParameter("Candidate names must be unique")
        }
    }

    private static func rank(_ reports: [CandidateReport], higherIsBetter: Bool) -> [CandidateReport] {
        reports.enumerated().sorted { lhs, rhs in
            let (a, b) = (lhs.element.meanScore, rhs.element.meanScore)
            if a.isNaN != b.isNaN { return b.isNaN }
            if a != b && !a.isNaN { return higherIsBetter ? a > b : a < b }
            return lhs.offset < rhs.offset
        }.map(\.element)
    }

    static func score(_ scoring: ClassificationScore, truth: [Int], predicted: [Int]) -> Double {
        switch scoring {
        case .accuracy:
            return Metrics.accuracy(yTrue: truth, yPred: predicted)
        case .balancedAccuracy:
            return Metrics.balancedAccuracy(yTrue: truth, yPred: predicted)
        case .macroF1:
            let classes = Set(truth).union(predicted).sorted()
            guard !classes.isEmpty else { return .nan }
            let f1 = classes.map { Metrics.f1Score(yTrue: truth, yPred: predicted, label: $0) }
            return f1.reduce(0, +) / Double(f1.count)
        }
    }

    static func score(_ scoring: RegressionScore, truth: [Double], predicted: [Double]) -> Double {
        switch scoring {
        case .rmse: return Metrics.rootMeanSquaredError(yTrue: truth, yPred: predicted)
        case .mae: return Metrics.meanAbsoluteError(yTrue: truth, yPred: predicted)
        case .r2: return Metrics.r2Score(yTrue: truth, yPred: predicted)
        }
    }
}

/// Deterministic assignment of row indices to folds.
struct FoldAssignment {
    /// `foldOf[row]` is the validation fold of each row.
    let foldOf: [Int]
    let folds: Int

    static func shuffled(count: Int, folds: Int, seed: UInt64) throws -> FoldAssignment {
        try check(count: count, folds: folds)
        var rng = SplitMix64(seed: seed)
        var order = Array(0..<count)
        order.shuffle(using: &rng)
        var foldOf = [Int](repeating: 0, count: count)
        for (position, row) in order.enumerated() { foldOf[row] = position % folds }
        return FoldAssignment(foldOf: foldOf, folds: folds)
    }

    /// Stratified: rows of each label are shuffled and dealt round-robin, continuing the deal across labels so every
    /// fold receives rows even when a class has fewer members than `folds`.
    static func stratified(labels: [Int], folds: Int, seed: UInt64) throws -> FoldAssignment {
        try check(count: labels.count, folds: folds)
        var rng = SplitMix64(seed: seed)
        var foldOf = [Int](repeating: 0, count: labels.count)
        var next = 0
        let groups = Dictionary(grouping: labels.indices, by: { labels[$0] })
        for label in groups.keys.sorted() {
            var rows = groups[label]!
            rows.shuffle(using: &rng)
            for row in rows {
                foldOf[row] = next % folds
                next += 1
            }
        }
        return FoldAssignment(foldOf: foldOf, folds: folds)
    }

    private static func check(count: Int, folds: Int) throws {
        guard folds >= 2 else { throw SwiftMLError.invalidParameter("folds must be at least 2, got \(folds)") }
        guard count >= folds else {
            throw SwiftMLError.invalidParameter("folds (\(folds)) cannot exceed the row count (\(count))")
        }
    }

    func split(_ data: PreparedSupervisedBatch, fold: Int) throws -> (train: PreparedSupervisedBatch,
                                                                       test: PreparedSupervisedBatch) {
        var train: [Int] = []
        var test: [Int] = []
        for (row, f) in foldOf.enumerated() {
            if f == fold { test.append(row) } else { train.append(row) }
        }
        return (try data.selectingRows(train), try data.selectingRows(test))
    }
}

/// SplitMix64: small, fast, platform-independent PRNG for reproducible fold assignment.
struct SplitMix64: RandomNumberGenerator {
    private var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
