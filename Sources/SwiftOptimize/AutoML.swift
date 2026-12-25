import Foundation
import SwiftDataFrame
import SwiftML

// MARK: - Task Type

/// Specifies the machine learning problem domain for an AutoML session.
public struct AutoMLTaskType: Sendable, Equatable, Hashable, Codable, CustomStringConvertible {
    /// Stable string identifier for the task type.
    public let rawValue: String

    /// Textual representation of the task type.
    public var description: String { rawValue }

    internal init(rawValue: String) {
        self.rawValue = rawValue
    }

    /// Decodes a task type from a single-value string representation.
    /// - Parameter decoder: Decoder containing the string identifier.
    /// - Throws: `DecodingError` if the encoded value is not a valid string.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        self.rawValue = try container.decode(String.self)
    }

    /// Encodes the task type as its stable string identifier.
    /// - Parameter encoder: Target encoder.
    /// - Throws: `EncodingError` if encoding fails.
    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }

    /// Inferred from target values using a conservative rule (see ``AutoML`` documentation).
    /// Throws ``AutoMLError/ambiguousTaskType(uniqueValues:sampleCount:)`` when the rule
    /// cannot decide with confidence; pass an explicit task type in that case.
    public static let auto = AutoMLTaskType(rawValue: "auto")
    /// Discrete classification. Every target must be a finite whole number.
    public static let classification = AutoMLTaskType(rawValue: "classification")
    /// Continuous regression.
    public static let regression = AutoMLTaskType(rawValue: "regression")
}

// MARK: - Strategy

/// AutoML search strategy.
public struct AutoMLStrategy: Sendable, Equatable, Hashable, CustomStringConvertible {
    /// Stable string identifier for the AutoML strategy.
    public let rawValue: String

    /// Textual representation of the strategy.
    public var description: String { rawValue }

    internal init(rawValue: String) {
        self.rawValue = rawValue
    }

    /// Evaluates a fixed set of baseline architectures with default hyperparameters:
    /// Logistic/Linear Regression, Decision Tree, Random Forest and MLP.
    public static let modelSelection = AutoMLStrategy(rawValue: "modelSelection")

    /// Evaluates deterministic hyperparameter grids over ``ParameterSpace`` across candidate model families.
    public static let gridSearch = AutoMLStrategy(rawValue: "gridSearch")

    /// Evaluates deterministic seeded random hyperparameter samples over ``ParameterSpace`` across candidate model families.
    public static let randomSearch = AutoMLStrategy(rawValue: "randomSearch")

    /// Evaluates hyperparameter configurations per model family using Gaussian Process Bayesian optimization.
    public static let bayesian = AutoMLStrategy(rawValue: "bayesian")

    /// Evaluates hyperparameter configurations per model family using multi-fidelity Hyperband search.
    public static let hyperband = AutoMLStrategy(rawValue: "hyperband")
}

// MARK: - Errors

/// Errors thrown by ``AutoML``.
public enum AutoMLError: Error, LocalizedError, Sendable, Equatable {
    /// Features/targets are empty or their counts differ.
    case invalidInput(String)
    /// Fewer samples than cross-validation folds.
    case insufficientSamples(count: Int, required: Int)
    /// Target contains a single unique value; nothing can be learned or ranked.
    case constantTarget
    /// `.auto` could not confidently decide between classification and regression.
    case ambiguousTaskType(uniqueValues: Int, sampleCount: Int)
    /// Explicit `.classification` was requested but a target is not a finite whole number.
    case nonIntegerClassLabel(Double)
    /// A class has fewer samples than folds, so stratified CV cannot place it in every fold.
    case insufficientClassSamples(label: Int, count: Int, required: Int)
    /// Every candidate failed on at least one fold.
    case allCandidatesFailed([AutoMLCandidateFailure])

    /// Localized human-readable error message.
    public var errorDescription: String? {
        switch self {
        case .invalidInput(let msg):
            return "Invalid AutoML input: \(msg)"
        case .insufficientSamples(let count, let required):
            return "AutoML needs at least \(required) samples for cross-validation, got \(count)."
        case .constantTarget:
            return "Target has a single unique value; AutoML cannot train or rank models."
        case .ambiguousTaskType(let unique, let n):
            return "Cannot infer task type: \(unique) distinct integer target values across \(n) samples. Pass taskType: .classification or .regression explicitly."
        case .nonIntegerClassLabel(let v):
            return "Classification requires whole-number class labels, found \(v)."
        case .insufficientClassSamples(let label, let count, let required):
            return "Class \(label) has \(count) sample(s); stratified \(required)-fold cross-validation needs at least \(required)."
        case .allCandidatesFailed(let failures):
            let details = failures.map { "\($0.name): \($0.reason)" }.joined(separator: "; ")
            return "All AutoML candidates failed during cross-validation (\(details))."
        }
    }
}

// MARK: - Leaderboard

/// Cross-validated result for a single candidate model.
public struct AutoMLLeaderboardEntry: Sendable, Equatable {
    /// Estimator type name, e.g. `"RandomForestClassifier"`.
    public let name: String
    /// Hyperparameters used for this candidate.
    public let parameters: [String: String]
    /// Name of the ranking metric: `"macroF1"` (classification) or `"r2"` (regression).
    public let metricName: String
    /// Mean of ``foldScores`` — the ranking key (higher is better).
    public let meanScore: Double
    /// Population standard deviation of ``foldScores``.
    public let stdScore: Double
    /// Ranking metric computed independently on each validation fold.
    public let foldScores: [Double]
    /// Wall-clock time spent fitting and predicting across all folds, in seconds.
    public let fitDuration: TimeInterval

    /// Human-readable label combining name and parameters, e.g. `"RandomForestClassifier (maxDepth: 5, nEstimators: 15)"`.
    public var displayName: String {
        guard !parameters.isEmpty else { return name }
        let params = parameters.keys.sorted().map { "\($0): \(parameters[$0]!)" }.joined(separator: ", ")
        return "\(name) (\(params))"
    }
}

/// A candidate that was excluded from the leaderboard because it failed on at least one fold.
public struct AutoMLCandidateFailure: Sendable, Equatable {
    /// Candidate display name.
    public let name: String
    /// Error description from the failing fold.
    public let reason: String
}

/// A trained model instance returned by AutoML after refitting on the full training dataset.
public enum AutoMLFittedModel: Persistable, CoreMLExportable {
    /// Fitted classification model conforming to `ClassifierEstimator`.
    case classifier(any ClassifierEstimator)
    /// Fitted regression model conforming to `RegressorEstimator`.
    case regressor(any RegressorEstimator)

    /// Exports the refitted AutoML model as binary Apple Core ML `.mlmodel` `Data`.
    ///
    /// Delegates to the underlying estimator's ``CoreMLExportable`` conformance, enabling
    /// ``CoreMLExportable/writeCoreML(to:featureNames:outputName:)``,
    /// ``CoreMLExportable/writeMLPackage(to:featureNames:outputName:author:description:)``, and
    /// ``CoreMLExportable/exportCompiledCoreML(to:featureNames:outputName:author:description:)``.
    ///
    /// - Parameters:
    ///   - featureNames: Ordered list of input feature column names matching training order.
    ///   - outputName: Name of the predicted output feature. Defaults to `"prediction"`.
    /// - Throws: ``SwiftMLError/exportFailed(_:)`` if the wrapped custom estimator does not conform
    ///   to ``CoreMLExportable``, or any error thrown by the underlying estimator's export.
    /// - Returns: Binary `.mlmodel` payload data.
    public func exportCoreML(featureNames: [String], outputName: String = "prediction") async throws -> Data {
        switch self {
        case .classifier(let model):
            guard let exportable = model as? any CoreMLExportable else {
                throw SwiftMLError.exportFailed(
                    "Wrapped classifier \(type(of: model)) does not conform to CoreMLExportable."
                )
            }
            return try await exportable.exportCoreML(featureNames: featureNames, outputName: outputName)
        case .regressor(let model):
            guard let exportable = model as? any CoreMLExportable else {
                throw SwiftMLError.exportFailed(
                    "Wrapped regressor \(type(of: model)) does not conform to CoreMLExportable."
                )
            }
            return try await exportable.exportCoreML(featureNames: featureNames, outputName: outputName)
        }
    }

    /// Predicts output values (class labels or continuous predictions) for the given features.
    public func predict(features: [[Double]]) async throws -> [Double] {
        switch self {
        case .classifier(let c):
            let labels = try await c.predict(features: features)
            return labels.map(Double.init)
        case .regressor(let r):
            return try await r.predict(features: features)
        }
    }

    /// Saves the refitted AutoML model as JSON (`EstimatorModelState`, or pipeline archive when wrapping
    /// preprocessing transformers) using security-scoped file access.
    /// - Parameter url: Destination file URL.
    /// - Throws: `SwiftMLError.notFitted` or `SwiftMLError.unsupportedOperation` if the underlying estimator cannot be serialized, or encoding/I/O errors.
    public func save(to url: URL) async throws {
        let data = try await serializedArchiveData()
        try SecurityScopedFileAccess.writeData(data, to: url, options: .atomic)
    }

    /// Loads a refitted AutoML model saved with ``save(to:)``; it predicts without retraining.
    /// - Parameter url: Source file URL.
    /// - Throws: I/O or decoding errors, or `SwiftMLError.invalidInput` if the saved state is malformed.
    /// - Returns: A restored ``AutoMLFittedModel`` (`.classifier` or `.regressor`).
    public static func load(from url: URL) async throws -> AutoMLFittedModel {
        let data = try SecurityScopedFileAccess.readData(from: url)
        return try decodeSerializedArchiveData(data)
    }

    internal func serializedArchiveData() async throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        switch self {
        case .classifier(let classifier):
            if let pipeline = classifier as? ClassificationPipeline {
                let archive = AutoMLPipelineArchive(
                    kind: .classification,
                    featureNames: pipeline.fittedFeatureNames,
                    steps: try pipeline.transformers.map { try TransformerState($0) },
                    estimator: try await EstimatorModelState(classifier: pipeline.estimator)
                )
                return try encoder.encode(archive)
            } else {
                let state = try await EstimatorModelState(classifier: classifier)
                return try encoder.encode(state)
            }
        case .regressor(let regressor):
            if let pipeline = regressor as? RegressionPipeline {
                let archive = AutoMLPipelineArchive(
                    kind: .regression,
                    featureNames: pipeline.preparedFeatureNames,
                    steps: try pipeline.transformers.map { try TransformerState($0) },
                    estimator: try await EstimatorModelState(regressor: pipeline.estimator)
                )
                return try encoder.encode(archive)
            } else {
                let state = try await EstimatorModelState(regressor: regressor)
                return try encoder.encode(state)
            }
        }
    }

    internal static func decodeSerializedArchiveData(_ data: Data) throws -> AutoMLFittedModel {
        let decoder = JSONDecoder()
        if let archive = try? decoder.decode(AutoMLPipelineArchive.self, from: data) {
            guard archive.autoMLPipelineVersion == 1 else {
                throw SwiftMLError.unsupportedFormat(
                    "Unsupported AutoMLPipelineArchive version \(archive.autoMLPipelineVersion); expected 1."
                )
            }
            let transformers = try archive.steps.map { try $0.makeTransformer() }
            switch archive.kind {
            case .classification:
                let estimator = try archive.estimator.makeClassifier()
                return .classifier(ClassificationPipeline(
                    transformers: transformers,
                    estimator: estimator,
                    fittedFeatureNames: archive.featureNames
                ))
            case .regression:
                let estimator = try archive.estimator.makeRegressor()
                return .regressor(RegressionPipeline(
                    transformers: transformers,
                    estimator: estimator,
                    fittedFeatureNames: archive.featureNames
                ))
            }
        }
        let state = try decoder.decode(EstimatorModelState.self, from: data)
        switch state {
        case .logisticRegression, .decisionTreeClassifier, .randomForestClassifier,
             .mlpClassifier, .oneVsRest, .linearSVC,
             .histGradientBoostingClassifier, .calibratedClassifier:
            return .classifier(try state.makeClassifier())
        case .linearRegression, .decisionTreeRegressor, .randomForestRegressor,
             .gradientBoostedTreesRegressor, .mlpRegressor, .histGradientBoostingRegressor:
            return .regressor(try state.makeRegressor())
        }
    }
}

private struct AutoMLPipelineArchive: Codable, Sendable {
    enum Kind: String, Codable, Sendable {
        case classification
        case regression
    }

    let autoMLPipelineVersion: Int
    let kind: Kind
    let featureNames: [String]?
    let steps: [TransformerState]
    let estimator: EstimatorModelState

    init(kind: Kind, featureNames: [String]?, steps: [TransformerState], estimator: EstimatorModelState) {
        self.autoMLPipelineVersion = 1
        self.kind = kind
        self.featureNames = featureNames
        self.steps = steps
        self.estimator = estimator
    }
}

// MARK: - AutoML

/// Automated model selection with stratified cross-validation.
///
/// ## Pipeline
/// 1. Resolve the task type (explicit or `.auto`).
/// 2. Split with ``StratifiedKFold`` (classification) or shuffled ``KFold`` (regression).
/// 3. Fit every candidate on every fold; score each fold with ``EvaluationHarness``.
/// 4. Rank by mean fold score (macro F1 or R²), tie-break by lower std, then candidate order.
/// 5. Return the winner's pooled out-of-fold `EvaluationReport`.
///
/// ## Task Type Inference (`.auto`)
/// - Any non-integer or non-finite target → regression.
/// - Integer targets with at most ``autoClassificationMaxClasses`` distinct values → classification.
/// - Integer targets with more than `max(autoClassificationMaxClasses, n / 2)` distinct values → regression.
/// - Otherwise → throws ``AutoMLError/ambiguousTaskType(uniqueValues:sampleCount:)``.
///
/// ## Time Budget Semantics
/// `timeBudgetSeconds` is a **soft** deadline:
/// - It is checked before each candidate and before each fold.
/// - A fit already in progress is **not** interrupted (SwiftML estimators do not support mid-fit cancellation).
/// - The first candidate always runs to completion, so a successful call returns at least one
///   leaderboard entry. Total wall time can exceed the budget by one candidate-fold fit
///   (or by one full candidate when the budget expires during the first one).
/// - Candidates cut off by the deadline are simply not evaluated; they are not reported as failures.
///
/// ## Cancellation
/// Parent `Task` cancellation is honoured at the same checkpoints and throws `CancellationError`.
///
/// ## Concurrency & Determinism
/// Candidates and folds run sequentially inside the actor: deterministic ordering, bounded memory,
/// and no CPU oversubscription from nested parallel fits. `seed` controls fold shuffling and is
/// forwarded to stochastic estimators (Random Forest, MLP).
public actor AutoML {
    /// Maximum number of distinct integer values for `.auto` to classify targets without ambiguity.
    public static let autoClassificationMaxClasses = 10

    /// Soft time budget in seconds (see *Time Budget Semantics*).
    public private(set) var timeBudgetSeconds: Double
    /// Model search strategy.
    public private(set) var strategy: AutoMLStrategy
    /// Requested task type.
    public private(set) var taskType: AutoMLTaskType
    /// Number of cross-validation folds (must be ≥ 2).
    public private(set) var nFolds: Int
    /// Seed for fold shuffling and stochastic estimators.
    public private(set) var seed: Int
    /// Search budget controlling trial limits, duration caps, and bounded concurrency for search strategies.
    public private(set) var budget: SearchBudget
    /// Number of random or Bayesian hyperparameter trials per model family for `.randomSearch` and `.bayesian`.
    public private(set) var searchIterations: Int
    /// 64-bit seed used by search strategies (`.randomSearch`, `.bayesian`, `.hyperband`) for deterministic sampling.
    public private(set) var searchSeed: UInt64
    /// Whether search strategies include inside-fold `"imputer"` and `"scaler"` preprocessing dimensions.
    public private(set) var includePreprocessingSearch: Bool
    /// Termination reason recorded by `.gridSearch`, `.randomSearch`, `.bayesian`, or `.hyperband` during the latest `fit` call.
    public private(set) var searchTerminationReason: SearchTerminationReason?

    /// Profile and ``TargetLeakageDetector`` warnings captured during the latest `fit(dataFrame:...)` call, or `nil`.
    public private(set) var lastDataProfile: AutoMLDataProfile?
    /// Task type resolved during the last `fit` call.
    public private(set) var resolvedTaskType: AutoMLTaskType?
    /// Display name of the winning candidate.
    public private(set) var bestModelName: String?
    /// Mean cross-validation score of the winning candidate.
    public private(set) var bestScore: Double?
    /// Ranked candidates (best first).
    public private(set) var leaderboard: [AutoMLLeaderboardEntry] = []
    /// Candidates excluded from the leaderboard because they failed on a fold.
    public private(set) var failedCandidates: [AutoMLCandidateFailure] = []
    /// Candidate specification of the winning model from the latest `fit` run.
    private var bestCandidateSpec: CandidateSpec?
    /// Ranked candidate specifications (best first) from the latest `fit` run.
    internal var rankedCandidateSpecs: [(entry: AutoMLLeaderboardEntry, candidate: CandidateSpec)] = []
    /// Refitted instance of the winning model trained on all samples, if `refitBestModel` was called.
    public private(set) var fittedBestModel: AutoMLFittedModel?

    /// Creates a new AutoML controller.
    /// - Parameters:
    ///   - timeBudgetSeconds: Soft time budget in seconds (default: 60).
    ///   - strategy: Search strategy (default: `.modelSelection`).
    ///   - taskType: Problem domain (default: `.auto`).
    ///   - nFolds: Number of cross-validation folds, at least 2 (default: 3).
    ///   - seed: Random seed (default: 42).
    ///   - budget: Search budget for `.gridSearch`, `.randomSearch`, `.bayesian`, and `.hyperband` strategies (default: `SearchBudget()`).
    ///   - searchIterations: Trials per model family for `.randomSearch` and `.bayesian` (default: 8).
    ///   - includePreprocessingSearch: When `true`, searches inside-fold imputation and scaling dimensions and wraps refitted models in a pipeline (default: `false`).
    public init(
        timeBudgetSeconds: Double = 60.0,
        strategy: AutoMLStrategy = .modelSelection,
        taskType: AutoMLTaskType = .auto,
        nFolds: Int = 3,
        seed: Int = 42,
        budget: SearchBudget = SearchBudget(),
        searchIterations: Int = 8,
        includePreprocessingSearch: Bool = false
    ) {
        self.timeBudgetSeconds = timeBudgetSeconds
        self.strategy = strategy
        self.taskType = taskType
        self.nFolds = nFolds
        self.seed = seed
        self.searchSeed = UInt64(bitPattern: Int64(seed))
        self.budget = budget
        self.searchIterations = searchIterations
        self.includePreprocessingSearch = includePreprocessingSearch
    }

    /// Creates a new AutoML controller with an explicit 64-bit search seed.
    /// - Parameters:
    ///   - timeBudgetSeconds: Soft time budget in seconds (default: 60).
    ///   - strategy: Search strategy (default: `.modelSelection`).
    ///   - taskType: Problem domain (default: `.auto`).
    ///   - nFolds: Number of cross-validation folds, at least 2 (default: 3).
    ///   - budget: Search budget for `.gridSearch`, `.randomSearch`, `.bayesian`, and `.hyperband` strategies (default: `SearchBudget()`).
    ///   - searchIterations: Trials per model family for `.randomSearch` and `.bayesian` (default: 8).
    ///   - seed: 64-bit random seed for deterministic fold shuffling and hyperparameter sampling.
    ///   - includePreprocessingSearch: When `true`, searches inside-fold imputation and scaling dimensions and wraps refitted models in a pipeline (default: `false`).
    public init(
        timeBudgetSeconds: Double = 60.0,
        strategy: AutoMLStrategy = .modelSelection,
        taskType: AutoMLTaskType = .auto,
        nFolds: Int = 3,
        budget: SearchBudget = SearchBudget(),
        searchIterations: Int = 8,
        seed: UInt64,
        includePreprocessingSearch: Bool = false
    ) {
        self.timeBudgetSeconds = timeBudgetSeconds
        self.strategy = strategy
        self.taskType = taskType
        self.nFolds = nFolds
        self.seed = Int(truncatingIfNeeded: seed)
        self.searchSeed = seed
        self.budget = budget
        self.searchIterations = searchIterations
        self.includePreprocessingSearch = includePreprocessingSearch
    }

    /// Runs model selection with cross-validation.
    /// - Parameters:
    ///   - features: Training samples of shape `[n, p]`.
    ///   - targets: Class labels (whole numbers) or continuous values, length `n`.
    /// - Returns: Pooled out-of-fold metrics of the winning candidate plus `cv_score`, `cv_std`
    ///   and `time_spent_seconds`. Classification reports include the confusion matrix.
    /// - Throws: ``AutoMLError`` for invalid or ambiguous input, `CancellationError` if the parent task is cancelled.
    public func fit(features: [[Double]], targets: [Double]) async throws -> EvaluationReport {
        try await fitInternal(
            features: features,
            targets: targets,
            forcePreprocessingSearch: false,
            dataProfile: nil
        )
    }

    internal func fitInternal(
        features: [[Double]],
        targets: [Double],
        forcePreprocessingSearch: Bool,
        dataProfile: AutoMLDataProfile?
    ) async throws -> EvaluationReport {
        guard nFolds >= 2 else {
            throw AutoMLError.invalidInput("nFolds must be at least 2, got \(nFolds)")
        }
        if (strategy == .randomSearch || strategy == .bayesian), searchIterations <= 0 {
            throw AutoMLError.invalidInput("searchIterations must be at least 1, got \(searchIterations)")
        }
        if let maxTrials = budget.maxTrials, maxTrials <= 0 {
            throw AutoMLError.invalidInput("budget.maxTrials must be at least 1, got \(maxTrials)")
        }
        guard !features.isEmpty, !targets.isEmpty else {
            throw AutoMLError.invalidInput("features and targets must not be empty")
        }
        guard features.count == targets.count else {
            throw AutoMLError.invalidInput("features count (\(features.count)) does not match targets count (\(targets.count))")
        }
        guard features.count >= nFolds else {
            throw AutoMLError.insufficientSamples(count: features.count, required: nFolds)
        }
        try Task.checkCancellation()

        let startTime = Date()
        let deadline = startTime.addingTimeInterval(timeBudgetSeconds)
        let priorState = (
            leaderboard: self.leaderboard,
            failedCandidates: self.failedCandidates,
            bestModelName: self.bestModelName,
            bestScore: self.bestScore,
            bestCandidateSpec: self.bestCandidateSpec,
            rankedCandidateSpecs: self.rankedCandidateSpecs,
            fittedBestModel: self.fittedBestModel,
            searchTerminationReason: self.searchTerminationReason,
            lastDataProfile: self.lastDataProfile,
            resolvedTaskType: self.resolvedTaskType
        )
        do {
            return try await performFitInternal(
                features: features,
                targets: targets,
                dataProfile: dataProfile,
                forcePreprocessingSearch: forcePreprocessingSearch,
                startTime: startTime,
                deadline: deadline
            )
        } catch {
            self.leaderboard = priorState.leaderboard
            self.failedCandidates = priorState.failedCandidates
            self.bestModelName = priorState.bestModelName
            self.bestScore = priorState.bestScore
            self.bestCandidateSpec = priorState.bestCandidateSpec
            self.rankedCandidateSpecs = priorState.rankedCandidateSpecs
            self.fittedBestModel = priorState.fittedBestModel
            self.searchTerminationReason = priorState.searchTerminationReason
            self.lastDataProfile = priorState.lastDataProfile
            self.resolvedTaskType = priorState.resolvedTaskType
            throw error
        }
    }

    private func performFitInternal(
        features: [[Double]],
        targets: [Double],
        dataProfile: AutoMLDataProfile?,
        forcePreprocessingSearch: Bool,
        startTime: Date,
        deadline: Date
    ) async throws -> EvaluationReport {
        leaderboard = []
        failedCandidates = []
        bestModelName = nil
        bestScore = nil
        bestCandidateSpec = nil
        rankedCandidateSpecs = []
        fittedBestModel = nil
        searchTerminationReason = nil
        lastDataProfile = dataProfile

        let usePreprocessing = includePreprocessingSearch || forcePreprocessingSearch

        // 1. Task type
        let isClassification = try Self.resolveTaskType(targets: targets, requestedTaskType: taskType)
        resolvedTaskType = isClassification ? .classification : .regression

        // 2. Folds
        let folds = try Self.makeCVFolds(
            features: features,
            targets: targets,
            isClassification: isClassification,
            nFolds: nFolds,
            seed: seed
        )

        // 3. Evaluate candidates
        let metricName = isClassification ? "macroF1" : "r2"

        struct Evaluated: Sendable {
            let entry: AutoMLLeaderboardEntry
            let candidate: CandidateSpec
            let order: Int
            let fidelity: Int
            let pooledTrue: [Double]
            let pooledPred: [Double]
        }
        var evaluated: [Evaluated] = []
        var failures: [AutoMLCandidateFailure] = []

        if strategy == .gridSearch || strategy == .randomSearch {
            let candidates = try Self.searchCandidates(
                strategy: strategy,
                isClassification: isClassification,
                searchIterations: searchIterations,
                searchSeed: searchSeed,
                estimatorSeed: seed,
                includePreprocessing: usePreprocessing
            )
            let effectiveBudget = Self.mergedBudget(budget: budget, timeBudgetSeconds: timeBudgetSeconds)
            let cappedCount = effectiveBudget.maxTrials.map { min($0, candidates.count) } ?? candidates.count

            enum CandidateOutcome: Sendable {
                case succeeded(CandidateSpec, [Double], [Double])
                case failed(name: String, reason: String)
            }

            let summary = try await HyperparameterSearch.executeTrials(
                trialCount: cappedCount,
                totalRequested: candidates.count,
                budget: effectiveBudget
            ) { index in
                let candidate = candidates[index]
                do {
                    let result = try await Self.evaluateCandidateOnFolds(
                        candidate: candidate,
                        folds: folds,
                        isClassification: isClassification,
                        metricName: metricName
                    )
                    return (
                        foldScores: result.foldScores,
                        payload: CandidateOutcome.succeeded(candidate, result.pooledTrue, result.pooledPred)
                    )
                } catch is CancellationError {
                    throw CancellationError()
                } catch {
                    return (
                        foldScores: [0.0],
                        payload: CandidateOutcome.failed(name: candidate.displayName, reason: error.localizedDescription)
                    )
                }
            }

            try Task.checkCancellation()
            searchTerminationReason = summary.terminationReason

            for trial in summary.trials {
                switch trial.payload {
                case .succeeded(let candidate, let pooledTrue, let pooledPred):
                    let entry = AutoMLLeaderboardEntry(
                        name: candidate.name,
                        parameters: candidate.parameters,
                        metricName: metricName,
                        meanScore: trial.meanScore,
                        stdScore: trial.stdScore,
                        foldScores: trial.foldScores,
                        fitDuration: trial.durationSeconds
                    )
                    evaluated.append(Evaluated(
                        entry: entry,
                        candidate: candidate,
                        order: trial.trialIndex,
                        fidelity: 1,
                        pooledTrue: pooledTrue,
                        pooledPred: pooledPred
                    ))
                case .failed(let name, let reason):
                    failures.append(AutoMLCandidateFailure(name: name, reason: reason))
                }
            }
        } else if strategy == .bayesian || strategy == .hyperband {
            let families = Self.modelFamilySearchSpecs(
                isClassification: isClassification,
                includePreprocessing: usePreprocessing
            )
            let baseBudget = Self.mergedBudget(budget: budget, timeBudgetSeconds: timeBudgetSeconds)
            let clock = ContinuousClock()
            let searchStart = clock.now
            let searchDeadline = baseBudget.maxDuration.map { searchStart.advanced(by: $0) }

            var remainingTrials = baseBudget.maxTrials
            var globalOrderOffset = 0
            var sawCancellation = false
            var hitTimeLimit = false
            var hitTrialLimit = false

            let maxResource = 9
            let minResource = 1
            let reductionFactor = 3

            for (familyIndex, family) in families.enumerated() {
                if Task.isCancelled {
                    if evaluated.isEmpty && failures.isEmpty {
                        throw CancellationError()
                    }
                    sawCancellation = true
                    break
                }
                if let searchDeadline, clock.now >= searchDeadline, !evaluated.isEmpty || !failures.isEmpty {
                    hitTimeLimit = true
                    break
                }
                if let rem = remainingTrials, rem <= 0 {
                    hitTrialLimit = true
                    break
                }

                let familiesLeft = families.count - familyIndex
                let familyMaxTrials = remainingTrials.map { max(1, ($0 + familiesLeft - 1) / familiesLeft) }
                let remainingDuration: Duration? = searchDeadline.map { deadlineInstant in
                    let now = clock.now
                    return now >= deadlineInstant ? .zero : now.duration(to: deadlineInstant)
                }
                var familyBudget = baseBudget
                familyBudget.maxTrials = familyMaxTrials
                familyBudget.maxDuration = remainingDuration

                let familySeed = searchSeed &+ UInt64(familyIndex + 1) &* 0x9E37_79B9_7F4A_7C15
                let estimatorSeed = seed
                let collector = LockedEvaluationCollector()

                if strategy == .bayesian {
                    let initialRandom = min(3, max(1, searchIterations / 2))
                    let result = try await HyperparameterSearch.bayesianSearch(
                        space: family.space,
                        iterations: searchIterations,
                        initialRandomTrials: initialRandom,
                        acquisition: .expectedImprovement,
                        seed: familySeed,
                        budget: familyBudget
                    ) { point in
                        let candidate = family.makeCandidate(point, estimatorSeed)
                        let trialStart = clock.now
                        do {
                            let evalResult = try await Self.evaluateCandidateOnFolds(
                                candidate: candidate,
                                folds: folds,
                                isClassification: isClassification,
                                metricName: metricName
                            )
                            let elapsed = HyperparameterSearch.seconds(from: trialStart.duration(to: clock.now))
                            collector.recordSuccess(
                                key: EvaluationKey(point: point, resource: 1),
                                candidate: candidate,
                                foldScores: evalResult.foldScores,
                                pooledTrue: evalResult.pooledTrue,
                                pooledPred: evalResult.pooledPred,
                                duration: elapsed
                            )
                            return evalResult.foldScores
                        } catch is CancellationError {
                            throw CancellationError()
                        } catch {
                            collector.recordFailure(
                                key: EvaluationKey(point: point, resource: 1),
                                name: candidate.displayName,
                                reason: error.localizedDescription
                            )
                            return [-1.0]
                        }
                    }

                    var seenPoints: Set<ParameterPoint> = []
                    for trial in result.trials {
                        guard seenPoints.insert(trial.point).inserted else { continue }
                        let key = EvaluationKey(point: trial.point, resource: 1)
                        guard let record = collector.record(for: key) else { continue }
                        switch record {
                        case .succeeded(let candidate, _, let pooledTrue, let pooledPred, let duration):
                            let entry = AutoMLLeaderboardEntry(
                                name: candidate.name,
                                parameters: candidate.parameters,
                                metricName: metricName,
                                meanScore: trial.meanScore,
                                stdScore: trial.stdScore,
                                foldScores: trial.foldScores,
                                fitDuration: duration
                            )
                            evaluated.append(Evaluated(
                                entry: entry,
                                candidate: candidate,
                                order: globalOrderOffset + trial.trialIndex,
                                fidelity: 1,
                                pooledTrue: pooledTrue,
                                pooledPred: pooledPred
                            ))
                        case .failed(let name, let reason):
                            failures.append(AutoMLCandidateFailure(name: name, reason: reason))
                        }
                    }

                    globalOrderOffset += result.trials.count
                    if let rem = remainingTrials {
                        remainingTrials = max(0, rem - result.trials.count)
                    }
                    if result.terminationReason == .cancelled {
                        sawCancellation = true
                        break
                    } else if result.terminationReason == .timeLimitReached {
                        hitTimeLimit = true
                        break
                    } else if result.terminationReason == .trialLimitReached {
                        hitTrialLimit = true
                    }
                } else {
                    let hb = try await HyperparameterSearch.runHyperband(
                        space: family.space,
                        minResource: minResource,
                        maxResource: maxResource,
                        reductionFactor: reductionFactor,
                        seed: familySeed,
                        budget: familyBudget
                    ) { point, resource in
                        let candidate = family.makeCandidate(point, estimatorSeed)
                        let trialStart = clock.now
                        do {
                            let evalResult = try await Self.evaluateCandidateOnFolds(
                                candidate: candidate,
                                folds: folds,
                                isClassification: isClassification,
                                metricName: metricName,
                                subsampleResource: resource,
                                maxResource: maxResource,
                                subsampleSeed: familySeed &+ UInt64(resource) &* 0xBF58_476D_1CE4_E5B9
                            )
                            let elapsed = HyperparameterSearch.seconds(from: trialStart.duration(to: clock.now))
                            collector.recordSuccess(
                                key: EvaluationKey(point: point, resource: resource),
                                candidate: candidate,
                                foldScores: evalResult.foldScores,
                                pooledTrue: evalResult.pooledTrue,
                                pooledPred: evalResult.pooledPred,
                                duration: elapsed
                            )
                            return evalResult.foldScores
                        } catch is CancellationError {
                            throw CancellationError()
                        } catch {
                            collector.recordFailure(
                                key: EvaluationKey(point: point, resource: resource),
                                name: candidate.displayName,
                                reason: error.localizedDescription
                            )
                            return [-1.0]
                        }
                    }

                    // Keep each point's highest-resource evaluation for the leaderboard.
                    var seenPoints: Set<ParameterPoint> = []
                    for trial in hb.multiFidelityTrials {
                        guard seenPoints.insert(trial.point).inserted else { continue }
                        let key = EvaluationKey(point: trial.point, resource: trial.resource)
                        guard let record = collector.record(for: key) else { continue }
                        switch record {
                        case .succeeded(let candidate, _, let pooledTrue, let pooledPred, let duration):
                            let entry = AutoMLLeaderboardEntry(
                                name: candidate.name,
                                parameters: candidate.parameters,
                                metricName: metricName,
                                meanScore: trial.meanScore,
                                stdScore: trial.stdScore,
                                foldScores: trial.foldScores,
                                fitDuration: duration
                            )
                            evaluated.append(Evaluated(
                                entry: entry,
                                candidate: candidate,
                                order: globalOrderOffset + trial.trialIndex,
                                fidelity: trial.resource,
                                pooledTrue: pooledTrue,
                                pooledPred: pooledPred
                            ))
                        case .failed(let name, let reason):
                            failures.append(AutoMLCandidateFailure(name: name, reason: reason))
                        }
                    }

                    globalOrderOffset += hb.multiFidelityTrials.count
                    if let rem = remainingTrials {
                        remainingTrials = max(0, rem - hb.multiFidelityTrials.count)
                    }
                    if hb.result.terminationReason == .cancelled {
                        sawCancellation = true
                        break
                    } else if hb.result.terminationReason == .timeLimitReached {
                        hitTimeLimit = true
                        break
                    } else if hb.result.terminationReason == .trialLimitReached {
                        hitTrialLimit = true
                    }
                }
            }

            if sawCancellation || Task.isCancelled {
                searchTerminationReason = .cancelled
            } else if hitTimeLimit {
                searchTerminationReason = .timeLimitReached
            } else if hitTrialLimit {
                searchTerminationReason = .trialLimitReached
            } else {
                searchTerminationReason = .completed
            }
        } else {
            let candidates = Self.baselineCandidates(
                isClassification: isClassification,
                seed: seed,
                includePreprocessing: usePreprocessing
            )

            candidateLoop: for (order, candidate) in candidates.enumerated() {
                try Task.checkCancellation()
                let hasResult = !evaluated.isEmpty
                if hasResult && Date() >= deadline { break }

                let candStart = Date()
                var foldScores: [Double] = []
                var pooledTrue: [Double] = []
                var pooledPred: [Double] = []

                for fold in folds {
                    try Task.checkCancellation()
                    if hasResult && Date() >= deadline { break candidateLoop }

                    do {
                        let preds = try await candidate.fitPredict(fold.trainFeatures, fold.trainTargets, fold.valFeatures)
                        guard preds.count == fold.valTargets.count else {
                            throw AutoMLError.invalidInput("predicted \(preds.count) values for \(fold.valTargets.count) validation samples")
                        }
                        let score = try Self.scoreFold(
                            isClassification: isClassification,
                            yTrue: fold.valTargets,
                            yPred: preds,
                            metricName: metricName
                        )
                        foldScores.append(score)
                        pooledTrue.append(contentsOf: fold.valTargets)
                        pooledPred.append(contentsOf: preds)
                    } catch is CancellationError {
                        throw CancellationError()
                    } catch {
                        failures.append(AutoMLCandidateFailure(name: candidate.displayName, reason: error.localizedDescription))
                        continue candidateLoop
                    }
                }

                let mean = foldScores.reduce(0, +) / Double(foldScores.count)
                let variance = foldScores.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(foldScores.count)
                let entry = AutoMLLeaderboardEntry(
                    name: candidate.name,
                    parameters: candidate.parameters,
                    metricName: metricName,
                    meanScore: mean,
                    stdScore: sqrt(variance),
                    foldScores: foldScores,
                    fitDuration: Date().timeIntervalSince(candStart)
                )
                evaluated.append(Evaluated(entry: entry, candidate: candidate, order: order, fidelity: 1, pooledTrue: pooledTrue, pooledPred: pooledPred))
            }
        }

        failedCandidates = failures

        // 4. Rank: (for Hyperband: highest fidelity first), then mean desc, std asc, candidate order asc
        evaluated.sort { a, b in
            if strategy == .hyperband && a.fidelity != b.fidelity {
                return a.fidelity > b.fidelity
            }
            if a.entry.meanScore != b.entry.meanScore { return a.entry.meanScore > b.entry.meanScore }
            if a.entry.stdScore != b.entry.stdScore { return a.entry.stdScore < b.entry.stdScore }
            return a.order < b.order
        }
        leaderboard = evaluated.map(\.entry)
        rankedCandidateSpecs = evaluated.map { ($0.entry, $0.candidate) }

        guard let winner = evaluated.first else {
            throw AutoMLError.allCandidatesFailed(failures)
        }
        bestModelName = winner.entry.displayName
        bestScore = winner.entry.meanScore
        bestCandidateSpec = winner.candidate

        // 5. Pooled out-of-fold report for the winner
        var metrics: [String: Double]
        var confusionMatrix: [[Int]]? = nil
        if isClassification {
            let eval = try EvaluationHarness.evaluateClassification(
                yTrue: winner.pooledTrue.map { Int($0.rounded()) },
                yPred: winner.pooledPred.map { Int($0.rounded()) }
            )
            metrics = eval.metrics
            confusionMatrix = eval.confusionMatrix
        } else {
            metrics = try EvaluationHarness.evaluateRegression(
                yTrue: winner.pooledTrue, yPred: winner.pooledPred, numFeatures: nil
            ).metrics
        }
        metrics["cv_score"] = winner.entry.meanScore
        metrics["cv_std"] = winner.entry.stdScore
        metrics["time_spent_seconds"] = Date().timeIntervalSince(startTime)
        return EvaluationReport(metrics: metrics, confusionMatrix: confusionMatrix)
    }

    /// Retrains the winning candidate model architecture on the entire training dataset.
    /// - Parameters:
    ///   - features: Full training samples of shape `[n, p]`.
    ///   - targets: Full ground-truth target values of length `n`.
    /// - Returns: The trained `AutoMLFittedModel` instance ready for predictions.
    /// - Throws: `AutoMLError` if `fit` has not been completed or if fitting fails.
    @discardableResult
    public func refitBestModel(features: [[Double]], targets: [Double]) async throws -> AutoMLFittedModel {
        try await refitBestModelInternal(
            features: features,
            targets: targets,
            featureNames: lastDataProfile?.featureColumns
        )
    }

    internal func refitBestModelInternal(
        features: [[Double]],
        targets: [Double],
        featureNames: [String]?
    ) async throws -> AutoMLFittedModel {
        guard let spec = bestCandidateSpec else {
            throw AutoMLError.invalidInput("No winning model available. Call fit(features:targets:) before refitting.")
        }
        guard !features.isEmpty, !targets.isEmpty else {
            throw AutoMLError.invalidInput("features and targets must not be empty")
        }
        guard features.count == targets.count else {
            throw AutoMLError.invalidInput("features count (\(features.count)) does not match targets count (\(targets.count))")
        }
        let model = try await spec.fitFull(features, targets, featureNames)
        self.fittedBestModel = model
        return model
    }

    /// Predicts target values using the refitted winning model.
    /// - Parameter features: Input feature vectors of shape `[m, p]`.
    /// - Returns: Predicted target values (class labels or continuous values).
    /// - Throws: `AutoMLError` if `refitBestModel` has not been called yet.
    public func predict(features: [[Double]]) async throws -> [Double] {
        guard let model = fittedBestModel else {
            throw AutoMLError.invalidInput("No refitted model available. Call refitBestModel(features:targets:) first.")
        }
        return try await model.predict(features: features)
    }

    // MARK: - Task Type Resolution & CV Folds

    internal static func makeCVFolds(
        features: [[Double]],
        targets: [Double],
        isClassification: Bool,
        nFolds: Int,
        seed: Int
    ) throws -> [Fold] {
        if isClassification {
            var classCounts: [Int: Int] = [:]
            for t in targets { classCounts[Int(t.rounded()), default: 0] += 1 }
            for label in classCounts.keys.sorted() {
                let count = classCounts[label]!
                guard count >= nFolds else {
                    throw AutoMLError.insufficientClassSamples(label: label, count: count, required: nFolds)
                }
            }
            do {
                return try StratifiedKFold(nSplits: nFolds, shuffle: true, seed: seed)
                    .split(features: features, targets: targets)
            } catch let error as ValidationError {
                switch error {
                case .insufficientClassSamples(let label, let count, let req):
                    throw AutoMLError.insufficientClassSamples(label: label, count: count, required: req)
                case .insufficientSamples(let count, let req):
                    throw AutoMLError.insufficientSamples(count: count, required: req)
                default:
                    throw AutoMLError.invalidInput(error.localizedDescription)
                }
            }
        } else {
            do {
                return try KFold(nSplits: nFolds, shuffle: true, seed: seed)
                    .split(features: features, targets: targets)
            } catch let error as ValidationError {
                switch error {
                case .insufficientSamples(let count, let req):
                    throw AutoMLError.insufficientSamples(count: count, required: req)
                default:
                    throw AutoMLError.invalidInput(error.localizedDescription)
                }
            }
        }
    }

    internal static func resolveTaskType(targets: [Double], requestedTaskType: AutoMLTaskType) throws -> Bool {
        let isWhole: (Double) -> Bool = { $0.isFinite && abs($0.rounded() - $0) < 1e-7 }
        let uniqueCount = Set(targets).count
        guard uniqueCount >= 2 else { throw AutoMLError.constantTarget }

        if requestedTaskType == .classification {
            if let bad = targets.first(where: { !isWhole($0) }) {
                throw AutoMLError.nonIntegerClassLabel(bad)
            }
            return true
        } else if requestedTaskType == .regression {
            return false
        } else {
            guard targets.allSatisfy(isWhole) else { return false }
            let maxClasses = Self.autoClassificationMaxClasses
            if uniqueCount <= maxClasses { return true }
            if uniqueCount > max(maxClasses, targets.count / 2) { return false }
            throw AutoMLError.ambiguousTaskType(uniqueValues: uniqueCount, sampleCount: targets.count)
        }
    }

    // MARK: - Candidates

    private static func scoreFold(
        isClassification: Bool,
        yTrue: [Double],
        yPred: [Double],
        metricName: String
    ) throws -> Double {
        let score: Double
        if isClassification {
            score = try EvaluationHarness.evaluateClassification(
                yTrue: yTrue.map { Int($0.rounded()) },
                yPred: yPred.map { Int($0.rounded()) }
            ).macroF1
        } else {
            score = try EvaluationHarness.evaluateRegression(
                yTrue: yTrue, yPred: yPred, numFeatures: nil
            ).r2
        }
        guard score.isFinite else {
            throw AutoMLError.invalidInput("non-finite \(metricName) on a validation fold")
        }
        return score
    }

    private struct EvaluationKey: Hashable, Sendable {
        let point: ParameterPoint
        let resource: Int
    }

    private final class LockedEvaluationCollector: @unchecked Sendable {
        // SAFETY: All mutable state in `records` is synchronized exclusively via `lock`.
        enum Record: Sendable {
            case succeeded(CandidateSpec, [Double], [Double], [Double], Double)
            case failed(name: String, reason: String)
        }

        private let lock = NSLock()
        private var records: [EvaluationKey: Record] = [:]

        func recordSuccess(
            key: EvaluationKey,
            candidate: CandidateSpec,
            foldScores: [Double],
            pooledTrue: [Double],
            pooledPred: [Double],
            duration: Double
        ) {
            lock.lock()
            defer { lock.unlock() }
            records[key] = .succeeded(candidate, foldScores, pooledTrue, pooledPred, duration)
        }

        func recordFailure(key: EvaluationKey, name: String, reason: String) {
            lock.lock()
            defer { lock.unlock() }
            records[key] = .failed(name: name, reason: reason)
        }

        func record(for key: EvaluationKey) -> Record? {
            lock.lock()
            defer { lock.unlock() }
            return records[key]
        }
    }

    private static func mergedBudget(budget: SearchBudget, timeBudgetSeconds: Double) -> SearchBudget {
        var effectiveBudget = budget
        let timeBudgetDuration = Duration.seconds(max(0.0, timeBudgetSeconds))
        if let explicitDuration = effectiveBudget.maxDuration {
            effectiveBudget.maxDuration = min(explicitDuration, timeBudgetDuration)
        } else {
            effectiveBudget.maxDuration = timeBudgetDuration
        }
        return effectiveBudget
    }

    private static func evaluateCandidateOnFolds(
        candidate: CandidateSpec,
        folds: [Fold],
        isClassification: Bool,
        metricName: String,
        subsampleResource: Int? = nil,
        maxResource: Int? = nil,
        subsampleSeed: UInt64 = 42
    ) async throws -> (foldScores: [Double], pooledTrue: [Double], pooledPred: [Double]) {
        var foldScores: [Double] = []
        var pooledTrue: [Double] = []
        var pooledPred: [Double] = []
        foldScores.reserveCapacity(folds.count)

        for (foldIndex, fold) in folds.enumerated() {
            try Task.checkCancellation()
            let trainX: [[Double]]
            let trainY: [Double]
            if let resource = subsampleResource, let maxRes = maxResource, resource < maxRes {
                let foldSeed = subsampleSeed &+ UInt64(foldIndex + 1) &* 0x9E37_79B9_7F4A_7C15
                (trainX, trainY) = Self.subsampleTrainingFold(
                    features: fold.trainFeatures,
                    targets: fold.trainTargets,
                    resource: resource,
                    maxResource: maxRes,
                    isClassification: isClassification,
                    seed: foldSeed
                )
            } else {
                trainX = fold.trainFeatures
                trainY = fold.trainTargets
            }

            let preds = try await candidate.fitPredict(trainX, trainY, fold.valFeatures)
            guard preds.count == fold.valTargets.count else {
                throw AutoMLError.invalidInput("predicted \(preds.count) values for \(fold.valTargets.count) validation samples")
            }
            let score = try Self.scoreFold(
                isClassification: isClassification,
                yTrue: fold.valTargets,
                yPred: preds,
                metricName: metricName
            )
            foldScores.append(score)
            pooledTrue.append(contentsOf: fold.valTargets)
            pooledPred.append(contentsOf: preds)
        }
        return (foldScores: foldScores, pooledTrue: pooledTrue, pooledPred: pooledPred)
    }

    private static func subsampleTrainingFold(
        features: [[Double]],
        targets: [Double],
        resource: Int,
        maxResource: Int,
        isClassification: Bool,
        seed: UInt64
    ) -> ([[Double]], [Double]) {
        let total = features.count
        guard resource < maxResource, total > 4 else {
            return (features, targets)
        }
        let fraction = Double(resource) / Double(maxResource)
        var rng = SplitMix64(seed: seed)

        if isClassification {
            var byClass: [Int: [Int]] = [:]
            for (idx, target) in targets.enumerated() {
                byClass[Int(target.rounded()), default: []].append(idx)
            }
            let sortedLabels = byClass.keys.sorted()
            let minRequired = min(total, max(sortedLabels.count * 2, 4))
            let targetCount = min(total, max(minRequired, Int(ceil(Double(total) * fraction))))
            if targetCount >= total {
                return (features, targets)
            }

            var shuffledPerClass: [[Int]] = []
            shuffledPerClass.reserveCapacity(sortedLabels.count)
            for label in sortedLabels {
                var indices = byClass[label]!
                if indices.count > 1 {
                    for i in stride(from: indices.count - 1, through: 1, by: -1) {
                        let j = rng.nextInt(upperBound: i + 1)
                        indices.swapAt(i, j)
                    }
                }
                shuffledPerClass.append(indices)
            }

            var selected: [Int] = []
            selected.reserveCapacity(targetCount)
            var cursors = [Int](repeating: 0, count: shuffledPerClass.count)
            while selected.count < targetCount {
                var addedAny = false
                for classIdx in 0..<shuffledPerClass.count where selected.count < targetCount {
                    let cursor = cursors[classIdx]
                    if cursor < shuffledPerClass[classIdx].count {
                        selected.append(shuffledPerClass[classIdx][cursor])
                        cursors[classIdx] += 1
                        addedAny = true
                    }
                }
                if !addedAny { break }
            }
            selected.sort()
            return (selected.map { features[$0] }, selected.map { targets[$0] })
        } else {
            let targetCount = min(total, max(4, Int(ceil(Double(total) * fraction))))
            if targetCount >= total {
                return (features, targets)
            }
            var indices = Array(0..<total)
            for i in stride(from: indices.count - 1, through: 1, by: -1) {
                let j = rng.nextInt(upperBound: i + 1)
                indices.swapAt(i, j)
            }
            let selected = Array(indices.prefix(targetCount)).sorted()
            return (selected.map { features[$0] }, selected.map { targets[$0] })
        }
    }

    internal struct CandidateSpec: Sendable {
        let name: String
        let parameters: [String: String]
        let fitPredict: @Sendable (_ trainX: [[Double]], _ trainY: [Double], _ testX: [[Double]]) async throws -> [Double]
        let fitFull: @Sendable (_ x: [[Double]], _ y: [Double], _ featureNames: [String]?) async throws -> AutoMLFittedModel

        var displayName: String {
            guard !parameters.isEmpty else { return name }
            let params = parameters.keys.sorted().map { "\($0): \(parameters[$0]!)" }.joined(separator: ", ")
            return "\(name) (\(params))"
        }
    }

    private struct ModelFamilySearchSpec: Sendable {
        let name: String
        let space: ParameterSpace
        let defaultPoint: ParameterPoint
        let makeCandidate: @Sendable (_ point: ParameterPoint, _ seed: Int) -> CandidateSpec
    }

    private static func makeClassifierCandidate<M: ClassifierEstimator>(
        name: String,
        parameters: [String: String],
        preprocessing: AutoMLPreprocessingConfiguration?,
        builder: @Sendable @escaping () throws -> M,
        fitEstimator: @Sendable @escaping (M, [[Double]], [Double]) async throws -> Void = { model, x, y in
            try await model.fit(features: x, targets: y)
        }
    ) -> CandidateSpec {
        CandidateSpec(
            name: name,
            parameters: parameters,
            fitPredict: { x, y, tx in
                let trainX: [[Double]]
                let testX: [[Double]]
                if let preprocessing {
                    let prepared = try AutoMLPreprocessingConfiguration.fitAndTransformFold(
                        configuration: preprocessing,
                        trainFeatures: x,
                        validationFeatures: tx
                    )
                    trainX = prepared.trainFeatures
                    testX = prepared.validationFeatures
                } else {
                    trainX = x
                    testX = tx
                }
                let model = try builder()
                try await fitEstimator(model, trainX, y)
                return try await model.predict(features: testX).map(Double.init)
            },
            fitFull: { x, y, featureNames in
                if let preprocessing {
                    let prepared = try AutoMLPreprocessingConfiguration.fitAndTransformFull(
                        configuration: preprocessing,
                        features: x
                    )
                    let model = try builder()
                    try await fitEstimator(model, prepared.features, y)
                    let pipeline = ClassificationPipeline(
                        transformers: prepared.fittedTransformers,
                        estimator: model,
                        fittedFeatureNames: featureNames
                    )
                    return .classifier(pipeline)
                } else {
                    let model = try builder()
                    try await fitEstimator(model, x, y)
                    return .classifier(model)
                }
            }
        )
    }

    private static func makeRegressorCandidate<M: RegressorEstimator>(
        name: String,
        parameters: [String: String],
        preprocessing: AutoMLPreprocessingConfiguration?,
        builder: @Sendable @escaping () throws -> M,
        fitEstimator: @Sendable @escaping (M, [[Double]], [Double]) async throws -> Void = { model, x, y in
            try await model.fit(features: x, targets: y)
        }
    ) -> CandidateSpec {
        CandidateSpec(
            name: name,
            parameters: parameters,
            fitPredict: { x, y, tx in
                let trainX: [[Double]]
                let testX: [[Double]]
                if let preprocessing {
                    let prepared = try AutoMLPreprocessingConfiguration.fitAndTransformFold(
                        configuration: preprocessing,
                        trainFeatures: x,
                        validationFeatures: tx
                    )
                    trainX = prepared.trainFeatures
                    testX = prepared.validationFeatures
                } else {
                    trainX = x
                    testX = tx
                }
                let model = try builder()
                try await fitEstimator(model, trainX, y)
                return try await model.predict(features: testX)
            },
            fitFull: { x, y, featureNames in
                if let preprocessing {
                    let prepared = try AutoMLPreprocessingConfiguration.fitAndTransformFull(
                        configuration: preprocessing,
                        features: x
                    )
                    let model = try builder()
                    try await fitEstimator(model, prepared.features, y)
                    let pipeline = RegressionPipeline(
                        transformers: prepared.fittedTransformers,
                        estimator: model,
                        fittedFeatureNames: featureNames
                    )
                    return .regressor(pipeline)
                } else {
                    let model = try builder()
                    try await fitEstimator(model, x, y)
                    return .regressor(model)
                }
            }
        )
    }

    private static func parseHiddenLayers(_ spec: String?) -> [Int] {
        guard let spec, !spec.isEmpty else { return [16, 8] }
        let parsed = spec.split(separator: "-").compactMap { Int($0) }.filter { $0 > 0 }
        return parsed.isEmpty ? [16, 8] : parsed
    }

    private static func searchCandidates(
        strategy: AutoMLStrategy,
        isClassification: Bool,
        searchIterations: Int,
        searchSeed: UInt64,
        estimatorSeed: Int,
        includePreprocessing: Bool
    ) throws -> [CandidateSpec] {
        let families = modelFamilySearchSpecs(
            isClassification: isClassification,
            includePreprocessing: includePreprocessing
        )
        var perFamilyCandidates: [[CandidateSpec]] = []
        perFamilyCandidates.reserveCapacity(families.count)

        for (familyIndex, family) in families.enumerated() {
            let points: [ParameterPoint]
            if strategy == .gridSearch {
                let grid = try family.space.gridPoints()
                // Evaluate the family's balanced default first so small maxTrials budgets
                // probe a strong configuration before grid corner points.
                let remaining = grid.filter { $0 != family.defaultPoint }
                points = [family.defaultPoint] + remaining
            } else {
                let familySeed = searchSeed &+ UInt64(familyIndex + 1) &* 0x9E37_79B9_7F4A_7C15
                if searchIterations == 1 {
                    points = try family.space.samplePoints(count: 1, seed: familySeed)
                } else {
                    let sampled = try family.space.samplePoints(count: searchIterations - 1, seed: familySeed)
                    points = [family.defaultPoint] + sampled
                }
            }
            perFamilyCandidates.append(points.map { family.makeCandidate($0, estimatorSeed) })
        }

        // Round-robin interleave across families so early budget termination explores every model family.
        let maxCount = perFamilyCandidates.map(\.count).max() ?? 0
        var interleaved: [CandidateSpec] = []
        interleaved.reserveCapacity(perFamilyCandidates.reduce(0) { $0 + $1.count })
        for idx in 0..<maxCount {
            for familyList in perFamilyCandidates where idx < familyList.count {
                interleaved.append(familyList[idx])
            }
        }
        return interleaved
    }

    private static func modelFamilySearchSpecs(
        isClassification: Bool,
        includePreprocessing: Bool
    ) -> [ModelFamilySearchSpec] {
        let baseFamilies: [ModelFamilySearchSpec]
        if isClassification {
            baseFamilies = [
                ModelFamilySearchSpec(
                    name: "LogisticRegression",
                    space: ParameterSpace([
                        ("learningRate", .logDouble(lower: 0.05, upper: 0.2, gridPoints: 3)),
                        ("epochs", .int(lower: 200, upper: 400, step: 200))
                    ]),
                    defaultPoint: ParameterPoint(values: [
                        "learningRate": .double(0.1),
                        "epochs": .int(200)
                    ]),
                    makeCandidate: { point, _ in
                        let lr = Float(point.double("learningRate") ?? 0.1)
                        let epochs = point.int("epochs") ?? 200
                        let prep = includePreprocessing ? AutoMLPreprocessingConfiguration.from(point: point) : nil
                        return makeClassifierCandidate(
                            name: "LogisticRegression",
                            parameters: point.stringDictionary,
                            preprocessing: prep,
                            builder: { LogisticRegression() },
                            fitEstimator: { m, x, y in
                                try await m.fit(features: x, targets: y, learningRate: lr, epochs: epochs)
                            }
                        )
                    }
                ),
                ModelFamilySearchSpec(
                    name: "LinearSVC",
                    space: ParameterSpace([
                        ("C", .logDouble(lower: 0.1, upper: 10.0, gridPoints: 3)),
                        ("learningRate", .logDouble(lower: 0.05, upper: 0.2, gridPoints: 2)),
                        ("epochs", .int(lower: 200, upper: 400, step: 200))
                    ]),
                    defaultPoint: ParameterPoint(values: [
                        "C": .double(1.0),
                        "learningRate": .double(0.1),
                        "epochs": .int(200)
                    ]),
                    makeCandidate: { point, _ in
                        let cValue = point.double("C") ?? 1.0
                        let lr = Float(point.double("learningRate") ?? 0.1)
                        let epochs = point.int("epochs") ?? 200
                        let prep = includePreprocessing ? AutoMLPreprocessingConfiguration.from(point: point) : nil
                        return makeClassifierCandidate(
                            name: "LinearSVC",
                            parameters: point.stringDictionary,
                            preprocessing: prep,
                            builder: { LinearSVC(C: cValue) },
                            fitEstimator: { m, x, y in
                                try await m.fit(features: x, targets: y, learningRate: lr, epochs: epochs)
                            }
                        )
                    }
                ),
                ModelFamilySearchSpec(
                    name: "DecisionTreeClassifier",
                    space: ParameterSpace([
                        ("maxDepth", .int(lower: 2, upper: 8, step: 2)),
                        ("minSamplesSplit", .int(lower: 2, upper: 4, step: 2)),
                        ("criterion", .categorical([.string("gini"), .string("entropy")]))
                    ]),
                    defaultPoint: ParameterPoint(values: [
                        "maxDepth": .int(4),
                        "minSamplesSplit": .int(2),
                        "criterion": .string("gini")
                    ]),
                    makeCandidate: { point, _ in
                        let maxDepth = point.int("maxDepth") ?? 4
                        let minSamplesSplit = point.int("minSamplesSplit") ?? 2
                        let criterion: SplitCriterion = point.string("criterion") == "entropy" ? .entropy : .gini
                        let prep = includePreprocessing ? AutoMLPreprocessingConfiguration.from(point: point) : nil
                        return makeClassifierCandidate(
                            name: "DecisionTreeClassifier",
                            parameters: point.stringDictionary,
                            preprocessing: prep,
                            builder: { DecisionTreeClassifier(maxDepth: maxDepth, minSamplesSplit: minSamplesSplit, criterion: criterion) }
                        )
                    }
                ),
                ModelFamilySearchSpec(
                    name: "RandomForestClassifier",
                    space: ParameterSpace([
                        ("nEstimators", .int(lower: 15, upper: 45, step: 15)),
                        ("maxDepth", .int(lower: 4, upper: 10, step: 3)),
                        ("criterion", .categorical([.string("gini"), .string("entropy")]))
                    ]),
                    defaultPoint: ParameterPoint(values: [
                        "nEstimators": .int(15),
                        "maxDepth": .int(5),
                        "criterion": .string("gini")
                    ]),
                    makeCandidate: { point, seed in
                        let nEstimators = point.int("nEstimators") ?? 15
                        let maxDepth = point.int("maxDepth") ?? 5
                        let criterion: SplitCriterion = point.string("criterion") == "entropy" ? .entropy : .gini
                        let prep = includePreprocessing ? AutoMLPreprocessingConfiguration.from(point: point) : nil
                        return makeClassifierCandidate(
                            name: "RandomForestClassifier",
                            parameters: point.stringDictionary,
                            preprocessing: prep,
                            builder: { RandomForestClassifier(nEstimators: nEstimators, maxDepth: maxDepth, criterion: criterion, randomState: seed) }
                        )
                    }
                ),
                ModelFamilySearchSpec(
                    name: "HistGradientBoostingClassifier",
                    space: ParameterSpace([
                        ("nEstimators", .int(lower: 30, upper: 90, step: 30)),
                        ("learningRate", .logDouble(lower: 0.05, upper: 0.25, gridPoints: 3)),
                        ("maxDepth", .int(lower: 3, upper: 7, step: 2)),
                        ("minSamplesLeaf", .categorical([.int(1), .int(3)]))
                    ]),
                    defaultPoint: ParameterPoint(values: [
                        "nEstimators": .int(60),
                        "learningRate": .double(0.1),
                        "maxDepth": .int(5),
                        "minSamplesLeaf": .int(1)
                    ]),
                    makeCandidate: { point, seed in
                        let nEstimators = point.int("nEstimators") ?? 30
                        let learningRate = point.double("learningRate") ?? 0.1
                        let maxDepth = point.int("maxDepth") ?? 5
                        let minSamplesLeaf = point.int("minSamplesLeaf") ?? 1
                        let prep = includePreprocessing ? AutoMLPreprocessingConfiguration.from(point: point) : nil
                        return makeClassifierCandidate(
                            name: "HistGradientBoostingClassifier",
                            parameters: point.stringDictionary,
                            preprocessing: prep,
                            builder: {
                                try HistGradientBoostingClassifier(
                                    nEstimators: nEstimators,
                                    learningRate: learningRate,
                                    maxDepth: maxDepth,
                                    minSamplesLeaf: minSamplesLeaf,
                                    randomState: seed
                                )
                            }
                        )
                    }
                ),
                ModelFamilySearchSpec(
                    name: "MLPClassifier",
                    space: ParameterSpace([
                        ("hiddenLayers", .categorical([.string("16"), .string("16-8"), .string("32-16")])),
                        ("learningRate", .logDouble(lower: 0.01, upper: 0.05, gridPoints: 2)),
                        ("maxIter", .int(lower: 30, upper: 60, step: 30))
                    ]),
                    defaultPoint: ParameterPoint(values: [
                        "hiddenLayers": .string("16-8"),
                        "learningRate": .double(0.05),
                        "maxIter": .int(60)
                    ]),
                    makeCandidate: { point, seed in
                        let layers = parseHiddenLayers(point.string("hiddenLayers"))
                        let learningRate = point.double("learningRate") ?? 0.05
                        let maxIter = point.int("maxIter") ?? 60
                        let prep = includePreprocessing ? AutoMLPreprocessingConfiguration.from(point: point) : nil
                        return makeClassifierCandidate(
                            name: "MLPClassifier",
                            parameters: point.stringDictionary,
                            preprocessing: prep,
                            builder: {
                                MLPClassifier(
                                    hiddenLayerSizes: layers,
                                    maxIter: maxIter,
                                    learningRate: learningRate,
                                    seed: seed
                                )
                            }
                        )
                    }
                )
            ]
        } else {
            baseFamilies = [
                ModelFamilySearchSpec(
                    name: "LinearRegression",
                    space: ParameterSpace([
                        ("learningRate", .logDouble(lower: 0.005, upper: 0.02, gridPoints: 3)),
                        ("epochs", .int(lower: 500, upper: 1000, step: 500))
                    ]),
                    defaultPoint: ParameterPoint(values: [
                        "learningRate": .double(0.01),
                        "epochs": .int(1000)
                    ]),
                    makeCandidate: { point, _ in
                        let lr = Float(point.double("learningRate") ?? 0.01)
                        let epochs = point.int("epochs") ?? 1000
                        let prep = includePreprocessing ? AutoMLPreprocessingConfiguration.from(point: point) : nil
                        return makeRegressorCandidate(
                            name: "LinearRegression",
                            parameters: point.stringDictionary,
                            preprocessing: prep,
                            builder: { LinearRegression() },
                            fitEstimator: { m, x, y in
                                try await m.fit(features: x, targets: y, learningRate: lr, epochs: epochs)
                            }
                        )
                    }
                ),
                ModelFamilySearchSpec(
                    name: "DecisionTreeRegressor",
                    space: ParameterSpace([
                        ("maxDepth", .int(lower: 2, upper: 8, step: 2)),
                        ("minSamplesSplit", .int(lower: 2, upper: 4, step: 2))
                    ]),
                    defaultPoint: ParameterPoint(values: [
                        "maxDepth": .int(4),
                        "minSamplesSplit": .int(2)
                    ]),
                    makeCandidate: { point, _ in
                        let maxDepth = point.int("maxDepth") ?? 4
                        let minSamplesSplit = point.int("minSamplesSplit") ?? 2
                        let prep = includePreprocessing ? AutoMLPreprocessingConfiguration.from(point: point) : nil
                        return makeRegressorCandidate(
                            name: "DecisionTreeRegressor",
                            parameters: point.stringDictionary,
                            preprocessing: prep,
                            builder: { DecisionTreeRegressor(maxDepth: maxDepth, minSamplesSplit: minSamplesSplit) }
                        )
                    }
                ),
                ModelFamilySearchSpec(
                    name: "RandomForestRegressor",
                    space: ParameterSpace([
                        ("nEstimators", .int(lower: 15, upper: 45, step: 15)),
                        ("maxDepth", .int(lower: 4, upper: 10, step: 3)),
                        ("minSamplesSplit", .int(lower: 2, upper: 4, step: 2))
                    ]),
                    defaultPoint: ParameterPoint(values: [
                        "nEstimators": .int(15),
                        "maxDepth": .int(5),
                        "minSamplesSplit": .int(2)
                    ]),
                    makeCandidate: { point, seed in
                        let nEstimators = point.int("nEstimators") ?? 15
                        let maxDepth = point.int("maxDepth") ?? 5
                        let minSamplesSplit = point.int("minSamplesSplit") ?? 2
                        let prep = includePreprocessing ? AutoMLPreprocessingConfiguration.from(point: point) : nil
                        return makeRegressorCandidate(
                            name: "RandomForestRegressor",
                            parameters: point.stringDictionary,
                            preprocessing: prep,
                            builder: { RandomForestRegressor(nEstimators: nEstimators, maxDepth: maxDepth, minSamplesSplit: minSamplesSplit, randomState: seed) }
                        )
                    }
                ),
                ModelFamilySearchSpec(
                    name: "GradientBoostedTreesRegressor",
                    space: ParameterSpace([
                        ("nEstimators", .int(lower: 30, upper: 90, step: 30)),
                        ("learningRate", .logDouble(lower: 0.05, upper: 0.25, gridPoints: 3)),
                        ("maxDepth", .int(lower: 3, upper: 7, step: 2)),
                        ("minSamplesSplit", .int(lower: 2, upper: 4, step: 2))
                    ]),
                    defaultPoint: ParameterPoint(values: [
                        "nEstimators": .int(60),
                        "learningRate": .double(0.1),
                        "maxDepth": .int(4),
                        "minSamplesSplit": .int(2)
                    ]),
                    makeCandidate: { point, _ in
                        let nEstimators = point.int("nEstimators") ?? 40
                        let learningRate = point.double("learningRate") ?? 0.1
                        let maxDepth = point.int("maxDepth") ?? 4
                        let minSamplesSplit = point.int("minSamplesSplit") ?? 2
                        let prep = includePreprocessing ? AutoMLPreprocessingConfiguration.from(point: point) : nil
                        return makeRegressorCandidate(
                            name: "GradientBoostedTreesRegressor",
                            parameters: point.stringDictionary,
                            preprocessing: prep,
                            builder: {
                                try GradientBoostedTreesRegressor(
                                    nEstimators: nEstimators,
                                    learningRate: learningRate,
                                    maxDepth: maxDepth,
                                    minSamplesSplit: minSamplesSplit
                                )
                            }
                        )
                    }
                ),
                ModelFamilySearchSpec(
                    name: "HistGradientBoostingRegressor",
                    space: ParameterSpace([
                        ("nEstimators", .int(lower: 30, upper: 90, step: 30)),
                        ("learningRate", .logDouble(lower: 0.05, upper: 0.25, gridPoints: 3)),
                        ("maxDepth", .int(lower: 3, upper: 7, step: 2)),
                        ("minSamplesLeaf", .categorical([.int(1), .int(3)]))
                    ]),
                    defaultPoint: ParameterPoint(values: [
                        "nEstimators": .int(60),
                        "learningRate": .double(0.1),
                        "maxDepth": .int(5),
                        "minSamplesLeaf": .int(1)
                    ]),
                    makeCandidate: { point, _ in
                        let nEstimators = point.int("nEstimators") ?? 60
                        let learningRate = point.double("learningRate") ?? 0.1
                        let maxDepth = point.int("maxDepth") ?? 5
                        let minSamplesLeaf = point.int("minSamplesLeaf") ?? 1
                        let prep = includePreprocessing ? AutoMLPreprocessingConfiguration.from(point: point) : nil
                        return makeRegressorCandidate(
                            name: "HistGradientBoostingRegressor",
                            parameters: point.stringDictionary,
                            preprocessing: prep,
                            builder: {
                                try HistGradientBoostingRegressor(
                                    nEstimators: nEstimators,
                                    learningRate: learningRate,
                                    maxDepth: maxDepth,
                                    minSamplesLeaf: minSamplesLeaf
                                )
                            }
                        )
                    }
                ),
                ModelFamilySearchSpec(
                    name: "MLPRegressor",
                    space: ParameterSpace([
                        ("hiddenLayers", .categorical([.string("16"), .string("16-8"), .string("32-16")])),
                        ("learningRate", .logDouble(lower: 0.01, upper: 0.05, gridPoints: 2)),
                        ("maxIter", .int(lower: 30, upper: 60, step: 30))
                    ]),
                    defaultPoint: ParameterPoint(values: [
                        "hiddenLayers": .string("16-8"),
                        "learningRate": .double(0.05),
                        "maxIter": .int(60)
                    ]),
                    makeCandidate: { point, seed in
                        let layers = parseHiddenLayers(point.string("hiddenLayers"))
                        let learningRate = point.double("learningRate") ?? 0.05
                        let maxIter = point.int("maxIter") ?? 60
                        let prep = includePreprocessing ? AutoMLPreprocessingConfiguration.from(point: point) : nil
                        return makeRegressorCandidate(
                            name: "MLPRegressor",
                            parameters: point.stringDictionary,
                            preprocessing: prep,
                            builder: {
                                MLPRegressor(
                                    hiddenLayerSizes: layers,
                                    maxIter: maxIter,
                                    learningRate: learningRate,
                                    seed: seed
                                )
                            }
                        )
                    }
                )
            ]
        }

        guard includePreprocessing else { return baseFamilies }
        return baseFamilies.map { family in
            ModelFamilySearchSpec(
                name: family.name,
                space: AutoMLPreprocessingConfiguration.augmentedSpace(family.space),
                defaultPoint: AutoMLPreprocessingConfiguration.augmentedPoint(family.defaultPoint),
                makeCandidate: family.makeCandidate
            )
        }
    }

    private static func baselineCandidates(
        isClassification: Bool,
        seed: Int,
        includePreprocessing: Bool
    ) -> [CandidateSpec] {
        let baselinePrep = includePreprocessing
            ? AutoMLPreprocessingConfiguration(imputer: .mean, scaler: .standard)
            : nil
        let prepParams: [String: String] = includePreprocessing
            ? ["imputer": AutoMLImputerChoice.mean.rawValue, "scaler": AutoMLScalerChoice.standard.rawValue]
            : [:]

        func merged(_ base: [String: String]) -> [String: String] {
            guard includePreprocessing else { return base }
            return base.merging(prepParams) { current, _ in current }
        }

        if isClassification {
            return [
                makeClassifierCandidate(
                    name: "LogisticRegression",
                    parameters: merged(["epochs": "200"]),
                    preprocessing: baselinePrep,
                    builder: { LogisticRegression() },
                    fitEstimator: { m, x, y in try await m.fit(features: x, targets: y, epochs: 200) }
                ),
                makeClassifierCandidate(
                    name: "DecisionTreeClassifier",
                    parameters: merged(["maxDepth": "4"]),
                    preprocessing: baselinePrep,
                    builder: { DecisionTreeClassifier(maxDepth: 4) }
                ),
                makeClassifierCandidate(
                    name: "RandomForestClassifier",
                    parameters: merged(["nEstimators": "15", "maxDepth": "5"]),
                    preprocessing: baselinePrep,
                    builder: { RandomForestClassifier(nEstimators: 15, maxDepth: 5, randomState: seed) }
                ),
                makeClassifierCandidate(
                    name: "MLPClassifier",
                    parameters: merged(["hiddenLayers": "16-8", "learningRate": "0.05", "maxIter": "50"]),
                    preprocessing: baselinePrep,
                    builder: { MLPClassifier(hiddenLayerSizes: [16, 8], maxIter: 50, learningRate: 0.05, seed: seed) }
                )
            ]
        } else {
            return [
                makeRegressorCandidate(
                    name: "LinearRegression",
                    parameters: merged([:]),
                    preprocessing: baselinePrep,
                    builder: { LinearRegression() }
                ),
                makeRegressorCandidate(
                    name: "DecisionTreeRegressor",
                    parameters: merged(["maxDepth": "4"]),
                    preprocessing: baselinePrep,
                    builder: { DecisionTreeRegressor(maxDepth: 4) }
                ),
                makeRegressorCandidate(
                    name: "RandomForestRegressor",
                    parameters: merged(["nEstimators": "15", "maxDepth": "5"]),
                    preprocessing: baselinePrep,
                    builder: { RandomForestRegressor(nEstimators: 15, maxDepth: 5, randomState: seed) }
                ),
                makeRegressorCandidate(
                    name: "MLPRegressor",
                    parameters: merged(["hiddenLayers": "16-8", "learningRate": "0.05", "maxIter": "50"]),
                    preprocessing: baselinePrep,
                    builder: { MLPRegressor(hiddenLayerSizes: [16, 8], maxIter: 50, learningRate: 0.05, seed: seed) }
                )
            ]
        }
    }
}
