import Foundation
import SwiftDataFrame
import SwiftML

// MARK: - AutoMLEnsembleStrategy

/// Strategy used by ``AutoMLEnsemble`` and ``AutoML/buildEnsemble(features:targets:topK:strategy:)``
/// to combine predictions from top-ranked AutoML candidates.
///
/// Implemented as an extensible struct rather than a closed `enum` so additional
/// ensemble strategies can be added in `4.x` minor releases without breaking client `switch` statements.
public struct AutoMLEnsembleStrategy: Sendable, Equatable, Hashable, Codable, CustomStringConvertible {
    /// Stable string identifier for the ensemble strategy.
    public let rawValue: String

    /// Textual representation of the ensemble strategy.
    public var description: String { rawValue }

    internal init(rawValue: String) {
        self.rawValue = rawValue
    }

    /// Combines base member predictions (or class probability distributions) using normalized positive CV-score weights.
    public static let weightedAverage = AutoMLEnsembleStrategy(rawValue: "weightedAverage")

    /// Combines base member out-of-fold predictions using a meta-learner fitted on strictly out-of-fold base features.
    public static let stacking = AutoMLEnsembleStrategy(rawValue: "stacking")

    /// Decodes an ensemble strategy from a single-value string representation.
    /// - Parameter decoder: Decoder containing the string identifier.
    /// - Throws: `DecodingError` if the encoded value is not a valid string.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        self.rawValue = try container.decode(String.self)
    }

    /// Encodes the ensemble strategy as its stable string identifier.
    /// - Parameter encoder: Target encoder.
    /// - Throws: `EncodingError` if encoding fails.
    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }
}

// MARK: - AutoMLEnsemble

/// A top-k composite ensemble built from ranked AutoML candidates using weighted blending or out-of-fold stacking.
public struct AutoMLEnsemble: Persistable, Sendable {
    /// Supervised problem domain (`.classification` or `.regression`).
    public let taskType: AutoMLTaskType
    /// Ensemble combination strategy (`.weightedAverage` or `.stacking`).
    public let strategy: AutoMLEnsembleStrategy
    /// Fitted base models ordered best-first by cross-validation score.
    public let members: [AutoMLFittedModel]
    /// Human-readable display names aligned 1:1 with ``members``.
    public let memberNames: [String]
    /// Normalized positive member weights aligned 1:1 with ``members``.
    public let weights: [Double]
    /// Fitted meta-learner used for `.stacking` ensembles, or `nil` for `.weightedAverage`.
    public let metaLearner: AutoMLFittedModel?
    /// Sorted integer class labels for classification ensembles, or `nil` for regression ensembles.
    public let classes: [Int]?

    /// Creates an AutoML ensemble from fitted base members and combination metadata.
    /// - Parameters:
    ///   - taskType: Supervised problem domain (`.classification` or `.regression`).
    ///   - strategy: Combination strategy (`.weightedAverage` or `.stacking`).
    ///   - members: Fitted base models ordered best-first.
    ///   - memberNames: Display names aligned 1:1 with `members`.
    ///   - weights: Normalized positive weights aligned 1:1 with `members`.
    ///   - metaLearner: Fitted meta-learner for `.stacking`, or `nil` for `.weightedAverage`.
    ///   - classes: Sorted integer class labels for classification, or `nil` for regression.
    public init(
        taskType: AutoMLTaskType,
        strategy: AutoMLEnsembleStrategy,
        members: [AutoMLFittedModel],
        memberNames: [String],
        weights: [Double],
        metaLearner: AutoMLFittedModel? = nil,
        classes: [Int]? = nil
    ) {
        self.taskType = taskType
        self.strategy = strategy
        self.members = members
        self.memberNames = memberNames
        self.weights = weights
        self.metaLearner = metaLearner
        self.classes = classes
    }

    /// Predicts target values (class labels as `Double` for classification, continuous values for regression)
    /// for the given feature matrix.
    /// - Parameter features: Input feature vectors of shape `[n, p]`.
    /// - Returns: Array of `n` ensemble predictions.
    /// - Throws: ``AutoMLError/invalidInput(_:)`` if the ensemble configuration is invalid, or errors from member/meta-learner inference.
    public func predict(features: [[Double]]) async throws -> [Double] {
        guard !members.isEmpty else {
            throw AutoMLError.invalidInput("AutoMLEnsemble contains no member models.")
        }
        guard !features.isEmpty else { return [] }

        switch taskType {
        case .classification:
            guard let classes, !classes.isEmpty else {
                throw AutoMLError.invalidInput("Classification AutoMLEnsemble requires non-empty class labels.")
            }
            if strategy == .weightedAverage {
                let probabilities = try await predictProbability(features: features)
                return probabilities.map { row in
                    var bestIdx = 0
                    var bestProb = row[0]
                    for j in 1..<row.count where row[j] > bestProb {
                        bestProb = row[j]
                        bestIdx = j
                    }
                    return Double(classes[bestIdx])
                }
            } else if strategy == .stacking {
                guard let metaLearner else {
                    throw AutoMLError.invalidInput("Stacking AutoMLEnsemble requires a fitted metaLearner.")
                }
                let metaFeatures = try await Self.buildClassificationMetaFeatures(
                    members: members,
                    features: features,
                    classes: classes
                )
                return try await metaLearner.predict(features: metaFeatures)
            } else {
                throw AutoMLError.invalidInput("Unsupported AutoMLEnsembleStrategy '\(strategy.rawValue)'.")
            }

        case .regression:
            if strategy == .weightedAverage {
                let normalizedWeights = try validatedNormalizedWeights()
                let rowCount = features.count
                var blended = [Double](repeating: 0.0, count: rowCount)
                for (memberIndex, member) in members.enumerated() {
                    let preds = try await member.predict(features: features)
                    guard preds.count == rowCount else {
                        throw AutoMLError.invalidInput(
                            "Ensemble member '\(memberNames[safe: memberIndex] ?? "#\(memberIndex)")' predicted \(preds.count) values for \(rowCount) samples."
                        )
                    }
                    let weight = normalizedWeights[memberIndex]
                    for row in 0..<rowCount {
                        blended[row] += weight * preds[row]
                    }
                }
                return blended
            } else if strategy == .stacking {
                guard let metaLearner else {
                    throw AutoMLError.invalidInput("Stacking AutoMLEnsemble requires a fitted metaLearner.")
                }
                let metaFeatures = try await Self.buildRegressionMetaFeatures(
                    members: members,
                    memberNames: memberNames,
                    features: features
                )
                return try await metaLearner.predict(features: metaFeatures)
            } else {
                throw AutoMLError.invalidInput("Unsupported AutoMLEnsembleStrategy '\(strategy.rawValue)'.")
            }

        default:
            throw AutoMLError.invalidInput("Unsupported ensemble task type '\(taskType.rawValue)'.")
        }
    }

    /// Predicts class probability distributions aligned with ``classes`` for a classification ensemble.
    /// - Parameter features: Input feature vectors of shape `[n, p]`.
    /// - Returns: Matrix of shape `[n, classes.count]` where each row sums to `1.0`.
    /// - Throws: ``AutoMLError/invalidInput(_:)`` if called on a regression ensemble or if ensemble state is invalid.
    public func predictProbability(features: [[Double]]) async throws -> [[Double]] {
        guard taskType == .classification else {
            throw AutoMLError.invalidInput("predictProbability is only supported for classification ensembles.")
        }
        guard !members.isEmpty else {
            throw AutoMLError.invalidInput("AutoMLEnsemble contains no member models.")
        }
        guard let classes, !classes.isEmpty else {
            throw AutoMLError.invalidInput("Classification AutoMLEnsemble requires non-empty class labels.")
        }
        guard !features.isEmpty else { return [] }

        let rowCount = features.count
        let classCount = classes.count

        if strategy == .weightedAverage {
            let normalizedWeights = try validatedNormalizedWeights()
            var blended = [[Double]](
                repeating: [Double](repeating: 0.0, count: classCount),
                count: rowCount
            )
            for (memberIndex, member) in members.enumerated() {
                let probs = try await Self.memberProbabilityMatrix(
                    member: member,
                    features: features,
                    classes: classes
                )
                let weight = normalizedWeights[memberIndex]
                for row in 0..<rowCount {
                    for c in 0..<classCount {
                        blended[row][c] += weight * probs[row][c]
                    }
                }
            }
            let uniform = [Double](repeating: 1.0 / Double(classCount), count: classCount)
            for row in 0..<rowCount {
                let sum = blended[row].reduce(0.0, +)
                if sum.isFinite && sum > 0.0 {
                    for c in 0..<classCount {
                        blended[row][c] /= sum
                    }
                } else {
                    blended[row] = uniform
                }
            }
            return blended
        } else if strategy == .stacking {
            guard let metaLearner else {
                throw AutoMLError.invalidInput("Stacking AutoMLEnsemble requires a fitted metaLearner.")
            }
            let metaFeatures = try await Self.buildClassificationMetaFeatures(
                members: members,
                features: features,
                classes: classes
            )
            return try await Self.memberProbabilityMatrix(
                member: metaLearner,
                features: metaFeatures,
                classes: classes
            )
        } else {
            throw AutoMLError.invalidInput("Unsupported AutoMLEnsembleStrategy '\(strategy.rawValue)'.")
        }
    }

    // MARK: - Persistable

    /// Saves the ensemble as a versioned JSON envelope embedding serialized member models and optional meta-learner
    /// using security-scoped file access.
    /// - Parameter url: Destination file URL.
    /// - Throws: `SwiftMLError` or encoding/I/O errors if any member or meta-learner cannot be serialized.
    public func save(to url: URL) async throws {
        var memberArchives: [Data] = []
        memberArchives.reserveCapacity(members.count)
        for member in members {
            memberArchives.append(try await member.serializedArchiveData())
        }
        let metaArchive: Data?
        if let metaLearner {
            metaArchive = try await metaLearner.serializedArchiveData()
        } else {
            metaArchive = nil
        }

        let envelope = AutoMLEnsembleArchive(
            formatVersion: 1,
            taskType: taskType,
            strategy: strategy,
            memberArchives: memberArchives,
            memberNames: memberNames,
            weights: weights,
            metaLearnerArchive: metaArchive,
            classes: classes
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(envelope)
        try SecurityScopedFileAccess.writeData(data, to: url, options: .atomic)
    }

    /// Loads an ``AutoMLEnsemble`` saved with ``save(to:)`` without retraining.
    /// - Parameter url: Source file URL.
    /// - Returns: Restored ``AutoMLEnsemble`` ready for inference.
    /// - Throws: I/O, decoding, or ``AutoMLError/invalidInput(_:)`` if the archive is malformed or unsupported.
    public static func load(from url: URL) async throws -> AutoMLEnsemble {
        let data = try SecurityScopedFileAccess.readData(from: url)
        let decoder = JSONDecoder()
        let envelope = try decoder.decode(AutoMLEnsembleArchive.self, from: data)

        guard envelope.formatVersion == 1 else {
            throw AutoMLError.invalidInput("Unsupported AutoMLEnsemble archive version \(envelope.formatVersion).")
        }
        guard !envelope.memberArchives.isEmpty else {
            throw AutoMLError.invalidInput("AutoMLEnsemble archive contains no member models.")
        }
        guard envelope.memberArchives.count == envelope.memberNames.count,
              envelope.memberArchives.count == envelope.weights.count else {
            throw AutoMLError.invalidInput("AutoMLEnsemble archive metadata lengths do not match member count.")
        }
        guard envelope.taskType == .classification || envelope.taskType == .regression else {
            throw AutoMLError.invalidInput("AutoMLEnsemble archive has unsupported taskType '\(envelope.taskType.rawValue)'.")
        }
        guard envelope.strategy == .weightedAverage || envelope.strategy == .stacking else {
            throw AutoMLError.invalidInput("AutoMLEnsemble archive has unsupported strategy '\(envelope.strategy.rawValue)'.")
        }
        guard envelope.weights.allSatisfy({ $0.isFinite && $0 >= 0.0 }) else {
            throw AutoMLError.invalidInput("AutoMLEnsemble archive weights must be finite and non-negative.")
        }
        if envelope.taskType == .classification {
            guard let classes = envelope.classes, !classes.isEmpty, Set(classes).count == classes.count else {
                throw AutoMLError.invalidInput("Classification AutoMLEnsemble archive must provide non-empty unique classes.")
            }
        }
        if envelope.strategy == .stacking && envelope.metaLearnerArchive == nil {
            throw AutoMLError.invalidInput("Stacking AutoMLEnsemble archive is missing metaLearner.")
        }

        let members = try envelope.memberArchives.map { try AutoMLFittedModel.decodeSerializedArchiveData($0) }
        let metaLearner = try envelope.metaLearnerArchive.map { try AutoMLFittedModel.decodeSerializedArchiveData($0) }

        if envelope.taskType == .classification {
            for member in members {
                guard case .classifier = member else {
                    throw AutoMLError.invalidInput("Classification AutoMLEnsemble archive contains a non-classifier member.")
                }
            }
            if let metaLearner {
                guard case .classifier = metaLearner else {
                    throw AutoMLError.invalidInput("Classification AutoMLEnsemble archive metaLearner must be a classifier.")
                }
            }
        } else {
            for member in members {
                guard case .regressor = member else {
                    throw AutoMLError.invalidInput("Regression AutoMLEnsemble archive contains a non-regressor member.")
                }
            }
            if let metaLearner {
                guard case .regressor = metaLearner else {
                    throw AutoMLError.invalidInput("Regression AutoMLEnsemble archive metaLearner must be a regressor.")
                }
            }
        }

        return AutoMLEnsemble(
            taskType: envelope.taskType,
            strategy: envelope.strategy,
            members: members,
            memberNames: envelope.memberNames,
            weights: envelope.weights,
            metaLearner: metaLearner,
            classes: envelope.classes
        )
    }

    // MARK: - Internal Helpers

    private func validatedNormalizedWeights() throws -> [Double] {
        guard weights.count == members.count else {
            throw AutoMLError.invalidInput(
                "Ensemble weights count (\(weights.count)) does not match members count (\(members.count))."
            )
        }
        let sum = weights.reduce(0.0, +)
        if sum.isFinite && sum > 0.0 {
            return weights.map { $0 / sum }
        }
        return [Double](repeating: 1.0 / Double(members.count), count: members.count)
    }

    internal static func memberProbabilityMatrix(
        member: AutoMLFittedModel,
        features: [[Double]],
        classes: [Int]
    ) async throws -> [[Double]] {
        guard case .classifier(let classifier) = member else {
            throw AutoMLError.invalidInput("Classification ensemble member is not a classifier.")
        }
        let rowCount = features.count
        let classCount = classes.count
        guard rowCount > 0 else { return [] }

        if let probs = try? await classifier.predictProbability(features: features),
           probs.count == rowCount,
           probs.allSatisfy({ row in row.count == classCount && row.allSatisfy({ $0.isFinite && $0 >= 0.0 }) }) {
            let uniform = [Double](repeating: 1.0 / Double(classCount), count: classCount)
            return probs.map { row in
                let sum = row.reduce(0.0, +)
                return (sum.isFinite && sum > 0.0) ? row.map { $0 / sum } : uniform
            }
        }

        // Fall back to discrete class votes mapped to one-hot distributions over `classes`.
        let labels = try await classifier.predict(features: features)
        guard labels.count == rowCount else {
            throw AutoMLError.invalidInput("Ensemble classifier predicted \(labels.count) labels for \(rowCount) samples.")
        }
        var indexLookup: [Int: Int] = [:]
        indexLookup.reserveCapacity(classCount)
        for (idx, label) in classes.enumerated() {
            indexLookup[label] = idx
        }
        let uniform = [Double](repeating: 1.0 / Double(classCount), count: classCount)
        return labels.map { label in
            if let idx = indexLookup[label] {
                var oneHot = [Double](repeating: 0.0, count: classCount)
                oneHot[idx] = 1.0
                return oneHot
            }
            return uniform
        }
    }

    private static func buildClassificationMetaFeatures(
        members: [AutoMLFittedModel],
        features: [[Double]],
        classes: [Int]
    ) async throws -> [[Double]] {
        let rowCount = features.count
        let classCount = classes.count
        var meta = [[Double]](repeating: [], count: rowCount)
        for row in 0..<rowCount {
            meta[row].reserveCapacity(members.count * classCount)
        }
        for member in members {
            let probs = try await memberProbabilityMatrix(member: member, features: features, classes: classes)
            for row in 0..<rowCount {
                meta[row].append(contentsOf: probs[row])
            }
        }
        return meta
    }

    private static func buildRegressionMetaFeatures(
        members: [AutoMLFittedModel],
        memberNames: [String],
        features: [[Double]]
    ) async throws -> [[Double]] {
        let rowCount = features.count
        var meta = [[Double]](repeating: [], count: rowCount)
        for row in 0..<rowCount {
            meta[row].reserveCapacity(members.count)
        }
        for (idx, member) in members.enumerated() {
            let preds = try await member.predict(features: features)
            guard preds.count == rowCount else {
                throw AutoMLError.invalidInput(
                    "Ensemble member '\(memberNames[safe: idx] ?? "#\(idx)")' predicted \(preds.count) values for \(rowCount) samples."
                )
            }
            for row in 0..<rowCount {
                meta[row].append(preds[row])
            }
        }
        return meta
    }
}

private struct AutoMLEnsembleArchive: Codable, Sendable {
    let formatVersion: Int
    let taskType: AutoMLTaskType
    let strategy: AutoMLEnsembleStrategy
    let memberArchives: [Data]
    let memberNames: [String]
    let weights: [Double]
    let metaLearnerArchive: Data?
    let classes: [Int]?
}

private extension Array {
    subscript(safe index: Int) -> Element? {
        indices.contains(index) ? self[index] : nil
    }
}

// MARK: - AutoML + Ensemble Builders

extension AutoML {

    /// Builds a top-`k` ensemble from the fitted leaderboard using weighted blending or strictly out-of-fold stacking.
    /// - Parameters:
    ///   - features: Training samples of shape `[n, p]`.
    ///   - targets: Ground-truth target values of length `n`.
    ///   - topK: Maximum number of distinct top-ranked candidates to include (must be `>= 1`, default: `3`).
    ///   - strategy: Ensemble strategy (`.weightedAverage` or `.stacking`, default: `.weightedAverage`).
    /// - Returns: A fitted ``AutoMLEnsemble`` ready for inference and persistence.
    /// - Throws: ``AutoMLError/invalidInput(_:)`` if `fit` has not been run, `topK < 1`, or inputs are invalid;
    ///   ``AutoMLError`` for CV fold issues; or `CancellationError` if cancelled.
    public func buildEnsemble(
        features: [[Double]],
        targets: [Double],
        topK: Int = 3,
        strategy: AutoMLEnsembleStrategy = .weightedAverage
    ) async throws -> AutoMLEnsemble {
        let inferredNames: [String]?
        if let profileCols = lastDataProfile?.featureColumns,
           let firstWidth = features.first?.count,
           profileCols.count == firstWidth {
            inferredNames = profileCols
        } else {
            inferredNames = nil
        }
        return try await buildEnsembleInternal(
            features: features,
            targets: targets,
            featureNames: inferredNames,
            topK: topK,
            strategy: strategy
        )
    }

    /// Builds a top-`k` ensemble from a tabular ``DataFrame``, wrapping inside-fold preprocessing pipelines
    /// on every base member when preprocessing search was enabled.
    /// - Parameters:
    ///   - dataFrame: Training ``DataFrame`` containing feature columns and `targetColumn`.
    ///   - targetColumn: Name of the numeric target column.
    ///   - featureColumns: Optional explicit feature columns. When `nil`, reuses ``lastDataProfile`` columns
    ///     if `targetColumn` matches, or auto-selects numeric/boolean columns.
    ///   - topK: Maximum number of distinct top-ranked candidates to include (must be `>= 1`, default: `3`).
    ///   - strategy: Ensemble strategy (`.weightedAverage` or `.stacking`, default: `.weightedAverage`).
    /// - Returns: A fitted ``AutoMLEnsemble`` that accepts raw tabular feature rows during inference.
    /// - Throws: ``SwiftMLError`` or ``AutoMLError`` on invalid inputs or if `fit` has not been run.
    public func buildEnsemble(
        dataFrame: DataFrame,
        targetColumn: String,
        featureColumns: [String]? = nil,
        topK: Int = 3,
        strategy: AutoMLEnsembleStrategy = .weightedAverage
    ) async throws -> AutoMLEnsemble {
        guard !rankedCandidateSpecs.isEmpty, let resolvedTaskType else {
            throw AutoMLError.invalidInput("No fitted AutoML candidates available. Call fit(dataFrame:targetColumn:) before building an ensemble.")
        }
        let resolvedColumns: [String]?
        if let featureColumns {
            resolvedColumns = featureColumns
        } else if let profile = lastDataProfile, profile.targetColumn == targetColumn {
            resolvedColumns = profile.featureColumns
        } else {
            resolvedColumns = nil
        }
        let extracted = try Self.extractTabularDataset(
            dataFrame: dataFrame,
            targetColumn: targetColumn,
            featureColumns: resolvedColumns,
            taskType: resolvedTaskType,
            checkLeakage: false
        )
        return try await buildEnsembleInternal(
            features: extracted.features,
            targets: extracted.targets,
            featureNames: extracted.profile.featureColumns,
            topK: topK,
            strategy: strategy
        )
    }

    internal func buildEnsembleInternal(
        features: [[Double]],
        targets: [Double],
        featureNames: [String]?,
        topK: Int,
        strategy: AutoMLEnsembleStrategy
    ) async throws -> AutoMLEnsemble {
        try Task.checkCancellation()
        guard !rankedCandidateSpecs.isEmpty, let resolvedTaskType else {
            throw AutoMLError.invalidInput("No fitted AutoML candidates available. Call fit(features:targets:) before building an ensemble.")
        }
        guard topK >= 1 else {
            throw AutoMLError.invalidInput("topK must be at least 1, got \(topK).")
        }
        guard strategy == .weightedAverage || strategy == .stacking else {
            throw AutoMLError.invalidInput("Unsupported AutoMLEnsembleStrategy '\(strategy.rawValue)'.")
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

        let isClassification = try Self.resolveTaskType(targets: targets, requestedTaskType: resolvedTaskType)
        let sortedClasses: [Int]? = isClassification
            ? Array(Set(targets.map { Int($0.rounded()) })).sorted()
            : nil

        // Deduplicate ranked candidates by full displayName (preserving best-first order).
        var seenDisplayNames: Set<String> = []
        var distinctRanked: [(entry: AutoMLLeaderboardEntry, candidate: CandidateSpec)] = []
        for item in rankedCandidateSpecs {
            if seenDisplayNames.insert(item.candidate.displayName).inserted {
                distinctRanked.append(item)
            }
        }

        let k = min(topK, distinctRanked.count)
        let selected = Array(distinctRanked.prefix(k))
        let weights = Self.normalizedEnsembleWeights(from: selected.map(\.entry.meanScore))
        let memberNames = selected.map(\.entry.displayName)

        if strategy == .weightedAverage {
            var fittedMembers: [AutoMLFittedModel] = []
            fittedMembers.reserveCapacity(k)
            for item in selected {
                try Task.checkCancellation()
                let fitted = try await item.candidate.fitFull(features, targets, featureNames)
                fittedMembers.append(fitted)
            }
            return AutoMLEnsemble(
                taskType: resolvedTaskType,
                strategy: .weightedAverage,
                members: fittedMembers,
                memberNames: memberNames,
                weights: weights,
                metaLearner: nil,
                classes: sortedClasses
            )
        }

        // Strictly out-of-fold stacking:
        let folds = try Self.makeCVFolds(
            features: features,
            targets: targets,
            isClassification: isClassification,
            nFolds: nFolds,
            seed: seed
        )

        var metaFeatures: [[Double]] = []
        var metaTargets: [Double] = []
        let totalValRows = folds.reduce(0) { $0 + $1.valFeatures.count }
        metaFeatures.reserveCapacity(totalValRows)
        metaTargets.reserveCapacity(totalValRows)

        if let classes = sortedClasses {
            // [memberIndex][foldIndex][rowIndex][classIndex]
            var oofProbs: [[[[Double]]]] = Array(
                repeating: Array(repeating: [], count: folds.count),
                count: k
            )
            for memberIdx in 0..<k {
                for foldIdx in 0..<folds.count {
                    try Task.checkCancellation()
                    let fold = folds[foldIdx]
                    let foldModel = try await selected[memberIdx].candidate.fitFull(
                        fold.trainFeatures,
                        fold.trainTargets,
                        nil
                    )
                    oofProbs[memberIdx][foldIdx] = try await AutoMLEnsemble.memberProbabilityMatrix(
                        member: foldModel,
                        features: fold.valFeatures,
                        classes: classes
                    )
                }
            }

            for foldIdx in 0..<folds.count {
                let fold = folds[foldIdx]
                for row in 0..<fold.valFeatures.count {
                    var metaRow: [Double] = []
                    metaRow.reserveCapacity(k * classes.count)
                    for memberIdx in 0..<k {
                        metaRow.append(contentsOf: oofProbs[memberIdx][foldIdx][row])
                    }
                    metaFeatures.append(metaRow)
                    metaTargets.append(fold.valTargets[row])
                }
            }

            let metaLearner: AutoMLFittedModel
            if classes == [0, 1] {
                let logistic = LogisticRegression(device: .cpu)
                try await logistic.fit(features: metaFeatures, targets: metaTargets)
                metaLearner = .classifier(logistic)
            } else {
                let ovr = OneVsRestClassifier(numClasses: classes.count)
                try await ovr.fit(features: metaFeatures, targets: metaTargets)
                metaLearner = .classifier(ovr)
            }

            var fittedMembers: [AutoMLFittedModel] = []
            fittedMembers.reserveCapacity(k)
            for item in selected {
                try Task.checkCancellation()
                let fitted = try await item.candidate.fitFull(features, targets, featureNames)
                fittedMembers.append(fitted)
            }

            return AutoMLEnsemble(
                taskType: resolvedTaskType,
                strategy: .stacking,
                members: fittedMembers,
                memberNames: memberNames,
                weights: weights,
                metaLearner: metaLearner,
                classes: classes
            )
        } else {
            // Regression stacking: [memberIndex][foldIndex][rowIndex]
            var oofPreds: [[[Double]]] = Array(
                repeating: Array(repeating: [], count: folds.count),
                count: k
            )
            for memberIdx in 0..<k {
                for foldIdx in 0..<folds.count {
                    try Task.checkCancellation()
                    let fold = folds[foldIdx]
                    let foldModel = try await selected[memberIdx].candidate.fitFull(
                        fold.trainFeatures,
                        fold.trainTargets,
                        nil
                    )
                    oofPreds[memberIdx][foldIdx] = try await foldModel.predict(features: fold.valFeatures)
                }
            }

            for foldIdx in 0..<folds.count {
                let fold = folds[foldIdx]
                for row in 0..<fold.valFeatures.count {
                    var metaRow: [Double] = []
                    metaRow.reserveCapacity(k)
                    for memberIdx in 0..<k {
                        metaRow.append(oofPreds[memberIdx][foldIdx][row])
                    }
                    metaFeatures.append(metaRow)
                    metaTargets.append(fold.valTargets[row])
                }
            }

            let linear = LinearRegression(device: .cpu)
            try await linear.fit(features: metaFeatures, targets: metaTargets)
            let metaLearner: AutoMLFittedModel = .regressor(linear)

            var fittedMembers: [AutoMLFittedModel] = []
            fittedMembers.reserveCapacity(k)
            for item in selected {
                try Task.checkCancellation()
                let fitted = try await item.candidate.fitFull(features, targets, featureNames)
                fittedMembers.append(fitted)
            }

            return AutoMLEnsemble(
                taskType: resolvedTaskType,
                strategy: .stacking,
                members: fittedMembers,
                memberNames: memberNames,
                weights: weights,
                metaLearner: metaLearner,
                classes: nil
            )
        }
    }

    private static func normalizedEnsembleWeights(from scores: [Double]) -> [Double] {
        guard !scores.isEmpty else { return [] }
        if scores.count == 1 { return [1.0] }

        if scores.allSatisfy({ $0.isFinite && $0 > 0.0 }) {
            let total = scores.reduce(0.0, +)
            if total.isFinite && total > 0.0 {
                return scores.map { $0 / total }
            }
        }

        let finiteScores = scores.map { $0.isFinite ? $0 : 0.0 }
        let minScore = finiteScores.min() ?? 0.0
        let maxScore = finiteScores.max() ?? 0.0
        let span = maxScore - minScore
        if span > 1e-12 {
            let floor = 0.1 * span
            let shifted = finiteScores.map { ($0 - minScore) + floor }
            let total = shifted.reduce(0.0, +)
            if total.isFinite && total > 0.0 {
                return shifted.map { $0 / total }
            }
        }
        return [Double](repeating: 1.0 / Double(scores.count), count: scores.count)
    }
}
