import Foundation
import SwiftDataFrame
import SwiftML
import Accelerate

/// Serialized state of a fitted ``ComplementNaiveBayesClassifier``.
public struct ComplementNaiveBayesModelState: Codable, Sendable, Equatable {
    /// Additive Laplace smoothing.
    public let alpha: Double
    /// Sorted class labels; probability column `j` belongs to `classes[j]`.
    public let classes: [Double]
    /// Per-class complement feature weights `[classes.count][featureCount]`, in `classes` order.
    public let featureWeights: [[Double]]

    /// Creates a serialized Complement Naive Bayes state.
    /// - Parameters:
    ///   - alpha: Additive Laplace smoothing.
    ///   - classes: Sorted class labels.
    ///   - featureWeights: Per-class complement feature weights.
    public init(alpha: Double, classes: [Double], featureWeights: [[Double]]) {
        self.alpha = alpha
        self.classes = classes
        self.featureWeights = featureWeights
    }
}

/// Complement Naive Bayes classifier designed for imbalanced text datasets, conforming to `ClassifierEstimator`.
public actor ComplementNaiveBayesClassifier: ClassifierEstimator, Persistable {
    /// Additive Laplace smoothing hyperparameter.
    public let alpha: Double

    /// Learned target classes.
    public private(set) var classes: [Double] = []

    private var featureWeights: [Double: [Double]] = [:]
    private var isFitted: Bool = false

    /// Creates a new `ComplementNaiveBayesClassifier` instance.
    /// - Parameter alpha: Additive Laplace smoothing hyperparameter. Defaults to 1.0.
    public init(alpha: Double = 1.0) {
        self.alpha = max(0.0, alpha)
    }

    /// Restores a fitted classifier from ``ComplementNaiveBayesModelState``; it predicts without retraining.
    /// - Parameter state: State from ``modelState()`` or ``load(from:)``.
    /// - Throws: `SwiftMLError.invalidInput` if the classes or weights are inconsistent.
    public init(modelState state: ComplementNaiveBayesModelState) throws {
        let width = state.featureWeights.first?.count ?? 0
        guard !state.classes.isEmpty, state.alpha >= 0, state.alpha.isFinite,
              state.classes.allSatisfy(\.isFinite), state.classes == state.classes.sorted(),
              Set(state.classes).count == state.classes.count,
              state.featureWeights.count == state.classes.count, width > 0,
              state.featureWeights.allSatisfy({ $0.count == width && $0.allSatisfy { !$0.isNaN } }) else {
            throw SwiftMLError.invalidInput("Complement Naive Bayes state has inconsistent classes or weights")
        }
        self.alpha = state.alpha
        self.classes = state.classes
        self.featureWeights = Dictionary(uniqueKeysWithValues: zip(state.classes, state.featureWeights))
        self.isFitted = true
    }

    /// Returns the fitted state for persistence.
    /// - Throws: `SwiftMLError.notFitted` if the model is not fitted.
    /// - Returns: Smoothing, classes and per-class complement feature weights.
    public func modelState() throws -> ComplementNaiveBayesModelState {
        guard isFitted, !classes.isEmpty else { throw SwiftMLError.notFitted }
        return ComplementNaiveBayesModelState(alpha: alpha, classes: classes,
                                              featureWeights: classes.map { featureWeights[$0] ?? [] })
    }

    /// Saves the fitted classifier as JSON (``ComplementNaiveBayesModelState``).
    /// - Parameter url: Target file `URL`.
    /// - Throws: `SwiftMLError.notFitted` if the model is not fitted, or I/O encoding errors.
    public func save(to url: URL) async throws {
        let data = try JSONEncoder().encode(try modelState())
        try SecurityScopedFileAccess.writeData(data, to: url, options: .atomic)
    }

    /// Loads a classifier saved with ``save(to:)``; it predicts without retraining.
    /// - Parameter url: Source file `URL`.
    /// - Throws: I/O or decoding errors, or `SwiftMLError.invalidInput` for an inconsistent state.
    /// - Returns: A fitted ``ComplementNaiveBayesClassifier``.
    public static func load(from url: URL) throws -> ComplementNaiveBayesClassifier {
        try ComplementNaiveBayesClassifier(
            modelState: JSONDecoder().decode(
                ComplementNaiveBayesModelState.self, from: SecurityScopedFileAccess.readData(from: url)))
    }

    /// Fits Complement Naive Bayes on count matrix X and class target array y.
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    ///   - targets: 1D array of ground-truth target values of length `N`.
    /// - Throws: `SwiftMLError` or `NLPError` if vocabulary is uninitialized, files are unreadable, or models fail.
    public func fit(features: [[Double]], targets: [Double]) async throws {
        guard !features.isEmpty, !features[0].isEmpty, features.count == targets.count else {
            throw SwiftMLError.invalidInput("Features and targets must not be empty and must have matching lengths.")
        }

        let nSamples = features.count
        let nFeatures = features[0].count
        let labelSet = Array(Set(targets)).sorted()
        self.classes = labelSet
        let nClasses = labelSet.count

        var classIndexMap: [Double: Int] = [:]
        for (idx, c) in labelSet.enumerated() {
            classIndexMap[c] = idx
        }

        var totalFeatureSums = [Double](repeating: 0.0, count: nFeatures)
        var flatClassSums = [Double](repeating: 0.0, count: nClasses * nFeatures)

        for rowIdx in 0..<nSamples {
            let label = targets[rowIdx]
            guard let cIdx = classIndexMap[label] else { continue }
            let offset = cIdx * nFeatures
            let row = features[rowIdx]
            for colIdx in 0..<nFeatures {
                let val = row[colIdx]
                totalFeatureSums[colIdx] += val
                flatClassSums[offset + colIdx] += val
            }
        }

        var weights: [Double: [Double]] = [:]

        for (cIdx, c) in labelSet.enumerated() {
            let offset = cIdx * nFeatures
            var complementSums = [Double](repeating: 0.0, count: nFeatures)
            var totalComplementSum = 0.0

            for j in 0..<nFeatures {
                let compVal = totalFeatureSums[j] - flatClassSums[offset + j]
                complementSums[j] = compVal
                totalComplementSum += compVal
            }

            let denominator = totalComplementSum + alpha * Double(nFeatures)
            var weightRow = [Double](repeating: 0.0, count: nFeatures)
            var weightSum = 0.0

            for j in 0..<nFeatures {
                let smoothedVal = complementSums[j] + alpha
                let w = log(smoothedVal / denominator)
                weightRow[j] = w
                weightSum += abs(w)
            }

            if weightSum > 0 {
                weightRow = weightRow.map { $0 / weightSum }
            }
            weights[c] = weightRow
        }

        self.featureWeights = weights
        self.isFitted = true
    }

    /// Predicts class labels (values from ``classes``) for a feature matrix.
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    /// - Throws: `SwiftMLError` or `NLPError` if vocabulary is uninitialized, files are unreadable, or models fail.
    /// - Returns: Array of predicted class labels for input observations.
    public func predict(features: [[Double]]) async throws -> [Int] {
        let probs = try await predictProbability(features: features)
        let fittedClasses = classes
        return probs.map { Int(fittedClasses[$0.argmax()]) }
    }

    /// Predicts normalized probability scores for each class.
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    /// - Throws: `SwiftMLError` or `NLPError` if vocabulary is uninitialized, files are unreadable, or models fail.
    /// - Returns: 2D array of predicted class probabilities across samples of shape `[N, K]`.
    public func predictProbability(features: [[Double]]) async throws -> [[Double]] {
        guard isFitted, !classes.isEmpty else {
            throw SwiftMLError.modelNotFitted
        }
        guard !features.isEmpty else { return [] }

        let nClasses = classes.count
        let weightsArray = classes.map { featureWeights[$0] ?? [] }

        var results: [[Double]] = []
        results.reserveCapacity(features.count)

        for x in features {
            var negScores = [Double](repeating: 0.0, count: nClasses)
            for cIdx in 0..<nClasses {
                let w = weightsArray[cIdx]
                guard w.count == x.count else {
                    negScores[cIdx] = Double.infinity
                    continue
                }
                var dotVal = 0.0
                vDSP_dotprD(x, 1, w, 1, &dotVal, vDSP_Length(x.count))
                negScores[cIdx] = dotVal
            }

            let minScore = negScores.min() ?? 0.0
            var exps = [Double](repeating: 0.0, count: nClasses)
            var sumExp = 0.0
            for cIdx in 0..<nClasses {
                let val = exp(-(negScores[cIdx] - minScore))
                exps[cIdx] = val
                sumExp += val
            }

            let probs = sumExp > 0 ? exps.map { $0 / sumExp } : Array(repeating: 1.0 / Double(nClasses), count: nClasses)
            results.append(probs)
        }

        return results
    }
}
