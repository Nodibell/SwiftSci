import Foundation
import SwiftDataFrame
import SwiftML
import Accelerate

/// Serialized state of a fitted ``NaiveBayesClassifier``.
public struct NaiveBayesModelState: Codable, Sendable, Equatable {
    /// Additive Laplace smoothing.
    public let alpha: Double
    /// Sorted class labels; probability column `j` belongs to `classes[j]`.
    public let classes: [Double]
    /// Log prior of each class, in `classes` order.
    public let classLogPriors: [Double]
    /// Per-class feature log-likelihoods `[classes.count][featureCount]`, in `classes` order.
    public let featureLogProbabilities: [[Double]]

    /// Creates a serialized Naive Bayes state.
    /// - Parameters:
    ///   - alpha: Additive Laplace smoothing.
    ///   - classes: Sorted class labels.
    ///   - classLogPriors: Log prior of each class.
    ///   - featureLogProbabilities: Per-class feature log-likelihoods.
    public init(alpha: Double, classes: [Double], classLogPriors: [Double], featureLogProbabilities: [[Double]]) {
        self.alpha = alpha
        self.classes = classes
        self.classLogPriors = classLogPriors
        self.featureLogProbabilities = featureLogProbabilities
    }
}

/// Actor-based Multinomial Naive Bayes classifier conforming to `ClassifierEstimator`.
public actor NaiveBayesClassifier: ClassifierEstimator, Persistable {
    /// Additive Laplace smoothing hyperparameter.
    public let alpha: Double

    /// Learned target classes (numeric representations).
    public private(set) var classes: [Double] = []
    
    private var classLogPriors: [Double: Double] = [:]
    private var featureLogProbs: [Double: [Double]] = [:]
    private var isFitted: Bool = false

    /// Creates a new `NaiveBayesClassifier` instance.
    /// - Parameter alpha: Additive Laplace smoothing hyperparameter. Defaults to 1.0.
    public init(alpha: Double = 1.0) {
        self.alpha = max(0.0, alpha)
    }

    /// Restores a fitted classifier from ``NaiveBayesModelState``; it predicts without retraining.
    /// - Parameter state: State from ``modelState()`` or ``load(from:)``.
    /// - Throws: `SwiftMLError.invalidInput` if the classes, priors or likelihoods are inconsistent.
    public init(modelState state: NaiveBayesModelState) throws {
        let width = state.featureLogProbabilities.first?.count ?? 0
        guard !state.classes.isEmpty, state.alpha >= 0, state.alpha.isFinite,
              state.classes.allSatisfy(\.isFinite), Set(state.classes).count == state.classes.count,
              state.classLogPriors.count == state.classes.count,
              state.featureLogProbabilities.count == state.classes.count, width > 0,
              state.featureLogProbabilities.allSatisfy({ $0.count == width && $0.allSatisfy { !$0.isNaN } }),
              state.classLogPriors.allSatisfy({ !$0.isNaN }) else {
            throw SwiftMLError.invalidInput("Naive Bayes state has inconsistent classes, priors or likelihoods")
        }
        self.alpha = state.alpha
        self.classes = state.classes
        self.classLogPriors = Dictionary(uniqueKeysWithValues: zip(state.classes, state.classLogPriors))
        self.featureLogProbs = Dictionary(uniqueKeysWithValues: zip(state.classes, state.featureLogProbabilities))
        self.isFitted = true
    }

    /// Returns the fitted state for persistence.
    /// - Throws: `SwiftMLError.notFitted` if the model is not fitted.
    /// - Returns: Smoothing, classes, log-priors and per-class feature log-likelihoods.
    public func modelState() throws -> NaiveBayesModelState {
        guard isFitted, !classes.isEmpty else { throw SwiftMLError.notFitted }
        return NaiveBayesModelState(alpha: alpha, classes: classes,
                                    classLogPriors: classes.map { classLogPriors[$0] ?? -.infinity },
                                    featureLogProbabilities: classes.map { featureLogProbs[$0] ?? [] })
    }

    /// Saves the fitted classifier as JSON (``NaiveBayesModelState``).
    /// - Parameter url: Target file `URL`.
    /// - Throws: `SwiftMLError.notFitted` if the model is not fitted, or I/O encoding errors.
    public func save(to url: URL) async throws {
        let data = try JSONEncoder().encode(try modelState())
        try SecurityScopedFileAccess.writeData(data, to: url)
    }

    /// Loads a classifier saved with ``save(to:)``; it predicts without retraining.
    /// - Parameter url: Source file `URL`.
    /// - Throws: I/O or decoding errors, or `SwiftMLError.invalidInput` for an inconsistent state.
    /// - Returns: A fitted ``NaiveBayesClassifier``.
    public static func load(from url: URL) throws -> NaiveBayesClassifier {
        try NaiveBayesClassifier(modelState: JSONDecoder().decode(
            NaiveBayesModelState.self, from: SecurityScopedFileAccess.readData(from: url)))
    }

    /// Fits the classifier model given a feature count matrix and target array.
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

        var classCounts = [Int](repeating: 0, count: nClasses)
        var flatFeatureSums = [Double](repeating: 0.0, count: nClasses * nFeatures)

        for rowIdx in 0..<nSamples {
            let label = targets[rowIdx]
            guard let cIdx = classIndexMap[label] else { continue }
            classCounts[cIdx] += 1
            let offset = cIdx * nFeatures
            let row = features[rowIdx]
            for colIdx in 0..<nFeatures {
                flatFeatureSums[offset + colIdx] += row[colIdx]
            }
        }

        var logPriors: [Double: Double] = [:]
        var logProbs: [Double: [Double]] = [:]

        for (cIdx, c) in labelSet.enumerated() {
            let count = Double(classCounts[cIdx])
            logPriors[c] = log(count / Double(nSamples))

            let offset = cIdx * nFeatures
            var totalSum = alpha * Double(nFeatures)
            for j in 0..<nFeatures {
                totalSum += flatFeatureSums[offset + j]
            }

            var featureLogProbRow = [Double](repeating: 0.0, count: nFeatures)
            for j in 0..<nFeatures {
                let smoothedNum = flatFeatureSums[offset + j] + alpha
                featureLogProbRow[j] = log(smoothedNum / totalSum)
            }
            logProbs[c] = featureLogProbRow
        }

        self.classLogPriors = logPriors
        self.featureLogProbs = logProbs
        self.isFitted = true
    }

    /// Fits the classifier model given a feature count matrix and integer target array.
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    ///   - targets: 1D array of ground-truth integer target labels.
    public func fit<T: BinaryInteger>(features: [[Double]], targets: [T]) async throws {
        try await fit(features: features, targets: targets.map { Double($0) })
    }

    /// Predicts the class label for an individual feature instance vector.
    /// - Parameter instance: 1D feature array of length `P`.
    /// - Returns: Predicted class label.
    public func predict(instance: [Double]) async throws -> Int {
        let preds = try await predict(features: [instance])
        return preds.first ?? 0
    }

    /// Predicts the class label for a sparse vector instance.
    /// - Parameter instance: Sparse vector representation.
    /// - Returns: Predicted class label.
    public func predict(instance: SparseVector) async throws -> Int {
        try await predict(instance: instance.toDense())
    }

    /// Predicts class labels (values from ``classes``) for a given feature matrix.
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    /// - Throws: `SwiftMLError` or `NLPError` if vocabulary is uninitialized, files are unreadable, or models fail.
    /// - Returns: Array of predicted discrete class labels for input observations.
    public func predict(features: [[Double]]) async throws -> [Int] {
        let probs = try await predictProbability(features: features)
        let fittedClasses = classes
        return probs.map { row in
            Int(fittedClasses[row.argmax()])
        }
    }

    /// Predicts class probabilities for each feature sample.
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    /// - Throws: `SwiftMLError` or `NLPError` if vocabulary is uninitialized, files are unreadable, or models fail.
    /// - Returns: 2D array of predicted class probabilities across samples of shape `[N, K]`.
    public func predictProbability(features: [[Double]]) async throws -> [[Double]] {
        guard isFitted, !classes.isEmpty else {
            throw SwiftMLError.modelNotFitted
        }
        guard !features.isEmpty else {
            return []
        }

        let nClasses = classes.count
        let classPriorsArray = classes.map { classLogPriors[$0] ?? -Double.infinity }
        let classLogProbsArray = classes.map { featureLogProbs[$0] ?? [] }

        var results: [[Double]] = []
        results.reserveCapacity(features.count)

        for x in features {
            var logPosteriors = [Double](repeating: 0.0, count: nClasses)
            for cIdx in 0..<nClasses {
                let prior = classPriorsArray[cIdx]
                let fProbs = classLogProbsArray[cIdx]
                guard fProbs.count == x.count else {
                    logPosteriors[cIdx] = -Double.infinity
                    continue
                }
                var dotVal = 0.0
                vDSP_dotprD(x, 1, fProbs, 1, &dotVal, vDSP_Length(x.count))
                logPosteriors[cIdx] = prior + dotVal
            }

            let maxLog = logPosteriors.max() ?? 0.0
            var exps = [Double](repeating: 0.0, count: nClasses)
            var sumExp = 0.0
            for cIdx in 0..<nClasses {
                let expVal = exp(logPosteriors[cIdx] - maxLog)
                exps[cIdx] = expVal
                sumExp += expVal
            }
            let probs = sumExp > 0 ? exps.map { $0 / sumExp } : Array(repeating: 1.0 / Double(nClasses), count: nClasses)
            results.append(probs)
        }

        return results
    }
}
