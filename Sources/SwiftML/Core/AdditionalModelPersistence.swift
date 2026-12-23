import Foundation
import SwiftDataFrame

// MARK: - Histogram gradient boosting

/// Serialized state of a fitted ``HistGradientBoostingClassifier``.
///
/// Binary models use ``trees`` and ``initialLogOdds``; multiclass models use ``multiclassTrees`` and
/// ``multiclassInitialLogOdds``, with one tree per class in every boosting iteration.
public struct HistGradientBoostingClassifierModelState: Codable, Sendable, Equatable {
    /// Number of boosting iterations.
    public let nEstimators: Int
    /// Shrinkage applied to every tree.
    public let learningRate: Double
    /// Maximum tree depth.
    public let maxDepth: Int
    /// Maximum number of bins per feature.
    public let maxBins: Int
    /// Minimum samples per leaf.
    public let minSamplesLeaf: Int
    /// L2 regularization of leaf values.
    public let l2Regularization: Double
    /// Random seed used for training, if any.
    public let randomState: Int?
    /// Ascending bin upper thresholds per feature.
    public let binEdges: [[Double]]
    /// Sorted class labels; probability column `j` belongs to `classes[j]`.
    public let classes: [Int]
    /// Baseline log-odds of a binary model.
    public let initialLogOdds: Double
    /// Flat trees of a binary model.
    public let trees: [[HistTreeNode]]
    /// Baseline logits of a multiclass model, one per class.
    public let multiclassInitialLogOdds: [Double]
    /// Trees of a multiclass model, `[iteration][class]`.
    public let multiclassTrees: [[[HistTreeNode]]]

    /// Creates a serialized histogram gradient boosting classifier state.
    /// - Parameters:
    ///   - nEstimators: Number of boosting iterations.
    ///   - learningRate: Shrinkage applied to every tree.
    ///   - maxDepth: Maximum tree depth.
    ///   - maxBins: Maximum number of bins per feature.
    ///   - minSamplesLeaf: Minimum samples per leaf.
    ///   - l2Regularization: L2 regularization of leaf values.
    ///   - randomState: Random seed used for training, if any.
    ///   - binEdges: Ascending bin upper thresholds per feature.
    ///   - classes: Sorted class labels.
    ///   - initialLogOdds: Baseline log-odds of a binary model.
    ///   - trees: Flat trees of a binary model.
    ///   - multiclassInitialLogOdds: Baseline logits of a multiclass model.
    ///   - multiclassTrees: Trees of a multiclass model, `[iteration][class]`.
    public init(nEstimators: Int, learningRate: Double, maxDepth: Int, maxBins: Int, minSamplesLeaf: Int,
                l2Regularization: Double, randomState: Int?, binEdges: [[Double]], classes: [Int],
                initialLogOdds: Double, trees: [[HistTreeNode]], multiclassInitialLogOdds: [Double],
                multiclassTrees: [[[HistTreeNode]]]) {
        self.nEstimators = nEstimators
        self.learningRate = learningRate
        self.maxDepth = maxDepth
        self.maxBins = maxBins
        self.minSamplesLeaf = minSamplesLeaf
        self.l2Regularization = l2Regularization
        self.randomState = randomState
        self.binEdges = binEdges
        self.classes = classes
        self.initialLogOdds = initialLogOdds
        self.trees = trees
        self.multiclassInitialLogOdds = multiclassInitialLogOdds
        self.multiclassTrees = multiclassTrees
    }
}

/// Serialized state of a fitted ``HistGradientBoostingRegressor``.
public struct HistGradientBoostingRegressorModelState: Codable, Sendable, Equatable {
    /// Number of boosting iterations.
    public let nEstimators: Int
    /// Shrinkage applied to every tree.
    public let learningRate: Double
    /// Maximum tree depth.
    public let maxDepth: Int
    /// Maximum number of bins per feature.
    public let maxBins: Int
    /// Minimum samples per leaf.
    public let minSamplesLeaf: Int
    /// L2 regularization of leaf values.
    public let l2Regularization: Double
    /// Ascending bin upper thresholds per feature.
    public let binEdges: [[Double]]
    /// Baseline prediction (training target mean).
    public let initialMean: Double
    /// Flat boosted trees.
    public let trees: [[HistTreeNode]]

    /// Creates a serialized histogram gradient boosting regressor state.
    /// - Parameters:
    ///   - nEstimators: Number of boosting iterations.
    ///   - learningRate: Shrinkage applied to every tree.
    ///   - maxDepth: Maximum tree depth.
    ///   - maxBins: Maximum number of bins per feature.
    ///   - minSamplesLeaf: Minimum samples per leaf.
    ///   - l2Regularization: L2 regularization of leaf values.
    ///   - binEdges: Ascending bin upper thresholds per feature.
    ///   - initialMean: Baseline prediction.
    ///   - trees: Flat boosted trees.
    public init(nEstimators: Int, learningRate: Double, maxDepth: Int, maxBins: Int, minSamplesLeaf: Int,
                l2Regularization: Double, binEdges: [[Double]], initialMean: Double, trees: [[HistTreeNode]]) {
        self.nEstimators = nEstimators
        self.learningRate = learningRate
        self.maxDepth = maxDepth
        self.maxBins = maxBins
        self.minSamplesLeaf = minSamplesLeaf
        self.l2Regularization = l2Regularization
        self.binEdges = binEdges
        self.initialMean = initialMean
        self.trees = trees
    }
}

/// Throws `SwiftMLError.invalidParameter` for hyperparameters the histogram GBDT initializers reject.
func validateHistHyperparameters(nEstimators: Int, learningRate: Double, maxDepth: Int, maxBins: Int,
                                 minSamplesLeaf: Int, l2Regularization: Double) throws {
    guard nEstimators > 0 else { throw SwiftMLError.invalidParameter("nEstimators must be > 0") }
    guard learningRate > 0.0, learningRate.isFinite else { throw SwiftMLError.invalidParameter("learningRate must be > 0") }
    guard maxDepth > 0 else { throw SwiftMLError.invalidParameter("maxDepth must be > 0") }
    guard maxBins >= 2 && maxBins <= 256 else { throw SwiftMLError.invalidParameter("maxBins must be in 2...256") }
    guard minSamplesLeaf > 0 else { throw SwiftMLError.invalidParameter("minSamplesLeaf must be > 0") }
    guard l2Regularization >= 0.0, l2Regularization.isFinite else {
        throw SwiftMLError.invalidParameter("l2Regularization must be >= 0")
    }
}

/// Whether every feature has finite, ascending bin edges that fit in a `UInt8` bin index.
func histBinEdgesAreValid(_ edges: [[Double]], maxBins: Int) -> Bool {
    edges.allSatisfy { column in
        column.count <= maxBins && column.allSatisfy(\.isFinite) && zip(column, column.dropFirst()).allSatisfy { $0 <= $1 }
    }
}

/// Whether a flat tree is well formed: split nodes use an existing feature and point to later nodes, so prediction
/// always reaches a leaf; leaf values are finite.
func histTreeIsValid(_ nodes: [HistTreeNode], featureCount: Int) -> Bool {
    guard !nodes.isEmpty else { return false }
    for (index, node) in nodes.enumerated() {
        if node.isLeaf {
            guard node.value.isFinite else { return false }
        } else {
            guard (0..<featureCount).contains(node.featureIndex),
                  node.leftChild > index, node.leftChild < nodes.count,
                  node.rightChild > index, node.rightChild < nodes.count else { return false }
        }
    }
    return true
}

extension HistGradientBoostingClassifier: Persistable {
    /// Saves the fitted classifier as JSON (``HistGradientBoostingClassifierModelState``).
    /// - Parameter url: Target file `URL`.
    /// - Throws: `SwiftMLError.notFitted` if the model is not fitted, or I/O encoding errors.
    public func save(to url: URL) async throws {
        let data = try JSONEncoder().encode(try modelState())
        try SecurityScopedFileAccess.writeData(data, to: url, options: .atomic)
    }

    /// Loads a classifier saved with ``save(to:)``; it predicts without retraining.
    /// - Parameter url: Source file `URL`.
    /// - Throws: I/O or decoding errors, or `SwiftMLError` for an inconsistent state.
    /// - Returns: A fitted ``HistGradientBoostingClassifier``.
    public static func load(from url: URL) throws -> HistGradientBoostingClassifier {
        try HistGradientBoostingClassifier(modelState: JSONDecoder().decode(
            HistGradientBoostingClassifierModelState.self, from: SecurityScopedFileAccess.readData(from: url)))
    }
}

extension HistGradientBoostingRegressor: Persistable {
    /// Saves the fitted regressor as JSON (``HistGradientBoostingRegressorModelState``).
    /// - Parameter url: Target file `URL`.
    /// - Throws: `SwiftMLError.notFitted` if the model is not fitted, or I/O encoding errors.
    public func save(to url: URL) async throws {
        let data = try JSONEncoder().encode(try modelState())
        try SecurityScopedFileAccess.writeData(data, to: url, options: .atomic)
    }

    /// Loads a regressor saved with ``save(to:)``; it predicts without retraining.
    /// - Parameter url: Source file `URL`.
    /// - Throws: I/O or decoding errors, or `SwiftMLError` for an inconsistent state.
    /// - Returns: A fitted ``HistGradientBoostingRegressor``.
    public static func load(from url: URL) throws -> HistGradientBoostingRegressor {
        try HistGradientBoostingRegressor(modelState: JSONDecoder().decode(
            HistGradientBoostingRegressorModelState.self, from: SecurityScopedFileAccess.readData(from: url)))
    }
}

// MARK: - Calibrated classifier

/// Serialized state of a fitted ``CalibratedClassifier``: the base estimator's state and the Platt parameters.
public struct CalibratedClassifierModelState: Codable, Sendable {
    /// State of the fitted base estimator.
    public let baseEstimator: EstimatorModelState
    /// Platt slope `a` in `sigmoid(a · p + b)`.
    public let plattA: Double
    /// Platt intercept `b` in `sigmoid(a · p + b)`.
    public let plattB: Double
    /// The two sorted class labels.
    public let classes: [Int]

    /// Creates a serialized calibrated classifier state.
    /// - Parameters:
    ///   - baseEstimator: State of the fitted base estimator.
    ///   - plattA: Platt slope.
    ///   - plattB: Platt intercept.
    ///   - classes: The two sorted class labels.
    public init(baseEstimator: EstimatorModelState, plattA: Double, plattB: Double, classes: [Int]) {
        self.baseEstimator = baseEstimator
        self.plattA = plattA
        self.plattB = plattB
        self.classes = classes
    }
}

extension CalibratedClassifier: Persistable {
    /// Saves the fitted classifier and its base estimator as JSON (``CalibratedClassifierModelState``).
    /// - Parameter url: Target file `URL`.
    /// - Throws: `SwiftMLError.notFitted`, `SwiftMLError.unsupportedOperation` for a base estimator without a
    ///   serializable state, or I/O encoding errors.
    public func save(to url: URL) async throws {
        let data = try JSONEncoder().encode(try await modelState())
        try SecurityScopedFileAccess.writeData(data, to: url, options: .atomic)
    }

    /// Loads a classifier saved with ``save(to:)``; it predicts without retraining.
    /// - Parameter url: Source file `URL`.
    /// - Throws: I/O or decoding errors, or `SwiftMLError` for an inconsistent state.
    /// - Returns: A fitted ``CalibratedClassifier``.
    public static func load(from url: URL) throws -> CalibratedClassifier {
        try CalibratedClassifier(modelState: JSONDecoder().decode(
            CalibratedClassifierModelState.self, from: SecurityScopedFileAccess.readData(from: url)))
    }
}

// MARK: - LinearSVC

/// Serialized state of a fitted `LinearSVC`.
public struct LinearSVCModelState: Codable, Sendable, Equatable {
    /// Regularization parameter.
    public let C: Double
    /// Feature weights.
    public let weights: [Double]
    /// Intercept.
    public let bias: Double

    /// Creates a serialized LinearSVC state.
    /// - Parameters:
    ///   - C: Regularization parameter.
    ///   - weights: Feature weights.
    ///   - bias: Intercept.
    public init(C: Double, weights: [Double], bias: Double) {
        self.C = C
        self.weights = weights
        self.bias = bias
    }
}

extension LinearSVC: Persistable {
    /// Restores a fitted classifier from ``LinearSVCModelState``; it predicts without retraining.
    /// - Parameters:
    ///   - state: State from ``modelState()`` or ``load(from:)``.
    ///   - device: Execution device for later training.
    /// - Throws: `SwiftMLError.invalidInput` for empty or non-finite weights.
    public init(modelState state: LinearSVCModelState, device: ExecutionDevice = .auto) throws {
        guard !state.weights.isEmpty, state.weights.allSatisfy(\.isFinite), state.bias.isFinite,
              state.C.isFinite, state.C > 0 else {
            throw SwiftMLError.invalidInput("LinearSVC state needs finite weights, bias and a positive C")
        }
        self.init(C: state.C, weights: state.weights, bias: state.bias, device: device)
    }

    /// Returns the fitted state for persistence.
    /// - Throws: `SwiftMLError.notFitted` if the model is not fitted.
    /// - Returns: Regularization, weights and intercept.
    public func modelState() throws -> LinearSVCModelState {
        let (weights, bias) = getWeightsAndBias()
        guard let weights, let bias else { throw SwiftMLError.notFitted }
        return LinearSVCModelState(C: C, weights: weights, bias: bias)
    }

    /// Saves the fitted classifier as JSON (``LinearSVCModelState``).
    /// - Parameter url: Target file `URL`.
    /// - Throws: `SwiftMLError.notFitted` if the model is not fitted, or I/O encoding errors.
    public func save(to url: URL) async throws {
        let data = try JSONEncoder().encode(try modelState())
        try SecurityScopedFileAccess.writeData(data, to: url, options: .atomic)
    }

    /// Loads a classifier saved with ``save(to:)``; it predicts without retraining.
    /// - Parameter url: Source file `URL`.
    /// - Throws: I/O or decoding errors, or `SwiftMLError.invalidInput` for an inconsistent state.
    /// - Returns: A fitted ``LinearSVC``.
    public static func load(from url: URL) throws -> LinearSVC {
        try LinearSVC(modelState: JSONDecoder().decode(
            LinearSVCModelState.self, from: SecurityScopedFileAccess.readData(from: url)))
    }
}
