import Foundation
import SwiftDataFrame
import SwiftPreprocessing

// MARK: - Codable Model State Containers

/// Represents linear regression model state.
public struct LinearRegressionModelState: Codable, Sendable {
    /// The weights.
    public let weights: [Double]
    /// The bias.
    public let bias: Double
}

/// Represents logistic regression model state.
public struct LogisticRegressionModelState: Codable, Sendable {
    /// The weights.
    public let weights: [Double]
    /// The bias.
    public let bias: Double

    /// Creates a serialized logistic regression state.
    /// - Parameters:
    ///   - weights: One weight per feature.
    ///   - bias: Intercept.
    public init(weights: [Double], bias: Double) {
        self.weights = weights
        self.bias = bias
    }
}

/// Represents decision tree model state.
public struct DecisionTreeModelState: Codable, Sendable {
    /// The max depth.
    public let maxDepth: Int
    /// The min samples split.
    public let minSamplesSplit: Int
    /// The nodes.
    public let nodes: [FlatTreeNode]
    /// The num features.
    public let numFeatures: Int
    /// The observed unique classes (classifiers only).
    public let classes: [Double]?
    /// The splitting impurity criterion ("gini", "entropy", "mse").
    public let criterion: String?

    /// Creates a serialized decision tree model state.
    public init(
        maxDepth: Int,
        minSamplesSplit: Int,
        nodes: [FlatTreeNode],
        numFeatures: Int,
        classes: [Double]? = nil,
        criterion: String? = nil
    ) {
        self.maxDepth = maxDepth
        self.minSamplesSplit = minSamplesSplit
        self.nodes = nodes
        self.numFeatures = numFeatures
        self.classes = classes
        self.criterion = criterion
    }
}

/// Represents random forest model state.
public struct RandomForestModelState: Codable, Sendable {
    /// The n estimators.
    public let nEstimators: Int
    /// The max depth.
    public let maxDepth: Int
    /// The min samples split.
    public let minSamplesSplit: Int
    /// The trees.
    public let trees: [[FlatTreeNode]]
    /// The num features.
    public let numFeatures: Int
    /// The number of unique classes (classifiers only).
    public let numClasses: Int?
    /// The observed unique class labels (classifiers only).
    public let classes: [Double]?
    /// The max features per split.
    public let maxFeatures: Int?
    /// The max bootstrap samples per tree.
    public let maxSamples: Int?
    /// The splitting criterion ("gini", "entropy", "mse").
    public let criterion: String?
    /// The random seed.
    public let randomState: Int?

    /// Creates a serialized random forest model state.
    public init(
        nEstimators: Int,
        maxDepth: Int,
        minSamplesSplit: Int,
        trees: [[FlatTreeNode]],
        numFeatures: Int,
        numClasses: Int? = nil,
        classes: [Double]? = nil,
        maxFeatures: Int? = nil,
        maxSamples: Int? = nil,
        criterion: String? = nil,
        randomState: Int? = nil
    ) {
        self.nEstimators = nEstimators
        self.maxDepth = maxDepth
        self.minSamplesSplit = minSamplesSplit
        self.trees = trees
        self.numFeatures = numFeatures
        self.numClasses = numClasses
        self.classes = classes
        self.maxFeatures = maxFeatures
        self.maxSamples = maxSamples
        self.criterion = criterion
        self.randomState = randomState
    }
}

/// Represents gradient boosted decision trees regressor model state.
public struct GradientBoostedTreesModelState: Codable, Sendable {
    /// The number of boosting estimators configured.
    public let nEstimators: Int
    /// The shrinkage learning rate applied to each boosting tree.
    public let learningRate: Double
    /// The maximum depth of individual regression trees.
    public let maxDepth: Int
    /// The minimum number of samples required to split an internal node.
    public let minSamplesSplit: Int
    /// The loss function utilized during boosting.
    public let loss: GBDTLoss
    /// The fitted decision trees in the boosting ensemble.
    public let trees: [[FlatTreeNode]]
    /// The initial base prediction offset before boosting updates.
    public let initialPrediction: Double
    /// The number of input features observed during training.
    public let numFeatures: Int

    /// Creates a serialized gradient boosted decision trees model state.
    /// - Parameters:
    ///   - nEstimators: The number of boosting estimators configured.
    ///   - learningRate: The shrinkage learning rate applied to each boosting tree.
    ///   - maxDepth: The maximum depth of individual regression trees.
    ///   - minSamplesSplit: The minimum number of samples required to split an internal node.
    ///   - loss: The loss function utilized during boosting.
    ///   - trees: The fitted decision trees in the boosting ensemble.
    ///   - initialPrediction: The initial base prediction offset before boosting updates.
    ///   - numFeatures: The number of input features observed during training.
    public init(
        nEstimators: Int,
        learningRate: Double,
        maxDepth: Int,
        minSamplesSplit: Int,
        loss: GBDTLoss,
        trees: [[FlatTreeNode]],
        initialPrediction: Double,
        numFeatures: Int
    ) {
        self.nEstimators = nEstimators
        self.learningRate = learningRate
        self.maxDepth = maxDepth
        self.minSamplesSplit = minSamplesSplit
        self.loss = loss
        self.trees = trees
        self.initialPrediction = initialPrediction
        self.numFeatures = numFeatures
    }
}

// MARK: - Model Persistence Extensions

extension LinearRegression: Persistable {
    /// Saves trained Linear Regression model parameters to a JSON file URL.
    /// - Parameter url: Target file `URL`.
    /// - Throws: `SwiftMLError.notFitted` if model is not fitted, or I/O encoding errors.
    public func save(to url: URL) async throws {
        let (weightsOpt, biasOpt) = getWeightsAndBias()
        guard let weights = weightsOpt, let bias = biasOpt else {
            throw SwiftMLError.notFitted
        }
        let state = LinearRegressionModelState(weights: weights, bias: bias)
        let data = try JSONEncoder().encode(state)
        try SecurityScopedFileAccess.writeData(data, to: url)
    }

    /// Loads a trained Linear Regression model from a JSON file URL.
    /// - Parameters:
    ///   - url: Source file `URL`.
    ///   - device: Preferred execution device (`.auto`, `.cpu`, or `.metal`).
    /// - Throws: I/O decoding errors if file is invalid.
    /// - Returns: A restored `LinearRegression` model instance.
    public static func load(from url: URL, device: ExecutionDevice = .auto) throws -> LinearRegression {
        let data = try SecurityScopedFileAccess.readData(from: url)
        let state = try JSONDecoder().decode(LinearRegressionModelState.self, from: data)
        guard !state.weights.isEmpty, state.weights.allSatisfy(\.isFinite), state.bias.isFinite else {
            throw SwiftMLError.invalidParameter("Loaded LinearRegression state must have non-empty finite weights and a finite bias")
        }
        return LinearRegression(weights: state.weights, bias: state.bias, device: device)
    }

    /// Loads a trained Linear Regression model from a JSON file URL using automatic device selection.
    /// - Parameter url: Source file `URL`.
    /// - Throws: I/O or decoding errors if the file is invalid.
    /// - Returns: A restored ``LinearRegression`` model instance.
    public static func load(from url: URL) async throws -> LinearRegression {
        try load(from: url, device: .auto)
    }
}

extension LogisticRegression: Persistable {
    /// Saves trained Logistic Regression model parameters to a JSON file URL.
    /// - Parameter url: Target file `URL`.
    /// - Throws: `SwiftMLError.notFitted` if model is not fitted, or I/O encoding errors.
    public func save(to url: URL) async throws {
        let (weightsOpt, biasOpt) = getWeightsAndBias()
        guard let weights = weightsOpt, let bias = biasOpt else {
            throw SwiftMLError.notFitted
        }
        let state = LogisticRegressionModelState(weights: weights, bias: bias)
        let data = try JSONEncoder().encode(state)
        try SecurityScopedFileAccess.writeData(data, to: url)
    }

    /// Loads a trained Logistic Regression model from a JSON file URL.
    /// - Parameters:
    ///   - url: Source file `URL`.
    ///   - device: Preferred execution device (`.auto`, `.cpu`, or `.metal`).
    /// - Throws: I/O decoding errors if file is invalid.
    /// - Returns: A restored `LogisticRegression` model instance.
    public static func load(from url: URL, device: ExecutionDevice = .auto) throws -> LogisticRegression {
        let data = try SecurityScopedFileAccess.readData(from: url)
        let state = try JSONDecoder().decode(LogisticRegressionModelState.self, from: data)
        guard !state.weights.isEmpty, state.weights.allSatisfy(\.isFinite), state.bias.isFinite else {
            throw SwiftMLError.invalidParameter("Loaded LogisticRegression state must have non-empty finite weights and a finite bias")
        }
        return LogisticRegression(weights: state.weights, bias: state.bias, device: device)
    }

    /// Loads a trained Logistic Regression model from a JSON file URL using automatic device selection.
    /// - Parameter url: Source file `URL`.
    /// - Throws: I/O or decoding errors if the file is invalid.
    /// - Returns: A restored ``LogisticRegression`` model instance.
    public static func load(from url: URL) async throws -> LogisticRegression {
        try load(from: url, device: .auto)
    }
}

extension DecisionTreeClassifier: Persistable {
    /// Saves trained Decision Tree Classifier parameters and tree structure to a JSON file URL.
    /// - Parameter url: Target file `URL`.
    public func save(to url: URL) async throws {
        let state = getModelState()
        guard !state.nodes.isEmpty else { throw SwiftMLError.notFitted }
        let data = try JSONEncoder().encode(state)
        try SecurityScopedFileAccess.writeData(data, to: url)
    }

    /// Loads a trained Decision Tree Classifier from a JSON file URL.
    /// - Parameter url: Source file `URL`.
    public static func load(from url: URL) throws -> DecisionTreeClassifier {
        let data = try SecurityScopedFileAccess.readData(from: url)
        let state = try JSONDecoder().decode(DecisionTreeModelState.self, from: data)
        let crit: SplitCriterion = state.criterion == "entropy" ? .entropy : .gini
        let resolvedClasses = try validatedPersistedClasses(classes: state.classes, numClasses: nil, context: "DecisionTreeClassifier")
        try validateFlatTree(state.nodes, numFeatures: state.numFeatures, integerLeaves: true, context: "DecisionTreeClassifier")
        return DecisionTreeClassifier(
            maxDepth: state.maxDepth,
            minSamplesSplit: state.minSamplesSplit,
            criterion: crit,
            nodes: state.nodes,
            numFeatures: state.numFeatures,
            classes: resolvedClasses
        )
    }
}

extension DecisionTreeRegressor: Persistable {
    /// Saves trained Decision Tree Regressor parameters and tree structure to a JSON file URL.
    /// - Parameter url: Target file `URL`.
    public func save(to url: URL) async throws {
        let state = getModelState()
        guard !state.nodes.isEmpty else { throw SwiftMLError.notFitted }
        let data = try JSONEncoder().encode(state)
        try SecurityScopedFileAccess.writeData(data, to: url)
    }

    /// Loads a trained Decision Tree Regressor from a JSON file URL.
    /// - Parameter url: Source file `URL`.
    public static func load(from url: URL) throws -> DecisionTreeRegressor {
        let data = try SecurityScopedFileAccess.readData(from: url)
        let state = try JSONDecoder().decode(DecisionTreeModelState.self, from: data)
        try validateFlatTree(state.nodes, numFeatures: state.numFeatures, context: "DecisionTreeRegressor")
        return DecisionTreeRegressor(
            maxDepth: state.maxDepth,
            minSamplesSplit: state.minSamplesSplit,
            nodes: state.nodes,
            numFeatures: state.numFeatures
        )
    }
}

extension RandomForestClassifier: Persistable {
    /// Saves trained Random Forest Classifier parameters and tree ensemble to a JSON file URL.
    /// - Parameter url: Target file `URL`.
    public func save(to url: URL) async throws {
        let state = getModelState()
        guard !state.trees.isEmpty else { throw SwiftMLError.notFitted }
        let data = try JSONEncoder().encode(state)
        try SecurityScopedFileAccess.writeData(data, to: url)
    }

    /// Loads a trained Random Forest Classifier from a JSON file URL.
    /// - Parameter url: Source file `URL`.
    public static func load(from url: URL) throws -> RandomForestClassifier {
        let data = try SecurityScopedFileAccess.readData(from: url)
        let state = try JSONDecoder().decode(RandomForestModelState.self, from: data)
        let crit: SplitCriterion = state.criterion == "entropy" ? .entropy : .gini
        let resolvedClasses = try validatedPersistedClasses(
            classes: state.classes, numClasses: state.numClasses, context: "RandomForestClassifier")
        try validateFlatForest(state.trees, numFeatures: state.numFeatures, integerLeaves: true, context: "RandomForestClassifier")
        return RandomForestClassifier(
            nEstimators: state.nEstimators,
            maxDepth: state.maxDepth,
            minSamplesSplit: state.minSamplesSplit,
            maxFeatures: state.maxFeatures,
            maxSamples: state.maxSamples,
            criterion: crit,
            randomState: state.randomState,
            trees: state.trees,
            numFeatures: state.numFeatures,
            numClasses: state.numClasses ?? resolvedClasses.count,
            classes: resolvedClasses
        )
    }
}

extension RandomForestRegressor: Persistable {
    /// Saves trained Random Forest Regressor parameters and tree ensemble to a JSON file URL.
    /// - Parameter url: Target file `URL`.
    public func save(to url: URL) async throws {
        let state = getModelState()
        guard !state.trees.isEmpty else { throw SwiftMLError.notFitted }
        let data = try JSONEncoder().encode(state)
        try SecurityScopedFileAccess.writeData(data, to: url)
    }

    /// Loads a trained Random Forest Regressor from a JSON file URL.
    /// - Parameter url: Source file `URL`.
    public static func load(from url: URL) throws -> RandomForestRegressor {
        let data = try SecurityScopedFileAccess.readData(from: url)
        let state = try JSONDecoder().decode(RandomForestModelState.self, from: data)
        try validateFlatForest(state.trees, numFeatures: state.numFeatures, context: "RandomForestRegressor")
        return RandomForestRegressor(
            nEstimators: state.nEstimators,
            maxDepth: state.maxDepth,
            minSamplesSplit: state.minSamplesSplit,
            maxFeatures: state.maxFeatures,
            maxSamples: state.maxSamples,
            randomState: state.randomState,
            trees: state.trees,
            numFeatures: state.numFeatures
        )
    }
}

extension GradientBoostedTreesRegressor: Persistable {
    /// Saves trained Gradient Boosted Decision Trees parameters, base offset, and tree ensemble to a JSON file URL.
    /// - Parameter url: Target file `URL`.
    /// - Throws: `SwiftMLError.notFitted` if the model has not been fitted, or I/O encoding errors.
    public func save(to url: URL) async throws {
        let state = getModelState()
        guard !state.trees.isEmpty else { throw SwiftMLError.notFitted }
        let data = try JSONEncoder().encode(state)
        try SecurityScopedFileAccess.writeData(data, to: url)
    }

    /// Loads a trained Gradient Boosted Decision Trees Regressor from a JSON file URL.
    /// - Parameter url: Source file `URL`.
    /// - Throws: I/O or decoding errors if the file is invalid, or `SwiftMLError` if parameters are invalid.
    /// - Returns: A restored ``GradientBoostedTreesRegressor`` model instance.
    public static func load(from url: URL) throws -> GradientBoostedTreesRegressor {
        let data = try SecurityScopedFileAccess.readData(from: url)
        let state = try JSONDecoder().decode(GradientBoostedTreesModelState.self, from: data)
        try validateFlatForest(state.trees, numFeatures: state.numFeatures, context: "GradientBoostedTreesRegressor")
        return try GradientBoostedTreesRegressor(
            nEstimators: state.nEstimators,
            learningRate: state.learningRate,
            maxDepth: state.maxDepth,
            minSamplesSplit: state.minSamplesSplit,
            loss: state.loss,
            trees: state.trees,
            initialPrediction: state.initialPrediction,
            numFeatures: state.numFeatures
        )
    }
}


/// Serialized state of a fitted ``MLPClassifier``: hyperparameters, layer weights and class labels.
public struct MLPClassifierModelState: Codable, Sendable {
    /// Hidden layer widths.
    public let hiddenLayerSizes: [Int]
    /// Hidden-layer activation.
    public let activation: ActivationFunction
    /// Optimizer used for training.
    public let solver: MLPSolver
    /// Maximum training epochs.
    public let maxIter: Int
    /// Optimizer learning rate.
    public let learningRate: Double
    /// Adam first-moment decay.
    public let beta1: Double
    /// Adam second-moment decay.
    public let beta2: Double
    /// Adam numerical-stability term.
    public let epsilon: Double
    /// Mini-batch size.
    public let batchSize: Int
    /// Random seed used for initialization and shuffling.
    public let seed: Int
    /// Fitted layers from input to output.
    public let layers: [LayerWeights]
    /// Sorted class labels observed during training; probability column `j` belongs to `classes[j]`.
    public let classes: [Double]

    /// Creates a serialized MLP classifier state.
    /// - Parameters:
    ///   - hiddenLayerSizes: Hidden layer widths.
    ///   - activation: Hidden-layer activation.
    ///   - solver: Optimizer used for training.
    ///   - maxIter: Maximum training epochs.
    ///   - learningRate: Optimizer learning rate.
    ///   - beta1: Adam first-moment decay.
    ///   - beta2: Adam second-moment decay.
    ///   - epsilon: Adam numerical-stability term.
    ///   - batchSize: Mini-batch size.
    ///   - seed: Random seed.
    ///   - layers: Fitted layers from input to output.
    ///   - classes: Sorted class labels.
    public init(hiddenLayerSizes: [Int], activation: ActivationFunction, solver: MLPSolver, maxIter: Int,
                learningRate: Double, beta1: Double, beta2: Double, epsilon: Double, batchSize: Int, seed: Int,
                layers: [LayerWeights], classes: [Double]) {
        self.hiddenLayerSizes = hiddenLayerSizes
        self.activation = activation
        self.solver = solver
        self.maxIter = maxIter
        self.learningRate = learningRate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.batchSize = batchSize
        self.seed = seed
        self.layers = layers
        self.classes = classes
    }
}

/// Serialized state of a fitted ``MLPRegressor``: hyperparameters and layer weights.
public struct MLPRegressorModelState: Codable, Sendable {
    /// Hidden layer widths.
    public let hiddenLayerSizes: [Int]
    /// Hidden-layer activation.
    public let activation: ActivationFunction
    /// Optimizer used for training.
    public let solver: MLPSolver
    /// Maximum training epochs.
    public let maxIter: Int
    /// Optimizer learning rate.
    public let learningRate: Double
    /// Adam first-moment decay.
    public let beta1: Double
    /// Adam second-moment decay.
    public let beta2: Double
    /// Adam numerical-stability term.
    public let epsilon: Double
    /// Mini-batch size.
    public let batchSize: Int
    /// Random seed used for initialization and shuffling.
    public let seed: Int
    /// Fitted layers from input to the single output.
    public let layers: [LayerWeights]

    /// Creates a serialized MLP regressor state.
    /// - Parameters:
    ///   - hiddenLayerSizes: Hidden layer widths.
    ///   - activation: Hidden-layer activation.
    ///   - solver: Optimizer used for training.
    ///   - maxIter: Maximum training epochs.
    ///   - learningRate: Optimizer learning rate.
    ///   - beta1: Adam first-moment decay.
    ///   - beta2: Adam second-moment decay.
    ///   - epsilon: Adam numerical-stability term.
    ///   - batchSize: Mini-batch size.
    ///   - seed: Random seed.
    ///   - layers: Fitted layers from input to the single output.
    public init(hiddenLayerSizes: [Int], activation: ActivationFunction, solver: MLPSolver, maxIter: Int,
                learningRate: Double, beta1: Double, beta2: Double, epsilon: Double, batchSize: Int, seed: Int,
                layers: [LayerWeights]) {
        self.hiddenLayerSizes = hiddenLayerSizes
        self.activation = activation
        self.solver = solver
        self.maxIter = maxIter
        self.learningRate = learningRate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.batchSize = batchSize
        self.seed = seed
        self.layers = layers
    }
}

/// Serialized state of a fitted ``OneVsRestClassifier``: one logistic model per class.
public struct OneVsRestModelState: Codable, Sendable {
    /// Configured number of classes.
    public let numClasses: Int
    /// Class labels; estimator and probability column `j` belong to `classes[j]`.
    public let classes: [Double]
    /// Number of input features.
    public let numFeatures: Int
    /// One fitted binary logistic model per class, in `classes` order.
    public let estimators: [LogisticRegressionModelState]

    /// Creates a serialized one-vs-rest state.
    /// - Parameters:
    ///   - numClasses: Configured number of classes.
    ///   - classes: Class labels in estimator order.
    ///   - numFeatures: Number of input features.
    ///   - estimators: One fitted binary logistic model per class.
    public init(numClasses: Int, classes: [Double], numFeatures: Int, estimators: [LogisticRegressionModelState]) {
        self.numClasses = numClasses
        self.classes = classes
        self.numFeatures = numFeatures
        self.estimators = estimators
    }
}

/// Validates the layer chain of a serialized MLP.
func mlpValidateRestoredLayers(_ layers: [LayerWeights], hiddenLayerSizes: [Int], outputWidth: Int) throws {
    guard !layers.isEmpty, layers.count == hiddenLayerSizes.count + 1 else {
        throw SwiftMLError.invalidInput("MLP state has \(layers.count) layers, expected \(hiddenLayerSizes.count + 1)")
    }
    for (index, layer) in layers.enumerated() {
        guard layer.inDim > 0, layer.outDim > 0, layer.W.count == layer.inDim * layer.outDim,
              layer.b.count == layer.outDim, layer.W.allSatisfy(\.isFinite), layer.b.allSatisfy(\.isFinite) else {
            throw SwiftMLError.invalidInput("MLP state layer \(index) has inconsistent or nonfinite weights")
        }
        if index > 0, layers[index - 1].outDim != layer.inDim {
            throw SwiftMLError.invalidInput("MLP state layer \(index) input width does not match the previous layer")
        }
        if index < hiddenLayerSizes.count, layer.outDim != hiddenLayerSizes[index] {
            throw SwiftMLError.invalidInput("MLP state layer \(index) width does not match hiddenLayerSizes")
        }
    }
    guard layers[layers.count - 1].outDim == outputWidth else {
        throw SwiftMLError.invalidInput("MLP state output width \(layers[layers.count - 1].outDim) != \(outputWidth)")
    }
}

extension MLPClassifier: Persistable {
    /// Saves the fitted classifier as JSON (``MLPClassifierModelState``).
    /// - Parameter url: Target file `URL`.
    /// - Throws: `SwiftMLError.notFitted` if the model is not fitted, or I/O encoding errors.
    public func save(to url: URL) async throws {
        try SecurityScopedFileAccess.writeData(JSONEncoder().encode(try modelState()), to: url)
    }

    /// Loads a classifier saved with ``save(to:)``; it predicts without retraining.
    /// - Parameter url: Source file `URL`.
    /// - Throws: I/O or decoding errors, or `SwiftMLError.invalidInput` for inconsistent weights.
    /// - Returns: A fitted ``MLPClassifier``.
    public static func load(from url: URL) throws -> MLPClassifier {
        try MLPClassifier(modelState: JSONDecoder().decode(
            MLPClassifierModelState.self, from: SecurityScopedFileAccess.readData(from: url)))
    }
}

extension MLPRegressor: Persistable {
    /// Saves the fitted regressor as JSON (``MLPRegressorModelState``).
    /// - Parameter url: Target file `URL`.
    /// - Throws: `SwiftMLError.notFitted` if the model is not fitted, or I/O encoding errors.
    public func save(to url: URL) async throws {
        try SecurityScopedFileAccess.writeData(JSONEncoder().encode(try modelState()), to: url)
    }

    /// Loads a regressor saved with ``save(to:)``; it predicts without retraining.
    /// - Parameter url: Source file `URL`.
    /// - Throws: I/O or decoding errors, or `SwiftMLError.invalidInput` for inconsistent weights.
    /// - Returns: A fitted ``MLPRegressor``.
    public static func load(from url: URL) throws -> MLPRegressor {
        try MLPRegressor(modelState: JSONDecoder().decode(
            MLPRegressorModelState.self, from: SecurityScopedFileAccess.readData(from: url)))
    }
}

extension OneVsRestClassifier: Persistable {
    /// Saves the fitted classifier as JSON (``OneVsRestModelState``).
    /// - Parameter url: Target file `URL`.
    /// - Throws: `SwiftMLError.notFitted` if the model is not fitted, or I/O encoding errors.
    public func save(to url: URL) async throws {
        try SecurityScopedFileAccess.writeData(JSONEncoder().encode(try await modelState()), to: url)
    }

    /// Loads a classifier saved with ``save(to:)``; it predicts without retraining.
    /// - Parameter url: Source file `URL`.
    /// - Throws: I/O or decoding errors, or `SwiftMLError.invalidInput` for inconsistent weights.
    /// - Returns: A fitted ``OneVsRestClassifier``.
    public static func load(from url: URL) throws -> OneVsRestClassifier {
        try OneVsRestClassifier(modelState: JSONDecoder().decode(
            OneVsRestModelState.self, from: SecurityScopedFileAccess.readData(from: url)))
    }
}
