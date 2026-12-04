import Foundation

/// Serializable fitted state of any persistable SwiftML estimator, used to persist pipelines.
///
/// Classifiers: ``LogisticRegression``, ``DecisionTreeClassifier``, ``RandomForestClassifier``,
/// ``MLPClassifier``, ``OneVsRestClassifier``. Regressors: ``LinearRegression``, ``DecisionTreeRegressor``,
/// ``RandomForestRegressor``, ``GradientBoostedTreesRegressor``, ``MLPRegressor``.
public enum EstimatorModelState: Codable, Sendable {
    /// ``LinearRegression`` weights.
    case linearRegression(LinearRegressionModelState)
    /// ``LogisticRegression`` weights.
    case logisticRegression(LogisticRegressionModelState)
    /// ``DecisionTreeClassifier`` tree.
    case decisionTreeClassifier(DecisionTreeModelState)
    /// ``DecisionTreeRegressor`` tree.
    case decisionTreeRegressor(DecisionTreeModelState)
    /// ``RandomForestClassifier`` trees.
    case randomForestClassifier(RandomForestModelState)
    /// ``RandomForestRegressor`` trees.
    case randomForestRegressor(RandomForestModelState)
    /// ``GradientBoostedTreesRegressor`` trees.
    case gradientBoostedTreesRegressor(GradientBoostedTreesModelState)
    /// ``MLPClassifier`` layers and classes.
    case mlpClassifier(MLPClassifierModelState)
    /// ``MLPRegressor`` layers.
    case mlpRegressor(MLPRegressorModelState)
    /// ``OneVsRestClassifier`` per-class logistic models.
    case oneVsRest(OneVsRestModelState)

    /// Captures a fitted classifier.
    /// - Parameter classifier: A fitted supported classifier.
    /// - Throws: `SwiftMLError.notFitted` for an unfitted model, or `SwiftMLError.unsupportedOperation` for a
    ///   classifier type without a serializable state.
    public init(classifier: any ClassifierEstimator) async throws {
        switch classifier {
        case let model as LogisticRegression:
            let (weights, bias) = await model.getWeightsAndBias()
            guard let weights, let bias else { throw SwiftMLError.notFitted }
            self = .logisticRegression(LogisticRegressionModelState(weights: weights, bias: bias))
        case let model as DecisionTreeClassifier:
            let state = await model.getModelState()
            guard !state.nodes.isEmpty else { throw SwiftMLError.notFitted }
            self = .decisionTreeClassifier(state)
        case let model as RandomForestClassifier:
            let state = await model.getModelState()
            guard !state.trees.isEmpty else { throw SwiftMLError.notFitted }
            self = .randomForestClassifier(state)
        case let model as MLPClassifier:
            self = .mlpClassifier(try await model.modelState())
        case let model as OneVsRestClassifier:
            self = .oneVsRest(try await model.modelState())
        default:
            throw SwiftMLError.unsupportedOperation(
                "\(type(of: classifier)) cannot be persisted; supported: LogisticRegression, DecisionTreeClassifier, "
                + "RandomForestClassifier, MLPClassifier, OneVsRestClassifier")
        }
    }

    /// Captures a fitted regressor.
    /// - Parameter regressor: A fitted supported regressor.
    /// - Throws: `SwiftMLError.notFitted` for an unfitted model, or `SwiftMLError.unsupportedOperation` for a
    ///   regressor type without a serializable state.
    public init(regressor: any RegressorEstimator) async throws {
        switch regressor {
        case let model as LinearRegression:
            let (weights, bias) = await model.getWeightsAndBias()
            guard let weights, let bias else { throw SwiftMLError.notFitted }
            self = .linearRegression(LinearRegressionModelState(weights: weights, bias: bias))
        case let model as DecisionTreeRegressor:
            let state = await model.getModelState()
            guard !state.nodes.isEmpty else { throw SwiftMLError.notFitted }
            self = .decisionTreeRegressor(state)
        case let model as RandomForestRegressor:
            let state = await model.getModelState()
            guard !state.trees.isEmpty else { throw SwiftMLError.notFitted }
            self = .randomForestRegressor(state)
        case let model as GradientBoostedTreesRegressor:
            let state = await model.getModelState()
            guard !state.trees.isEmpty else { throw SwiftMLError.notFitted }
            self = .gradientBoostedTreesRegressor(state)
        case let model as MLPRegressor:
            self = .mlpRegressor(try await model.modelState())
        default:
            throw SwiftMLError.unsupportedOperation(
                "\(type(of: regressor)) cannot be persisted; supported: LinearRegression, DecisionTreeRegressor, "
                + "RandomForestRegressor, GradientBoostedTreesRegressor, MLPRegressor")
        }
    }

    /// Rebuilds the fitted classifier; it predicts without retraining.
    /// - Throws: `SwiftMLError.invalidInput` if this state holds a regressor or inconsistent weights.
    /// - Returns: The restored classifier.
    public func makeClassifier() throws -> any ClassifierEstimator {
        switch self {
        case let .logisticRegression(state):
            return LogisticRegression(weights: state.weights, bias: state.bias, device: .cpu)
        case let .decisionTreeClassifier(state):
            return DecisionTreeClassifier(maxDepth: state.maxDepth, minSamplesSplit: state.minSamplesSplit,
                                          criterion: state.criterion == "entropy" ? .entropy : .gini,
                                          nodes: state.nodes, numFeatures: state.numFeatures,
                                          classes: state.classes ?? [])
        case let .randomForestClassifier(state):
            let classes = state.classes ?? (0..<(state.numClasses ?? 0)).map(Double.init)
            return RandomForestClassifier(nEstimators: state.nEstimators, maxDepth: state.maxDepth,
                                          minSamplesSplit: state.minSamplesSplit, maxFeatures: state.maxFeatures,
                                          maxSamples: state.maxSamples,
                                          criterion: state.criterion == "entropy" ? .entropy : .gini,
                                          randomState: state.randomState, trees: state.trees,
                                          numFeatures: state.numFeatures,
                                          numClasses: state.numClasses ?? classes.count, classes: classes)
        case let .mlpClassifier(state):
            return try MLPClassifier(modelState: state)
        case let .oneVsRest(state):
            return try OneVsRestClassifier(modelState: state)
        default:
            throw SwiftMLError.invalidInput("Estimator state holds a regressor, not a classifier")
        }
    }

    /// Rebuilds the fitted regressor; it predicts without retraining.
    /// - Throws: `SwiftMLError.invalidInput` if this state holds a classifier or inconsistent weights.
    /// - Returns: The restored regressor.
    public func makeRegressor() throws -> any RegressorEstimator {
        switch self {
        case let .linearRegression(state):
            return LinearRegression(weights: state.weights, bias: state.bias, device: .cpu)
        case let .decisionTreeRegressor(state):
            return DecisionTreeRegressor(maxDepth: state.maxDepth, minSamplesSplit: state.minSamplesSplit,
                                         nodes: state.nodes, numFeatures: state.numFeatures)
        case let .randomForestRegressor(state):
            return RandomForestRegressor(nEstimators: state.nEstimators, maxDepth: state.maxDepth,
                                         minSamplesSplit: state.minSamplesSplit, maxFeatures: state.maxFeatures,
                                         maxSamples: state.maxSamples, randomState: state.randomState,
                                         trees: state.trees, numFeatures: state.numFeatures)
        case let .gradientBoostedTreesRegressor(state):
            return try GradientBoostedTreesRegressor(nEstimators: state.nEstimators, learningRate: state.learningRate,
                                                     maxDepth: state.maxDepth, minSamplesSplit: state.minSamplesSplit,
                                                     loss: state.loss, trees: state.trees,
                                                     initialPrediction: state.initialPrediction,
                                                     numFeatures: state.numFeatures)
        case let .mlpRegressor(state):
            return try MLPRegressor(modelState: state)
        default:
            throw SwiftMLError.invalidInput("Estimator state holds a classifier, not a regressor")
        }
    }
}
