import Foundation
import SwiftDataFrame
#if canImport(CoreML)
import CoreML
#endif

// MARK: - Vision FeaturePrint Revision

/// Vision FeaturePrint Scene model revision used by Core ML image feature extraction.
public enum VisionScenePrintRevision: Int, Sendable, Equatable {
    /// ScenePrint v1 (`SCENE_VERSION_1`): 299×299 RGB input producing a 2048-element `Float32` embedding (`specificationVersion = 4`).
    case v1 = 1
    /// ScenePrint v2 (`SCENE_VERSION_2`): 360×360 RGB input producing a 768-element `Float32` embedding (`specificationVersion = 7`).
    case v2 = 2
}

// MARK: - CoreMLExporter

/// Exports fitted SwiftML models to Apple Core ML artifact formats.
///
/// ## Supported export formats
///
/// | Method | Output | Status |
/// |--------|--------|--------|
/// | ``exportBinaryLinearModel(name:inputNames:outputName:weights:bias:)`` | `.mlmodel` binary | ✅ Recommended |
/// | ``exportBinaryLogisticModel(name:inputNames:outputName:weights:bias:classLabels:)`` | `.mlmodel` binary | ✅ |
/// | ``exportBinaryLinearSVC(name:inputNames:outputName:weights:bias:classLabels:)`` | `.mlmodel` binary | ✅ |
/// | ``exportBinaryDecisionTreeClassifier(state:featureNames:outputName:classLabels:)`` | `.mlmodel` binary | ✅ |
/// | ``exportBinaryDecisionTreeRegressor(state:featureNames:outputName:)`` | `.mlmodel` binary | ✅ |
/// | ``exportBinaryRandomForestClassifier(state:featureNames:outputName:classLabels:)`` | `.mlmodel` binary | ✅ |
/// | ``exportBinaryRandomForestRegressor(state:featureNames:outputName:)`` | `.mlmodel` binary | ✅ |
/// | ``exportBinaryGradientBoostedTreesRegressor(trees:initialPrediction:learningRate:featureNames:outputName:)`` | `.mlmodel` binary | ✅ |
/// | ``exportBinaryHistGradientBoostingClassifier(state:featureNames:outputName:)`` | `.mlmodel` binary | ✅ |
/// | ``exportBinaryHistGradientBoostingRegressor(state:featureNames:outputName:)`` | `.mlmodel` binary | ✅ |
/// | ``exportBinaryMLPClassifier(name:inputNames:outputName:layers:activation:classLabels:)`` | `.mlmodel` binary | ✅ |
/// | ``exportBinaryMLPRegressor(name:inputNames:outputName:layers:activation:)`` | `.mlmodel` binary | ✅ |
/// | ``exportCompiledCoreML(modelData:to:author:description:)`` | `.mlmodelc` compiled bundle | ✅ |
///
/// ## Binary format compatibility
///
/// All `exportBinary*` methods produce `specificationVersion = 4` Core ML models,
/// compatible with Xcode 15+, macOS 14+, iOS 17+, and visionOS 1+.
/// Binary `.mlmodel` files can be loaded with `MLModel(contentsOf:)` and deployed to
/// CPU, GPU, or Apple Neural Engine via Core ML inference pipeline.
/// Directory `.mlpackage` bundles are supported via ``writeMLPackage(modelData:to:author:description:)``.
///
/// ## Example
///
/// ```swift
/// import SwiftML
///
/// // Fit a linear regression model
/// let model = LinearRegression()
/// try await model.fit(features: X_train, targets: y_train)
///
/// // Export as binary .mlmodel
/// let url = URL(fileURLWithPath: "/tmp/MyModel.mlmodel")
/// try await model.writeCoreML(to: url, featureNames: ["x1", "x2"], outputName: "prediction")
/// ```
public enum CoreMLExporter {

    // MARK: - Deprecated JSON export (legacy)

    // MARK: - Binary Linear Regression (GLMRegressor)

    /// Encodes a fitted linear regression model as a binary Apple Core ML `.mlmodel` artifact.
    ///
    /// The output uses the `GLMRegressor` Core ML message with `specificationVersion = 4`.
    /// Feature weights and bias are encoded as double-precision packed fields.
    ///
    /// - Parameters:
    ///   - name: Model display name (embedded in the `.mlmodel` spec description).
    ///   - inputNames: Ordered list of input feature names, matching the training feature order.
    ///   - outputName: Output prediction feature name.
    ///   - weights: Fitted regression coefficients (one per feature).
    ///   - bias: Fitted intercept / bias term.
    /// - Returns: Binary `Data` that can be written to a `.mlmodel` file and loaded via
    ///   `MLModel(contentsOf:)` on macOS 14+ or iOS 17+.
    ///
    /// ## Example
    ///
    /// ```swift
    /// let data = CoreMLExporter.exportBinaryLinearModel(
    ///     name: "PricePredictor",
    ///     inputNames: ["sqft", "bedrooms"],
    ///     outputName: "price",
    ///     weights: [250.0, 15000.0],
    ///     bias: 50000.0
    /// )
    /// try data.write(to: URL(fileURLWithPath: "/tmp/PricePredictor.mlmodel"))
    /// ```
    public static func exportBinaryLinearModel(
        name: String = "SwiftSciLinearModel",
        inputNames: [String],
        outputName: String = "target",
        weights: [Double],
        bias: Double
    ) -> Data {
        buildGLMRegressorModel(name: name, inputNames: inputNames, outputName: outputName, weights: weights, bias: bias)
    }

    /// Writes a fitted linear regression model as a binary `.mlmodel` file to disk.
    ///
    /// - Parameters:
    ///   - url: Destination file URL (`.mlmodel` extension recommended).
    ///   - name: Model display name.
    ///   - inputNames: Ordered list of input feature names.
    ///   - outputName: Output prediction feature name.
    ///   - weights: Fitted regression coefficients.
    ///   - bias: Fitted intercept term.
    /// - Throws: `SwiftMLError.exportFailed` if the file cannot be written.
    public static func writeLinearModel(
        to url: URL,
        name: String = "SwiftSciLinearModel",
        inputNames: [String],
        outputName: String = "target",
        weights: [Double],
        bias: Double
    ) throws {
        let data = exportBinaryLinearModel(name: name, inputNames: inputNames, outputName: outputName, weights: weights, bias: bias)
        try writeBinaryModel(data, to: url, label: "linear")
    }

    // MARK: - Binary Logistic Regression (GLMClassifier)

    /// Encodes a fitted binary logistic regression model as a binary Apple Core ML `.mlmodel` artifact.
    ///
    /// The output uses the `GLMClassifier` Core ML message with `postEvaluationTransform = Logit`
    /// (sigmoid probability conversion). Class labels default to `[0, 1]` for binary classification.
    ///
    /// - Parameters:
    ///   - name: Model display name.
    ///   - inputNames: Ordered input feature names.
    ///   - outputName: Predicted class label output name (Int64).
    ///   - weights: Fitted logistic regression coefficients.
    ///   - bias: Fitted intercept term.
    ///   - classLabels: Integer class label values (default `[0, 1]`).
    /// - Returns: Binary `.mlmodel` `Data`.
    public static func exportBinaryLogisticModel(
        name: String = "SwiftSciLogisticModel",
        inputNames: [String],
        outputName: String = "label",
        weights: [Double],
        bias: Double,
        classLabels: [Int64] = [0, 1]
    ) -> Data {
        buildGLMClassifierModel(name: name, inputNames: inputNames, outputName: outputName, weights: weights, bias: bias, classLabels: classLabels)
    }

    /// Writes a fitted logistic regression model as a binary `.mlmodel` file to disk.
    ///
    /// - Parameters:
    ///   - url: Destination file URL.
    ///   - name: Model display name.
    ///   - inputNames: Ordered input feature names.
    ///   - outputName: Predicted class label output name.
    ///   - weights: Fitted coefficients.
    ///   - bias: Fitted intercept.
    ///   - classLabels: Integer class labels.
    /// - Throws: `SwiftMLError.exportFailed` on I/O failure.
    public static func writeLogisticModel(
        to url: URL,
        name: String = "SwiftSciLogisticModel",
        inputNames: [String],
        outputName: String = "label",
        weights: [Double],
        bias: Double,
        classLabels: [Int64] = [0, 1]
    ) throws {
        let data = exportBinaryLogisticModel(name: name, inputNames: inputNames, outputName: outputName, weights: weights, bias: bias, classLabels: classLabels)
        try writeBinaryModel(data, to: url, label: "logistic")
    }

    // MARK: - Binary LinearSVC (GLMClassifier)

    /// Encodes a fitted binary ``LinearSVC`` model as a binary Apple Core ML `.mlmodel` artifact.
    ///
    /// Uses `GLMClassifier` (`ReferenceClass` with `Logit` post-evaluation transform) so Core ML
    /// predicts the same decision boundary (`w^T x + b >= 0`) and sigmoid-calibrated probabilities
    /// as ``LinearSVC/predict(features:)`` and ``LinearSVC/predictProbability(features:)``.
    ///
    /// - Parameters:
    ///   - name: Model display name.
    ///   - inputNames: Ordered input feature names.
    ///   - outputName: Predicted class label output name (`Int64`).
    ///   - weights: Fitted primal SVM coefficients.
    ///   - bias: Fitted intercept term.
    ///   - classLabels: Integer class label values (default `[0, 1]`).
    /// - Returns: Binary `.mlmodel` `Data`.
    public static func exportBinaryLinearSVC(
        name: String = "SwiftSciLinearSVC",
        inputNames: [String],
        outputName: String = "label",
        weights: [Double],
        bias: Double,
        classLabels: [Int64] = [0, 1]
    ) -> Data {
        buildGLMClassifierModel(
            name: name,
            inputNames: inputNames,
            outputName: outputName,
            weights: weights,
            bias: bias,
            classLabels: classLabels
        )
    }

    /// Writes a fitted ``LinearSVC`` model as a binary `.mlmodel` file to disk.
    ///
    /// - Parameters:
    ///   - url: Destination file URL.
    ///   - name: Model display name.
    ///   - inputNames: Ordered input feature names.
    ///   - outputName: Predicted class label output name.
    ///   - weights: Fitted primal SVM coefficients.
    ///   - bias: Fitted intercept term.
    ///   - classLabels: Integer class labels.
    /// - Throws: `SwiftMLError.exportFailed` on I/O failure.
    public static func writeLinearSVC(
        to url: URL,
        name: String = "SwiftSciLinearSVC",
        inputNames: [String],
        outputName: String = "label",
        weights: [Double],
        bias: Double,
        classLabels: [Int64] = [0, 1]
    ) throws {
        let data = exportBinaryLinearSVC(
            name: name,
            inputNames: inputNames,
            outputName: outputName,
            weights: weights,
            bias: bias,
            classLabels: classLabels
        )
        try writeBinaryModel(data, to: url, label: "LinearSVC")
    }

    // MARK: - Binary Decision Tree Classifier (TreeEnsembleClassifier)

    /// Encodes a fitted decision tree classifier model state as a binary Apple Core ML `.mlmodel`.
    ///
    /// - Parameters:
    ///   - state: The serialised ``DecisionTreeModelState`` containing fitted `FlatTreeNode` array.
    ///   - featureNames: Ordered list of input feature names matching training column order.
    ///   - outputName: Output predicted class label name (Int64).
    ///   - classLabels: Integer class labels (default `[0, 1]`).
    /// - Returns: Binary `.mlmodel` `Data`.
    public static func exportBinaryDecisionTreeClassifier(
        state: DecisionTreeModelState,
        featureNames: [String],
        outputName: String = "label",
        classLabels: [Int64] = [0, 1]
    ) -> Data {
        buildTreeEnsembleClassifierModel(
            name: "SwiftSciDecisionTreeClassifier",
            inputNames: featureNames,
            outputName: outputName,
            treesNodes: [state.nodes],
            classLabels: classLabels,
            leafProbabilities: true
        )
    }

    /// Writes a fitted decision tree classifier as a binary `.mlmodel` file to disk.
    ///
    /// - Parameters:
    ///   - url: Destination file URL.
    ///   - state: Fitted model state.
    ///   - featureNames: Input feature names.
    ///   - outputName: Output label feature name.
    ///   - classLabels: Integer class labels.
    /// - Throws: `SwiftMLError.exportFailed` on I/O failure.
    public static func writeDecisionTreeClassifier(
        to url: URL,
        state: DecisionTreeModelState,
        featureNames: [String],
        outputName: String = "label",
        classLabels: [Int64] = [0, 1]
    ) throws {
        let data = exportBinaryDecisionTreeClassifier(state: state, featureNames: featureNames, outputName: outputName, classLabels: classLabels)
        try writeBinaryModel(data, to: url, label: "decision tree classifier")
    }

    // MARK: - Binary Decision Tree Regressor (TreeEnsembleRegressor)

    /// Encodes a fitted decision tree regressor model state as a binary Apple Core ML `.mlmodel`.
    ///
    /// - Parameters:
    ///   - state: The serialised ``DecisionTreeModelState`` with fitted `FlatTreeNode` array.
    ///   - featureNames: Input feature names matching training column order.
    ///   - outputName: Output prediction column name (Double).
    /// - Returns: Binary `.mlmodel` `Data`.
    public static func exportBinaryDecisionTreeRegressor(
        state: DecisionTreeModelState,
        featureNames: [String],
        outputName: String = "prediction"
    ) -> Data {
        buildTreeEnsembleRegressorModel(
            name: "SwiftSciDecisionTreeRegressor",
            inputNames: featureNames,
            outputName: outputName,
            treesNodes: [state.nodes]
        )
    }

    /// Writes a fitted decision tree regressor as a binary `.mlmodel` file to disk.
    ///
    /// - Parameters:
    ///   - url: Destination file URL.
    ///   - state: Fitted model state.
    ///   - featureNames: Input feature names.
    ///   - outputName: Output prediction feature name.
    /// - Throws: `SwiftMLError.exportFailed` on I/O failure.
    public static func writeDecisionTreeRegressor(
        to url: URL,
        state: DecisionTreeModelState,
        featureNames: [String],
        outputName: String = "prediction"
    ) throws {
        let data = exportBinaryDecisionTreeRegressor(state: state, featureNames: featureNames, outputName: outputName)
        try writeBinaryModel(data, to: url, label: "decision tree regressor")
    }

    // MARK: - Binary Random Forest Classifier (TreeEnsembleClassifier, multi-tree)

    /// Encodes a fitted random forest classifier state as a binary Apple Core ML `.mlmodel`.
    ///
    /// All trees in the forest are encoded as separate tree IDs within a single
    /// `TreeEnsembleClassifier` message. Core ML applies majority-vote aggregation by default.
    ///
    /// - Parameters:
    ///   - state: The serialised ``RandomForestModelState`` containing all fitted trees.
    ///   - featureNames: Input feature names matching training column order.
    ///   - outputName: Output predicted class label name (Int64).
    ///   - classLabels: Integer class labels (default `[0, 1]`).
    /// - Returns: Binary `.mlmodel` `Data`.
    public static func exportBinaryRandomForestClassifier(
        state: RandomForestModelState,
        featureNames: [String],
        outputName: String = "label",
        classLabels: [Int64] = [0, 1]
    ) -> Data {
        buildTreeEnsembleClassifierModel(
            name: "SwiftSciRandomForestClassifier",
            inputNames: featureNames,
            outputName: outputName,
            treesNodes: state.trees,
            classLabels: classLabels
        )
    }

    /// Writes a fitted random forest classifier as a binary `.mlmodel` file to disk.
    ///
    /// - Parameters:
    ///   - url: Destination file URL.
    ///   - state: Fitted model state.
    ///   - featureNames: Input feature names.
    ///   - outputName: Output label feature name.
    ///   - classLabels: Integer class labels.
    /// - Throws: `SwiftMLError.exportFailed` on I/O failure.
    public static func writeRandomForestClassifier(
        to url: URL,
        state: RandomForestModelState,
        featureNames: [String],
        outputName: String = "label",
        classLabels: [Int64] = [0, 1]
    ) throws {
        let data = exportBinaryRandomForestClassifier(state: state, featureNames: featureNames, outputName: outputName, classLabels: classLabels)
        try writeBinaryModel(data, to: url, label: "random forest classifier")
    }

    // MARK: - Binary Random Forest Regressor (TreeEnsembleRegressor, multi-tree)

    /// Encodes a fitted random forest regressor state as a binary Apple Core ML `.mlmodel`.
    ///
    /// All trees are encoded in a single `TreeEnsembleRegressor` message. Core ML applies
    /// average aggregation across trees by default.
    ///
    /// - Parameters:
    ///   - state: The serialised ``RandomForestModelState`` containing fitted trees.
    ///   - featureNames: Input feature names.
    ///   - outputName: Output prediction column name (Double).
    /// - Returns: Binary `.mlmodel` `Data`.
    public static func exportBinaryRandomForestRegressor(
        state: RandomForestModelState,
        featureNames: [String],
        outputName: String = "prediction"
    ) -> Data {
        buildTreeEnsembleRegressorModel(
            name: "SwiftSciRandomForestRegressor",
            inputNames: featureNames,
            outputName: outputName,
            treesNodes: state.trees
        )
    }

    /// Writes a fitted random forest regressor as a binary `.mlmodel` file to disk.
    ///
    /// - Parameters:
    ///   - url: Destination file URL.
    ///   - state: Fitted model state.
    ///   - featureNames: Input feature names.
    ///   - outputName: Output prediction feature name.
    /// - Throws: `SwiftMLError.exportFailed` on I/O failure.
    public static func writeRandomForestRegressor(
        to url: URL,
        state: RandomForestModelState,
        featureNames: [String],
        outputName: String = "prediction"
    ) throws {
        let data = exportBinaryRandomForestRegressor(state: state, featureNames: featureNames, outputName: outputName)
        try writeBinaryModel(data, to: url, label: "random forest regressor")
    }

    // MARK: - Binary Gradient Boosted Trees Regressor

    /// Encodes a fitted gradient boosted trees regressor as a binary Apple Core ML `.mlmodel` artifact.
    ///
    /// The model uses `TreeEnsembleRegressor` with specification version 4, mapping the initial base
    /// prediction and additive shrinkage-weighted regression trees.
    ///
    /// - Parameters:
    ///   - trees: Array of flat tree node arrays.
    ///   - initialPrediction: Initial prediction offset.
    ///   - learningRate: Shrinkage learning rate multiplier.
    ///   - featureNames: Input feature identifiers.
    ///   - outputName: Output prediction column name (Double).
    /// - Returns: Binary `.mlmodel` `Data`.
    public static func exportBinaryGradientBoostedTreesRegressor(
        trees: [[FlatTreeNode]],
        initialPrediction: Double,
        learningRate: Double,
        featureNames: [String],
        outputName: String = "prediction"
    ) -> Data {
        buildGBDTTreeEnsembleRegressorModel(
            name: "SwiftSciGradientBoostedTreesRegressor",
            inputNames: featureNames,
            outputName: outputName,
            treesNodes: trees,
            initialPrediction: initialPrediction,
            learningRate: learningRate
        )
    }

    /// Writes a fitted gradient boosted trees regressor as a binary `.mlmodel` file to disk.
    ///
    /// - Parameters:
    ///   - url: Destination file URL.
    ///   - trees: Array of flat tree node arrays.
    ///   - initialPrediction: Initial prediction offset.
    ///   - learningRate: Shrinkage learning rate multiplier.
    ///   - featureNames: Input feature identifiers.
    ///   - outputName: Output prediction column name.
    /// - Throws: `SwiftMLError.exportFailed` on I/O failure.
    public static func writeGradientBoostedTreesRegressor(
        to url: URL,
        trees: [[FlatTreeNode]],
        initialPrediction: Double,
        learningRate: Double,
        featureNames: [String],
        outputName: String = "prediction"
    ) throws {
        let data = exportBinaryGradientBoostedTreesRegressor(
            trees: trees,
            initialPrediction: initialPrediction,
            learningRate: learningRate,
            featureNames: featureNames,
            outputName: outputName
        )
        try writeBinaryModel(data, to: url, label: "GBDT regressor")
    }

    // MARK: - Binary Histogram Gradient Boosted Trees

    /// Encodes a fitted ``HistGradientBoostingClassifier`` state as a binary Apple Core ML `.mlmodel` artifact.
    ///
    /// Both binary and multiclass ensembles are exported as `TreeEnsembleClassifier` using exact
    /// continuous split thresholds (`HistTreeNode.continuousThreshold`), shrinkage-scaled leaf values,
    /// initial log-odds, and `Classification_SoftMax` post-evaluation transform.
    ///
    /// - Parameters:
    ///   - state: Fitted ``HistGradientBoostingClassifierModelState``.
    ///   - featureNames: Input feature identifiers matching training column order.
    ///   - outputName: Output predicted class label name (`Int64`).
    /// - Returns: Binary `.mlmodel` `Data`.
    public static func exportBinaryHistGradientBoostingClassifier(
        state: HistGradientBoostingClassifierModelState,
        featureNames: [String],
        outputName: String = "label"
    ) -> Data {
        let labels = state.classes.map { Int64($0) }
        let probsName = outputName == "classProbability" ? "classProbabilities" : "classProbability"
        return buildHistGBDTClassifierModel(
            name: "SwiftSciHistGradientBoostingClassifier",
            input: .doubleScalars(featureNames),
            outputName: outputName,
            probabilitiesName: probsName,
            state: state,
            classLabels: .int64(labels)
        )
    }

    /// Writes a fitted ``HistGradientBoostingClassifier`` state as a binary `.mlmodel` file to disk.
    ///
    /// - Parameters:
    ///   - url: Destination file URL.
    ///   - state: Fitted ``HistGradientBoostingClassifierModelState``.
    ///   - featureNames: Input feature identifiers.
    ///   - outputName: Output predicted class label name.
    /// - Throws: `SwiftMLError.exportFailed` on I/O failure.
    public static func writeHistGradientBoostingClassifier(
        to url: URL,
        state: HistGradientBoostingClassifierModelState,
        featureNames: [String],
        outputName: String = "label"
    ) throws {
        let data = exportBinaryHistGradientBoostingClassifier(
            state: state,
            featureNames: featureNames,
            outputName: outputName
        )
        try writeBinaryModel(data, to: url, label: "HistGBDT classifier")
    }

    /// Encodes a fitted ``HistGradientBoostingRegressor`` state as a binary Apple Core ML `.mlmodel` artifact.
    ///
    /// Exported as `TreeEnsembleRegressor` using exact continuous split thresholds, baseline mean,
    /// and shrinkage-scaled additive tree leaves.
    ///
    /// - Parameters:
    ///   - state: Fitted ``HistGradientBoostingRegressorModelState``.
    ///   - featureNames: Input feature identifiers matching training column order.
    ///   - outputName: Output prediction column name (`Double`).
    /// - Returns: Binary `.mlmodel` `Data`.
    public static func exportBinaryHistGradientBoostingRegressor(
        state: HistGradientBoostingRegressorModelState,
        featureNames: [String],
        outputName: String = "prediction"
    ) -> Data {
        buildHistGBDTRegressorModel(
            name: "SwiftSciHistGradientBoostingRegressor",
            inputNames: featureNames,
            outputName: outputName,
            state: state
        )
    }

    /// Writes a fitted ``HistGradientBoostingRegressor`` state as a binary `.mlmodel` file to disk.
    ///
    /// - Parameters:
    ///   - url: Destination file URL.
    ///   - state: Fitted ``HistGradientBoostingRegressorModelState``.
    ///   - featureNames: Input feature identifiers.
    ///   - outputName: Output prediction column name.
    /// - Throws: `SwiftMLError.exportFailed` on I/O failure.
    public static func writeHistGradientBoostingRegressor(
        to url: URL,
        state: HistGradientBoostingRegressorModelState,
        featureNames: [String],
        outputName: String = "prediction"
    ) throws {
        let data = exportBinaryHistGradientBoostingRegressor(
            state: state,
            featureNames: featureNames,
            outputName: outputName
        )
        try writeBinaryModel(data, to: url, label: "HistGBDT regressor")
    }

    // MARK: - Binary Scaler (StandardScaler)

    /// Encodes a feature standard scaler as a binary Apple Core ML `.mlmodel` artifact.
    ///
    /// A single feature uses a Core ML `Scaler`. Multiple named features use a pipeline
    /// of scalar stages, with `specificationVersion = 4` and the same public feature names.
    /// Shift and scale arrays must be empty, contain one broadcast value, or match the input count.
    /// Output names must match the input count.
    ///
    /// - Parameters:
    ///   - name: Model display name.
    ///   - inputNames: Input feature identifiers.
    ///   - outputNames: Output scaled feature identifiers.
    ///   - shiftValues: Shift offsets (typically `-mean`).
    ///   - scaleValues: Scale multipliers (typically `1 / std`).
    /// - Returns: Binary `.mlmodel` `Data`.
    public static func exportBinaryStandardScaler(
        name: String = "SwiftSciStandardScaler",
        inputNames: [String],
        outputNames: [String]? = nil,
        shiftValues: [Double],
        scaleValues: [Double]
    ) -> Data {
        buildScalerModel(
            name: name,
            inputNames: inputNames,
            outputNames: outputNames,
            shiftValues: shiftValues,
            scaleValues: scaleValues
        )
    }

    /// Writes a standard scaler as a binary `.mlmodel` file to disk.
    ///
    /// - Parameters:
    ///   - url: Destination file URL.
    ///   - name: Model display name.
    ///   - inputNames: Input feature identifiers.
    ///   - outputNames: Output scaled feature identifiers.
    ///   - shiftValues: Shift offsets.
    ///   - scaleValues: Scale multipliers.
    /// - Throws: `SwiftMLError.exportFailed` on I/O failure.
    public static func writeStandardScaler(
        to url: URL,
        name: String = "SwiftSciStandardScaler",
        inputNames: [String],
        outputNames: [String]? = nil,
        shiftValues: [Double],
        scaleValues: [Double]
    ) throws {
        let data = exportBinaryStandardScaler(
            name: name,
            inputNames: inputNames,
            outputNames: outputNames,
            shiftValues: shiftValues,
            scaleValues: scaleValues
        )
        try writeBinaryModel(data, to: url, label: "standard scaler")
    }

    // MARK: - Binary Multi-Layer Perceptron (NeuralNetwork)

    /// Encodes a fitted Multi-Layer Perceptron classifier as a binary Apple Core ML `.mlmodel` artifact.
    /// The output is a probability vector, or a single positive-class probability for binary models.
    /// - Parameters:
    ///   - name: Name or identifier string.
    ///   - inputNames: Names of the model input features or layers.
    ///   - outputName: Name assigned to the output layer or feature.
    ///   - layers: Ordered collection of neural network layer weight definitions.
    ///   - activation: Non-linear activation function identifier (e.g., relu, tanh, sigmoid).
    ///   - classLabels: Accepted for compatibility; label metadata is not encoded in the probability output.
    /// - Returns: Raw serialized binary data representation.
    private static func mlpLayerWeightsAndBiases(_ layers: [LayerWeights]) -> (weights: [[[Double]]], biases: [[Double]]) {
        let weights = layers.map { (layer: LayerWeights) -> [[Double]] in
            var w2D = [[Double]](repeating: [Double](repeating: 0.0, count: layer.inDim), count: layer.outDim)
            for i in 0..<layer.inDim {
                for j in 0..<layer.outDim {
                    let flatIdx = i * layer.outDim + j
                    if flatIdx < layer.W.count {
                        w2D[j][i] = layer.W[flatIdx]
                    }
                }
            }
            return w2D
        }
        let biases = layers.map { (layer: LayerWeights) -> [Double] in layer.b }
        return (weights, biases)
    }

    public static func exportBinaryMLPClassifier(
        name: String = "SwiftSciMLPClassifier",
        inputNames: [String],
        outputName: String = "target",
        layers: [LayerWeights],
        activation: String = "relu",
        classLabels: [String]? = nil
    ) -> Data {
        let (weights, biases) = mlpLayerWeightsAndBiases(layers)

        return buildNeuralNetworkModel(
            name: name,
            inputNames: inputNames,
            outputName: outputName,
            layerWeights: weights,
            layerBiases: biases,
            hiddenActivation: activation,
            outputActivation: layers.last?.outDim == 1 ? "sigmoid" : "softmax"
        )
    }

    /// Encodes a fitted Multi-Layer Perceptron regressor as a binary Apple Core ML `.mlmodel` artifact.
    /// - Parameters:
    ///   - name: Name or identifier string.
    ///   - inputNames: Names of the model input features or layers.
    ///   - outputName: Name assigned to the output layer or feature.
    ///   - layers: Ordered collection of neural network layer weight definitions.
    ///   - activation: Non-linear activation function identifier (e.g., relu, tanh, sigmoid).
    /// - Returns: Raw serialized binary data representation.
    public static func exportBinaryMLPRegressor(
        name: String = "SwiftSciMLPRegressor",
        inputNames: [String],
        outputName: String = "target",
        layers: [LayerWeights],
        activation: String = "relu"
    ) -> Data {
        let (weights, biases) = mlpLayerWeightsAndBiases(layers)

        return buildNeuralNetworkModel(
            name: name,
            inputNames: inputNames,
            outputName: outputName,
            layerWeights: weights,
            layerBiases: biases,
            hiddenActivation: activation,
            outputActivation: "linear"
        )
    }

    /// Writes a binary `.mlmodel` file for a fitted MLP classifier.
    /// - Parameters:
    ///   - url: Destination URL for the `.mlmodel` file.
    ///   - name: Model name.
    ///   - inputNames: Input feature names.
    ///   - outputName: Output target name.
    ///   - layers: Layer weights.
    ///   - activation: Hidden activation function (default: `"relu"`).
    ///   - classLabels: Optional class labels for multi-class classification.
    /// - Throws: `SwiftMLError.exportFailed` if writing fails.
    public static func writeMLPClassifier(
        to url: URL,
        name: String = "SwiftSciMLPClassifier",
        inputNames: [String],
        outputName: String = "target",
        layers: [LayerWeights],
        activation: String = "relu",
        classLabels: [String]? = nil
    ) throws {
        let data = exportBinaryMLPClassifier(
            name: name,
            inputNames: inputNames,
            outputName: outputName,
            layers: layers,
            activation: activation,
            classLabels: classLabels
        )
        try writeBinaryModel(data, to: url, label: "MLP classifier")
    }

    /// Writes a binary `.mlmodel` file for a fitted MLP regressor.
    /// - Parameters:
    ///   - url: Destination URL for the `.mlmodel` file.
    ///   - name: Model name.
    ///   - inputNames: Input feature names.
    ///   - outputName: Output target name.
    ///   - layers: Layer weights.
    ///   - activation: Hidden activation function (default: `"relu"`).
    /// - Throws: `SwiftMLError.exportFailed` if writing fails.
    public static func writeMLPRegressor(
        to url: URL,
        name: String = "SwiftSciMLPRegressor",
        inputNames: [String],
        outputName: String = "target",
        layers: [LayerWeights],
        activation: String = "relu"
    ) throws {
        let data = exportBinaryMLPRegressor(
            name: name,
            inputNames: inputNames,
            outputName: outputName,
            layers: layers,
            activation: activation
        )
        try writeBinaryModel(data, to: url, label: "MLP regressor")
    }

    // MARK: - Binary Pipeline Exporter (PipelineClassifier / PipelineRegressor)

    /// Encodes a composite sequence of submodels into a single binary Apple Core ML `PipelineClassifier` `.mlmodel`.
    ///
    /// - Parameters:
    ///   - name: Composite pipeline model display name.
    ///   - inputNames: Input feature identifiers for the initial pipeline stage.
    ///   - outputName: Final classification label output name.
    ///   - submodelsData: Ordered array of serialized submodel `.mlmodel` binary Data (e.g. `[scalerData, modelData]`).
    ///   - submodelNames: Optional display names for each submodel stage.
    ///   - classLabels: Class label values (default `[0, 1]`).
    /// - Returns: Binary `.mlmodel` `Data`.
    public static func exportBinaryPipelineClassifier(
        name: String = "SwiftSciPipelineClassifier",
        inputNames: [String],
        outputName: String = "label",
        submodelsData: [Data],
        submodelNames: [String]? = nil,
        classLabels: [Int64] = [0, 1]
    ) -> Data {
        buildPipelineClassifierModel(
            name: name,
            inputNames: inputNames,
            outputName: outputName,
            submodelsData: submodelsData,
            submodelNames: submodelNames,
            classLabels: classLabels
        )
    }

    /// Writes a composite `PipelineClassifier` as a binary `.mlmodel` file to disk.
    ///
    /// - Parameters:
    ///   - url: Destination `.mlmodel` file URL.
    ///   - name: Composite pipeline model display name.
    ///   - inputNames: Input feature identifiers.
    ///   - outputName: Final classification label output name.
    ///   - submodelsData: Ordered array of serialized submodel `.mlmodel` binaries.
    ///   - submodelNames: Optional display names for each stage.
    ///   - classLabels: Class label values.
    /// - Throws: `SwiftMLError.exportFailed` on I/O write failure.
    public static func writePipelineClassifier(
        to url: URL,
        name: String = "SwiftSciPipelineClassifier",
        inputNames: [String],
        outputName: String = "label",
        submodelsData: [Data],
        submodelNames: [String]? = nil,
        classLabels: [Int64] = [0, 1]
    ) throws {
        let data = exportBinaryPipelineClassifier(
            name: name,
            inputNames: inputNames,
            outputName: outputName,
            submodelsData: submodelsData,
            submodelNames: submodelNames,
            classLabels: classLabels
        )
        try writeBinaryModel(data, to: url, label: "pipeline classifier")
    }

    /// Encodes a composite sequence of submodels into a single binary Apple Core ML `PipelineRegressor` `.mlmodel`.
    ///
    /// - Parameters:
    ///   - name: Composite pipeline model display name.
    ///   - inputNames: Input feature identifiers for the initial pipeline stage.
    ///   - outputName: Final continuous prediction output name.
    ///   - submodelsData: Ordered array of serialized submodel `.mlmodel` binary Data.
    ///   - submodelNames: Optional display names for each submodel stage.
    /// - Returns: Binary `.mlmodel` `Data`.
    public static func exportBinaryPipelineRegressor(
        name: String = "SwiftSciPipelineRegressor",
        inputNames: [String],
        outputName: String = "target",
        submodelsData: [Data],
        submodelNames: [String]? = nil
    ) -> Data {
        buildPipelineRegressorModel(
            name: name,
            inputNames: inputNames,
            outputName: outputName,
            submodelsData: submodelsData,
            submodelNames: submodelNames
        )
    }

    /// Writes a composite `PipelineRegressor` as a binary `.mlmodel` file to disk.
    ///
    /// - Parameters:
    ///   - url: Destination `.mlmodel` file URL.
    ///   - name: Composite pipeline model display name.
    ///   - inputNames: Input feature identifiers.
    ///   - outputName: Final continuous prediction output name.
    ///   - submodelsData: Ordered array of serialized submodel `.mlmodel` binaries.
    ///   - submodelNames: Optional display names for each stage.
    /// - Throws: `SwiftMLError.exportFailed` on I/O write failure.
    public static func writePipelineRegressor(
        to url: URL,
        name: String = "SwiftSciPipelineRegressor",
        inputNames: [String],
        outputName: String = "target",
        submodelsData: [Data],
        submodelNames: [String]? = nil
    ) throws {
        let data = exportBinaryPipelineRegressor(
            name: name,
            inputNames: inputNames,
            outputName: outputName,
            submodelsData: submodelsData,
            submodelNames: submodelNames
        )
        try writeBinaryModel(data, to: url, label: "pipeline regressor")
    }

    private static func writeBinaryModel(_ data: Data, to url: URL, label: String) throws {
        do {
            try SecurityScopedFileAccess.writeData(data, to: url)
        } catch {
            throw SwiftMLError.exportFailed("Failed to write \(label) .mlmodel to \(url.path): \(error.localizedDescription)")
        }
    }

    // MARK: - Vision FeaturePrint & Composite Vision Classifier Pipeline

    /// Encodes a standalone Core ML `VisionFeaturePrint.Scene` feature-extractor `.mlmodel`.
    ///
    /// - Parameters:
    ///   - inputImageName: Input image feature name (`ImageFeatureType`, RGB). Defaults to `"image"`.
    ///   - outputFeatureName: Output embedding `MLMultiArray` (`Float32`) feature name. Defaults to `"scenePrint"`.
    ///   - revision: Vision ScenePrint revision (`.v1` = `299×299 → [2048]`, `.v2` = `360×360 → [768]`). Defaults to `.v2`.
    /// - Returns: Binary `.mlmodel` `Data` representing the `VisionFeaturePrint.Scene` model.
    public static func exportBinaryVisionFeaturePrint(
        inputImageName: String = "image",
        outputFeatureName: String = "scenePrint",
        revision: VisionScenePrintRevision = .v2
    ) -> Data {
        buildVisionFeaturePrintSceneModel(
            inputImageName: inputImageName,
            outputFeatureName: outputFeatureName,
            revision: revision
        )
    }

    /// Exports a composite Core ML `PipelineClassifier` combining `VisionFeaturePrint.Scene` with a fitted SwiftML classifier.
    ///
    /// The generated `.mlmodel` accepts an RGB image (`299×299` for `.v1` or `360×360` for `.v2`), extracts the
    /// ScenePrint embedding, and classifies it using the supplied fitted classifier (`OneVsRestClassifier`,
    /// `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, or `MLPClassifier`).
    ///
    /// - Parameters:
    ///   - classifier: Fitted SwiftML classifier conforming to ``CoreMLExportable``.
    ///   - inputImageName: Input image feature name. Defaults to `"image"`.
    ///   - outputLabelName: Output predicted class label feature name. Defaults to `"label"`.
    ///   - classLabels: Optional ordered string class labels matching the classifier's sorted classes.
    ///     When `nil`, integer class labels from the classifier are used.
    ///   - revision: Vision ScenePrint revision (`.v1` expects `2048` features; `.v2` expects `768`). Defaults to `.v2`.
    /// - Throws: ``SwiftMLError/modelNotFitted`` if the classifier is unfitted,
    ///   ``SwiftMLError/dimensionMismatch(expected:got:)`` if the classifier's feature count does not match `revision`,
    ///   ``SwiftMLError/invalidParameter(_:)`` if `classLabels` length mismatches, or
    ///   ``SwiftMLError/unsupportedOperation(_:)`` for unsupported classifier types.
    /// - Returns: Binary `.mlmodel` `Data` encoding a native Core ML `PipelineClassifier`.
    public static func exportVisionClassifierPipeline(
        classifier: any CoreMLExportable,
        inputImageName: String = "image",
        outputLabelName: String = "label",
        classLabels: [String]? = nil,
        revision: VisionScenePrintRevision = .v2
    ) async throws -> Data {
        let expectedDim = revision == .v1 ? 2048 : 768
        let sceneFeatureName = inputImageName == "scenePrint" ? "__swiftsci_scenePrint" : "scenePrint"
        let probabilitiesName = outputLabelName == "classProbability" ? "classProbabilities" : "classProbability"

        let visionStageData = buildVisionFeaturePrintSceneModel(
            inputImageName: inputImageName,
            outputFeatureName: sceneFeatureName,
            revision: revision
        )

        let stage2Input = CoreMLClassifierInputKind.float32Vector(name: sceneFeatureName, dimension: expectedDim)
        let classifierStageData: Data
        let usesStringLabels: Bool

        switch classifier {
        case let dt as DecisionTreeClassifier:
            let nodes = await dt.getTreeNodes()
            guard !nodes.isEmpty else { throw SwiftMLError.modelNotFitted }
            let state = await dt.getModelState()
            guard state.numFeatures == expectedDim else {
                throw SwiftMLError.dimensionMismatch(expected: expectedDim, got: state.numFeatures)
            }
            let fittedClasses = await dt.classes
            let resolvedNumeric = !fittedClasses.isEmpty ? fittedClasses : [0.0, 1.0]
            let resolvedLabels = try resolveVisionClassLabels(numericClasses: resolvedNumeric, stringLabels: classLabels)
            usesStringLabels = resolvedLabels.usesStringLabels
            classifierStageData = buildTreeEnsembleClassifierModel(
                name: "VisionDecisionTreeStage",
                input: stage2Input,
                outputName: outputLabelName,
                probabilitiesName: probabilitiesName,
                treesNodes: [nodes],
                numericClasses: resolvedNumeric,
                classLabels: resolvedLabels,
                leafProbabilities: true
            )

        case let rf as RandomForestClassifier:
            let trees = await rf.getForestTrees()
            guard !trees.isEmpty else { throw SwiftMLError.modelNotFitted }
            let nf = await rf.getNumFeatures()
            guard nf == expectedDim else {
                throw SwiftMLError.dimensionMismatch(expected: expectedDim, got: nf)
            }
            let fittedClasses = await rf.classes
            let nc = await rf.numClasses
            let resolvedNumeric = !fittedClasses.isEmpty
                ? fittedClasses
                : (0..<max(nc, 2)).map { (idx: Int) -> Double in Double(idx) }
            let resolvedLabels = try resolveVisionClassLabels(numericClasses: resolvedNumeric, stringLabels: classLabels)
            usesStringLabels = resolvedLabels.usesStringLabels
            classifierStageData = buildTreeEnsembleClassifierModel(
                name: "VisionRandomForestStage",
                input: stage2Input,
                outputName: outputLabelName,
                probabilitiesName: probabilitiesName,
                treesNodes: trees,
                numericClasses: resolvedNumeric,
                classLabels: resolvedLabels
            )

        case let ovr as OneVsRestClassifier:
            let fittedClasses = await ovr.classes
            guard !fittedClasses.isEmpty else { throw SwiftMLError.modelNotFitted }
            let nf = await ovr.getNumFeatures()
            guard nf > 0 else { throw SwiftMLError.modelNotFitted }
            guard nf == expectedDim else {
                throw SwiftMLError.dimensionMismatch(expected: expectedDim, got: nf)
            }
            guard fittedClasses.count >= 2 else {
                throw SwiftMLError.invalidParameter("Vision classifier pipeline requires at least 2 classes.")
            }
            let resolvedLabels = try resolveVisionClassLabels(numericClasses: fittedClasses, stringLabels: classLabels)
            usesStringLabels = resolvedLabels.usesStringLabels
            var weightsList: [[Double]] = []
            var biasesList: [Double] = []
            let classEncoding: Int
            if fittedClasses.count == 2 {
                let (w1, b1) = try await ovr.getWeightsAndBias(forClass: 1)
                weightsList = [w1]
                biasesList = [b1]
                classEncoding = 0
            } else {
                weightsList.reserveCapacity(fittedClasses.count)
                biasesList.reserveCapacity(fittedClasses.count)
                for c in 0..<fittedClasses.count {
                    let (w, b) = try await ovr.getWeightsAndBias(forClass: c)
                    weightsList.append(w)
                    biasesList.append(b)
                }
                classEncoding = 1
            }
            classifierStageData = buildGLMClassifierModel(
                name: "VisionOneVsRestStage",
                input: stage2Input,
                outputName: outputLabelName,
                probabilitiesName: probabilitiesName,
                weightsList: weightsList,
                biases: biasesList,
                classEncoding: classEncoding,
                postTransform: 0,
                classLabels: resolvedLabels
            )

        case let lr as LogisticRegression:
            let (wOpt, bOpt) = await lr.getWeightsAndBias()
            guard let w = wOpt, let b = bOpt else { throw SwiftMLError.modelNotFitted }
            guard w.count == expectedDim else {
                throw SwiftMLError.dimensionMismatch(expected: expectedDim, got: w.count)
            }
            let resolvedLabels = try resolveVisionClassLabels(numericClasses: [0.0, 1.0], stringLabels: classLabels)
            usesStringLabels = resolvedLabels.usesStringLabels
            classifierStageData = buildGLMClassifierModel(
                name: "VisionLogisticStage",
                input: stage2Input,
                outputName: outputLabelName,
                probabilitiesName: probabilitiesName,
                weightsList: [w],
                biases: [b],
                classEncoding: 0,
                postTransform: 0,
                classLabels: resolvedLabels
            )

        case let svc as LinearSVC:
            let (wOpt, bOpt) = await svc.getWeightsAndBias()
            guard let w = wOpt, let b = bOpt else { throw SwiftMLError.modelNotFitted }
            guard w.count == expectedDim else {
                throw SwiftMLError.dimensionMismatch(expected: expectedDim, got: w.count)
            }
            let resolvedLabels = try resolveVisionClassLabels(numericClasses: [0.0, 1.0], stringLabels: classLabels)
            usesStringLabels = resolvedLabels.usesStringLabels
            classifierStageData = buildGLMClassifierModel(
                name: "VisionLinearSVCStage",
                input: stage2Input,
                outputName: outputLabelName,
                probabilitiesName: probabilitiesName,
                weightsList: [w],
                biases: [b],
                classEncoding: 0,
                postTransform: 0,
                classLabels: resolvedLabels
            )

        case let hgb as HistGradientBoostingClassifier:
            let state = try await hgb.modelState()
            let nf = state.binEdges.count
            guard nf == expectedDim else {
                throw SwiftMLError.dimensionMismatch(expected: expectedDim, got: nf)
            }
            let resolvedNumeric = state.classes.map { Double($0) }
            let resolvedLabels = try resolveVisionClassLabels(numericClasses: resolvedNumeric, stringLabels: classLabels)
            usesStringLabels = resolvedLabels.usesStringLabels
            classifierStageData = buildHistGBDTClassifierModel(
                name: "VisionHistGBDTStage",
                input: stage2Input,
                outputName: outputLabelName,
                probabilitiesName: probabilitiesName,
                state: state,
                classLabels: resolvedLabels
            )

        case let mlp as MLPClassifier:
            guard let layers = await mlp.trainedLayers, !layers.isEmpty else {
                throw SwiftMLError.modelNotFitted
            }
            let nf = layers[0].inDim
            guard nf == expectedDim else {
                throw SwiftMLError.dimensionMismatch(expected: expectedDim, got: nf)
            }
            let fittedClasses = await mlp.trainedClasses ?? [0.0, 1.0]
            let resolvedNumeric = fittedClasses.count >= 2 ? fittedClasses : [0.0, 1.0]
            let resolvedLabels = try resolveVisionClassLabels(numericClasses: resolvedNumeric, stringLabels: classLabels)
            usesStringLabels = resolvedLabels.usesStringLabels
            let (weights, biases) = mlpLayerWeightsAndBiases(layers)
            let actRaw = mlp.activation.rawValue
            classifierStageData = buildNeuralNetworkClassifierModel(
                name: "VisionMLPClassifierStage",
                input: stage2Input,
                outputName: outputLabelName,
                probabilitiesName: probabilitiesName,
                layerWeights: weights,
                layerBiases: biases,
                hiddenActivation: actRaw,
                classLabels: resolvedLabels
            )

        default:
            throw SwiftMLError.unsupportedOperation(
                "Vision classifier pipeline export does not support \(type(of: classifier))."
            )
        }

        return buildVisionPipelineClassifierModel(
            inputImageName: inputImageName,
            outputLabelName: outputLabelName,
            probabilitiesName: probabilitiesName,
            usesStringLabels: usesStringLabels,
            revision: revision,
            visionStageData: visionStageData,
            classifierStageData: classifierStageData
        )
    }

    private static func resolveVisionClassLabels(
        numericClasses: [Double],
        stringLabels: [String]?
    ) throws -> CoreMLClassLabels {
        if let labels = stringLabels {
            guard labels.count == numericClasses.count else {
                throw SwiftMLError.invalidParameter(
                    "classLabels count (\(labels.count)) must match classifier class count (\(numericClasses.count))"
                )
            }
            return .string(labels)
        }
        return .int64(numericClasses.map { (c: Double) -> Int64 in Int64(c) })
    }

    // MARK: - Modern .mlpackage Directory Bundle Exporter

    /// Writes a Core ML model payload into a modern `.mlpackage` directory bundle format.
    ///
    /// - Parameters:
    ///   - modelData: Serialized `.mlmodel` binary payload data.
    ///   - packageURL: Destination `.mlpackage` bundle directory URL.
    ///   - author: Model author metadata string.
    ///   - description: Model summary description string.
    /// - Throws: `SwiftMLError.exportFailed` if directory creation or file writing fails.
    public static func writeMLPackage(
        modelData: Data,
        to packageURL: URL,
        author: String = "SwiftSci",
        description: String = "CoreML Model exported by SwiftSci"
    ) throws {
        let fm = FileManager.default
        let dataDir = packageURL.appendingPathComponent("Data/com.apple.CoreML", isDirectory: true)

        do {
            try SecurityScopedFileAccess.withWriteAccess(to: packageURL) {
                try fm.createDirectory(at: dataDir, withIntermediateDirectories: true)
                let modelURL = dataDir.appendingPathComponent("model.mlmodel")
                try modelData.write(to: modelURL)

                let manifestObject: [String: Any] = [
                    "fileFormatVersion": "1.0.0",
                    "itemInfoEntries": [
                        "com.apple.CoreML/model.mlmodel": [
                            "author": author,
                            "description": description,
                            "name": "model.mlmodel",
                            "path": "com.apple.CoreML/model.mlmodel"
                        ]
                    ],
                    "rootModelIdentifier": "com.apple.CoreML/model.mlmodel"
                ]
                let manifestData = try JSONSerialization.data(
                    withJSONObject: manifestObject,
                    options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
                )
                let manifestURL = packageURL.appendingPathComponent("Manifest.json")
                try manifestData.write(to: manifestURL, options: .atomic)
            }
        } catch {
            throw SwiftMLError.exportFailed("Failed to generate .mlpackage at \(packageURL.path): \(error.localizedDescription)")
        }
    }

    /// Exports a trained `CoreMLExportable` model directly into a modern `.mlpackage` directory bundle.
    ///
    /// - Parameters:
    ///   - model: A fitted estimator conforming to `CoreMLExportable`.
    ///   - url: Destination URL with `.mlpackage` extension.
    ///   - featureNames: Optional list of input feature identifiers.
    ///   - outputName: Name of the output prediction.
    ///   - author: Model author metadata string.
    ///   - description: Model summary description string.
    public static func export(
        model: any CoreMLExportable,
        to url: URL,
        featureNames: [String] = [],
        outputName: String = "label",
        author: String = "SwiftSci Engineering",
        description: String = "Exported CoreML Model"
    ) async throws {
        try await model.writeMLPackage(
            to: url,
            featureNames: featureNames,
            outputName: outputName,
            author: author,
            description: description
        )
    }

    #if canImport(CoreML)
    /// Packages serialized `.mlmodel` data into a temporary `.mlpackage`, compiles it on-device
    /// with `MLModel.compileModel(at:)`, and writes the resulting `.mlmodelc` bundle to `destinationURL`.
    ///
    /// - Parameters:
    ///   - modelData: Serialized `.mlmodel` binary payload data.
    ///   - destinationURL: Destination `.mlmodelc` directory URL.
    ///   - author: Model author metadata string embedded in `Manifest.json`.
    ///   - description: Model summary description string embedded in `Manifest.json`.
    /// - Throws: ``SwiftMLError/exportFailed(_:)`` if packaging, compilation, or writing fails.
    /// - Returns: `destinationURL` pointing to the compiled `.mlmodelc` bundle.
    @discardableResult
    public static func exportCompiledCoreML(
        modelData: Data,
        to destinationURL: URL,
        author: String = "SwiftSci",
        description: String = "Exported by SwiftSci"
    ) async throws -> URL {
        let fm = FileManager.default
        let tempDir = fm.temporaryDirectory.appendingPathComponent(
            "SwiftSciCoreML-\(UUID().uuidString)",
            isDirectory: true
        )
        do {
            try fm.createDirectory(at: tempDir, withIntermediateDirectories: true)
        } catch {
            throw SwiftMLError.exportFailed(
                "Failed to create temporary Core ML staging directory: \(error.localizedDescription)"
            )
        }
        defer { try? fm.removeItem(at: tempDir) }

        let packageURL = tempDir.appendingPathComponent("Model.mlpackage", isDirectory: true)
        try writeMLPackage(
            modelData: modelData,
            to: packageURL,
            author: author,
            description: description
        )

        let compiledURL: URL
        do {
            compiledURL = try await MLModel.compileModel(at: packageURL)
        } catch {
            throw SwiftMLError.exportFailed(
                "Core ML compilation failed: \(error.localizedDescription)"
            )
        }
        defer { try? fm.removeItem(at: compiledURL) }

        do {
            let parentDir = destinationURL.deletingLastPathComponent()
            try SecurityScopedFileAccess.withWriteAccess(to: destinationURL) {
                try fm.createDirectory(at: parentDir, withIntermediateDirectories: true)
                if fm.fileExists(atPath: destinationURL.path) {
                    try fm.removeItem(at: destinationURL)
                }
                try fm.copyItem(at: compiledURL, to: destinationURL)
            }
        } catch {
            throw SwiftMLError.exportFailed(
                "Failed to write compiled .mlmodelc to \(destinationURL.path): \(error.localizedDescription)"
            )
        }

        return destinationURL
    }
    #endif
}
