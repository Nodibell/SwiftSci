import Foundation
import SwiftDataFrame
#if canImport(CoreML)
import CoreML
#endif

// MARK: - CoreMLExportable Protocol

/// A protocol for SwiftML estimators that support exporting a trained model
/// as a binary Apple Core ML `.mlmodel` artifact.
///
/// Conforming types produce a binary payload compatible with `MLModel(contentsOf:)`
/// on macOS 14+, iOS 17+, and visionOS 1+, following the Core ML specification v4
/// (`GLMRegressor`, `GLMClassifier`, `TreeEnsembleClassifier`, `TreeEnsembleRegressor`).
///
/// ## Supported conformances
///
/// | Type | Core ML message |
/// |------|----------------|
/// | ``LinearRegression`` | `GLMRegressor` |
/// | ``LogisticRegression`` | `GLMClassifier` |
/// | ``LinearSVC`` | `GLMClassifier` |
/// | ``OneVsRestClassifier`` | `GLMClassifier` (binary or multiclass OneVsRest) |
/// | ``DecisionTreeClassifier`` | `TreeEnsembleClassifier` |
/// | ``DecisionTreeRegressor`` | `TreeEnsembleRegressor` |
/// | ``RandomForestClassifier`` | `TreeEnsembleClassifier` (multi-tree) |
/// | ``RandomForestRegressor`` | `TreeEnsembleRegressor` (multi-tree) |
/// | ``GradientBoostedTreesRegressor`` | `TreeEnsembleRegressor` (additive GBDT) |
/// | ``HistGradientBoostingClassifier`` | `TreeEnsembleClassifier` (binary and multiclass SoftMax GBDT) |
/// | ``HistGradientBoostingRegressor`` | `TreeEnsembleRegressor` (histogram GBDT) |
/// | ``MLPClassifier`` | `NeuralNetwork` (macOS) |
/// | ``MLPRegressor`` | `NeuralNetwork` (macOS) |
///
/// ## Example
///
/// ```swift
/// import SwiftML
///
/// let clf = RandomForestClassifier(nEstimators: 50)
/// try await clf.fit(features: X_train, targets: y_train)
///
/// // Export as binary .mlmodel
/// let url = URL(fileURLWithPath: "/tmp/Forest.mlmodel")
/// try await clf.writeCoreML(to: url, featureNames: ["age", "income", "score"], outputName: "label")
/// ```
public protocol CoreMLExportable: Sendable {
    /// Exports the fitted model as binary Apple Core ML `.mlmodel` `Data`.
    ///
    /// - Parameters:
    ///   - featureNames: Ordered list of input feature column names, matching the training data order.
    ///   - outputName: Name of the predicted output feature.
    /// - Throws: ``SwiftMLError/modelNotFitted`` if the model has not been fitted,
    ///   or ``SwiftMLError/exportFailed(_:)`` on encoding failure.
    /// - Returns: Binary `Data` representing a complete, loadable `.mlmodel` file.
    func exportCoreML(featureNames: [String], outputName: String) async throws -> Data

    /// Writes the fitted model as a binary Apple Core ML `.mlmodel` file to disk.
    ///
    /// - Parameters:
    ///   - url: Destination file URL (`.mlmodel` extension recommended).
    ///   - featureNames: Ordered list of input feature column names.
    ///   - outputName: Name of the predicted output feature.
    /// - Throws: ``SwiftMLError/modelNotFitted`` if not fitted,
    ///   or ``SwiftMLError/exportFailed(_:)`` on I/O failure.
    func writeCoreML(to url: URL, featureNames: [String], outputName: String) async throws

    /// Writes the fitted model into a modern Apple Core ML `.mlpackage` directory bundle.
    ///
    /// - Parameters:
    ///   - url: Destination directory URL (`.mlpackage` extension recommended).
    ///   - featureNames: Ordered list of input feature column names.
    ///   - outputName: Name of the predicted output feature.
    ///   - author: Model author metadata string.
    ///   - description: Model summary description string.
    /// - Throws: ``SwiftMLError/modelNotFitted`` if not fitted,
    ///   or ``SwiftMLError/exportFailed(_:)`` on I/O failure.
    func writeMLPackage(to url: URL, featureNames: [String], outputName: String, author: String, description: String) async throws
}

// MARK: - Default writeCoreML & writeMLPackage implementations

extension CoreMLExportable {
    /// Default implementation: encodes via ``exportCoreML(featureNames:outputName:)`` and writes to disk.
    /// - Parameters:
    ///   - url: File or network URL endpoint.
    ///   - featureNames: Ordered list of feature column names.
    ///   - outputName: Name assigned to the output layer or feature.
    /// - Throws: `SwiftMLError` if feature-target dimensions mismatch, inputs are empty, or optimization fails.
    public func writeCoreML(to url: URL, featureNames: [String], outputName: String) async throws {
        let data = try await exportCoreML(featureNames: featureNames, outputName: outputName)
        do {
            try SecurityScopedFileAccess.writeData(data, to: url)
        } catch {
            throw SwiftMLError.exportFailed("Failed to write .mlmodel to \(url.path): \(error.localizedDescription)")
        }
    }

    /// Default implementation: encodes via ``exportCoreML(featureNames:outputName:)`` and packages into `.mlpackage`.
    /// - Parameters:
    ///   - url: File or network URL endpoint.
    ///   - featureNames: Ordered list of feature column names.
    ///   - outputName: Name assigned to the output layer or feature.
    ///   - author: Author or organization metadata string for model export.
    ///   - description: Human-readable description metadata for the exported model.
    /// - Throws: `SwiftMLError` if feature-target dimensions mismatch, inputs are empty, or optimization fails.
    public func writeMLPackage(
        to url: URL,
        featureNames: [String],
        outputName: String,
        author: String = "SwiftSci",
        description: String = "CoreML Model Package"
    ) async throws {
        let data = try await exportCoreML(featureNames: featureNames, outputName: outputName)
        try CoreMLExporter.writeMLPackage(modelData: data, to: url, author: author, description: description)
    }

    #if canImport(CoreML)
    /// Exports the fitted model to a temporary `.mlpackage`, compiles it on-device via Core ML,
    /// and writes the resulting `.mlmodelc` bundle to `destinationURL`.
    ///
    /// - Parameters:
    ///   - destinationURL: Destination `.mlmodelc` directory URL.
    ///   - featureNames: Ordered list of input feature column names.
    ///   - outputName: Name of the predicted output feature. Defaults to `"prediction"`.
    ///   - author: Model author metadata string. Defaults to `"SwiftSci"`.
    ///   - description: Model summary description string. Defaults to `"Exported by SwiftSci"`.
    /// - Throws: ``SwiftMLError/modelNotFitted`` if the model has not been fitted,
    ///   or ``SwiftMLError/exportFailed(_:)`` on packaging, compilation, or I/O failure.
    /// - Returns: `destinationURL` pointing to the compiled `.mlmodelc` bundle.
    @discardableResult
    public func exportCompiledCoreML(
        to destinationURL: URL,
        featureNames: [String],
        outputName: String = "prediction",
        author: String = "SwiftSci",
        description: String = "Exported by SwiftSci"
    ) async throws -> URL {
        let data = try await exportCoreML(featureNames: featureNames, outputName: outputName)
        return try await CoreMLExporter.exportCompiledCoreML(
            modelData: data,
            to: destinationURL,
            author: author,
            description: description
        )
    }
    #endif
}

// MARK: - DecisionTreeClassifier Conformance

extension DecisionTreeClassifier: CoreMLExportable {
    /// Exports the fitted decision tree classifier as a binary `.mlmodel` (`TreeEnsembleClassifier`).
    ///
    /// - Parameters:
    ///   - featureNames: Input feature column names matching training order.
    ///   - outputName: Output predicted class label name (stored as `Int64`).
    /// - Throws: ``SwiftMLError/modelNotFitted`` if the tree has not been fitted.
    /// - Returns: Raw serialized binary data representation.
    public func exportCoreML(featureNames: [String], outputName: String = "label") async throws -> Data {
        let nodes = getTreeNodes()
        guard !nodes.isEmpty else { throw SwiftMLError.modelNotFitted }
        let classLabels = !classes.isEmpty ? classes.map { Int64($0) } : [0, 1]
        return CoreMLExporter.exportBinaryDecisionTreeClassifier(
            state: DecisionTreeModelState(maxDepth: 0, minSamplesSplit: 2, nodes: nodes, numFeatures: featureNames.count, classes: classes),
            featureNames: featureNames,
            outputName: outputName,
            classLabels: classLabels
        )
    }
}

// MARK: - DecisionTreeRegressor Conformance

extension DecisionTreeRegressor: CoreMLExportable {
    /// Exports the fitted decision tree regressor as a binary `.mlmodel` (`TreeEnsembleRegressor`).
    ///
    /// - Parameters:
    ///   - featureNames: Input feature column names matching training order.
    ///   - outputName: Output prediction column name (stored as `Double`).
    /// - Throws: ``SwiftMLError/modelNotFitted`` if the tree has not been fitted.
    /// - Returns: Raw serialized binary data representation.
    public func exportCoreML(featureNames: [String], outputName: String = "prediction") async throws -> Data {
        let nodes = getTreeNodes()
        guard !nodes.isEmpty else { throw SwiftMLError.modelNotFitted }
        return CoreMLExporter.exportBinaryDecisionTreeRegressor(
            state: DecisionTreeModelState(maxDepth: 0, minSamplesSplit: 2, nodes: nodes, numFeatures: featureNames.count),
            featureNames: featureNames,
            outputName: outputName
        )
    }
}

// MARK: - RandomForestClassifier Conformance

extension RandomForestClassifier: CoreMLExportable {
    /// Exports the fitted random forest classifier as a binary `.mlmodel` (`TreeEnsembleClassifier`).
    ///
    /// All trees are encoded in a single `TreeEnsembleClassifier` message with per-tree IDs.
    ///
    /// - Parameters:
    ///   - featureNames: Input feature column names matching training order.
    ///   - outputName: Output predicted class label name (stored as `Int64`).
    /// - Throws: ``SwiftMLError/modelNotFitted`` if the forest has not been fitted.
    /// - Returns: Raw serialized binary data representation.
    public func exportCoreML(featureNames: [String] = [], outputName: String = "label") async throws -> Data {
        let treesNodes = getForestTrees()
        guard !treesNodes.isEmpty else { throw SwiftMLError.modelNotFitted }
        let nf = getNumFeatures()
        let names = featureNames.isEmpty ? (0..<nf).map { "feature_\($0)" } : featureNames
        let state = RandomForestModelState(
            nEstimators: treesNodes.count,
            maxDepth: 0,
            minSamplesSplit: 2,
            trees: treesNodes,
            numFeatures: nf,
            numClasses: numClasses,
            classes: classes
        )
        let classLabels = !classes.isEmpty ? classes.map { Int64($0) } : (0..<Int64(max(numClasses, 2))).map { $0 }
        return CoreMLExporter.exportBinaryRandomForestClassifier(
            state: state,
            featureNames: names,
            outputName: outputName,
            classLabels: classLabels
        )
    }
}

// MARK: - RandomForestRegressor Conformance

extension RandomForestRegressor: CoreMLExportable {
    /// Exports the fitted random forest regressor as a binary `.mlmodel` (`TreeEnsembleRegressor`).
    ///
    /// - Parameters:
    ///   - featureNames: Input feature column names matching training order.
    ///   - outputName: Output prediction column name (stored as `Double`).
    /// - Throws: ``SwiftMLError/modelNotFitted`` if the forest has not been fitted.
    /// - Returns: Raw serialized binary data representation.
    public func exportCoreML(featureNames: [String] = [], outputName: String = "prediction") async throws -> Data {
        let treesNodes = getForestTrees()
        guard !treesNodes.isEmpty else { throw SwiftMLError.modelNotFitted }
        let nf = getNumFeatures()
        let names = featureNames.isEmpty ? (0..<nf).map { "feature_\($0)" } : featureNames
        let state = RandomForestModelState(
            nEstimators: treesNodes.count,
            maxDepth: 0,
            minSamplesSplit: 2,
            trees: treesNodes,
            numFeatures: nf
        )
        return CoreMLExporter.exportBinaryRandomForestRegressor(
            state: state,
            featureNames: names,
            outputName: outputName
        )
    }
}

// MARK: - GradientBoostedTreesRegressor Conformance

extension GradientBoostedTreesRegressor: CoreMLExportable {
    /// Exports the fitted gradient boosted trees regressor as a binary `.mlmodel` (`TreeEnsembleRegressor`).
    ///
    /// - Parameters:
    ///   - featureNames: Input feature column names matching training order.
    ///   - outputName: Output prediction column name (stored as `Double`).
    /// - Throws: ``SwiftMLError/modelNotFitted`` if the ensemble has not been fitted.
    /// - Returns: Binary `.mlmodel` artifact data.
    public func exportCoreML(featureNames: [String], outputName: String = "prediction") async throws -> Data {
        let treesNodes = getEnsembleTrees()
        guard !treesNodes.isEmpty else { throw SwiftMLError.modelNotFitted }
        let initPred = getInitialPrediction()
        let lr = learningRate
        return CoreMLExporter.exportBinaryGradientBoostedTreesRegressor(
            trees: treesNodes,
            initialPrediction: initPred,
            learningRate: lr,
            featureNames: featureNames,
            outputName: outputName
        )
    }
}

// MARK: - HistGradientBoostingClassifier Conformance

extension HistGradientBoostingClassifier: CoreMLExportable {
    /// Exports the fitted histogram gradient boosted classifier as a binary `.mlmodel` (`TreeEnsembleClassifier`).
    ///
    /// Supports both binary and multiclass models with exact continuous split thresholds and
    /// `Classification_SoftMax` post-evaluation transform.
    ///
    /// - Parameters:
    ///   - featureNames: Input feature column names matching training order. Defaults to `feature_0`, `feature_1`, ... when empty.
    ///   - outputName: Output predicted class label name (`Int64`). Defaults to `"label"`.
    /// - Throws: ``SwiftMLError/modelNotFitted`` if the model has not been fitted, or
    ///   ``SwiftMLError/dimensionMismatch(expected:got:)`` if `featureNames` count mismatches.
    /// - Returns: Binary `.mlmodel` artifact data.
    public func exportCoreML(featureNames: [String] = [], outputName: String = "label") async throws -> Data {
        let state = try modelState()
        let nf = state.binEdges.count
        let names = featureNames.isEmpty ? (0..<nf).map { (i: Int) -> String in "feature_\(i)" } : featureNames
        guard names.count == nf else {
            throw SwiftMLError.dimensionMismatch(expected: nf, got: names.count)
        }
        return CoreMLExporter.exportBinaryHistGradientBoostingClassifier(
            state: state,
            featureNames: names,
            outputName: outputName
        )
    }
}

// MARK: - HistGradientBoostingRegressor Conformance

extension HistGradientBoostingRegressor: CoreMLExportable {
    /// Exports the fitted histogram gradient boosted regressor as a binary `.mlmodel` (`TreeEnsembleRegressor`).
    ///
    /// - Parameters:
    ///   - featureNames: Input feature column names matching training order. Defaults to `feature_0`, `feature_1`, ... when empty.
    ///   - outputName: Output prediction column name (`Double`). Defaults to `"prediction"`.
    /// - Throws: ``SwiftMLError/modelNotFitted`` if the model has not been fitted, or
    ///   ``SwiftMLError/dimensionMismatch(expected:got:)`` if `featureNames` count mismatches.
    /// - Returns: Binary `.mlmodel` artifact data.
    public func exportCoreML(featureNames: [String] = [], outputName: String = "prediction") async throws -> Data {
        let state = try modelState()
        let nf = state.binEdges.count
        let names = featureNames.isEmpty ? (0..<nf).map { (i: Int) -> String in "feature_\(i)" } : featureNames
        guard names.count == nf else {
            throw SwiftMLError.dimensionMismatch(expected: nf, got: names.count)
        }
        return CoreMLExporter.exportBinaryHistGradientBoostingRegressor(
            state: state,
            featureNames: names,
            outputName: outputName
        )
    }
}

// MARK: - macOS-only conformances (LinearRegression, LogisticRegression use MLX)


// MARK: - LinearRegression Conformance

extension LinearRegression: CoreMLExportable {
    /// Exports the fitted linear regression model as a binary `.mlmodel` (`GLMRegressor`).
    ///
    /// - Parameters:
    ///   - featureNames: Input feature column names matching the training data column order.
    ///   - outputName: Output predicted value column name (stored as `Double`).
    /// - Throws: ``SwiftMLError/modelNotFitted`` if weights have not been fitted yet.
    /// - Returns: Binary `.mlmodel` artifact data.
    public func exportCoreML(featureNames: [String] = [], outputName: String = "prediction") async throws -> Data {
        let (weightsOpt, biasOpt) = getWeightsAndBias()
        guard let weights = weightsOpt, let bias = biasOpt else { throw SwiftMLError.modelNotFitted }
        let names = featureNames.isEmpty ? (0..<weights.count).map { "feature_\($0)" } : featureNames
        return CoreMLExporter.exportBinaryLinearModel(
            name: "LinearRegressionModel",
            inputNames: names,
            outputName: outputName,
            weights: weights,
            bias: bias
        )
    }
}

// MARK: - LogisticRegression Conformance

extension LogisticRegression: CoreMLExportable {
    /// Exports the fitted binary logistic regression model as a binary `.mlmodel` (`GLMClassifier`).
    ///
    /// Class labels default to `[0, 1]` for standard binary classification. Use
    /// ``CoreMLExporter/exportBinaryLogisticModel(name:inputNames:outputName:weights:bias:classLabels:)``
    /// directly if custom label integers are required.
    ///
    /// - Parameters:
    ///   - featureNames: Input feature column names matching training order.
    ///   - outputName: Output predicted class label name (stored as `Int64`).
    /// - Throws: ``SwiftMLError/modelNotFitted`` if the model has not been fitted.
    /// - Returns: Binary `.mlmodel` artifact data.
    public func exportCoreML(featureNames: [String] = [], outputName: String = "label") async throws -> Data {
        let (weightsOpt, biasOpt) = getWeightsAndBias()
        guard let weights = weightsOpt, let bias = biasOpt else { throw SwiftMLError.modelNotFitted }
        let names = featureNames.isEmpty ? (0..<weights.count).map { "feature_\($0)" } : featureNames
        return CoreMLExporter.exportBinaryLogisticModel(
            name: "LogisticRegressionModel",
            inputNames: names,
            outputName: outputName,
            weights: weights,
            bias: bias
        )
    }
}

// MARK: - LinearSVC Conformance

extension LinearSVC: CoreMLExportable {
    /// Exports the fitted binary ``LinearSVC`` model as a binary `.mlmodel` (`GLMClassifier`).
    ///
    /// Encodes the primal linear decision boundary (`w^T x + b`) with `Logit` post-evaluation
    /// transform so Core ML matches ``LinearSVC/predict(features:)`` and ``LinearSVC/predictProbability(features:)``.
    ///
    /// - Parameters:
    ///   - featureNames: Input feature column names matching training order. Defaults to `feature_0`, `feature_1`, ... when empty.
    ///   - outputName: Output predicted class label name (`Int64`). Defaults to `"label"`.
    /// - Throws: ``SwiftMLError/modelNotFitted`` if the model has not been fitted, or
    ///   ``SwiftMLError/dimensionMismatch(expected:got:)`` if `featureNames` count mismatches.
    /// - Returns: Binary `.mlmodel` artifact data.
    public func exportCoreML(featureNames: [String] = [], outputName: String = "label") async throws -> Data {
        let (weightsOpt, biasOpt) = getWeightsAndBias()
        guard let weights = weightsOpt, let bias = biasOpt else { throw SwiftMLError.modelNotFitted }
        let names = featureNames.isEmpty ? (0..<weights.count).map { (i: Int) -> String in "feature_\(i)" } : featureNames
        guard names.count == weights.count else {
            throw SwiftMLError.dimensionMismatch(expected: weights.count, got: names.count)
        }
        return CoreMLExporter.exportBinaryLinearSVC(
            name: "LinearSVCModel",
            inputNames: names,
            outputName: outputName,
            weights: weights,
            bias: bias
        )
    }
}

// MARK: - OneVsRestClassifier Conformance

extension OneVsRestClassifier: CoreMLExportable {
    /// Exports the fitted One-Vs-Rest classifier as a binary `.mlmodel` (`GLMClassifier`).
    ///
    /// For binary (`classes.count == 2`) models, exports a single `ReferenceClass` weight vector
    /// for `classes[1]`. For multiclass (`classes.count >= 3`) models, exports all `classes.count`
    /// weight vectors and offsets with `OneVsRest` class encoding and `Logit` post-transform.
    ///
    /// - Parameters:
    ///   - featureNames: Ordered input feature column names. Defaults to `feature_0`, `feature_1`, ... when empty.
    ///   - outputName: Output predicted class label name (stored as `Int64`). Defaults to `"label"`.
    /// - Throws: ``SwiftMLError/modelNotFitted`` if the model is unfitted,
    ///   ``SwiftMLError/dimensionMismatch(expected:got:)`` if `featureNames` count mismatches, or
    ///   ``SwiftMLError/exportFailed(_:)`` if fewer than 2 classes are present.
    /// - Returns: Binary `.mlmodel` artifact data.
    public func exportCoreML(featureNames: [String] = [], outputName: String = "label") async throws -> Data {
        let fittedClasses = classes
        guard !fittedClasses.isEmpty else { throw SwiftMLError.modelNotFitted }
        guard fittedClasses.count >= 2 else {
            throw SwiftMLError.exportFailed("Core ML GLMClassifier requires at least 2 classes.")
        }
        let nf = getNumFeatures()
        guard nf > 0 else { throw SwiftMLError.modelNotFitted }
        let names = featureNames.isEmpty ? (0..<nf).map { (i: Int) -> String in "feature_\(i)" } : featureNames
        guard names.count == nf else {
            throw SwiftMLError.dimensionMismatch(expected: nf, got: names.count)
        }

        var weightsList: [[Double]] = []
        var biasesList: [Double] = []
        let classEncoding: Int
        if fittedClasses.count == 2 {
            let (w1, b1) = try await getWeightsAndBias(forClass: 1)
            weightsList = [w1]
            biasesList = [b1]
            classEncoding = 0
        } else {
            weightsList.reserveCapacity(fittedClasses.count)
            biasesList.reserveCapacity(fittedClasses.count)
            for c in 0..<fittedClasses.count {
                let (w, b) = try await getWeightsAndBias(forClass: c)
                weightsList.append(w)
                biasesList.append(b)
            }
            classEncoding = 1
        }

        let labels = fittedClasses.map { (c: Double) -> Int64 in Int64(c) }
        let probsName = outputName == "classProbability" ? "classProbabilities" : "classProbability"
        return buildGLMClassifierModel(
            name: "SwiftSciOneVsRestClassifier",
            input: .doubleScalars(names),
            outputName: outputName,
            probabilitiesName: probsName,
            weightsList: weightsList,
            biases: biasesList,
            classEncoding: classEncoding,
            postTransform: 0,
            classLabels: .int64(labels)
        )
    }
}

// MARK: - MLPClassifier Conformance

extension MLPClassifier: CoreMLExportable {
    /// Exports the fitted Multi-Layer Perceptron classifier as a binary `.mlmodel` (`NeuralNetwork`).
    /// The output is a probability vector in `trainedClasses` order for multiclass models,
    /// or the probability of the second class for binary models.
    /// - Parameters:
    ///   - featureNames: Names of the input features.
    ///   - outputName: Name of the probability output.
    /// - Throws: `SwiftMLError.modelNotFitted` if the network has not been trained.
    /// - Returns: Binary `.mlmodel` artifact data.
    public func exportCoreML(featureNames: [String], outputName: String = "label") async throws -> Data {
        guard let layers = trainedLayers, !layers.isEmpty else {
            throw SwiftMLError.modelNotFitted
        }
        let labels = trainedClasses?.map { String(Int($0)) }
        return CoreMLExporter.exportBinaryMLPClassifier(
            name: "SwiftSciMLPClassifier",
            inputNames: featureNames,
            outputName: outputName,
            layers: layers,
            activation: activation.rawValue,
            classLabels: labels
        )
    }
}

// MARK: - MLPRegressor Conformance

extension MLPRegressor: CoreMLExportable {
    /// Exports the fitted Multi-Layer Perceptron regressor as a binary `.mlmodel` (`NeuralNetwork`).
    /// - Parameters:
    ///   - featureNames: Names of the input features.
    ///   - outputName: Name of the predicted continuous target output.
    /// - Throws: `SwiftMLError.modelNotFitted` if the network has not been trained.
    /// - Returns: Binary `.mlmodel` artifact data.
    public func exportCoreML(featureNames: [String], outputName: String = "target") async throws -> Data {
        guard let layers = trainedLayers, !layers.isEmpty else {
            throw SwiftMLError.modelNotFitted
        }
        return CoreMLExporter.exportBinaryMLPRegressor(
            name: "SwiftSciMLPRegressor",
            inputNames: featureNames,
            outputName: outputName,
            layers: layers,
            activation: activation.rawValue
        )
    }
}

