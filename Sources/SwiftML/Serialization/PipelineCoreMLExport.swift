import Foundation

// MARK: - Whole-pipeline Core ML export

/// Core ML stages for a chain of fitted preprocessing transformers over named double features.
struct PipelineCoreMLStages {
    var models: [Data] = []
    var names: [String] = []
    var currentFeatures: [String]

    init(inputs: [String]) { currentFeatures = inputs }

    private mutating func freshNames() -> [String] {
        let stage = models.count
        return currentFeatures.indices.map { "__swiftsci_stage\(stage)_f\($0)" }
    }

    /// Adds one `Scaler` per feature computing `(x + shift[i]) * scale[i]`.
    mutating func appendAffine(shift: [Double], scale: [Double], name: String) throws {
        guard shift.count == currentFeatures.count, scale.count == currentFeatures.count else {
            throw SwiftMLError.dimensionMismatch(expected: currentFeatures.count, got: shift.count)
        }
        let outputs = freshNames()
        for index in currentFeatures.indices {
            models.append(buildScalerModel(name: name, inputNames: [currentFeatures[index]],
                                           outputNames: [outputs[index]],
                                           shiftValues: [shift[index]], scaleValues: [scale[index]]))
            names.append("\(name)_\(index)")
        }
        currentFeatures = outputs
    }

    /// Adds one `Imputer` per feature replacing NaN with `values[i]`.
    mutating func appendImputer(values: [Double]) throws {
        guard values.count == currentFeatures.count else {
            throw SwiftMLError.dimensionMismatch(expected: currentFeatures.count, got: values.count)
        }
        let outputs = freshNames()
        for index in currentFeatures.indices {
            models.append(buildImputerModel(inputName: currentFeatures[index], outputName: outputs[index],
                                            imputedValue: values[index]))
            names.append("Imputer_\(index)")
        }
        currentFeatures = outputs
    }

    /// Appends the Core ML equivalent of a fitted transformer.
    mutating func append(_ transformer: any PreprocessingTransformer) throws {
        switch transformer {
        case let pipeline as Pipeline:
            for step in pipeline.steps { try append(step) }
        case let scaler as StandardScaler:
            guard let mean = scaler.mean, let std = scaler.std else { throw SwiftMLError.modelNotFitted }
            try appendAffine(shift: mean.map { -$0 }, scale: std.map { 1 / $0 }, name: "StandardScaler")
        case let scaler as MinMaxScaler:
            guard let dataMin = scaler.dataMin, let dataMax = scaler.dataMax else { throw SwiftMLError.modelNotFitted }
            let width = scaler.range.max - scaler.range.min
            let factors = zip(dataMin, dataMax).map { $1 - $0 < 1e-12 ? 0 : width / ($1 - $0) }
            try appendAffine(shift: dataMin.map { -$0 }, scale: factors, name: "MinMaxScaler")
            try appendAffine(shift: Array(repeating: scaler.range.min, count: factors.count),
                             scale: Array(repeating: 1, count: factors.count), name: "MinMaxOffset")
        case let scaler as RobustScaler:
            guard let center = scaler.center, let scale = scaler.scale else { throw SwiftMLError.modelNotFitted }
            try appendAffine(shift: scaler.withCentering ? center.map { -$0 } : Array(repeating: 0, count: center.count),
                             scale: scaler.withScaling ? scale.map { 1 / $0 } : Array(repeating: 1, count: scale.count),
                             name: "RobustScaler")
        case let imputer as Imputer:
            guard let statistics = imputer.statistics else { throw SwiftMLError.modelNotFitted }
            try appendImputer(values: statistics)
        default:
            throw SwiftMLError.unsupportedOperation(
                "\(type(of: transformer)) has no Core ML export; supported steps: StandardScaler, MinMaxScaler, "
                + "RobustScaler, Imputer, Pipeline")
        }
    }
}

extension ClassificationPipeline: CoreMLExportable {
    /// Exports the fitted pipeline — preprocessing and classifier — as one Core ML `PipelineClassifier`.
    ///
    /// Inputs are the named double features; outputs are the `Int64` class label (`outputName`) and a class
    /// probability dictionary. Supported steps: ``StandardScaler``, ``MinMaxScaler``, ``RobustScaler``, ``Imputer``
    /// and nested ``Pipeline``s of them. Supported classifiers: ``LogisticRegression``, ``LinearSVC``,
    /// ``OneVsRestClassifier``, ``DecisionTreeClassifier``, ``RandomForestClassifier``,
    /// ``HistGradientBoostingClassifier``.
    ///
    /// Core ML scales by multiplying with the reciprocal (`(x + shift) * scale`) where SwiftSci divides, so
    /// results agree to rounding; for tree models an input that lands exactly on a split threshold after scaling
    /// can take the other branch.
    /// - Parameters:
    ///   - featureNames: Input feature names in training column order (`fittedFeatureNames` when empty).
    ///   - outputName: Predicted label output name.
    /// - Throws: `SwiftMLError.modelNotFitted`, `SwiftMLError.unsupportedOperation` for steps or classifiers
    ///   without a Core ML equivalent, or `SwiftMLError.dimensionMismatch`.
    /// - Returns: Binary `.mlmodel` data.
    public func exportCoreML(featureNames: [String] = [], outputName: String = "label") async throws -> Data {
        let inputs = featureNames.isEmpty ? (fittedFeatureNames ?? []) : featureNames
        guard !inputs.isEmpty else {
            throw SwiftMLError.invalidParameter("Core ML pipeline export needs feature names")
        }
        var stages = PipelineCoreMLStages(inputs: inputs)
        for transformer in transformers { try stages.append(transformer) }
        let labels: [Int64]
        switch estimator {
        case is LogisticRegression, is LinearSVC:
            labels = [0, 1]
        case let model as OneVsRestClassifier:
            labels = await model.classes.map { Int64($0) }
        case let model as DecisionTreeClassifier:
            let classes = await model.classes
            labels = classes.isEmpty ? [0, 1] : classes.map { Int64($0) }
        case let model as RandomForestClassifier:
            let classes = await model.classes
            labels = classes.isEmpty ? [0, 1] : classes.map { Int64($0) }
        case let model as HistGradientBoostingClassifier:
            let state = try await model.modelState()
            labels = state.classes.map { Int64($0) }
        default:
            throw SwiftMLError.unsupportedOperation(
                "\(type(of: estimator)) cannot be the final stage of a Core ML pipeline classifier; supported: "
                + "LogisticRegression, LinearSVC, OneVsRestClassifier, DecisionTreeClassifier, RandomForestClassifier, "
                + "HistGradientBoostingClassifier")
        }
        guard let exportable = estimator as? any CoreMLExportable else {
            throw SwiftMLError.unsupportedOperation("\(type(of: estimator)) has no Core ML export")
        }
        let classifier = try await exportable.exportCoreML(featureNames: stages.currentFeatures, outputName: outputName)
        return CoreMLExporter.exportBinaryPipelineClassifier(
            name: "SwiftSciClassificationPipeline", inputNames: inputs, outputName: outputName,
            submodelsData: stages.models + [classifier], submodelNames: stages.names + ["Classifier"],
            classLabels: labels)
    }
}

extension RegressionPipeline: CoreMLExportable {
    /// Exports the fitted pipeline — preprocessing and regressor — as one Core ML `PipelineRegressor`.
    ///
    /// Supported steps: ``StandardScaler``, ``MinMaxScaler``, ``RobustScaler``, ``Imputer`` and nested
    /// ``Pipeline``s of them. Supported regressors: ``LinearRegression``, ``DecisionTreeRegressor``,
    /// ``RandomForestRegressor``, ``GradientBoostedTreesRegressor``, ``HistGradientBoostingRegressor``.
    ///
    /// Core ML scales by multiplying with the reciprocal (`(x + shift) * scale`) where SwiftSci divides, so
    /// results agree to rounding; for tree models an input that lands exactly on a split threshold after scaling
    /// can take the other branch.
    /// - Parameters:
    ///   - featureNames: Input feature names in training column order (`preparedFeatureNames` when empty).
    ///   - outputName: Predicted value output name.
    /// - Throws: `SwiftMLError.modelNotFitted`, `SwiftMLError.unsupportedOperation` for steps or regressors
    ///   without a Core ML equivalent, or `SwiftMLError.dimensionMismatch`.
    /// - Returns: Binary `.mlmodel` data.
    public func exportCoreML(featureNames: [String] = [], outputName: String = "target") async throws -> Data {
        let inputs = featureNames.isEmpty ? (preparedFeatureNames ?? []) : featureNames
        guard !inputs.isEmpty else {
            throw SwiftMLError.invalidParameter("Core ML pipeline export needs feature names")
        }
        var stages = PipelineCoreMLStages(inputs: inputs)
        for transformer in transformers { try stages.append(transformer) }
        switch estimator {
        case is LinearRegression, is DecisionTreeRegressor, is RandomForestRegressor,
             is GradientBoostedTreesRegressor, is HistGradientBoostingRegressor:
            break
        default:
            throw SwiftMLError.unsupportedOperation(
                "\(type(of: estimator)) cannot be the final stage of a Core ML pipeline regressor; supported: "
                + "LinearRegression, DecisionTreeRegressor, RandomForestRegressor, GradientBoostedTreesRegressor, "
                + "HistGradientBoostingRegressor")
        }
        guard let exportable = estimator as? any CoreMLExportable else {
            throw SwiftMLError.unsupportedOperation("\(type(of: estimator)) has no Core ML export")
        }
        let regressor = try await exportable.exportCoreML(featureNames: stages.currentFeatures, outputName: outputName)
        return CoreMLExporter.exportBinaryPipelineRegressor(
            name: "SwiftSciRegressionPipeline", inputNames: inputs, outputName: outputName,
            submodelsData: stages.models + [regressor], submodelNames: stages.names + ["Regressor"])
    }
}
