import Foundation

// MARK: - Apple Core ML Model.proto Wire-Format Builders
//
// Encodes binary `.mlmodel` artifacts following Apple's CoreML specification v4
// (compatible with Xcode 15+ / macOS 14+ / iOS 17+).
//
// Field numbers are derived directly from Apple's public CoreML proto repository:
//   https://github.com/apple/coremltools/tree/main/mlmodel/format
//
// ## Supported model types
//   - GLMRegressor           (field 300) → linear regression
//   - GLMClassifier          (field 400) → binary logistic regression
//   - TreeEnsembleClassifier (field 402) → decision tree & random forest classifiers
//   - TreeEnsembleRegressor  (field 302) → decision tree & random forest regressors

// MARK: - Model.proto field numbers

private enum ModelField {
    static let specificationVersion: Int    = 1    // int32
    static let description: Int             = 2    // ModelDescription
    static let pipelineClassifier: Int      = 200  // PipelineClassifier
    static let pipelineRegressor: Int       = 201  // PipelineRegressor
    static let pipeline: Int                = 202  // Pipeline
    static let glmRegressor: Int            = 300  // GLMRegressor
    static let treeEnsembleRegressor: Int   = 302  // TreeEnsembleRegressor
    static let glmClassifier: Int           = 400  // GLMClassifier
    static let treeEnsembleClassifier: Int  = 402  // TreeEnsembleClassifier
    static let neuralNetworkClassifier: Int = 403  // NeuralNetworkClassifier
    static let neuralNetwork: Int           = 500  // NeuralNetwork
    static let imputer: Int                 = 601  // Imputer
    static let scaler: Int                  = 604  // Scaler
    static let visionFeaturePrint: Int      = 2002 // VisionFeaturePrint
}

private enum PipelineField {
    static let models: Int = 1 // repeated Model
    static let names: Int  = 2 // repeated string
}

private enum PipelineClassifierField {
    static let pipeline: Int = 1 // Pipeline
}

private enum PipelineRegressorField {
    static let pipeline: Int = 1 // Pipeline
}

private enum ImputerField {
    static let imputedDoubleValue: Int = 1  // double
    static let replaceDoubleValue: Int = 11 // double
}

private enum ScalerField {
    static let shiftValue: Int = 1 // repeated double (packed)
    static let scaleValue: Int = 2 // repeated double (packed)
}

private enum NeuralNetworkField {
    static let layers: Int = 1                // repeated NeuralNetworkLayer
    static let arrayInputShapeMapping: Int = 5 // enum: 0 = RANK5_ARRAY_MAPPING, 1 = EXACT_ARRAY_MAPPING
}

private enum NeuralNetworkLayerField {
    static let name: Int = 1           // string
    static let input: Int = 2          // repeated string
    static let output: Int = 3         // repeated string
    static let activation: Int = 130   // ActivationParams
    static let innerProduct: Int = 140 // InnerProductLayerParams
    static let softmaxND: Int = 950    // SoftmaxNDLayerParams
    static let concat: Int = 320       // ConcatLayerParams
}

private enum InnerProductLayerParamsField {
    static let inputChannels: Int = 1  // uint64
    static let outputChannels: Int = 2 // uint64
    static let hasBias: Int = 10       // bool
    static let weights: Int = 20       // WeightParams
    static let bias: Int = 21          // WeightParams
}

private enum WeightParamsField {
    static let floatValue: Int = 1 // repeated float (packed)
}

private enum ActivationParamsField {
    static let linear: Int = 5
    static let reLU: Int = 10
    static let tanh: Int = 30
    static let sigmoid: Int = 40
}

private enum SoftmaxNDLayerParamsField {
    static let axis: Int = 1 // int64
}

private enum ModelDescriptionField {
    static let input: Int                      = 1  // repeated FeatureDescription
    static let output: Int                     = 10 // repeated FeatureDescription
    static let predictedFeatureName: Int       = 11 // string
    static let predictedProbabilitiesName: Int = 12 // string
}

private enum FeatureDescriptionField {
    static let name: Int = 1  // string
    static let type: Int = 3  // FeatureType
}

private enum FeatureTypeField {
    static let int64Type: Int      = 1 // Int64FeatureType
    static let doubleType: Int     = 2 // DoubleFeatureType
    static let stringType: Int     = 3 // StringFeatureType
    static let imageType: Int      = 4 // ImageFeatureType
    static let multiArrayType: Int = 5 // ArrayFeatureType
    static let dictionaryType: Int = 6 // DictionaryFeatureType
}

private enum ImageFeatureTypeField {
    static let width: Int      = 1 // int64
    static let height: Int     = 2 // int64
    static let colorSpace: Int = 3 // ColorSpace enum (RGB = 20)
}

private enum ImageColorSpace {
    static let rgb: UInt64 = 20
}

private enum DictionaryFeatureTypeField {
    static let int64KeyType: Int  = 1 // Int64FeatureType
    static let stringKeyType: Int = 2 // StringFeatureType
}

private enum ArrayFeatureTypeField {
    static let shape: Int    = 1 // repeated int64
    static let dataType: Int = 2 // ArrayDataType enum (DOUBLE = 65600, FLOAT32 = 65568)
}

private enum NeuralNetworkClassifierField {
    static let layers: Int                      = 1   // repeated NeuralNetworkLayer
    static let arrayInputShapeMapping: Int      = 5   // 1 = EXACT_ARRAY_MAPPING
    static let stringClassLabels: Int           = 100 // StringVector
    static let int64ClassLabels: Int            = 101 // Int64Vector
    static let labelProbabilityLayerName: Int = 200 // string
}

private enum VisionFeaturePrintField {
    static let scene: Int = 20 // VisionFeaturePrint.Scene
}

private enum VisionFeaturePrintSceneField {
    static let version: Int = 1 // SceneVersion (1 = SCENE_VERSION_1, 2 = SCENE_VERSION_2)
}

// MARK: - GLMRegressor field numbers (GLMRegressor.proto)

private enum GLMRegressorField {
    static let weights: Int        = 1 // repeated DoubleArray
    static let offset: Int         = 2 // repeated double (bias)
    static let postTransform: Int  = 3 // PostEvaluationTransform enum (0 = NoTransform)
}

private enum DoubleArrayField {
    static let values: Int = 1 // repeated double (packed)
}

// MARK: - GLMClassifier field numbers (GLMClassifier.proto)

private enum GLMClassifierField {
    static let weights: Int          = 1   // repeated DoubleArray
    static let offset: Int           = 2   // repeated double (bias)
    static let postTransform: Int    = 3   // PostEvaluationTransform (0 = Logit)
    static let classEncoding: Int    = 4   // ClassEncoding (0 = ReferenceClass)
    static let stringClassLabels: Int = 100 // StringVector
    static let int64ClassLabels: Int = 101 // Int64Vector
}

private enum Int64VectorField {
    static let vector: Int = 1 // repeated int64 (packed)
}

private enum StringVectorField {
    static let vector: Int = 1 // repeated string
}

// MARK: - TreeEnsemble field numbers (TreeEnsemble.proto)

private enum TreeEnsembleClassifierField {
    static let treeEnsemble: Int      = 1   // TreeEnsembleParameters
    static let postTransform: Int     = 2   // TreeEnsemblePostEvaluationTransform (0 = NoTransform)
    static let stringClassLabels: Int = 100 // StringVector
    static let int64ClassLabels: Int  = 101 // Int64Vector
}

private enum TreeEnsembleRegressorField {
    static let treeEnsemble: Int  = 1 // TreeEnsembleParameters
    static let postTransform: Int = 2 // TreeEnsemblePostEvaluationTransform (0 = NoTransform)
}

private enum TreeEnsembleParametersField {
    static let nodes: Int                   = 1 // repeated TreeNode
    static let numPredictionDimensions: Int = 2 // uint64
    static let basePredictionValue: Int     = 3 // repeated double
}

private enum TreeNodeField {
    static let treeId: Int              = 1  // uint64
    static let nodeId: Int              = 2  // uint64
    static let nodeBehavior: Int        = 3  // TreeNodeBehavior enum
    static let branchFeatureIndex: Int  = 10 // uint64
    static let branchFeatureValue: Int  = 11 // double
    static let trueChildNodeId: Int     = 12 // uint64
    static let falseChildNodeId: Int    = 13 // uint64
    static let evaluationInfo: Int      = 20 // repeated EvaluationInfo
}

// TreeNodeBehavior enum values in TreeEnsemble.proto
private enum TreeNodeBehavior: UInt64 {
    case branchOnValueLessThanEqual = 0
    case leafNode                   = 6
}

private enum EvaluationInfoField {
    static let evaluationIndex: Int = 1 // uint64 — which output dimension
    static let evaluationValue: Int = 2 // double — prediction value
}

// MARK: - Classifier Description Helpers

internal enum CoreMLClassifierInputKind {
    case doubleScalars([String])
    case float32Vector(name: String, dimension: Int)
}

internal enum CoreMLClassLabels {
    case int64([Int64])
    case string([String])

    var count: Int {
        switch self {
        case .int64(let labels): return labels.count
        case .string(let labels): return labels.count
        }
    }

    var usesStringLabels: Bool {
        switch self {
        case .int64: return false
        case .string: return true
        }
    }
}

private func encodeDoubleFeature(name: String) -> Data {
    var fw = ProtobufWriter()
    fw.writeStringField(fieldNumber: FeatureDescriptionField.name, value: name)
    // DoubleFeatureType (field 2 in FeatureType) is an empty message — presence signals Double
    var tw = ProtobufWriter()
    tw.writeBytesField(fieldNumber: FeatureTypeField.doubleType, bytes: Data())
    fw.writeBytesField(fieldNumber: FeatureDescriptionField.type, bytes: tw.data)
    return fw.data
}

private func encodeMultiArrayFeature(name: String, shape: [Int] = [1], isDouble: Bool = true) -> Data {
    var fw = ProtobufWriter()
    fw.writeStringField(fieldNumber: FeatureDescriptionField.name, value: name)
    var arrayType = ProtobufWriter()
    for s in shape {
        arrayType.writeVarintField(fieldNumber: ArrayFeatureTypeField.shape, value: UInt64(s))
    }
    arrayType.writeVarintField(fieldNumber: ArrayFeatureTypeField.dataType, value: isDouble ? 65600 : 65568)
    var tw = ProtobufWriter()
    tw.writeBytesField(fieldNumber: FeatureTypeField.multiArrayType, bytes: arrayType.data)
    fw.writeBytesField(fieldNumber: FeatureDescriptionField.type, bytes: tw.data)
    return fw.data
}

private func encodeInt64Feature(name: String) -> Data {
    var fw = ProtobufWriter()
    fw.writeStringField(fieldNumber: FeatureDescriptionField.name, value: name)
    var tw = ProtobufWriter()
    tw.writeBytesField(fieldNumber: FeatureTypeField.int64Type, bytes: Data())
    fw.writeBytesField(fieldNumber: FeatureDescriptionField.type, bytes: tw.data)
    return fw.data
}

private func encodeStringFeature(name: String) -> Data {
    var fw = ProtobufWriter()
    fw.writeStringField(fieldNumber: FeatureDescriptionField.name, value: name)
    var tw = ProtobufWriter()
    tw.writeBytesField(fieldNumber: FeatureTypeField.stringType, bytes: Data())
    fw.writeBytesField(fieldNumber: FeatureDescriptionField.type, bytes: tw.data)
    return fw.data
}

private func encodeImageFeature(name: String, width: Int, height: Int, colorSpace: UInt64 = ImageColorSpace.rgb) -> Data {
    var fw = ProtobufWriter()
    fw.writeStringField(fieldNumber: FeatureDescriptionField.name, value: name)
    var img = ProtobufWriter()
    img.writeVarintField(fieldNumber: ImageFeatureTypeField.width, value: UInt64(width))
    img.writeVarintField(fieldNumber: ImageFeatureTypeField.height, value: UInt64(height))
    img.writeVarintField(fieldNumber: ImageFeatureTypeField.colorSpace, value: colorSpace)
    var tw = ProtobufWriter()
    tw.writeBytesField(fieldNumber: FeatureTypeField.imageType, bytes: img.data)
    fw.writeBytesField(fieldNumber: FeatureDescriptionField.type, bytes: tw.data)
    return fw.data
}

private func encodeDictionaryFeature(name: String, stringKeys: Bool) -> Data {
    var fw = ProtobufWriter()
    fw.writeStringField(fieldNumber: FeatureDescriptionField.name, value: name)
    var dictType = ProtobufWriter()
    let keyField = stringKeys ? DictionaryFeatureTypeField.stringKeyType : DictionaryFeatureTypeField.int64KeyType
    dictType.writeBytesField(fieldNumber: keyField, bytes: Data())
    var tw = ProtobufWriter()
    tw.writeBytesField(fieldNumber: FeatureTypeField.dictionaryType, bytes: dictType.data)
    fw.writeBytesField(fieldNumber: FeatureDescriptionField.type, bytes: tw.data)
    return fw.data
}

private func encodeClassLabelsField(
    into writer: inout ProtobufWriter,
    labels: CoreMLClassLabels,
    stringField: Int,
    int64Field: Int
) {
    switch labels {
    case .int64(let intLabels):
        var labelVec = ProtobufWriter()
        let encoded = intLabels.map { (value: Int64) -> UInt64 in UInt64(bitPattern: value) }
        labelVec.writePackedVarintsField(fieldNumber: Int64VectorField.vector, values: encoded)
        writer.writeBytesField(fieldNumber: int64Field, bytes: labelVec.data)
    case .string(let strLabels):
        var labelVec = ProtobufWriter()
        for str in strLabels {
            labelVec.writeStringField(fieldNumber: StringVectorField.vector, value: str)
        }
        writer.writeBytesField(fieldNumber: stringField, bytes: labelVec.data)
    }
}

private func defaultProbabilitiesOutputName(for outputName: String) -> String {
    outputName == "classProbability" ? "classProbabilities" : "classProbability"
}

private func buildModelDescription(inputNames: [String], outputName: String, outputIsInt64: Bool = false) -> Data {
    var desc = ProtobufWriter()
    for name in inputNames {
        desc.writeBytesField(fieldNumber: ModelDescriptionField.input, bytes: encodeDoubleFeature(name: name))
    }
    let outData = outputIsInt64 ? encodeInt64Feature(name: outputName) : encodeDoubleFeature(name: outputName)
    desc.writeBytesField(fieldNumber: ModelDescriptionField.output, bytes: outData)
    desc.writeStringField(fieldNumber: ModelDescriptionField.predictedFeatureName, value: outputName)
    return desc.data
}

private func buildClassifierModelDescription(
    input: CoreMLClassifierInputKind,
    outputLabelName: String,
    probabilitiesName: String?,
    usesStringLabels: Bool
) -> Data {
    var desc = ProtobufWriter()
    switch input {
    case .doubleScalars(let names):
        for name in names {
            desc.writeBytesField(fieldNumber: ModelDescriptionField.input, bytes: encodeDoubleFeature(name: name))
        }
    case .float32Vector(let name, let dimension):
        desc.writeBytesField(
            fieldNumber: ModelDescriptionField.input,
            bytes: encodeMultiArrayFeature(name: name, shape: [dimension], isDouble: false)
        )
    }
    let labelOut = usesStringLabels
        ? encodeStringFeature(name: outputLabelName)
        : encodeInt64Feature(name: outputLabelName)
    desc.writeBytesField(fieldNumber: ModelDescriptionField.output, bytes: labelOut)
    if let probsName = probabilitiesName {
        desc.writeBytesField(
            fieldNumber: ModelDescriptionField.output,
            bytes: encodeDictionaryFeature(name: probsName, stringKeys: usesStringLabels)
        )
    }
    desc.writeStringField(fieldNumber: ModelDescriptionField.predictedFeatureName, value: outputLabelName)
    if let probsName = probabilitiesName {
        desc.writeStringField(fieldNumber: ModelDescriptionField.predictedProbabilitiesName, value: probsName)
    }
    return desc.data
}

// MARK: - GLMRegressor builder

/// Builds a binary `.mlmodel` payload encoding a linear regression model as a `GLMRegressor`.
///
/// - Parameters:
///   - name: Model display name embedded in the spec description.
///   - inputNames: Names of the input double features.
///   - outputName: Name of the predicted double output.
///   - weights: Fitted regression coefficients (one per input feature).
///   - bias: Fitted intercept term.
/// - Returns: Binary `Data` representing a complete, loadable Apple Core ML `.mlmodel` file.
internal func buildGLMRegressorModel(
    name: String,
    inputNames: [String],
    outputName: String,
    weights: [Double],
    bias: Double
) -> Data {
    var model = ProtobufWriter()

    // specificationVersion = 4 (CoreML v4, Xcode 15+ / macOS 14+)
    model.writeVarintField(fieldNumber: ModelField.specificationVersion, value: 4)

    // ModelDescription
    model.writeBytesField(
        fieldNumber: ModelField.description,
        bytes: buildModelDescription(inputNames: inputNames, outputName: outputName)
    )

    // GLMRegressor payload
    var glm = ProtobufWriter()
    // weights: repeated DoubleArray — one DoubleArray per output dimension (1 for regression)
    var doubleArray = ProtobufWriter()
    doubleArray.writePackedDoublesField(fieldNumber: DoubleArrayField.values, values: weights)
    glm.writeBytesField(fieldNumber: GLMRegressorField.weights, bytes: doubleArray.data)
    // offset (bias)
    glm.writePackedDoublesField(fieldNumber: GLMRegressorField.offset, values: [bias])
    // postEvaluationTransform = 0 (NoTransform — identity)
    glm.writeVarintField(fieldNumber: GLMRegressorField.postTransform, value: 0)

    model.writeBytesField(fieldNumber: ModelField.glmRegressor, bytes: glm.data)
    return model.data
}

// MARK: - GLMClassifier builder

/// Builds a binary `.mlmodel` payload encoding a binary logistic regression model as a `GLMClassifier`.
///
/// - Parameters:
///   - name: Model display name.
///   - inputNames: Names of the input double features.
///   - outputName: Name of the predicted label output (Int64: 0 or 1).
///   - weights: Fitted logistic regression coefficients.
///   - bias: Fitted intercept term.
///   - classLabels: Integer class labels (default: `[0, 1]`).
/// - Returns: Binary `Data` representing a complete, loadable Apple Core ML `.mlmodel` file.
internal func buildGLMClassifierModel(
    name: String,
    inputNames: [String],
    outputName: String,
    weights: [Double],
    bias: Double,
    classLabels: [Int64] = [0, 1]
) -> Data {
    buildGLMClassifierModel(
        name: name,
        input: .doubleScalars(inputNames),
        outputName: outputName,
        probabilitiesName: defaultProbabilitiesOutputName(for: outputName),
        weightsList: [weights],
        biases: [bias],
        classEncoding: 0,
        postTransform: 0,
        classLabels: .int64(classLabels)
    )
}

/// Builds a binary `.mlmodel` payload encoding a binary or multiclass `GLMClassifier`.
///
/// - Parameters:
///   - name: Model display name.
///   - input: Scalar double inputs or a single Float32 vector input.
///   - outputName: Name of the predicted class label output.
///   - probabilitiesName: Optional predicted probabilities dictionary output name.
///   - weightsList: Weight vectors (1 vector for binary ReferenceClass; `C` vectors for OneVsRest `C >= 3`).
///   - biases: Intercept offsets matching `weightsList.count`.
///   - classEncoding: `0` for `ReferenceClass`, `1` for `OneVsRest`.
///   - postTransform: `0` for `Logit`.
///   - classLabels: `Int64` or `String` class labels.
/// - Returns: Binary `Data` representing a complete, loadable Apple Core ML `.mlmodel` file.
internal func buildGLMClassifierModel(
    name: String,
    input: CoreMLClassifierInputKind,
    outputName: String,
    probabilitiesName: String?,
    weightsList: [[Double]],
    biases: [Double],
    classEncoding: Int,
    postTransform: Int = 0,
    classLabels: CoreMLClassLabels
) -> Data {
    var model = ProtobufWriter()
    model.writeVarintField(fieldNumber: ModelField.specificationVersion, value: 4)
    model.writeBytesField(
        fieldNumber: ModelField.description,
        bytes: buildClassifierModelDescription(
            input: input,
            outputLabelName: outputName,
            probabilitiesName: probabilitiesName,
            usesStringLabels: classLabels.usesStringLabels
        )
    )

    var glm = ProtobufWriter()
    for weights in weightsList {
        var doubleArray = ProtobufWriter()
        doubleArray.writePackedDoublesField(fieldNumber: DoubleArrayField.values, values: weights)
        glm.writeBytesField(fieldNumber: GLMClassifierField.weights, bytes: doubleArray.data)
    }
    glm.writePackedDoublesField(fieldNumber: GLMClassifierField.offset, values: biases)
    glm.writeVarintField(fieldNumber: GLMClassifierField.postTransform, value: UInt64(postTransform))
    glm.writeVarintField(fieldNumber: GLMClassifierField.classEncoding, value: UInt64(classEncoding))
    encodeClassLabelsField(
        into: &glm,
        labels: classLabels,
        stringField: GLMClassifierField.stringClassLabels,
        int64Field: GLMClassifierField.int64ClassLabels
    )

    model.writeBytesField(fieldNumber: ModelField.glmClassifier, bytes: glm.data)
    return model.data
}

// MARK: - TreeEnsembleClassifier builder

/// Builds a binary `.mlmodel` for a decision tree or random forest **classifier**.
///
/// - Parameters:
///   - name: Model display name.
///   - inputNames: Feature column names.
///   - outputName: Output label column name (Int64).
///   - treesNodes: Array of per-tree node arrays (one element for single tree, multiple for forest).
///   - classLabels: Integer class labels (default: `[0, 1]`).
///   - leafProbabilities: Write each leaf's class distribution (a decision tree's `predictProbability`)
///     instead of one vote for its majority class (a random forest's default hard vote).
/// - Returns: Binary `.mlmodel` `Data`.
internal func buildTreeEnsembleClassifierModel(
    name: String,
    inputNames: [String],
    outputName: String,
    treesNodes: [[FlatTreeNode]],
    classLabels: [Int64] = [0, 1],
    leafProbabilities: Bool = false
) -> Data {
    buildTreeEnsembleClassifierModel(
        name: name,
        input: .doubleScalars(inputNames),
        outputName: outputName,
        probabilitiesName: defaultProbabilitiesOutputName(for: outputName),
        treesNodes: treesNodes,
        numericClasses: classLabels.map { (c: Int64) -> Double in Double(c) },
        classLabels: .int64(classLabels),
        leafProbabilities: leafProbabilities
    )
}

/// Builds a binary `.mlmodel` for a decision tree or random forest **classifier** with scalar or vector inputs.
internal func buildTreeEnsembleClassifierModel(
    name: String,
    input: CoreMLClassifierInputKind,
    outputName: String,
    probabilitiesName: String?,
    treesNodes: [[FlatTreeNode]],
    numericClasses: [Double],
    classLabels: CoreMLClassLabels,
    leafProbabilities: Bool = false
) -> Data {
    var model = ProtobufWriter()
    model.writeVarintField(fieldNumber: ModelField.specificationVersion, value: 4)
    model.writeBytesField(
        fieldNumber: ModelField.description,
        bytes: buildClassifierModelDescription(
            input: input,
            outputLabelName: outputName,
            probabilitiesName: probabilitiesName,
            usesStringLabels: classLabels.usesStringLabels
        )
    )

    var clf = ProtobufWriter()
    var params = ProtobufWriter()
    let numClasses = max(1, classLabels.count)
    params.writeVarintField(fieldNumber: TreeEnsembleParametersField.numPredictionDimensions, value: UInt64(numClasses))
    let basePred = [Double](repeating: 0.0, count: numClasses)
    params.writePackedDoublesField(fieldNumber: TreeEnsembleParametersField.basePredictionValue, values: basePred)

    let leafWeight = 1.0 / Double(max(1, treesNodes.count))
    for (treeIdx, nodes) in treesNodes.enumerated() {
        for (i, node) in nodes.enumerated() {
            var n = ProtobufWriter()
            n.writeVarintField(fieldNumber: TreeNodeField.treeId, value: UInt64(treeIdx))
            n.writeVarintField(fieldNumber: TreeNodeField.nodeId, value: UInt64(i))
            if node.isLeaf {
                n.writeVarintField(fieldNumber: TreeNodeField.nodeBehavior, value: TreeNodeBehavior.leafNode.rawValue)
                // A leaf's class distribution is ordered like the sorted fitted classes, which is `numericClasses`.
                if leafProbabilities, let distribution = node.classDistribution, distribution.count == numClasses {
                    // Core ML breaks an exact tie toward the highest class index; SwiftSci predicts the smallest
                    // tied label (`value`). Raising that class by one ULP keeps the exported label identical.
                    let majority = numericClasses.firstIndex(of: node.value)
                    let top = distribution.max() ?? 0
                    let tied = distribution.filter { $0 == top }.count > 1
                    for (classIndex, probability) in distribution.enumerated() where probability != 0 {
                        var leaf = ProtobufWriter()
                        let value = tied && classIndex == majority ? (probability * leafWeight).nextUp : probability * leafWeight
                        leaf.writeVarintField(fieldNumber: EvaluationInfoField.evaluationIndex, value: UInt64(classIndex))
                        leaf.writeDoubleField(fieldNumber: EvaluationInfoField.evaluationValue, value: value)
                        n.writeBytesField(fieldNumber: TreeNodeField.evaluationInfo, bytes: leaf.data)
                    }
                    params.writeBytesField(fieldNumber: TreeEnsembleParametersField.nodes, bytes: n.data)
                    continue
                }
                var leaf = ProtobufWriter()
                let evalIdx = numericClasses.firstIndex(of: node.value)
                    ?? numericClasses.firstIndex(where: { (c: Double) -> Bool in Int64(c) == Int64(node.value) })
                    ?? min(max(0, Int(node.value)), numClasses - 1)
                leaf.writeVarintField(fieldNumber: EvaluationInfoField.evaluationIndex, value: UInt64(evalIdx))
                leaf.writeDoubleField(fieldNumber: EvaluationInfoField.evaluationValue, value: leafWeight)
                n.writeBytesField(fieldNumber: TreeNodeField.evaluationInfo, bytes: leaf.data)
            } else {
                n.writeVarintField(fieldNumber: TreeNodeField.nodeBehavior, value: TreeNodeBehavior.branchOnValueLessThanEqual.rawValue)
                n.writeVarintField(fieldNumber: TreeNodeField.branchFeatureIndex, value: UInt64(node.featureIndex))
                n.writeDoubleField(fieldNumber: TreeNodeField.branchFeatureValue, value: node.threshold)
                n.writeVarintField(fieldNumber: TreeNodeField.trueChildNodeId, value: UInt64(node.leftChild))
                n.writeVarintField(fieldNumber: TreeNodeField.falseChildNodeId, value: UInt64(node.rightChild))
            }
            params.writeBytesField(fieldNumber: TreeEnsembleParametersField.nodes, bytes: n.data)
        }
    }

    clf.writeBytesField(fieldNumber: TreeEnsembleClassifierField.treeEnsemble, bytes: params.data)
    clf.writeVarintField(fieldNumber: TreeEnsembleClassifierField.postTransform, value: 0) // NoTransform
    encodeClassLabelsField(
        into: &clf,
        labels: classLabels,
        stringField: TreeEnsembleClassifierField.stringClassLabels,
        int64Field: TreeEnsembleClassifierField.int64ClassLabels
    )

    model.writeBytesField(fieldNumber: ModelField.treeEnsembleClassifier, bytes: clf.data)
    return model.data
}

// MARK: - TreeEnsembleRegressor builder

/// Builds a binary `.mlmodel` for a decision tree or random forest **regressor**.
///
/// - Parameters:
///   - name: Model display name.
///   - inputNames: Feature column names.
///   - outputName: Output prediction column name (Double).
///   - treesNodes: Per-tree node arrays.
/// - Returns: Binary `.mlmodel` `Data`.
internal func buildTreeEnsembleRegressorModel(
    name: String,
    inputNames: [String],
    outputName: String,
    treesNodes: [[FlatTreeNode]]
) -> Data {
    var model = ProtobufWriter()
    model.writeVarintField(fieldNumber: ModelField.specificationVersion, value: 4)
    model.writeBytesField(
        fieldNumber: ModelField.description,
        bytes: buildModelDescription(inputNames: inputNames, outputName: outputName)
    )

    var reg = ProtobufWriter()
    var params = ProtobufWriter()
    params.writeVarintField(fieldNumber: TreeEnsembleParametersField.numPredictionDimensions, value: 1)
    params.writePackedDoublesField(fieldNumber: TreeEnsembleParametersField.basePredictionValue, values: [0.0])

    let treeWeight = 1.0 / Double(max(1, treesNodes.count))
    for (treeIdx, nodes) in treesNodes.enumerated() {
        for (i, node) in nodes.enumerated() {
            var n = ProtobufWriter()
            n.writeVarintField(fieldNumber: TreeNodeField.treeId, value: UInt64(treeIdx))
            n.writeVarintField(fieldNumber: TreeNodeField.nodeId, value: UInt64(i))
            if node.isLeaf {
                n.writeVarintField(fieldNumber: TreeNodeField.nodeBehavior, value: TreeNodeBehavior.leafNode.rawValue)
                var leaf = ProtobufWriter()
                leaf.writeVarintField(fieldNumber: EvaluationInfoField.evaluationIndex, value: 0)
                leaf.writeDoubleField(fieldNumber: EvaluationInfoField.evaluationValue, value: node.value * treeWeight)
                n.writeBytesField(fieldNumber: TreeNodeField.evaluationInfo, bytes: leaf.data)
            } else {
                n.writeVarintField(fieldNumber: TreeNodeField.nodeBehavior, value: TreeNodeBehavior.branchOnValueLessThanEqual.rawValue)
                n.writeVarintField(fieldNumber: TreeNodeField.branchFeatureIndex, value: UInt64(node.featureIndex))
                n.writeDoubleField(fieldNumber: TreeNodeField.branchFeatureValue, value: node.threshold)
                n.writeVarintField(fieldNumber: TreeNodeField.trueChildNodeId, value: UInt64(node.leftChild))
                n.writeVarintField(fieldNumber: TreeNodeField.falseChildNodeId, value: UInt64(node.rightChild))
            }
            params.writeBytesField(fieldNumber: TreeEnsembleParametersField.nodes, bytes: n.data)
        }
    }

    reg.writeBytesField(fieldNumber: TreeEnsembleRegressorField.treeEnsemble, bytes: params.data)
    reg.writeVarintField(fieldNumber: TreeEnsembleRegressorField.postTransform, value: 0)

    model.writeBytesField(fieldNumber: ModelField.treeEnsembleRegressor, bytes: reg.data)
    return model.data
}

/// Builds a binary Core ML `TreeEnsembleRegressor` model for a Gradient Boosted Trees ensemble.
///
/// Unlike Random Forests which average unweighted trees with a zero base, GBDT uses an initial base prediction
/// and scales each additive tree's leaf predictions by the learning rate shrinkage factor.
///
/// - Parameters:
///   - name: Model identifier name.
///   - inputNames: Input feature identifiers.
///   - outputName: Output prediction feature identifier.
///   - treesNodes: Per-tree node arrays.
///   - initialPrediction: Base initial prediction value.
///   - learningRate: Shrinkage multiplier applied to each tree's leaf nodes.
/// - Returns: Binary `.mlmodel` `Data`.
internal func buildGBDTTreeEnsembleRegressorModel(
    name: String,
    inputNames: [String],
    outputName: String,
    treesNodes: [[FlatTreeNode]],
    initialPrediction: Double,
    learningRate: Double
) -> Data {
    var model = ProtobufWriter()
    model.writeVarintField(fieldNumber: ModelField.specificationVersion, value: 4)
    model.writeBytesField(
        fieldNumber: ModelField.description,
        bytes: buildModelDescription(inputNames: inputNames, outputName: outputName)
    )

    var reg = ProtobufWriter()
    var params = ProtobufWriter()
    params.writeVarintField(fieldNumber: TreeEnsembleParametersField.numPredictionDimensions, value: 1)
    params.writePackedDoublesField(fieldNumber: TreeEnsembleParametersField.basePredictionValue, values: [initialPrediction])

    for (treeIdx, nodes) in treesNodes.enumerated() {
        for (i, node) in nodes.enumerated() {
            var n = ProtobufWriter()
            n.writeVarintField(fieldNumber: TreeNodeField.treeId, value: UInt64(treeIdx))
            n.writeVarintField(fieldNumber: TreeNodeField.nodeId, value: UInt64(i))
            if node.isLeaf {
                n.writeVarintField(fieldNumber: TreeNodeField.nodeBehavior, value: TreeNodeBehavior.leafNode.rawValue)
                var leaf = ProtobufWriter()
                leaf.writeVarintField(fieldNumber: EvaluationInfoField.evaluationIndex, value: 0)
                leaf.writeDoubleField(fieldNumber: EvaluationInfoField.evaluationValue, value: node.value * learningRate)
                n.writeBytesField(fieldNumber: TreeNodeField.evaluationInfo, bytes: leaf.data)
            } else {
                n.writeVarintField(fieldNumber: TreeNodeField.nodeBehavior, value: TreeNodeBehavior.branchOnValueLessThanEqual.rawValue)
                n.writeVarintField(fieldNumber: TreeNodeField.branchFeatureIndex, value: UInt64(node.featureIndex))
                n.writeDoubleField(fieldNumber: TreeNodeField.branchFeatureValue, value: node.threshold)
                n.writeVarintField(fieldNumber: TreeNodeField.trueChildNodeId, value: UInt64(node.leftChild))
                n.writeVarintField(fieldNumber: TreeNodeField.falseChildNodeId, value: UInt64(node.rightChild))
            }
            params.writeBytesField(fieldNumber: TreeEnsembleParametersField.nodes, bytes: n.data)
        }
    }

    reg.writeBytesField(fieldNumber: TreeEnsembleRegressorField.treeEnsemble, bytes: params.data)
    reg.writeVarintField(fieldNumber: TreeEnsembleRegressorField.postTransform, value: 0)

    model.writeBytesField(fieldNumber: ModelField.treeEnsembleRegressor, bytes: reg.data)
    return model.data
}

// MARK: - HistGradientBoosting Builders

/// Encodes a single `HistTreeNode` array into `TreeEnsembleParameters` (`TreeNode` messages) using exact
/// continuous thresholds (`continuousThreshold`) and scaled leaf deltas (`node.value * learningRate`)
/// targeting `evaluationIndex`.
private func encodeHistTree(
    into params: inout ProtobufWriter,
    nodes: [HistTreeNode],
    treeId: Int,
    evaluationIndex: Int,
    learningRate: Double
) {
    for (nodeId, node) in nodes.enumerated() {
        var n = ProtobufWriter()
        n.writeVarintField(fieldNumber: TreeNodeField.treeId, value: UInt64(treeId))
        n.writeVarintField(fieldNumber: TreeNodeField.nodeId, value: UInt64(nodeId))
        if node.isLeaf {
            n.writeVarintField(fieldNumber: TreeNodeField.nodeBehavior, value: TreeNodeBehavior.leafNode.rawValue)
            var leaf = ProtobufWriter()
            leaf.writeVarintField(fieldNumber: EvaluationInfoField.evaluationIndex, value: UInt64(evaluationIndex))
            leaf.writeDoubleField(fieldNumber: EvaluationInfoField.evaluationValue, value: node.value * learningRate)
            n.writeBytesField(fieldNumber: TreeNodeField.evaluationInfo, bytes: leaf.data)
        } else {
            n.writeVarintField(fieldNumber: TreeNodeField.nodeBehavior, value: TreeNodeBehavior.branchOnValueLessThanEqual.rawValue)
            n.writeVarintField(fieldNumber: TreeNodeField.branchFeatureIndex, value: UInt64(node.featureIndex))
            n.writeDoubleField(fieldNumber: TreeNodeField.branchFeatureValue, value: node.continuousThreshold)
            n.writeVarintField(fieldNumber: TreeNodeField.trueChildNodeId, value: UInt64(node.leftChild))
            n.writeVarintField(fieldNumber: TreeNodeField.falseChildNodeId, value: UInt64(node.rightChild))
        }
        params.writeBytesField(fieldNumber: TreeEnsembleParametersField.nodes, bytes: n.data)
    }
}

/// Builds a binary `.mlmodel` (`TreeEnsembleClassifier` with `Classification_SoftMax`) for a fitted
/// ``HistGradientBoostingClassifier`` (binary or multiclass).
internal func buildHistGBDTClassifierModel(
    name: String,
    input: CoreMLClassifierInputKind,
    outputName: String,
    probabilitiesName: String?,
    state: HistGradientBoostingClassifierModelState,
    classLabels: CoreMLClassLabels
) -> Data {
    var model = ProtobufWriter()
    model.writeVarintField(fieldNumber: ModelField.specificationVersion, value: 4)
    model.writeBytesField(
        fieldNumber: ModelField.description,
        bytes: buildClassifierModelDescription(
            input: input,
            outputLabelName: outputName,
            probabilitiesName: probabilitiesName,
            usesStringLabels: classLabels.usesStringLabels
        )
    )

    let numClasses = max(2, state.classes.count)
    var params = ProtobufWriter()
    params.writeVarintField(fieldNumber: TreeEnsembleParametersField.numPredictionDimensions, value: UInt64(numClasses))

    if numClasses == 2 {
        // Binary logits: [0, logOdds] under SoftMax equals [1 - sigmoid(logOdds), sigmoid(logOdds)].
        params.writePackedDoublesField(
            fieldNumber: TreeEnsembleParametersField.basePredictionValue,
            values: [0.0, state.initialLogOdds]
        )
        for (treeIdx, nodes) in state.trees.enumerated() {
            encodeHistTree(
                into: &params,
                nodes: nodes,
                treeId: treeIdx,
                evaluationIndex: 1,
                learningRate: state.learningRate
            )
        }
    } else {
        params.writePackedDoublesField(
            fieldNumber: TreeEnsembleParametersField.basePredictionValue,
            values: state.multiclassInitialLogOdds
        )
        for (iterIdx, iterTrees) in state.multiclassTrees.enumerated() {
            for (classIdx, nodes) in iterTrees.enumerated() {
                encodeHistTree(
                    into: &params,
                    nodes: nodes,
                    treeId: iterIdx * numClasses + classIdx,
                    evaluationIndex: classIdx,
                    learningRate: state.learningRate
                )
            }
        }
    }

    var clf = ProtobufWriter()
    clf.writeBytesField(fieldNumber: TreeEnsembleClassifierField.treeEnsemble, bytes: params.data)
    clf.writeVarintField(fieldNumber: TreeEnsembleClassifierField.postTransform, value: 1) // Classification_SoftMax
    encodeClassLabelsField(
        into: &clf,
        labels: classLabels,
        stringField: TreeEnsembleClassifierField.stringClassLabels,
        int64Field: TreeEnsembleClassifierField.int64ClassLabels
    )

    model.writeBytesField(fieldNumber: ModelField.treeEnsembleClassifier, bytes: clf.data)
    return model.data
}

/// Builds a binary `.mlmodel` (`TreeEnsembleRegressor`) for a fitted ``HistGradientBoostingRegressor``.
internal func buildHistGBDTRegressorModel(
    name: String,
    inputNames: [String],
    outputName: String,
    state: HistGradientBoostingRegressorModelState
) -> Data {
    let flatTrees = state.trees.map { nodes in
        nodes.map { node in
            FlatTreeNode(
                featureIndex: node.featureIndex,
                threshold: node.continuousThreshold,
                leftChild: node.leftChild,
                rightChild: node.rightChild,
                value: node.value,
                isLeaf: node.isLeaf
            )
        }
    }
    return buildGBDTTreeEnsembleRegressorModel(
        name: name,
        inputNames: inputNames,
        outputName: outputName,
        treesNodes: flatTrees,
        initialPrediction: state.initialMean,
        learningRate: state.learningRate
    )
}

// MARK: - Scaler builder

/// Builds a binary `.mlmodel` payload encoding a feature standard scaler as a `Scaler`.
///
/// - Parameters:
///   - name: Model display name.
///   - inputNames: Names of the input double features.
///   - outputName: Name of the output feature.
///   - shiftValues: Offset shifts for each feature (typically -mean).
///   - scaleValues: Scaling factors for each feature (typically 1 / std).
/// - Returns: Binary `Data` representing a loadable Apple Core ML `.mlmodel` file.
internal func buildScalerModel(
    name: String,
    inputNames: [String],
    outputNames: [String]? = nil,
    shiftValues: [Double],
    scaleValues: [Double]
) -> Data {
    let outs = outputNames ?? inputNames.map { "scaled_\($0)" }
    precondition(!inputNames.isEmpty && outs.count == inputNames.count)
    precondition([0, 1, inputNames.count].contains(shiftValues.count))
    precondition([0, 1, inputNames.count].contains(scaleValues.count))
    if inputNames.count > 1 {
        var model = ProtobufWriter()
        model.writeVarintField(fieldNumber: ModelField.specificationVersion, value: 4)
        var description = ProtobufWriter()
        for input in inputNames {
            description.writeBytesField(fieldNumber: ModelDescriptionField.input, bytes: encodeDoubleFeature(name: input))
        }
        for output in outs {
            description.writeBytesField(fieldNumber: ModelDescriptionField.output, bytes: encodeDoubleFeature(name: output))
        }
        model.writeBytesField(fieldNumber: ModelField.description, bytes: description.data)

        // Core ML Scaler accepts one scalar or array feature, not multiple named scalars.
        // Stage overlapping names so one output cannot replace another scaler's input.
        var stageNames = outs
        let needsStaging = !Set(inputNames).isDisjoint(with: outs)
        if needsStaging {
            var usedNames = Set(inputNames + outs)
            stageNames = inputNames.indices.map { index in
                var stageName = "__swiftsci_scaled_\(index)"
                while usedNames.contains(stageName) { stageName += "_" }
                usedNames.insert(stageName)
                return stageName
            }
        }
        var pipeline = ProtobufWriter()
        for index in inputNames.indices {
            let shift = shiftValues.isEmpty ? [] : [shiftValues[shiftValues.count == 1 ? 0 : index]]
            let scale = scaleValues.isEmpty ? [] : [scaleValues[scaleValues.count == 1 ? 0 : index]]
            let stage = buildScalerModel(name: name, inputNames: [inputNames[index]],
                outputNames: [stageNames[index]], shiftValues: shift, scaleValues: scale)
            pipeline.writeBytesField(fieldNumber: PipelineField.models, bytes: stage)
        }
        if needsStaging {
            for index in outs.indices {
                let rename = buildScalerModel(name: name, inputNames: [stageNames[index]],
                    outputNames: [outs[index]], shiftValues: [], scaleValues: [])
                pipeline.writeBytesField(fieldNumber: PipelineField.models, bytes: rename)
            }
        }
        model.writeBytesField(fieldNumber: ModelField.pipeline, bytes: pipeline.data)
        return model.data
    }

    var model = ProtobufWriter()
    model.writeVarintField(fieldNumber: ModelField.specificationVersion, value: 4)

    var desc = ProtobufWriter()
    for name in inputNames {
        desc.writeBytesField(fieldNumber: ModelDescriptionField.input, bytes: encodeDoubleFeature(name: name))
    }
    for name in outs {
        desc.writeBytesField(fieldNumber: ModelDescriptionField.output, bytes: encodeDoubleFeature(name: name))
    }
    model.writeBytesField(fieldNumber: ModelField.description, bytes: desc.data)

    var scalerMsg = ProtobufWriter()
    if !shiftValues.isEmpty {
        scalerMsg.writePackedDoublesField(fieldNumber: ScalerField.shiftValue, values: shiftValues)
    }
    if !scaleValues.isEmpty {
        scalerMsg.writePackedDoublesField(fieldNumber: ScalerField.scaleValue, values: scaleValues)
    }

    model.writeBytesField(fieldNumber: ModelField.scaler, bytes: scalerMsg.data)
    return model.data
}

// MARK: - NeuralNetwork builder

/// Builds a binary `.mlmodel` payload encoding a Multi-Layer Perceptron (MLP) as a Core ML `NeuralNetwork`.
///
/// - Parameters:
///   - name: Model display name.
///   - inputNames: Names of the input double features.
///   - outputName: Name of the output feature.
///   - layerWeights: Array of 2D weight matrices for each layer.
///   - layerBiases: Array of 1D bias vectors for each layer.
///   - hiddenActivation: Activation function for hidden layers ("relu", "sigmoid", "tanh", "linear").
///   - outputActivation: Activation function for the output layer (or nil for linear).
/// - Returns: Binary `Data` representing a loadable Apple Core ML `.mlmodel` file.
internal func buildNeuralNetworkModel(
    name: String,
    inputNames: [String],
    outputName: String,
    layerWeights: [[[Double]]],
    layerBiases: [[Double]],
    hiddenActivation: String = "relu",
    outputActivation: String? = nil
) -> Data {
    var model = ProtobufWriter()
    model.writeVarintField(fieldNumber: ModelField.specificationVersion, value: 4)

    let inDim = layerWeights.first?.first?.count ?? inputNames.count
    let inFeatureName = inputNames.count == 1 ? inputNames[0] : (inputNames.first ?? "features")

    var desc = ProtobufWriter()
    desc.writeBytesField(fieldNumber: ModelDescriptionField.input, bytes: encodeMultiArrayFeature(name: inFeatureName, shape: [inDim], isDouble: true))
    let lastOutDim = layerBiases.last?.count ?? 1
    desc.writeBytesField(fieldNumber: ModelDescriptionField.output, bytes: encodeMultiArrayFeature(name: outputName, shape: [lastOutDim], isDouble: true))
    model.writeBytesField(fieldNumber: ModelField.description, bytes: desc.data)

    var nnMsg = ProtobufWriter()
    encodeNeuralNetworkLayers(
        into: &nnMsg,
        startInputName: inFeatureName,
        finalOutputName: outputName,
        layerWeights: layerWeights,
        layerBiases: layerBiases,
        hiddenActivation: hiddenActivation,
        outputActivation: outputActivation
    )
    nnMsg.writeVarintField(fieldNumber: NeuralNetworkField.arrayInputShapeMapping, value: 1)
    model.writeBytesField(fieldNumber: ModelField.neuralNetwork, bytes: nnMsg.data)
    return model.data
}

private func encodeNeuralNetworkLayers(
    into nnWriter: inout ProtobufWriter,
    startInputName: String,
    finalOutputName: String,
    layerWeights: [[[Double]]],
    layerBiases: [[Double]],
    hiddenActivation: String,
    outputActivation: String?
) {
    var currentInputs = [startInputName]

    for layerIdx in 0..<layerWeights.count {
        let weights2D = layerWeights[layerIdx]
        let biases = layerBiases[layerIdx]
        let outDim = biases.count
        let inDim = weights2D.count > 0 ? weights2D[0].count : currentInputs.count

        // Flatten weights to [outDim * inDim] in row-major order
        var flatWeights: [Float] = []
        flatWeights.reserveCapacity(outDim * inDim)
        for r in 0..<outDim {
            for c in 0..<inDim {
                if r < weights2D.count && c < weights2D[r].count {
                    flatWeights.append(Float(weights2D[r][c]))
                } else if c < weights2D.count && r < weights2D[c].count {
                    flatWeights.append(Float(weights2D[c][r]))
                } else {
                    flatWeights.append(0.0)
                }
            }
        }

        let isLastLayer = (layerIdx == layerWeights.count - 1)
        let actType = isLastLayer ? (outputActivation ?? "linear") : hiddenActivation
        let hasActivation = actType.lowercased() != "linear"
        let ipOutName = (!hasActivation && isLastLayer) ? finalOutputName : "dense_out_\(layerIdx)"

        var ipLayer = ProtobufWriter()
        ipLayer.writeStringField(fieldNumber: NeuralNetworkLayerField.name, value: "dense_\(layerIdx)")
        for inp in currentInputs {
            ipLayer.writeStringField(fieldNumber: NeuralNetworkLayerField.input, value: inp)
        }
        ipLayer.writeStringField(fieldNumber: NeuralNetworkLayerField.output, value: ipOutName)

        var ipParams = ProtobufWriter()
        ipParams.writeVarintField(fieldNumber: InnerProductLayerParamsField.inputChannels, value: UInt64(inDim))
        ipParams.writeVarintField(fieldNumber: InnerProductLayerParamsField.outputChannels, value: UInt64(outDim))
        ipParams.writeVarintField(fieldNumber: InnerProductLayerParamsField.hasBias, value: 1)

        var wParams = ProtobufWriter()
        wParams.writePackedFloatsField(fieldNumber: WeightParamsField.floatValue, values: flatWeights)
        ipParams.writeBytesField(fieldNumber: InnerProductLayerParamsField.weights, bytes: wParams.data)

        var bParams = ProtobufWriter()
        let floatBiases = biases.map { (b: Double) -> Float in Float(b) }
        bParams.writePackedFloatsField(fieldNumber: WeightParamsField.floatValue, values: floatBiases)
        ipParams.writeBytesField(fieldNumber: InnerProductLayerParamsField.bias, bytes: bParams.data)

        ipLayer.writeBytesField(fieldNumber: NeuralNetworkLayerField.innerProduct, bytes: ipParams.data)
        nnWriter.writeBytesField(fieldNumber: NeuralNetworkField.layers, bytes: ipLayer.data)

        if hasActivation {
            let finalLayerOut = isLastLayer ? finalOutputName : "act_out_\(layerIdx)"
            var actLayer = ProtobufWriter()
            actLayer.writeStringField(fieldNumber: NeuralNetworkLayerField.name, value: "act_\(layerIdx)")
            actLayer.writeStringField(fieldNumber: NeuralNetworkLayerField.input, value: ipOutName)
            actLayer.writeStringField(fieldNumber: NeuralNetworkLayerField.output, value: finalLayerOut)

            var actParams = ProtobufWriter()
            let activationField: Int
            switch actType.lowercased() {
            case "softmax":
                actParams.writeVarintField(
                    fieldNumber: SoftmaxNDLayerParamsField.axis,
                    value: UInt64(bitPattern: Int64(-1))
                )
                activationField = NeuralNetworkLayerField.softmaxND
            case "relu":
                actParams.writeBytesField(fieldNumber: ActivationParamsField.reLU, bytes: Data())
                activationField = NeuralNetworkLayerField.activation
            case "sigmoid":
                actParams.writeBytesField(fieldNumber: ActivationParamsField.sigmoid, bytes: Data())
                activationField = NeuralNetworkLayerField.activation
            case "tanh":
                actParams.writeBytesField(fieldNumber: ActivationParamsField.tanh, bytes: Data())
                activationField = NeuralNetworkLayerField.activation
            default:
                activationField = NeuralNetworkLayerField.activation
            }
            actLayer.writeBytesField(fieldNumber: activationField, bytes: actParams.data)
            nnWriter.writeBytesField(fieldNumber: NeuralNetworkField.layers, bytes: actLayer.data)
            currentInputs = [finalLayerOut]
        } else {
            currentInputs = [ipOutName]
        }
    }
}

/// Builds a binary `.mlmodel` payload encoding a `NeuralNetworkClassifier` (`ModelField.neuralNetworkClassifier = 403`).
internal func buildNeuralNetworkClassifierModel(
    name: String,
    input: CoreMLClassifierInputKind,
    outputName: String,
    probabilitiesName: String,
    layerWeights: [[[Double]]],
    layerBiases: [[Double]],
    hiddenActivation: String,
    classLabels: CoreMLClassLabels
) -> Data {
    var model = ProtobufWriter()
    model.writeVarintField(fieldNumber: ModelField.specificationVersion, value: 4)
    model.writeBytesField(
        fieldNumber: ModelField.description,
        bytes: buildClassifierModelDescription(
            input: input,
            outputLabelName: outputName,
            probabilitiesName: probabilitiesName,
            usesStringLabels: classLabels.usesStringLabels
        )
    )

    let startInputName: String
    switch input {
    case .doubleScalars(let names):
        startInputName = names.first ?? "features"
    case .float32Vector(let vectorName, _):
        startInputName = vectorName
    }

    let probLayerOutName = (startInputName == "probabilities") ? "classProbabilitiesOutput" : "probabilities"
    var resolvedWeights = layerWeights
    var resolvedBiases = layerBiases
    if let lastWeights = resolvedWeights.last,
       let lastBiases = resolvedBiases.last,
       lastBiases.count == 1,
       classLabels.count == 2 {
        // Core ML NeuralNetworkClassifier requires class score vector length == classLabels.count.
        // For binary sigmoid (1 logit z), [0, z] under softmax equals [1 - sigmoid(z), sigmoid(z)].
        let inDim = lastWeights.first?.count ?? 0
        let zeroRow = [Double](repeating: 0.0, count: inDim)
        let posRow = lastWeights.first ?? zeroRow
        resolvedWeights[resolvedWeights.count - 1] = [zeroRow, posRow]
        resolvedBiases[resolvedBiases.count - 1] = [0.0, lastBiases[0]]
    }
    let lastOutDim = resolvedBiases.last?.count ?? 1
    let outputActivation = (lastOutDim == 1) ? "sigmoid" : "softmax"

    var nnClf = ProtobufWriter()
    encodeNeuralNetworkLayers(
        into: &nnClf,
        startInputName: startInputName,
        finalOutputName: probLayerOutName,
        layerWeights: resolvedWeights,
        layerBiases: resolvedBiases,
        hiddenActivation: hiddenActivation,
        outputActivation: outputActivation
    )
    nnClf.writeVarintField(fieldNumber: NeuralNetworkClassifierField.arrayInputShapeMapping, value: 1)
    encodeClassLabelsField(
        into: &nnClf,
        labels: classLabels,
        stringField: NeuralNetworkClassifierField.stringClassLabels,
        int64Field: NeuralNetworkClassifierField.int64ClassLabels
    )
    nnClf.writeStringField(
        fieldNumber: NeuralNetworkClassifierField.labelProbabilityLayerName,
        value: probLayerOutName
    )

    model.writeBytesField(fieldNumber: ModelField.neuralNetworkClassifier, bytes: nnClf.data)
    return model.data
}

// MARK: - VisionFeaturePrint.Scene builder

/// Builds a binary `.mlmodel` payload encoding a Core ML `VisionFeaturePrint.Scene` model (`field 2002`).
internal func buildVisionFeaturePrintSceneModel(
    inputImageName: String,
    outputFeatureName: String,
    revision: VisionScenePrintRevision
) -> Data {
    let specVersion: UInt64 = revision == .v1 ? 4 : 7
    let imageSize = revision == .v1 ? 299 : 360
    let featureDim = revision == .v1 ? 2048 : 768

    var model = ProtobufWriter()
    model.writeVarintField(fieldNumber: ModelField.specificationVersion, value: specVersion)

    var desc = ProtobufWriter()
    desc.writeBytesField(
        fieldNumber: ModelDescriptionField.input,
        bytes: encodeImageFeature(name: inputImageName, width: imageSize, height: imageSize, colorSpace: ImageColorSpace.rgb)
    )
    desc.writeBytesField(
        fieldNumber: ModelDescriptionField.output,
        bytes: encodeMultiArrayFeature(name: outputFeatureName, shape: [featureDim], isDouble: false)
    )
    model.writeBytesField(fieldNumber: ModelField.description, bytes: desc.data)

    var scene = ProtobufWriter()
    scene.writeVarintField(fieldNumber: VisionFeaturePrintSceneField.version, value: UInt64(revision.rawValue))

    var vfp = ProtobufWriter()
    vfp.writeBytesField(fieldNumber: VisionFeaturePrintField.scene, bytes: scene.data)

    model.writeBytesField(fieldNumber: ModelField.visionFeaturePrint, bytes: vfp.data)
    return model.data
}

// MARK: - Pipeline Builders

internal func buildPipelineClassifierModel(
    name: String,
    inputNames: [String],
    outputName: String,
    submodelsData: [Data],
    submodelNames: [String]? = nil,
    classLabels: [Int64] = [0, 1]
) -> Data {
    var model = ProtobufWriter()
    model.writeVarintField(fieldNumber: ModelField.specificationVersion, value: 4)

    let probsName = defaultProbabilitiesOutputName(for: outputName)
    let desc = buildClassifierModelDescription(
        input: .doubleScalars(inputNames),
        outputLabelName: outputName,
        probabilitiesName: probsName,
        usesStringLabels: false
    )
    model.writeBytesField(fieldNumber: ModelField.description, bytes: desc)

    var pipelineMsg = ProtobufWriter()
    for submodel in submodelsData {
        pipelineMsg.writeBytesField(fieldNumber: PipelineField.models, bytes: submodel)
    }
    if let names = submodelNames {
        for n in names {
            pipelineMsg.writeStringField(fieldNumber: PipelineField.names, value: n)
        }
    }

    var pipelineClassifierMsg = ProtobufWriter()
    pipelineClassifierMsg.writeBytesField(fieldNumber: PipelineClassifierField.pipeline, bytes: pipelineMsg.data)

    model.writeBytesField(fieldNumber: ModelField.pipelineClassifier, bytes: pipelineClassifierMsg.data)
    return model.data
}

/// Builds a binary `.mlmodel` `PipelineClassifier` combining `VisionFeaturePrint.Scene` and a stage-2 classifier.
internal func buildVisionPipelineClassifierModel(
    inputImageName: String,
    outputLabelName: String,
    probabilitiesName: String,
    usesStringLabels: Bool,
    revision: VisionScenePrintRevision,
    visionStageData: Data,
    classifierStageData: Data
) -> Data {
    let specVersion: UInt64 = revision == .v1 ? 4 : 7
    let imageSize = revision == .v1 ? 299 : 360

    var model = ProtobufWriter()
    model.writeVarintField(fieldNumber: ModelField.specificationVersion, value: specVersion)

    var desc = ProtobufWriter()
    desc.writeBytesField(
        fieldNumber: ModelDescriptionField.input,
        bytes: encodeImageFeature(name: inputImageName, width: imageSize, height: imageSize, colorSpace: ImageColorSpace.rgb)
    )
    let labelOut = usesStringLabels
        ? encodeStringFeature(name: outputLabelName)
        : encodeInt64Feature(name: outputLabelName)
    desc.writeBytesField(fieldNumber: ModelDescriptionField.output, bytes: labelOut)
    desc.writeBytesField(
        fieldNumber: ModelDescriptionField.output,
        bytes: encodeDictionaryFeature(name: probabilitiesName, stringKeys: usesStringLabels)
    )
    desc.writeStringField(fieldNumber: ModelDescriptionField.predictedFeatureName, value: outputLabelName)
    desc.writeStringField(fieldNumber: ModelDescriptionField.predictedProbabilitiesName, value: probabilitiesName)
    model.writeBytesField(fieldNumber: ModelField.description, bytes: desc.data)

    var pipelineMsg = ProtobufWriter()
    pipelineMsg.writeBytesField(fieldNumber: PipelineField.models, bytes: visionStageData)
    pipelineMsg.writeBytesField(fieldNumber: PipelineField.models, bytes: classifierStageData)
    pipelineMsg.writeStringField(fieldNumber: PipelineField.names, value: "VisionFeaturePrint")
    pipelineMsg.writeStringField(fieldNumber: PipelineField.names, value: "Classifier")

    var pipelineClassifierMsg = ProtobufWriter()
    pipelineClassifierMsg.writeBytesField(fieldNumber: PipelineClassifierField.pipeline, bytes: pipelineMsg.data)

    model.writeBytesField(fieldNumber: ModelField.pipelineClassifier, bytes: pipelineClassifierMsg.data)
    return model.data
}

internal func buildPipelineRegressorModel(
    name: String,
    inputNames: [String],
    outputName: String,
    submodelsData: [Data],
    submodelNames: [String]? = nil
) -> Data {
    var model = ProtobufWriter()
    model.writeVarintField(fieldNumber: ModelField.specificationVersion, value: 4)

    let desc = buildModelDescription(inputNames: inputNames, outputName: outputName, outputIsInt64: false)
    model.writeBytesField(fieldNumber: ModelField.description, bytes: desc)

    var pipelineMsg = ProtobufWriter()
    for submodel in submodelsData {
        pipelineMsg.writeBytesField(fieldNumber: PipelineField.models, bytes: submodel)
    }
    if let names = submodelNames {
        for n in names {
            pipelineMsg.writeStringField(fieldNumber: PipelineField.names, value: n)
        }
    }

    var pipelineRegressorMsg = ProtobufWriter()
    pipelineRegressorMsg.writeBytesField(fieldNumber: PipelineRegressorField.pipeline, bytes: pipelineMsg.data)

    model.writeBytesField(fieldNumber: ModelField.pipelineRegressor, bytes: pipelineRegressorMsg.data)
    return model.data
}



// MARK: - Imputer builder

/// Builds a one-feature Core ML `Imputer` that replaces NaN with `imputedValue`.
/// - Parameters:
///   - inputName: Input double feature.
///   - outputName: Output double feature.
///   - imputedValue: Replacement for NaN.
/// - Returns: Binary `.mlmodel` payload.
internal func buildImputerModel(inputName: String, outputName: String, imputedValue: Double) -> Data {
    var model = ProtobufWriter()
    model.writeVarintField(fieldNumber: ModelField.specificationVersion, value: 4)
    var description = ProtobufWriter()
    description.writeBytesField(fieldNumber: ModelDescriptionField.input, bytes: encodeDoubleFeature(name: inputName))
    description.writeBytesField(fieldNumber: ModelDescriptionField.output, bytes: encodeDoubleFeature(name: outputName))
    model.writeBytesField(fieldNumber: ModelField.description, bytes: description.data)
    var imputer = ProtobufWriter()
    imputer.writeDoubleField(fieldNumber: ImputerField.imputedDoubleValue, value: imputedValue)
    imputer.writeDoubleField(fieldNumber: ImputerField.replaceDoubleValue, value: .nan)
    model.writeBytesField(fieldNumber: ModelField.imputer, bytes: imputer.data)
    return model.data
}
