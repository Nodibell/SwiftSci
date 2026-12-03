# Exporting Models to Core ML and ONNX

Export trained SwiftSci estimators to native Apple Core ML (`.mlmodel`) and cross-platform ONNX (`.onnx`) binary artifacts for production deployment.

## Overview

SwiftSci provides native, wire-format serialization engines for both Apple Core ML and ONNX without requiring external Python tooling or code generation steps. Models trained natively in Swift can be directly exported to binary artifacts that load in Core ML and ONNX Runtime.

## 1. Core ML Binary Export (`.mlmodel`)

SwiftSci implements binary Protocol Buffer serialization directly conforming to Apple's `Model.proto` specification (v4).

### Supported Estimators

| Estimator | Core ML Message | Compute units Core ML can use |
| :--- | :--- | :--- |
| `LinearRegression` | `GLMRegressor` | CPU |
| `LogisticRegression` | `GLMClassifier` | CPU |
| `OneVsRestClassifier` | `GLMClassifier` (binary or multiclass OneVsRest) | CPU |
| `DecisionTreeClassifier` | `TreeEnsembleClassifier` | CPU |
| `DecisionTreeRegressor` | `TreeEnsembleRegressor` | CPU |
| `RandomForestClassifier` | `TreeEnsembleClassifier` (multi-tree) | CPU |
| `RandomForestRegressor` | `TreeEnsembleRegressor` (multi-tree) | CPU |
| `GradientBoostedTreesRegressor` | `TreeEnsembleRegressor` (additive GBDT) | CPU |
| `MLPClassifier` / `MLPRegressor` | `NeuralNetwork` | CPU / GPU / Neural Engine |

Core ML evaluates GLM and tree-ensemble models on the CPU; only `NeuralNetwork` models are eligible for the GPU or Neural Engine, and Core ML decides at load time.

### Using the `CoreMLExportable` Protocol

All supported model types conform to the ``CoreMLExportable`` protocol, providing asynchronous export methods:

```swift
import SwiftML

// Train a Random Forest Classifier
let rf = try RandomForestClassifier(nEstimators: 50, maxDepth: 8)
try await rf.fit(features: X_train, targets: y_train)

// Export directly to a .mlmodel file
let exportURL = URL(fileURLWithPath: "/path/to/RandomForest.mlmodel")
try await rf.writeCoreML(
    to: exportURL,
    featureNames: ["age", "income", "credit_score"],
    outputName: "approved"
)
```

### Direct Serialization via `CoreMLExporter`

You can also use static methods on ``CoreMLExporter`` to produce binary `Data` payloads:

```swift
// Export fitted linear regression
let modelData = CoreMLExporter.exportBinaryLinearModel(
    name: "HousePricePredictor",
    inputNames: ["sqft", "bedrooms", "bathrooms"],
    outputName: "price",
    weights: [250.0, 15000.0, 10000.0],
    bias: 50000.0
)

try modelData.write(to: URL(fileURLWithPath: "HousePricePredictor.mlmodel"))
```

### Exporting Composite Pipelines & Modern .mlpackage

Since v3.3.0, SwiftSci supports exporting multi-stage composite pipelines and modern `.mlpackage` directory bundles:

```swift
// 1. Export each stage
let scalerData = CoreMLExporter.exportBinaryStandardScaler(
    inputNames: ["age", "income"],
    shiftValues: [-41.5, -62000.0],      // -mean per feature
    scaleValues: [1 / 12.3, 1 / 18500.0] // 1 / std per feature
)
let rf = RandomForestClassifier(nEstimators: 20, maxDepth: 6)
try await rf.fit(features: [[-1.2, 0.4], [0.8, -0.3], [1.5, 1.1], [-0.4, -1.0]], targets: [0, 1, 1, 0])
let rfData = CoreMLExporter.exportBinaryRandomForestClassifier(
    state: await rf.getModelState(),
    featureNames: ["age", "income"],
    outputName: "approved"
)

// 2. Chain preprocessing + classifier into one composite pipeline
let pipelineData = CoreMLExporter.exportBinaryPipelineClassifier(
    inputNames: ["age", "income"],
    outputName: "approved",
    submodelsData: [scalerData, rfData],
    submodelNames: ["Scaler", "RandomForestClassifier"]
)

// Export directly into modern .mlpackage bundle format
try CoreMLExporter.writeMLPackage(
    modelData: pipelineData,
    to: URL(fileURLWithPath: "/path/to/MyPipeline.mlpackage"),
    author: "SwiftSci Developer",
    description: "End-to-end data science inference pipeline"
)
```

### Loading in Client Applications

Exported `.mlmodel` and `.mlpackage` files can be compiled and loaded dynamically using Apple's `CoreML` framework:

```swift
import CoreML

let exportURL = URL(fileURLWithPath: "HousePricePredictor.mlmodel")
let compiledURL = try await MLModel.compileModel(at: exportURL)
let mlModel = try MLModel(contentsOf: compiledURL)

let inputDict: [String: Any] = ["age": 35.0, "income": 75000.0, "credit_score": 720.0]
let featureProvider = try MLDictionaryFeatureProvider(dictionary: inputDict)
let output = try await mlModel.prediction(from: featureProvider)
```

## 2. ONNX Binary Export (`.onnx`)

SwiftSci provides native binary ONNX wire-format export via ``ONNXExporter``:

```swift
import SwiftML

let onnxData = ONNXExporter.exportBinaryONNX(
    name: "LinearONNX",
    inputs: ["features"],
    output: "prediction",
    weights: [1.5, -2.0, 0.75],
    bias: 0.5
)

try onnxData.write(to: URL(fileURLWithPath: "model.onnx"))
```

## Topics

### Core ML Exporter API
- ``CoreMLExportable``
- ``CoreMLExporter``
- ``ONNXExporter``
