# Deploying SwiftSci Models with Core ML

Train tabular, pipeline, AutoML, and vision models in SwiftSci and deploy them natively to macOS, iOS, iPadOS, and visionOS through Apple Core ML.

## Overview

Apple Core ML is the primary deployment target for SwiftSci models across Apple platforms, routing work across the CPU, GPU, and Apple Neural Engine (ANE) through `MLModel` and `CoreMLPredictor`. ONNX (``ONNXExporter`` and `YOLOXDetector.exportONNX(to:)`) remains available as a secondary cross-platform interchange format for Linux or non-Apple runtimes.

Every Core ML export produces a standard `specificationVersion = 4` `.mlmodel` payload (or `.mlpackage` directory bundle) directly in Swift without Python dependencies, and can be compiled on-device into an `.mlmodelc` bundle in one step.

## Deployment Workflows

Choose the workflow that fits how your app ships models:

- **One-step on-device compilation (``CoreMLExportable/exportCompiledCoreML(to:featureNames:outputName:author:description:)``)**: writes a temporary `.mlpackage`, compiles it with `MLModel.compileModel(at:)`, and places the ready-to-load `.mlmodelc` bundle at your destination URL using security-scoped write access. Ideal for on-device personalization and dynamic training.
- **Package bundle (``CoreMLExportable/writeMLPackage(to:featureNames:outputName:author:description:)``)**: writes a modern `.mlpackage` directory bundle with `Manifest.json` metadata for Xcode, Model Explorer, or deferred compilation.
- **Single binary file (``CoreMLExportable/writeCoreML(to:featureNames:outputName:)``)**: writes a standalone `.mlmodel` binary file.

## 1. Training and Deploying `SwiftML` Estimators

All core supervised estimators in `SwiftML` conform to ``CoreMLExportable``:

- Linear & SVM: ``LinearRegression`` (`GLMRegressor`), ``LogisticRegression`` (`GLMClassifier`), ``LinearSVC`` (`GLMClassifier`), and ``OneVsRestClassifier`` (`GLMClassifier`).
- Trees & Forests: ``DecisionTreeClassifier``, ``DecisionTreeRegressor``, ``RandomForestClassifier``, ``RandomForestRegressor``.
- Gradient Boosting: ``GradientBoostedTreesRegressor``, ``HistGradientBoostingClassifier`` (binary and multiclass SoftMax), and ``HistGradientBoostingRegressor``.
- Neural Networks: ``MLPClassifier`` and ``MLPRegressor`` (`NeuralNetwork`, eligible for GPU and Apple Neural Engine execution).

<!-- docc-snippet-article-setup
let compiledURL = URL(fileURLWithPath: "/tmp/ChurnModel.mlmodelc")
-->
```swift
import CoreML
import SwiftML

let model = try HistGradientBoostingClassifier(nEstimators: 30, maxDepth: 4, minSamplesLeaf: 1)
try await model.fit(features: X_train, targets: y_train)

// Export and compile on-device in one step
try await model.exportCompiledCoreML(
    to: compiledURL,
    featureNames: ["f1", "f2"],
    outputName: "label"
)

// Load on macOS, iOS, iPadOS, or visionOS
let mlModel = try MLModel(contentsOf: compiledURL)
let provider = try MLDictionaryFeatureProvider(dictionary: ["f1": 0.15, "f2": 0.85])
let output = try await mlModel.prediction(from: provider)
```

For high-throughput batched or matrix inference over `PreparedNumericBatch` with cooperative memory admission, pass the compiled `.mlmodelc` URL to ``CoreMLPredictor`` or ``CoreMLMatrixPool`` (see <doc:CoreMLInference>).

## 2. Composite Pipelines (`ClassificationPipeline` / `RegressionPipeline`)

`ClassificationPipeline` and `RegressionPipeline` (`SwiftWorkflow` / `SwiftML`) conform to ``CoreMLExportable`` and serialize supported preprocessing stages (`Imputer`, `StandardScaler`, `MinMaxScaler`, `RobustScaler`, and nested `Pipeline` steps) together with the final estimator as a single Core ML `PipelineClassifier` or `PipelineRegressor`:

```swift
import CoreML
import SwiftML
import SwiftPreprocessing

let pipeline = ClassificationPipeline(
    transformers: [Imputer(strategy: .mean), StandardScaler()],
    estimator: LinearSVC(C: 1.0)
)
try await pipeline.fit(features: X_train, targets: y_train)

let packageURL = URL(fileURLWithPath: "/tmp/Pipeline.mlpackage")
try await pipeline.writeMLPackage(
    to: packageURL,
    featureNames: ["f1", "f2"],
    outputName: "label"
)
```

## 3. AutoML (`AutoMLFittedModel`)

`AutoMLFittedModel` conforms to ``CoreMLExportable``, delegating directly to the winning estimator selected during cross-validation so you can deploy the refitted winner to Core ML without unwrapping it manually:

```swift
import CoreML
import SwiftML
import SwiftOptimize

let automl = AutoML(timeBudgetSeconds: 15, taskType: .regression, nFolds: 3)
_ = try await automl.fit(features: X_train, targets: y_train)
let winner = try await automl.refitBestModel(features: X_train, targets: y_train)

let automlCompiledURL = URL(fileURLWithPath: "/tmp/AutoMLWinner.mlmodelc")
try await winner.exportCompiledCoreML(
    to: automlCompiledURL,
    featureNames: ["f1", "f2"],
    outputName: "prediction"
)
```

## 4. Object Detection with `SwiftVision` (`YOLOXDetector`)

In `SwiftVision`, `YOLOXDetector` (Apache-2.0 / MIT, without AGPL dependencies) exports its trained or pre-trained network to `.mlmodel`, `.mlpackage`, or compiled `.mlmodelc` for on-device camera and image pipelines:

<!-- docc-snippet-setup
import SwiftVision
let detector = try YOLOXDetector(size: .nano, weightsURL: URL(fileURLWithPath: "yolox_nano.safetensors"))
-->
```swift
// Standalone .mlmodel, .mlpackage bundle, or one-step compiled .mlmodelc
try detector.exportCoreML(to: URL(fileURLWithPath: "/tmp/YOLOXNano.mlmodel"), input: .image)
try detector.writeMLPackage(to: URL(fileURLWithPath: "/tmp/YOLOXNano.mlpackage"), input: .image)
let yoloxCompiled = try await detector.exportCompiledCoreML(
    to: URL(fileURLWithPath: "/tmp/YOLOXNano.mlmodelc"),
    input: .image
)
```

## Platform & Compute Unit Notes

- **macOS, iOS, iPadOS, and visionOS**: All exported `specificationVersion = 4` models compile and run on Apple platforms through `CoreML`.
- **Compute unit routing**: `GLMRegressor`, `GLMClassifier`, `TreeEnsembleClassifier`, and `TreeEnsembleRegressor` run on the CPU; `NeuralNetwork` models (`MLPClassifier`, `MLPRegressor`, `YOLOXDetector`) are eligible for Apple Neural Engine, GPU, and CPU scheduling via `MLModelConfiguration.computeUnits`.
- **Secondary ONNX interchange**: When deploying outside Apple platforms, use ``ONNXExporter`` for linear models or `YOLOXDetector.exportONNX(to:)` for YOLOX object detection.

## Topics

### Core ML Export API
- ``CoreMLExportable``
- ``CoreMLExporter``
- ``CoreMLPredictor``
- ``ONNXExporter``
