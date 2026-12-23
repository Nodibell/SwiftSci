# ``SwiftML``

@Metadata {
    @Available(macOS, introduced: "26.0")
    @Available(iOS, introduced: "26.0")
    @Available(iPadOS, introduced: "26.0")
    @Available(visionOS, introduced: "26.0")
}

Supervised Machine Learning Estimators & Neural Networks.

## Overview

`SwiftML` features production-ready supervised learning algorithms, analytical OLS solvers, pre-sorted decision trees, and multi-layer perceptrons.

### Key Capabilities

- **Linear Models**: `LinearRegression` (LAPACK OLS, falling back to gradient descent) and binary `LogisticRegression` with CPU or MLX GPU gradient descent.
- **Support Vector Machines**: binary `LinearSVC` (L2-regularized Hinge loss SVM) with CPU and MLX GPU backends.

> Important: `LogisticRegression` and `LinearSVC` are binary classifiers. They accept multiclass targets without an error but do not model them: `LinearSVC` treats every target above `0.5` as positive, and `LogisticRegression` needs targets in `[0, 1]`. Wrap them in `OneVsRestClassifier` (or use `LinearSVCOneVsRest`) for more than two classes.
- **Multi-Class Support**: `OneVsRestClassifier` and `LinearSVCOneVsRest` multi-class reduction wrappers.
- **Tree Ensembles**: Pre-sorted `DecisionTreeClassifier` / `DecisionTreeRegressor`, `RandomForestClassifier` / `RandomForestRegressor`, `GradientBoostedTreesRegressor` (squared, absolute and quantile loss), and `HistGradientBoostingClassifier` / `HistGradientBoostingRegressor`.
- **Class probabilities**: `predictProbability` columns follow each model's sorted class labels, so a column index equals the class label only when the labels are `0…K-1`.
- **Deep Learning**: `MLPClassifier` and `MLPRegressor` with BLAS `cblas_dgemm` matrix multiplication and Adam optimizer.
- **Model Export**: ``CoreMLExporter`` producing loadable binary `.mlmodel` files (via ``CoreMLExportable`` protocol) and ``ONNXExporter`` producing standard binary `.onnx` files.

### Example Usage

<!-- docc-snippet-article-setup
let X_train: [[Double]] = [[0.0, 1.0], [1.0, 0.0], [0.2, 0.9], [0.9, 0.1], [0.1, 0.7], [0.8, 0.3]]
let y_train: [Double] = [0, 1, 0, 1, 0, 1]
let X_test: [[Double]] = [[0.15, 0.85], [0.85, 0.2]]
-->
```swift
import SwiftML

let rf = try RandomForestClassifier(nEstimators: 100, maxDepth: 8)
try await rf.fit(features: X_train, targets: y_train)
let predictions = try await rf.predict(features: X_test)

// Export to binary Core ML
let exportURL = URL(fileURLWithPath: "RandomForest.mlmodel")
try await rf.writeCoreML(to: exportURL, featureNames: ["f1", "f2"], outputName: "label")
```

## Topics

### Guides & Tutorials
- <doc:SupervisedClassifiers>
- <doc:SupervisedRegressors>
- <doc:PreparedRegression>
- <doc:PreparedClassification>
- <doc:DeployingWithCoreML>
- <doc:CoreMLInference>
- <doc:BoundedInference>
- <doc:EnsembleLearning>
- <doc:HistogramGradientBoosting>
- <doc:EarlyStoppingCallbacks>
- <doc:ReproducibilityAndPRNG>
- <doc:MLOpsExport>

## Reusable CPU prediction

- <doc:ReusableCPUPrediction>
