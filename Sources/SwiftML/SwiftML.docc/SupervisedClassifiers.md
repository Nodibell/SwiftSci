# Supervised Classification Models

Train classification models using LogisticRegression, DecisionTreeClassifier, RandomForestClassifier, and MLPClassifier.

## Overview

`SwiftML` provides production-ready classification estimators with parallel training and evaluation.

### 1. Random Forest Classifier

<!-- docc-snippet-article-setup
let X_train: [[Double]] = [[0.0, 1.0], [1.0, 0.0], [0.2, 0.9], [0.9, 0.1], [0.1, 0.7], [0.8, 0.3]]
let y_train: [Double] = [0, 1, 0, 1, 0, 1]
let X_test: [[Double]] = [[0.15, 0.85], [0.85, 0.2]]
-->
```swift
import SwiftML

let rf = RandomForestClassifier(nEstimators: 100, maxDepth: 10)
try await rf.fit(features: X_train, targets: y_train)

let predictions = try await rf.predict(features: X_test)
let probabilities = try await rf.predictProbability(features: X_test)
```

### 2. LinearSVC / Support Vector Classifier

`LinearSVC` is a binary classifier that uses L2-regularized Hinge loss. With the default `.auto` device it trains on the CPU below 50,000 input cells and on the GPU through MLX above that. Targets greater than `0.5` are the positive class; multiclass targets are accepted without an error but collapsed to two classes, so use `LinearSVCOneVsRest` or `OneVsRestClassifier` for more than two classes:

```swift
import SwiftML

// Binary SVC
let svc = LinearSVC(C: 1.0, device: .auto)
try await svc.fit(features: X_train, targets: y_train)
let predictions = try await svc.predict(features: X_test)

// Multi-class (One-Vs-Rest)
let ovrSVC = LinearSVCOneVsRest(numClasses: 5)
try await ovrSVC.fit(features: X_train, targets: y_train)
let multiPredictions = try await ovrSVC.predict(features: X_test)
```

### 3. Multi-Layer Perceptron (MLP)

```swift
let mlp = MLPClassifier(hiddenLayerSizes: [64, 32], activation: .relu, maxIter: 200)
try await mlp.fit(features: X_train, targets: y_train)
```

### 4. Binary Core ML Export

Fitted classifiers conforming to ``CoreMLExportable`` can be exported directly to `.mlmodel`:

<!-- docc-snippet-setup
let rf = RandomForestClassifier(nEstimators: 10, maxDepth: 4)
try await rf.fit(features: X_train, targets: y_train)
-->
```swift
let exportURL = URL(fileURLWithPath: "Classifier.mlmodel")
try await rf.writeCoreML(
    to: exportURL,
    featureNames: ["feature_1", "feature_2"],
    outputName: "label"
)
```

For full details, see <doc:MLOpsExport>.
