# Supervised Regression Models

Perform continuous target predictions using LinearRegression (exact OLS), DecisionTreeRegressor, and GradientBoostedTreesRegressor.

## Overview

Optimized regression solvers leveraging LAPACK linear algebra and decision trees.

### 1. Linear Regression (Exact OLS)

<!-- docc-snippet-article-setup
let X_train: [[Double]] = [[0.0, 1.0], [1.0, 0.0], [0.2, 0.9], [0.9, 0.1], [0.1, 0.7], [0.8, 0.3]]
let y_train: [Double] = [0, 1, 0, 1, 0, 1]
let X_test: [[Double]] = [[0.15, 0.85], [0.85, 0.2]]
-->
```swift
import SwiftML

let reg = LinearRegression(device: .auto)
try await reg.fit(features: X_train, targets: y_train)

let (weights, bias) = await reg.getWeightsAndBias()
print("Weights: \(weights ?? []), Bias: \(bias ?? 0.0)")
```

### 2. Gradient Boosted Trees Regressor

```swift
let gbdt = try GradientBoostedTreesRegressor(nEstimators: 50, learningRate: 0.1, maxDepth: 4)
try await gbdt.fit(features: X_train, targets: y_train)
let preds = try await gbdt.predict(features: X_test)
```

### 3. Binary Core ML Export

Fitted regression models conforming to ``CoreMLExportable`` can be exported directly to `.mlmodel`:

<!-- docc-snippet-setup
let reg = LinearRegression(device: .auto)
try await reg.fit(features: X_train, targets: y_train)
-->
```swift
let exportURL = URL(fileURLWithPath: "Regressor.mlmodel")
try await reg.writeCoreML(
    to: exportURL,
    featureNames: ["sqft", "bedrooms"],
    outputName: "price"
)
```

For full details, see <doc:MLOpsExport>.
