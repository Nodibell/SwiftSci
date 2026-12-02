# Machine Learning Workflow with SwiftML

End-to-end Machine Learning pipelines using `SwiftML`, `SwiftPreprocessing`, and `SwiftCluster`.

## Overview

`SwiftML` provides vectorized classification, regression, clustering, and neural network algorithms using Apple Accelerate (`vDSP`, `BLAS`, `LAPACK`).

### 1. Preprocessing Data

```swift
import SwiftDataFrame
import SwiftPreprocessing

let features: [[Double]] = (0..<20).map { (i: Int) -> [Double] in [Double(i), Double(i % 4), sin(Double(i))] }
let targets: [Double] = (0..<20).map { Double($0 % 2) }

var scaler = StandardScaler()
let scaledX = try scaler.fitTransform(features)

let split = try trainTestSplit(scaledX, targets, testSize: 0.2, seed: 42)
```

### 2. Training Multi-Layer Perceptron (MLP)

<!-- docc-snippet-setup
let split = try trainTestSplit((0..<20).map { [Double($0), Double($0 % 3), 1.0] }, (0..<20).map { Double($0 % 2) }, testSize: 0.2, seed: 42)
-->
```swift
import SwiftML

let mlp = MLPClassifier(
    hiddenLayerSizes: [64, 32],
    maxIter: 200,
    learningRate: 0.01,
    seed: 42
)

try await mlp.fit(features: split.trainFeatures, targets: split.trainTargets)
let predictions = try await mlp.predict(features: split.testFeatures)
```

### 3. Dimensionality Reduction & Clustering

<!-- docc-snippet-setup
let split = try trainTestSplit((0..<20).map { [Double($0), Double($0 % 3), 1.0] }, (0..<20).map { Double($0 % 2) }, testSize: 0.2, seed: 42)
-->
```swift
import SwiftCluster

let pca = try PCA(nComponents: 2)
let reducedX = try await pca.fitTransform(split.trainFeatures)

let kmeans = try KMeans(nClusters: 3)
try await kmeans.fit(features: reducedX)
let labels = try await kmeans.predict(features: reducedX)
```
