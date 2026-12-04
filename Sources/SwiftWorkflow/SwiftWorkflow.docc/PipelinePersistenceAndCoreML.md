# Saving Fitted Pipelines and Exporting Them to Core ML

Persist a fitted preprocessing-plus-estimator pipeline as a versioned file, and ship the same pipeline as one Core ML model.

## Overview

A `ClassificationPipeline` or `RegressionPipeline` learns state in every step: imputation
statistics, scaling parameters, and the estimator's weights or trees. ``PipelineArtifact`` captures all of it in a
versioned JSON file (`formatVersion` 1), so a restored pipeline predicts exactly like the original without refitting.

- `ClassificationPipeline.save(to:)` and `ClassificationPipeline.load(from:)` cover the common case.
- ``PipelineArtifact`` itself exposes the format: kind, feature names, fitted steps, estimator, and producer.
- Loading checks ``PipelineArtifact/formatVersion`` and the pipeline kind, and throws `SwiftMLError.invalidInput`
  for a file this release cannot read.

### Save and reload a fitted pipeline

<!-- docc-snippet-setup
let trainingRows: [[Double]] = [[0.1, 1.0, 2.0], [0.2, .nan, 2.5], [2.1, -1.0, 0.5], [2.3, -0.5, 0.2], [4.0, 0.0, 3.0], [4.2, 0.5, 3.5]]
let trainingLabels: [Double] = [0, 0, 1, 1, 2, 2]
let newRows: [[Double]] = [[0.15, 0.9, 2.1], [4.1, 0.2, 3.2]]
-->
```swift
import Foundation
import SwiftML
import SwiftPreprocessing
import SwiftWorkflow

let pipeline = ClassificationPipeline(
    transformers: [Imputer(strategy: .median), StandardScaler()],
    estimator: OneVsRestClassifier(numClasses: 3))
try await pipeline.fit(features: trainingRows, targets: trainingLabels)

let url = URL(fileURLWithPath: "pipeline.json")
try await pipeline.save(to: url)

let restored = try ClassificationPipeline.load(from: url)
let labels = try await restored.predict(features: newRows)
```

Saving supports `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `Imputer`, `Normalizer` and nested `Pipeline`
steps, and every SwiftML estimator: logistic regression, `LinearSVC`, decision tree, random forest, histogram
gradient boosting, MLP, one-vs-rest and calibrated classifiers, and linear, tree, random forest, gradient-boosted,
histogram gradient boosting and MLP regressors. Any other step throws `PreprocessingError.unsupportedOperation`
and any other estimator `SwiftMLError.unsupportedOperation`, each naming the type; an unfitted step throws
`PreprocessingError.fitNotCalled` and an unfitted estimator `SwiftMLError.notFitted`. Regression pipelines use the
same calls on `RegressionPipeline`.

### Inspect the artifact

Read the file as a ``PipelineArtifact`` to check what it holds before rebuilding the pipeline:

<!-- docc-snippet-setup
let url = URL(fileURLWithPath: "pipeline.json")
-->
```swift
let artifact = try PipelineArtifact.read(from: url)
print(artifact.kind, artifact.formatVersion, artifact.producer, artifact.steps.count)
let pipeline = try artifact.makeClassificationPipeline()
```

### Export the pipeline to Core ML

Pipelines conform to `CoreMLExportable`. The export is one Core ML `PipelineClassifier` or `PipelineRegressor`:
`Imputer` and `Scaler` stages followed by the estimator. Supported steps are `StandardScaler`, `MinMaxScaler`,
`RobustScaler`, `Imputer` and nested `Pipeline`s of them. Supported estimators are logistic regression,
one-vs-rest, decision tree and random forest classifiers, and linear, tree, random forest and gradient-boosted
regressors. MLP estimators and `Normalizer` steps throw `SwiftMLError.unsupportedOperation`.

<!-- docc-snippet-setup
let pipeline = ClassificationPipeline(transformers: [StandardScaler()], estimator: DecisionTreeClassifier(maxDepth: 4))
try await pipeline.fit(features: [[0, 1], [1, 0], [2, 2], [3, 1]], targets: [0, 0, 1, 1])
-->
```swift
let modelURL = URL(fileURLWithPath: "Pipeline.mlmodel")
try await pipeline.writeCoreML(to: modelURL, featureNames: ["signal", "noise"], outputName: "label")
```

Compiled models match SwiftSci predictions within `1e-6` on continuous inputs. Core ML's `Scaler` multiplies by a
reciprocal of the scale, so an input that lies exactly on a tree split can fall on the other side.

## Topics

### Artifact format
- ``PipelineArtifact``
- ``PipelineArtifact/Kind``
