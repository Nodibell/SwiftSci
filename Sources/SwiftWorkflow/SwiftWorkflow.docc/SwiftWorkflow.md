# ``SwiftWorkflow``

@Metadata {
    @Available(macOS, introduced: "26.0")
    @Available(iOS, introduced: "26.0")
    @Available(iPadOS, introduced: "26.0")
    @Available(visionOS, introduced: "26.0")
}

Production Machine Learning Pipelines, Preprocessing Composition, and Artifact Serialization.

## Overview

`SwiftWorkflow` provides immutable, production-grade pipelines that compose missing-value imputation, feature scaling, dimensionality reduction, and classification into single deployable units.

### Key Capabilities

- **Fitted End-to-End Pipeline**: `PCAClassificationWorkflow` integrating mean imputation, standard scaling, SVD-based PCA projection, and binary logistic regression.
- **Strict Row Provenance**: `Predictions` preserving `sourceRowIndices` directly from the input `PreparedSupervisedBatch` or `PreparedNumericBatch` across non-contiguous batch selections.
- **Training-Only Fitting**: Fitted state is computed solely on the designated training batch, preventing data leakage from test or validation sets.
- **Atomic JSON Serialization**: Lightweight, versioned JSON serialization (`save(to:)`, `load(from:)`) enabling cross-process persistence and cold-start inference without retaining raw datasets.

### Example Usage

<!-- docc-snippet-setup
let rawDF = try DataFrame(columns: [
    TypedColumn<Double>(name: "signal", values: [-2, -1, 1, 2, -1.5, 1.5]),
    TypedColumn<Double>(name: "companion", values: [-1, -0.5, 0.5, 1, -0.7, 0.8]),
    TypedColumn<Double>(name: "noise", values: [0.1, -0.2, 0.05, 0.3, -0.1, 0.2]),
    TypedColumn<Double>(name: "target", values: [0, 0, 1, 1, 0, 1])])
-->
```swift
import Foundation
import SwiftDataFrame
import SwiftWorkflow

// 1. Prepare supervised numeric batch
let batch = try rawDF.prepareNumericBatch(["signal", "companion", "noise", "target"])
let supervised = try PreparedSupervisedBatch(batch, targetColumn: "target")

// 2. Train workflow strictly on training partition
let trainingBatch = try supervised.selectingRows([0, 1, 2, 4, 5])
let heldOutBatch = try supervised.selectingRows([3])
let workflow = try await PCAClassificationWorkflow.train(
    training: trainingBatch,
    components: 2,
    learningRate: 0.125,
    epochs: 64
)

// 3. Atomically persist to disk
let fileURL = URL(fileURLWithPath: "model.json")
try workflow.save(to: fileURL)

// 4. Reload and predict with zero test leakage
let loadedWorkflow = try PCAClassificationWorkflow.load(from: fileURL)
let predictions = try await loadedWorkflow.predict(heldOutBatch.features)
```

## Topics

### Workflows
- ``PCAClassificationWorkflow``
- ``AdaptiveRegressionWorkflow``
- ``AdaptiveClassificationWorkflow``
- ``AdaptiveClassifierBackend``
- ``StreamingAnomalyWorkflow``

### Adaptive Sessions
- ``AdaptationSession``
- ``AdaptationSessionConfiguration``

### Persistence and export
- ``PipelineArtifact``
- <doc:PipelinePersistenceAndCoreML>

### Model selection
- ``PipelineCrossValidation``
- ``PipelineCandidate``

### Articles
- <doc:WorkflowPersistence>
- <doc:LeakageSafeModelSelection>

