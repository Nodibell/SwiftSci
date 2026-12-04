# SwiftWorkflow: Composable Supervised Pipelines — Design Proposal

**Status:** Implemented. `3.15.0` shipped `PipelineCrossValidation` (leakage-safe k-fold model selection over `PipelineCandidate` factories, classification and regression, seeded/stratified folds, cancellation, progress). `3.16.0` adds goal 5: persistence of fitted `ClassificationPipeline` / `RegressionPipeline` values in the versioned `PipelineArtifact` format (`TransformerState`, `EstimatorModelState`), and whole-pipeline Core ML export (`PipelineClassifier` / `PipelineRegressor`) for scaler and imputer steps with GLM and tree estimators. Open questions in section 5 were answered for 3.16: classification and regression; `SwiftWorkflow` depends on `SwiftOptimize`; a new versioned format; Core ML export included.
**Scope note:** the earlier plan called this "SwiftWorkflow 2.0". A new major-sounding name inside a 3.x minor release is misleading, and the work is additive, so this document uses "composable pipelines".

## 1. What exists today

| Building block | Module | Notes |
| :--- | :--- | :--- |
| `PCAClassificationWorkflow` | `SwiftWorkflow` | One fixed chain: mean imputation → standardization → PCA → binary logistic regression; `train`, `predict`, `save`. Works on `PreparedSupervisedBatch` / `PreparedNumericBatch`. |
| `Pipeline` | `SwiftPreprocessing` | Ordered `[any PreprocessingTransformer]`; transforms `[[Double]]` and `PreparedNumericBatch`. No estimator stage. |
| `GridSearchCV` | `SwiftOptimize` | **Decision-tree-specific** grid (`maxDepthValues`, `criterionValues`), k-fold CV. Not generic over estimators. |
| `RandomizedSearchCV`, `AutoML`, CV splitters, metrics | `SwiftOptimize` | Model selection utilities, each with its own model coupling. |
| `Estimator`, `ClassifierEstimator`, `RegressorEstimator` | `SwiftML` | Public protocols under the API freeze. |

`SwiftWorkflow` depends on `SwiftDataFrame`, `SwiftPreprocessing`, `SwiftCluster`, `SwiftML`. It does not depend on `SwiftOptimize` or `SwiftForecast`.

## 2. Problem

Users (Saura in particular) rebuild the same glue for every model: fit preprocessing on the training split only, apply it to validation/test, fit an estimator, evaluate, search hyperparameters, persist the fitted chain, and cancel long runs from the UI. `PCAClassificationWorkflow` shows the right guarantees (fit-only-on-training, no refit on save, row-order preservation) but for one hard-coded chain.

## 3. Goals and non-goals

**Goals**
1. Compose an existing `Pipeline` with any existing `ClassifierEstimator` / `RegressorEstimator` without new protocols on the estimator side.
2. Leakage-safe cross-validation: preprocessing refit inside every fold.
3. Generic hyperparameter search over a closure-built candidate list, reusing `SwiftOptimize` splitters and metrics.
4. Cooperative cancellation (`Task.checkCancellation()` between folds/candidates) and a progress callback.
5. Persistence of the fitted chain where every stage already supports persistence; Core ML export where every stage is exportable.

**Non-goals**
- A DAG / graph execution engine. Linear chains cover the reported use cases; a DAG adds scheduling and serialization complexity without a concrete requirement.
- Changing `Pipeline`, `GridSearchCV`, or estimator protocols (API freeze).
- Forecasting pipelines in the first iteration (different data shape and split semantics; revisit with `SwiftForecast` owners).

## 4. Proposed API sketch

```swift
public struct SupervisedPipeline<Model: ClassifierEstimator>: Sendable {
    public init(preprocessing: Pipeline, makeModel: @escaping @Sendable () throws -> Model)
    public func fit(_ training: PreparedSupervisedBatch) async throws -> FittedSupervisedPipeline<Model>
}

public struct FittedSupervisedPipeline<Model: ClassifierEstimator>: Sendable {
    public func predict(_ batch: PreparedNumericBatch) async throws -> [Double]
    public func predictProbability(_ batch: PreparedNumericBatch) async throws -> [[Double]]
}

public struct PipelineSearch<Model: ClassifierEstimator>: Sendable {
    public struct Candidate: Sendable { public let name: String; public let pipeline: SupervisedPipeline<Model> }
    public init(candidates: [Candidate], folds: Int = 5, seed: Int = 42, scoring: @escaping @Sendable ([Double], [Double]) -> Double)
    public func run(_ data: PreparedSupervisedBatch,
                    progress: (@Sendable (_ completed: Int, _ total: Int) -> Void)? = nil) async throws -> [SearchResult]
}
```

A regressor variant mirrors the classifier one. Names are placeholders for review.

## 5. Open questions (need answers before implementation)

1. Which Saura workflows must this cover first (classification only, or regression too)?
2. Should `SwiftWorkflow` take a dependency on `SwiftOptimize` for splitters/metrics, or should those move to a lower module? (Check the dependency graph for cycles first.)
3. Persistence format: extend the existing `PCAClassificationWorkflow` artifact format or define a new versioned one?
4. Is Core ML export of whole pipelines required in the first iteration?

## 6. Acceptance criteria (draft)

- No change to existing public symbols; all additions listed in CHANGELOG.
- Fold-leakage test: a scaler fitted inside CV never sees validation rows (verified with a sentinel-valued fixture).
- Search results identical across runs with the same seed; cancellation stops within one fold.
- Parity: `SupervisedPipeline` with the PCA + logistic stages reproduces `PCAClassificationWorkflow` predictions exactly on its existing fixtures.
- DocC coverage 100%, Cookbook recipe added and verified.
