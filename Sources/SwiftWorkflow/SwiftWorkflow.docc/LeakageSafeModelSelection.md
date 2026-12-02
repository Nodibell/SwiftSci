# Leakage-safe model selection

Compare preprocessing-plus-model candidates with k-fold cross-validation that refits every stage on each fold's training rows.

## Overview

``PipelineCrossValidation`` evaluates ``PipelineCandidate`` values on a `PreparedSupervisedBatch`. Each candidate's factory returns a **new, unfitted** model, usually a `ClassificationPipeline` or `RegressionPipeline` that wraps preprocessing transformers and an estimator. For every fold, the factory is called, the model is fit on the training rows only, and the held-out rows are scored, so a scaler or imputer never sees validation data.

- Folds are deterministic for a given `seed`. Classification folds are stratified by label.
- Candidates and folds run sequentially. The task is checked for cancellation before every fit, and the optional `progress` callback reports each completed fold.
- Reports are sorted best-first: highest score for ``ClassificationScore`` and ``RegressionScore/r2``, lowest for ``RegressionScore/rmse`` and ``RegressionScore/mae``. Ties keep the input order.
- Metrics come from `SwiftOptimize.Metrics`.

```swift
import SwiftDataFrame
import SwiftML
import SwiftPreprocessing
import SwiftWorkflow

// Two separable classes on `signal`, plus a `noise` column
let signal: [Double] = (0..<40).map { (i: Int) -> Double in i < 20 ? -2.0 : 2.0 }
let noise: [Double] = (0..<40).map { (i: Int) -> Double in sin(Double(i)) }
let label: [Double] = (0..<40).map { (i: Int) -> Double in i < 20 ? 0 : 1 }
let batch = try PreparedNumericBatch(columnNames: ["signal", "noise", "label"], columns: [signal, noise, label])
let data = try PreparedSupervisedBatch(batch, targetColumn: "label")

let candidates: [PipelineCandidate<any ClassifierEstimator>] = [
    PipelineCandidate(name: "scaled-logistic") {
        ClassificationPipeline(transformers: [StandardScaler()], estimator: LogisticRegression(device: .cpu))
    },
    PipelineCandidate(name: "tree-depth-3") { DecisionTreeClassifier(maxDepth: 3) },
]

let reports = try await PipelineCrossValidation.evaluate(
    classifiers: candidates,
    data: data,
    folds: 5,
    seed: 42,
    scoring: .macroF1
) { progress in
    print("\(progress.completed)/\(progress.total) folds (\(progress.candidate))")
}

for report in reports {
    print("\(report.name): \(report.meanScore) ± \(report.standardDeviation)")
}
```

After choosing a candidate, call its factory once more and fit it on all training data.

Regression works the same way with `PipelineCandidate<any RegressorEstimator>` and
``PipelineCrossValidation/evaluate(regressors:data:folds:seed:scoring:progress:)``.

## Topics

### Model selection
- ``PipelineCrossValidation``
- ``PipelineCandidate``
- ``CandidateReport``
- ``CrossValidationProgress``
- ``ClassificationScore``
- ``RegressionScore``
