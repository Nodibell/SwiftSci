# Hyperparameter Tuning with Grid & Random Search

Optimize machine learning model architectures using cross-validated search strategies.

## Overview

Finding optimal hyperparameters is crucial for maximizing predictive performance. `SwiftOptimize` provides parallelized **Grid Search** and **Random Search** cross-validation engines. Both currently tune `DecisionTreeClassifier` only, over `maxDepth` and the split `criterion`, scoring each combination with stratified k-fold cross-validation. For model-family selection use ``AutoML``; for other estimators, loop over candidates with ``KFold``.

## 1. Grid Search Cross-Validation

```swift
import SwiftOptimize
import SwiftML

let search = GridSearchCV(
    maxDepthValues: [4, 8, 12],
    criterionValues: [.gini, .entropy],
    nSplits: 5,
    seed: 42
)

// Results are sorted best-first
let results = try await search.search(features: X_train, targets: y_train)
if let best = results.first {
    print("Best Parameters: maxDepth=\(best.maxDepth), criterion=\(best.criterion)")
    print("Best CV Score: \(best.meanScore) ± \(best.stdScore)")
}
```

## Topics

### Optimization Types
- ``GridSearchCV``
- ``RandomizedSearchCV``
- ``KFold``
