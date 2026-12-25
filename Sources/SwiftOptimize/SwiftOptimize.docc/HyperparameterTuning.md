
# Hyperparameter Tuning & AutoML Engine

Automate model exploration and parameter optimization with `GridSearchCV`, `RandomizedSearchCV`, and the intelligent `AutoML` model selector.

## Overview

Finding the optimal combination of hyperparameters is critical for maximizing generalization accuracy. `SwiftOptimize` provides exhaustive grid search, randomized sampling for high-dimensional parameter spaces, and end-to-end `AutoML` selection across multiple model families.

---

## 1. AutoML — Automated Model Selection

`AutoML` cross-validates a fixed set of baseline architectures (Logistic/Linear Regression, Decision Tree, Random Forest, MLP) and ranks them by the **mean per-fold** score: macro F1 for classification, R² for regression. Classification uses ``StratifiedKFold``; regression uses shuffled ``KFold``. All metrics come from ``EvaluationHarness``.

```swift
import Foundation
import SwiftOptimize
import SwiftML

// 1. Synthetic classification dataset
let N = 120
let D = 4
let X: [[Double]] = (0..<N).map { (i: Int) -> [Double] in
    (0..<D).map { (d: Int) -> Double in
        let base: Double = Double(i * D + d) * 0.05
        return base + sin(Double(i + d))
    }
}
let y = (0..<N).map { i in Double(i % 2) }

// 2. Configure AutoML with 3-fold stratified cross-validation
let autoML = AutoML(
    timeBudgetSeconds: 30,
    taskType: .classification,
    nFolds: 3,
    seed: 42
)

// 3. Run model selection
let report = try await autoML.fit(features: X, targets: y)

print("Best model: \(await autoML.bestModelName ?? "-")")
print("CV macro F1: \(report.metrics["cv_score"]!) ± \(report.metrics["cv_std"]!)")

for entry in await autoML.leaderboard {
    print(entry.displayName, entry.meanScore, entry.foldScores)
}
```

- **Task type:** `.auto` (default) classifies integer targets with ≤ 10 distinct values, treats non-integer or high-cardinality targets as regression, and throws ``AutoMLError/ambiguousTaskType(uniqueValues:sampleCount:)`` in between. Pass `taskType` explicitly in that case.
- **Time budget:** soft. It is checked before each candidate and fold; a running fit is not interrupted, and the first candidate always completes.
- **Search:** `.modelSelection` evaluates fixed baselines; `.gridSearch` and `.randomSearch` tune hyperparameters across model families over typed ``ParameterSpace`` definitions using ``SearchBudget``. To tune a single decision tree directly, use ``GridSearchCV`` or ``RandomizedSearchCV`` below, or use ``HyperparameterSearch`` for arbitrary evaluators.

---

## 2. Exhaustive Grid Search (`GridSearchCV`)

`GridSearchCV` exhaustively tests all combinations of `DecisionTreeClassifier` depth and split criterion with stratified k-fold cross-validation.

<!-- docc-snippet-setup
let X: [[Double]] = (0..<60).map { (i: Int) -> [Double] in [Double(i % 7), sin(Double(i)), Double(i % 3)] }
let y: [Double] = (0..<60).map { Double($0 % 2) }
-->
```swift
import SwiftOptimize
import SwiftML

// Search grid for DecisionTreeClassifier
let gridSearch = GridSearchCV(
    maxDepthValues: [3, 5, 8],
    criterionValues: [.gini, .entropy],
    nSplits: 5,
    seed: 42
)

let results = try await gridSearch.search(features: X, targets: y)   // best-first
if let best = results.first {
    print("Optimal Depth: \(best.maxDepth), criterion: \(best.criterion)")
    print("Peak CV Score: \(String(format: "%.4f", best.meanScore))")
}
```

---

## 3. Randomized Search (`RandomizedSearchCV`)

When the grid is large, `RandomizedSearchCV` samples `nIter` random `DecisionTreeClassifier` configurations instead of evaluating every combination.

<!-- docc-snippet-setup
let X: [[Double]] = (0..<60).map { (i: Int) -> [Double] in [Double(i % 7), sin(Double(i)), Double(i % 3)] }
let y: [Double] = (0..<60).map { Double($0 % 2) }
-->
```swift
import SwiftOptimize
import SwiftML

let randomSearch = RandomizedSearchCV(
    maxDepthValues: Array(2...20),
    criterionValues: [.gini, .entropy],
    nIter: 20,
    nSplits: 3,
    seed: 42
)

let sampled = try await randomSearch.search(features: X, targets: y)   // best-first
print("Top Configuration Score: \(sampled.first?.meanScore ?? 0.0)")
```
