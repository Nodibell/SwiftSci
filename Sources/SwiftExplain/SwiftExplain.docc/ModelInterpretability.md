# Model Interpretability & XAI Guide

Understand black-box machine learning predictions using `TreeSHAP`, `KernelSHAP`, `LIMEExplainer`, `PermutationImportance`, and `PartialDependencePlot`.

## Overview

Explainable Artificial Intelligence (XAI) bridges the gap between predictive accuracy and decision transparency. `SwiftExplain` provides exact Shapley mathematical decomposition for tree-based models, local linear surrogate modeling with LIME, and model-agnostic permutation metrics.

---

## 📊 Explainability Methods Comparison

| Method | Supported Models | Algorithmic Complexity | Scope | Recommendation |
| :--- | :--- | :--- | :--- | :--- |
| **`TreeSHAP`** | `DecisionTreeClassifier`, `DecisionTreeRegressor`, `RandomForestClassifier`, `RandomForestRegressor`, `GradientBoostedTreesRegressor` | `O(T · L · D²)` exact (any `K`) | Local & Global | **Exact path-dependent Shapley values for any number of split features** using `.empiricalCover` (default since 3.16.2, equal to `shap`) or `.uniformLeaf` leaf weights; supports GBDT additive explanations and per-class probability decomposition. |
| **`KernelSHAP`** | Any black-box model (MLP, SVM, Ensembles) | `O(S · D²)` | Local | Universal Shapley attribution using weighted coalition sampling. |
| **`LIME`** | Any black-box model (MLP, Vision, NLP) | `O(S · D)` | Local | **Fast local surrogate.** Fits an interpretable weighted linear model around perturbations. |
| **`PermutationImportance`** | Any model | `O(D · N)` | Global | Fast global feature ranking by measuring validation loss degradation upon feature column shuffling. |
| **`PartialDependencePlot`** | Any model | `O(G · N)` | Global | Visualizes marginal effect of 1 or 2 features across an evaluation grid. |

---

## 1. Path-Dependent TreeSHAP for Trees, Forests & GBDTs

`TreeSHAP` evaluates path-dependent conditional expectations over each tree's leaves using either ``TreeNodeWeighting/empiricalCover`` (the default since 3.16.2: leaf weight `FlatTreeNode.cover`, as `shap` does, with automatic fallback to `1.0` when decoding legacy `<= 3.13.3` serialized models) or ``TreeNodeWeighting/uniformLeaf`` (leaf weight `1.0`, the earlier default). Since `3.15.0`, every finite tree is solved exactly with Lundberg's polynomial path-tracking recursion (`extend`/`unwind`) in `O(L · D²)` per tree, where `L` is the leaf count and `D` the maximum depth, regardless of the number `K` of distinct split features. There is no `2^K` coalition enumeration and no Monte Carlo sampling, so results are deterministic. `TreeSHAP.maxExactFeatures`, `TreeSHAP.approximationSamples`, and `permutationSeed` no longer affect results; they are deprecated since 3.17.0 and removed in 4.0, so create explainers with `TreeSHAP(weighting:)`; `isExact(tree:numFeatures:)` returns `true` for every non-empty tree. Ensemble and batch evaluations check `Task.isCancelled` cooperatively.

> Important: For trees that split on more than 12 distinct features, `3.14.0` returned seeded Monte Carlo approximations; `3.15.0` returns exact values, so attributions for such trees differ from `3.14.0` output.

Model-specific entry points:

- **GBDT (`GradientBoostedTreesRegressor`)**: `explainDetailed(gbdt:instance:)`, `explain(gbdt:instance:)`, and `explainBatch(gbdt:instances:)` apply `initialPrediction + learningRate * sum_m T_m(x)` with per-tree Shapley attributions scaled by `learningRate`.
- **Per-Class Classification (`DecisionTreeClassifier`, `RandomForestClassifier`)**: `explainClassDetailed`, `explainAllClassesDetailed`, and `explainBatchClass` decompose calibrated `predictProbability` outputs (supporting `ForestProbabilityMode.hardVote` and `ForestProbabilityMode.softLeafDistribution`), while `explain(decisionTree:)` and `explain(randomForest:)` preserve scalar `FlatTreeNode.value` compatibility. `DecisionTreeClassifier.prune(alpha:)` preserves both empirical `classDistribution` and `cover` on collapsed leaves.

```swift
import Foundation
import SwiftML
import SwiftExplain

// 1. Train a Random Forest Classifier
let X = [[1.0, 2.0], [2.0, 1.0], [5.0, 4.0], [6.0, 5.0]]
let y: [Double] = [0, 0, 1, 1]

let forest = RandomForestClassifier(nEstimators: 10, maxDepth: 4)
try await forest.fit(features: X, targets: y)

// 2. Explain prediction on a target instance
let treeSHAP = TreeSHAP()
let instance = [5.5, 4.2]

let shapValues = await treeSHAP.explain(randomForest: forest, instance: instance)

print("=== TreeSHAP Feature Attributions ===")
for (featureIdx, attribution) in shapValues.enumerated() {
    print("Feature \(featureIdx): Contribution = \(String(format: "%+.4f", attribution))")
}
```

---

## 2. Local Interpretable Model-agnostic Explanations (`LIME`)

`LIMEExplainer` perturbs the neighborhood of a target sample using Box-Muller Gaussian noise, weights samples by an exponential distance kernel, and fits a weighted Ridge regression surrogate model:

```swift
import SwiftExplain
import SwiftML

// Black-box model closure
let modelClosure: @Sendable ([Double]) async -> Double = { x in
    // Non-linear complex interaction
    return 3.0 * x[0] + sin(x[1] * 2.0) - 1.5 * x[2] * x[2] + 4.0
}

let instance = [1.5, 0.8, -0.4]

let lime = LIMEExplainer(kernelWidth: 0.75, regularization: 0.1)
let explanation = await lime.explain(
    model: modelClosure,
    instance: instance,
    numSamples: 500
)

print("=== LIME Local Surrogate Explanation ===")
print("Local Prediction: \(String(format: "%.4f", explanation.prediction))")
print("Surrogate Intercept: \(String(format: "%.4f", explanation.intercept))")
print("Local Goodness-of-Fit (R²): \(String(format: "%.2f%%", explanation.localR2 * 100))")

for (d, weight) in explanation.featureWeights.enumerated() {
    print("Feature [\(d)] Local Slope: \(String(format: "%+.4f", weight))")
}
```

---

## 3. Global Permutation Feature Importance

Measure global model dependence by quantifying score drop when a single feature column is randomly permuted:

<!-- docc-snippet-setup
let X = [[1.0, 2.0], [2.0, 1.0], [5.0, 4.0], [6.0, 5.0]]
let y = [0, 0, 1, 1]
let forest = RandomForestClassifier(nEstimators: 10, maxDepth: 4)
try await forest.fit(features: X, targets: y.map(Double.init))
-->
```swift
import SwiftExplain

let perm = PermutationImportance()
let importances = try await perm.computeImportance(
    features: X,
    targets: y.map(Double.init)
) { matrix in
    try await forest.predict(features: matrix).map(Double.init)
}

print("=== Global Feature Importance Ranking ===")
for (feat, score) in importances.sorted(by: { $0.value > $1.value }) {
    print("\(feat): Importance Score = \(String(format: "%.4f", score))")
}
```
