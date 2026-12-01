# Permutation Feature Importance & Model Diagnostics

Measure true feature importance by evaluating loss degradation after shuffling feature columns.

## Overview

**Permutation Feature Importance** measures how much a trained model's error increases when a single feature column is randomly shuffled, breaking the relationship between that feature and the target outcome.

> **Importance Metric:** `Importance(f_j) = Loss(X_shuffled(j), y) - Loss(X, y)`

## 1. Computing Permutation Importance

<!-- docc-snippet-setup
let trainedModel = LinearRegression(device: .cpu)
try await trainedModel.fit(features: X_train, targets: y_train)
-->
```swift
import SwiftExplain
import SwiftML

let importance = try await PermutationImportance().computeImportance(
    features: X_val,
    targets: y_val,
    repeats: 10
) { matrix in
    try await trainedModel.predict(features: matrix)
}

for (feature, drop) in importance.sorted(by: { $0.value > $1.value }) {
    print("\(feature): mean score drop = \(drop)")
}
```

## Topics

### Diagnostic Tools
- ``PermutationImportance``
