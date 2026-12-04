# Reproducibility, Determinism & High-Quality PRNG

Ensure bit-exact experimental reproducibility and statistical robustness across ensemble models and clustering estimators.

## Overview

In machine learning workflows, deterministic reproducibility is vital for auditing, hyperparameter tuning, and regression testing. SwiftSci provides:
1. **Xoshiro256++ Generator**: A modern, high-throughput pseudo-random number generator conforming to standard `RandomNumberGenerator` with period $2^{256} - 1$ passing BigCrush.
2. **Seed Parameters**: `randomState: Int?` on ensemble estimators (``RandomForestClassifier``, ``RandomForestRegressor``; `nil` uses seed `42`) and a `seed` on clustering models such as `KMeans` (also readable as `randomState`).
3. **Deterministic Parallel Construction**: Fixed-order tree compilation preserving deterministic tie-breaking even under multi-threaded Swift Concurrency execution (`TaskGroup`).

## 1. Using `randomState` in Random Forests

Pass an integer `randomState` to ensure identical bootstrapping and split selections across runs:

<!-- docc-snippet-article-setup
let X_train: [[Double]] = [[0.0, 1.0], [1.0, 0.0], [0.2, 0.9], [0.9, 0.1], [0.1, 0.7], [0.8, 0.3]]
let y_train: [Double] = [0, 1, 0, 1, 0, 1]
let X_test: [[Double]] = [[0.15, 0.85], [0.85, 0.2]]
-->
```swift
import SwiftML

let rf = try RandomForestClassifier(
    nEstimators: 50,
    maxDepth: 8,
    randomState: 42
)

try await rf.fit(features: X_train, targets: y_train)
let predictions = try await rf.predict(features: X_test)
```

## 2. Low-Level PRNG with `SeededRandom`

`SwiftPreprocessing` provides `SeededRandom`, backed by Xoshiro256++ and SplitMix64 initialization:

```swift
import SwiftPreprocessing

var rng = SeededRandom(seed: 12345)
let randomValue = rng.nextDouble() // in [0, 1)
let randomIndex = rng.nextInt(upperBound: 100)

// Conforms to Swift's standard RandomNumberGenerator
var items = [1, 2, 3, 4, 5]
items.shuffle(using: &rng)
```

## Topics

### Estimators
- ``RandomForestClassifier``
- ``RandomForestRegressor``
