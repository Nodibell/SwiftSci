---
title: SwiftSci 4.1.0 Engineering Handbook
subtitle: Local Adaptive Learning, AutoML, Apache-2.0 YOLOX vision, and on-device AI on Apple Silicon (OS 26)
lang: en
---

The API baseline is [SwiftSci v4.1.0](https://github.com/Nodibell/SwiftSci/tree/v4.1.0) (tag `v4.1.0`, merge commit `caed3885006e1b4db290577b014a4b461ba345c9`). Strictly additive minor release on top of `v4.0.0` with **zero breaking changes**.

# Install and select modules

Use `macOS 26`, `iOS 26` / `iPadOS 26`, or `visionOS 26` (CPU-only) and Swift 6.3 or later (`swift-tools-version: 6.3`). All `4.1.0` Local Adaptive Learning algorithms run purely on CPU (`Accelerate` / pure Swift) and work identically with or without the `MLX` package trait:

```swift
.package(url: "https://github.com/Nodibell/SwiftSci.git", exact: "4.1.0")
```

DocC coverage is **`100.00%` (`3,762/3,762` matched declarations documented)** with zero unresolved placeholders. See the [online API reference](https://nodibell.github.io/SwiftSci/).

# What is new in 4.1.0 — Local Adaptive Learning

| Module | New Public APIs |
|---|---|
| `SwiftDataFrame` | `IncrementalFittable` protocol, `OnlineModelStateEnvelope` (versioned atomic JSON persistence) |
| `SwiftPreprocessing` | `OnlineStandardScaler` (Welford/Chan streaming moments, zero-drift `update`/`transform`) |
| `SwiftML` | `RecursiveLeastSquares` (discounted-ridge exponential forgetting via Cholesky solve, `P_t ⪯ (1/α)I`), `OnlineLinearModel` (SGD, PA-I, PA-II), `HoeffdingTreeClassifier`, `ADWINDetector`, `PageHinkleyDetector`, `DriftAwareLearner`, `DriftPolicy`, `DriftStatus` |
| `SwiftForecast` | `OnlineKalmanFilter` (incremental step-wise filtering with SPD/symmetry restore checks) |
| `SwiftOptimize` | `PrequentialEvaluator` & `PrequentialMetrics` (strict test-then-train rolling evaluation) |
| `SwiftWorkflow` | `AdaptationSession` actor (debounced atomic checkpointing & `maxStateBytes` cap), `AdaptiveClassificationWorkflow`, `AdaptiveRegressionWorkflow`, `StreamingAnomalyWorkflow` |

## Quick Example — Drift-Aware Streaming Regression

```swift
import SwiftDataFrame
import SwiftML
import SwiftWorkflow

let url = URL.temporaryDirectory.appendingPathComponent("adaptive_session.json")
let cfg = try AdaptationSessionConfiguration(autosaveEveryUpdates: 50, autosaveDebounceSeconds: 15.0)
let session = try await AdaptationSession<AdaptiveRegressionWorkflow>(
    checkpointURL: url,
    configuration: cfg,
    defaultModel: { try! AdaptiveRegressionWorkflow(forgettingFactor: 0.90, regularization: 0.5) }
)

let obs = OnlineRegressionObservation(features: [1.0, -0.5, 0.25], target: 2.3)
try await session.update(obs)
let pred = try await session.predict { try $0.predict([1.0, -0.5, 0.25]) }
try await session.flush()
```

# Benchmarks & Field Validation (`4.1.0`)

Measured in Release (`traits: []`, CPU-only) on **Apple M4 Pro** (`macOS 27.3.1`, Swift `6.4.4`, full tables in [`PERFORMANCE/4.1.0.md`](../PERFORMANCE/4.1.0.md) and [`Benchmarks/RESULTS_4_1_ADAPTIVE_M4_PRO.md`](../Benchmarks/RESULTS_4_1_ADAPTIVE_M4_PRO.md)):

- `OnlineStandardScaler` (`d=8`): **`0.18 µs/op`** (`5.64M ops/s`)
- `RecursiveLeastSquares` (`d=8`, `λ=0.88` discounted-ridge): **`3.78 µs/op`** (`264k ops/s`); `λ=1.0` fast path: **`1.25 µs/op`** (`803k ops/s`)
- `OnlineLinearModel` (`d=8`, logistic SGD): **`0.12 µs/op`** (`8.41M ops/s`)
- `HoeffdingTreeClassifier` (`d=8`, 3 classes): **`0.29 µs/op`** (`3.41M ops/s`)
- `ADWINDetector`: **`0.17 µs/op`** (`5.80M ops/s`); `PageHinkleyDetector`: **`0.01 µs/op`** (`115.1M ops/s`)
- `AdaptiveRegressionWorkflow` (`Scaler+RLS+ADWIN`): **`4.58 µs/op`** (`218k ops/s`)
- `AdaptationSession` atomic `flush()` **`0.018 ms`** / `load()` **`0.230 ms`** (`13,084 bytes`)
- Live iPhone 15 Pro (`AetherDrift`) dogfooding: **744/744 observations**, bounded covariance (`P_diag ≤ 2.12`), **`81.0%` peak live accuracy**.

Batch engine baselines (`6/6` AC `production-default` campaigns, `10,300` samples, `39/39` scientific suite, `A-022` parity `PARTIAL`) carry forward unchanged from [`Handbook-4.0.0.md`](Handbook-4.0.0.md).

# Downloadable editions

- **Handbook PDF & EPUB (`4.1.0`):** hosted in [`docs/downloads/`](https://github.com/Nodibell/SwiftSci/tree/main/docs/downloads) and attached to [Release v4.1.0](https://github.com/Nodibell/SwiftSci/releases/tag/v4.1.0).
- **Cookbook PDF & EPUB (`4.1.0`):** attached to [Release v4.1.0](https://github.com/Nodibell/SwiftSci/releases/tag/v4.1.0).
