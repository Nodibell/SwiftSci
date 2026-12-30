# SwiftSci 4.1.0 — Local Adaptive Learning Benchmark Baseline (Apple M4 Pro)

Real, uninstrumented Release-mode measurements executed on Apple M4 Pro using [`Benchmarks/AdaptiveLearning`](AdaptiveLearning/Package.swift) (CPU-only `traits: []`, matching the pure-Swift / Accelerate baseline of all SwiftSci `4.1.0` online algorithms). Each row runs 1 warmup iteration followed by 5 timed iterations using `ContinuousClock`.

## Environment & Provenance

| Field | Value |
|---|---|
| **Release Commit** | `caed3885006e1b4db290577b014a4b461ba345c9` (`v4.1.0` / `main`) |
| **Host CPU** | Apple M4 Pro (`arm64`, 12 cores) |
| **Unified Memory** | 24.0 GB (`25,769,803,776` bytes) |
| **OS** | macOS 27.3.1 (`26C91`) |
| **Toolchain** | Apple Swift version 6.4.4 (`swiftlang-6.4.4.3.6 clang-2100.5.3.3`) |
| **Build Mode** | Release (`-c release`, `traits: []` CPU-only) |

### Reproduce Locally

```bash
swift run -c release --package-path Benchmarks/AdaptiveLearning AdaptiveBench
```

---

## 1. Per-Observation Throughput & Latency

| Benchmark | Iterations | Median (µs/op) | p95 (µs/op) | Throughput (ops/s) |
|---|---:|---:|---:|---:|
| `OnlineStandardScaler (d=8, update+transform)` | 10,000 | 0.18 | 0.26 | 5,640,823 |
| `RecursiveLeastSquares (d=8, lambda=0.88, ridge)` | 10,000 | 3.78 | 3.82 | 264,745 |
| `RecursiveLeastSquares (d=8, lambda=1.0, fast)` | 10,000 | 1.25 | 1.27 | 803,207 |
| `OnlineLinearModel (d=8, logistic SGD)` | 10,000 | 0.12 | 0.12 | 8,413,677 |
| `OnlineLinearModel (d=8, hinge PA-II)`¹ | 10,000 | 0.04 | 0.04 | 27,579,892 |
| `HoeffdingTreeClassifier (d=8, 3 classes)` | 5,000 | 0.29 | 0.30 | 3,414,232 |
| `OnlineKalmanFilter (state=4, obs=2)` | 5,000 | 2.19 | 2.21 | 455,995 |
| `ADWINDetector (update, delta=0.002)` | 50,000 | 0.17 | 0.18 | 5,797,017 |
| `PageHinkleyDetector (update)` | 50,000 | 0.01 | 0.01 | 115,107,914 |
| `PrequentialEvaluator (classification, win=200)` | 50,000 | 3.31 | 3.67 | 302,311 |
| `AdaptiveClassificationWorkflow (Hoeffding+ADWIN)` | 5,000 | 10.11 | 10.36 | 98,906 |
| `AdaptiveRegressionWorkflow (Scaler+RLS+ADWIN)` | 5,000 | 4.58 | 4.62 | 218,337 |
| `StreamingAnomalyWorkflow (Scaler+PageHinkley)` | 5,000 | 0.22 | 0.23 | 4,556,328 |
| `AdaptationSession<AdaptiveRegression> (actor update)`² | 2,000 | 13.55 | 13.77 | 73,795 |

> ¹ `hinge PA-II` skips parameter updates once the margin constraint is satisfied on separable synthetic observations.  
> ² Includes Swift actor isolation hop on every `update` plus `predict` every 10th observation.

---

## 2. `AdaptationSession` Atomic Persistence (`OnlineModelStateEnvelope`)

Measured over 5 atomic `flush()` + fresh reload cycles of `AdaptationSession<AdaptiveRegressionWorkflow>` after 2,000 observations (`d = 8`):

| Operation | Median | Value |
|---|---:|---:|
| Atomic checkpoint `flush()` | `0.018 ms` | `SecurityScopedFileAccess` atomic JSON write |
| Fresh instance `load()` | `0.230 ms` | Full schema, finiteness & SPD covariance validation |
| Checkpoint size | `13,084 bytes` | Sorted JSON envelope (`≈ 12.8 KB`) |

---

## 3. On-Device Real-World Telemetry (`AetherDrift`, iPhone 15 Pro)

During pre-release dogfooding on a physical **iPhone 15 Pro** (`AetherDrift` SpriteKit game, `v4.1.0` PR `#202`), unregularized `(1/lambda)` exponential forgetting in `RecursiveLeastSquares` hit covariance wind-up (`1.155 × 10¹² > 1e12` at tick #162 under `λ = 0.84, reg = 0.4`). Replacing it with exact **discounted-ridge exponential forgetting** via lower-triangular Cholesky solve of `M = λI + (1 − λ)αP` bounded `P_t ⪯ (1/α)I` for all `t ≥ 0`:

- **5 consecutive live runs (`744/744` observations, `0` failures)**
- **Bounded covariance after 744 ticks:** `P_diag = [0.323, 0.533, 2.119, 0.215, 0.704]` (`≤ 2.5`)
- **Live prequential lane accuracy:** `73.3% → 74.8% → 66.1% (8 feints) → 71.9% (1 ADWIN drift) → 81.0%` peak (`192/237`)
