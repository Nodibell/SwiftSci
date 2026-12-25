# SwiftSci 4.0.0 — Wave 3 Benchmark Baseline (Apple M4 Pro)

Real, uninstrumented Release-mode measurements executed live on Apple M4 Pro using `SwiftSciBenchmarkWorker --wave3-trial` via `Benchmarks/Tools/bench.py trial wave3`. Each trial runs in an isolated fresh process so `ledger_phys_footprint_peak`, `ru_maxrss`, and `MLX.Memory.peakMemory` belong exclusively to that trial.

## Environment & Provenance

| Field | Value |
|---|---|
| **Base Commit** | `f3dcb2d11a623d195c23b30917c4fc666ce3e6e2` (`release/4.0.0`, PRs `#181`–`#190` merged) |
| **Host CPU** | Apple M4 Pro (12 physical / 12 logical cores, `arm64`) |
| **Unified Memory** | 24.0 GB |
| **OS** | macOS 27.3.1 |
| **Build Mode** | Uninstrumented Release via `bench.py build` (`MTL_FAST_MATH=NO`, `MTL_MATH_MODE=SAFE`, `MTL_MATH_FP32_FUNCTIONS=PRECISE`) |
| **Thermal / Power** | `nominal`, `low_power_mode = false` across all 9 trials |
| **Overall Result** | **9 / 9 trials PASSED (`all_passed: true`)** |

### Reproduce Locally

```bash
uv run --project Benchmarks python Benchmarks/Tools/bench.py build
uv run --project Benchmarks python Benchmarks/Tools/bench.py trial wave3 \
  --output Benchmarks/Runs/wave3-m4-pro-4.0.0
```

> **Companion Physical Device Baselines:** Live Release measurements are recorded separately for physical iPhone 15 Pro (`iPhone16,1`, iOS 27.3.1, A17 Pro) in [Benchmarks/RESULTS_4_0_IPHONE_15_PRO.md](RESULTS_4_0_IPHONE_15_PRO.md) and physical iPad Pro 11″ M2 (`iPad14,3`, iPadOS 27.3.1, 120 Hz ProMotion) in [Benchmarks/RESULTS_4_0_IPAD_PRO_M2.md](RESULTS_4_0_IPAD_PRO_M2.md). Physical Apple Vision Pro (`visionOS`, CPU-only path) is not attached to this Mac run and is **not** extrapolated or fabricated here.

---

## 1. Worker Scaling (1 → 12 Concurrent Swift `TaskGroup` Workers)

Workload: 50,000-row `DataFrame` filter → groupBy/agg → sort → `Stats.mean`/`standardDeviation`, 4 tasks per worker (`tasks_total = 4 × workers`), SHA-256 output hash verified against `workers = 1`.

| Workers | Tasks | Wall (ms) | Throughput (ops/s) | Throughput (M rows/s) | Speedup vs 1 | Efficiency | Task p50 (ms) | Task p95 (ms) | Peak Footprint (MB) | Hash Verified |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 4 | 1.80 | 2,224.64 | 111.2 | 1.000× | 100.0% | 0.41 | 0.42 | 9.61 | PASS |
| 2 | 8 | 2.00 | 4,008.02 | 200.4 | 1.802× | 90.1% | 0.42 | 0.46 | 11.72 | PASS |
| 4 | 16 | 2.02 | 7,922.92 | 396.1 | 3.561× | 89.0% | 0.42 | 0.56 | 17.67 | PASS |
| 6 | 24 | 2.18 | 10,985.24 | 549.3 | 4.938× | 82.3% | 0.46 | 0.51 | 23.72 | PASS |
| 8 | 32 | 2.30 | 13,917.83 | 695.9 | 6.256× | 78.2% | 0.48 | 0.57 | 29.06 | PASS |
| 10 | 40 | 2.59 | 15,464.17 | 773.2 | 6.951× | 69.5% | 0.51 | 0.68 | 29.56 | PASS |
| 12 | 48 | 3.22 | 14,901.82 | 745.1 | 6.699× | 55.8% | 0.49 | 0.91 | 33.19 | PASS |

---

## 2. CPU / GPU Crossover & `HardwareRouter.Thresholds.macOS` Validation

`HardwareRouter.Thresholds.macOS`: `linearModels = 100,000`, `linearSVC = 250,000`, `kMeans = 500,000`, `pca = 200,000` cells (`rows × features`).

| Model | Shape (`n × p`) | Cells | Router `.auto` | CPU (ms) | GPU (ms) | GPU Speedup | Max Abs Diff |
|---|---|---:|:---:|---:|---:|---:|---:|
| `LinearRegression` | 500 × 32 | 16,000 | `cpu` | 0.45 | 0.44 | 1.011× | 0.0 |
| `LogisticRegression` | 500 × 32 | 16,000 | `cpu` | 10.34 | 40.52 | 0.255× | 0.0 |
| `LinearSVC` | 500 × 32 | 16,000 | `cpu` | 9.01 | 61.33 | 0.147× | 0.0 |
| `KMeans` | 500 × 32 | 16,000 | `cpu` | 1.77 | 33.15 | 0.053× | 0.0 |
| `PCA` | 500 × 32 | 16,000 | `cpu` | 0.15 | 0.33 | 0.443× | 1.399741* |
| `LogisticRegression` | 2,000 × 32 | 64,000 | `cpu` | 43.85 | 45.50 | 0.964× | 0.0 |
| `LinearSVC` | 2,000 × 32 | 64,000 | `cpu` | 35.27 | 118.93 | 0.297× | 0.0 |
| `KMeans` | 2,000 × 32 | 64,000 | `cpu` | 19.89 | 76.50 | 0.260× | 0.0 |
| `LogisticRegression` | 5,000 × 32 | 160,000 | `gpu` | 123.34 | 71.47 | **1.726×** | 0.0 |
| `LinearSVC` | 5,000 × 32 | 160,000 | `cpu` | 88.41 | 91.13 | 0.970× | 0.0 |
| `KMeans` | 5,000 × 32 | 160,000 | `cpu` | 91.73 | 56.88 | **1.612×** | 0.0 |
| `PCA` | 5,000 × 32 | 160,000 | `cpu` | 0.80 | 0.60 | **1.337×** | 1.330893* |
| `LogisticRegression` | 20,000 × 32 | 640,000 | `gpu` | 563.86 | 210.13 | **2.683×** | 0.0 |
| `LinearSVC` | 20,000 × 32 | 640,000 | `gpu` | 354.51 | 226.04 | **1.568×** | 0.0 |
| `KMeans` | 20,000 × 32 | 640,000 | `gpu` | 493.19 | 93.40 | **5.281×** | 0.0 |
| `PCA` | 20,000 × 32 | 640,000 | `gpu` | 3.05 | 2.37 | **1.285×** | 1.491763* |
| `LinearRegression` | 50,000 × 32 | 1,600,000 | `gpu` | 43.36 | 42.85 | 1.012× | 0.0 |
| `LogisticRegression` | 50,000 × 32 | 1,600,000 | `gpu` | 1,521.29 | 564.26 | **2.696×** | 0.0 |
| `LinearSVC` | 50,000 × 32 | 1,600,000 | `gpu` | 918.90 | 532.32 | **1.726×** | 0.0 |
| `KMeans` | 50,000 × 32 | 1,600,000 | `gpu` | 1,368.29 | 162.68 | **8.411×** | 0.0 |
| `PCA` | 50,000 × 32 | 1,600,000 | `gpu` | 8.52 | 4.31 | **1.980×** | 1.643265* |
| `LogisticRegression` | 5,000 × 128 | 640,000 | `gpu` | 497.27 | 75.55 | **6.582×** | 1e-6 |
| `LinearSVC` | 5,000 × 128 | 640,000 | `gpu` | 350.79 | 119.96 | **2.924×** | 0.0 |
| `KMeans` | 5,000 × 128 | 640,000 | `gpu` | 92.35 | 82.68 | **1.117×** | 0.0 |

*Trial totals:* elapsed `14.358 s`, peak footprint `428.49 MB`, MLX peak `156.27 MB`.
*\*PCA synthetic features are isotropic random Gaussian-like draws with near-degenerate singular values, so CPU/GPU singular vector rotations within near-equal eigenspaces differ in elementwise projection coordinates while spanning the same variance subspace.*

---

## 3. `PagedKVCache` Reclamation Stress

Config: `pageSize = 16`, `numHeads = 8`, `headDim = 64`, `numLayers = 4`, `float16`, 4 concurrent sequences × 6 full create/append/reset churn cycles (`24` sequences created and reset per context length).

| Context | Peak Allocated Pages | Free Pages at End | Reused Pages | Reuse Ratio | Tokens Appended | Tokens/s | Step p50 (ms) | Step p95 (ms) | MLX Peak (MB) | Peak Footprint (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 32 | 32 | 160 | **83.33%** | 3,072 | 225,627 | 0.011 | 0.014 | 0.25 | 77.69 |
| 512 | 128 | 128 | 640 | **83.33%** | 12,288 | 224,682 | 0.010 | 0.011 | 1.00 | 81.92 |
| 1,024 | 256 | 256 | 1,280 | **83.33%** | 24,576 | 190,120 | 0.010 | 0.011 | 2.00 | 91.06 |
| 2,048 | 512 | 512 | 2,560 | **83.33%** | 49,152 | 134,103 | 0.011 | 0.013 | 4.00 | 121.44 |

*Verification:* Across 6 churn cycles, 100% of cycles 2–6 (`5/6 = 83.33%`) were satisfied from the reclaimed free list with **zero unbounded page growth** (`allocated_pages_peak == concurrent_sequences × ceil(context / pageSize)`).

---

## 4. Memory Scaling

| Workload | Scale | Logical Input (MB) | Before (MB) | During (MB) | After Reclaim (MB) | MLX Peak (MB) | Elapsed (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `DataFrame` | 50,000 × 3 | 1.14 | 4.31 | 9.77 | 9.77 | 0.00 | 0.60 |
| `DataFrame` | 250,000 × 3 | 5.72 | 9.77 | 34.14 | 34.14 | 0.00 | 2.98 |
| `DataFrame` | 1,000,000 × 3 | 22.89 | 34.14 | 141.20 | 141.20 | 0.00 | 10.44 |
| `LogisticRegression-GPU` | 5,000 × 32 | 1.22 | 141.22 | 96.99 | 95.95 | 2.93 | 124.15 |
| `LogisticRegression-GPU` | 20,000 × 32 | 4.88 | 95.95 | 108.17 | 106.89 | 8.18 | 214.52 |
| `LogisticRegression-GPU` | 50,000 × 32 | 12.21 | 106.75 | 112.88 | 111.16 | 20.96 | 563.30 |
| `YOLOX-Nano-Forward` | batch 4, 224×224 | 2.30 | 111.16 | 125.39 | 125.14 | 21.32 | 23.09 |
| `YOLOX-Nano-Forward` | batch 4, 320×320 | 4.69 | 125.13 | 165.64 | 165.24 | 57.86 | 15.71 |
| `YOLOX-Nano-Forward` | batch 4, 416×416 | 7.92 | 165.24 | 218.74 | 218.27 | 97.64 | 18.08 |

*Trial totals:* elapsed `0.996 s`, peak footprint `249.99 MB`, MLX peak `97.64 MB`, MLX active after `Memory.clearCache()` = `0.00 MB`.

---

## 5. YOLOX-Nano Training & Inference (`SwiftVision`)

Config: `YOLOX-Nano` (`numClasses = 1`), `320×320`, `batchSize = 8`, `5` epochs (`20` iterations) on 32 synthetic annotated PNG samples, followed by `YOLOXDetector` inference and `ObjectDetectionEvaluator` mAP evaluation.

| Metric | Measured Value |
|---|---:|
| Total Training Time | **1,914.73 ms** (20 iterations) |
| First Step (Metal warmup) | 167.07 ms |
| Steady Step Latency (p50 / p95) | **87.03 ms / 112.22 ms** |
| Steady Training Throughput | **86.77 images/sec** |
| Loss Convergence (`first → last`) | **821.13 → 14.49** (finite, monotonic drop) |
| `YOLOXDetector` Inference Throughput | **375.06 images/sec** (`320×320`, batch 8) |
| Post-5-Epoch Synthetic `mAP@50` / `mAP@50:95` | `0.0000` / `0.0000` *(expected for 20-step scratch init; verifies evaluator end-to-end)* |
| Peak Footprint / MLX Peak | **2,382.38 MB / 1,447.62 MB** |

---

## 6. Concurrent Multi-Lane Inference (`SwiftML` + `SwiftVision` + `SwiftLLM`)

Concurrent callers dispatching across 3 real lanes (`LinearRegression`, `YOLOXDetector` 224×224, `TransformerDecoder` 2-layer MLX forward), 8 requests per caller, with SHA-256 parity check on ML predictions.

| Callers | Total Reqs | Wall (ms) | Aggregate (req/s) | Vision p50 / p95 (ms) | LLM p50 / p95 (ms) | ML p50 (ms) | Parity | Peak Footprint (MB) |
|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| 1 | 8 | 30.90 | 258.89 | 9.52 / 9.52 | 0.98 / 0.98 | <0.01 | PASS | 115.00 |
| 2 | 16 | 45.19 | 354.07 | 9.69 / 10.14 | 4.96 / 5.28 | <0.01 | PASS | 118.17 |
| 4 | 32 | 52.78 | 606.34 | 15.30 / 18.73 | 2.16 / 3.04 | <0.01 | PASS | 120.77 |
| 8 | 64 | 77.30 | **827.94** | 25.21 / 27.61 | 1.07 / 1.47 | <0.01 | PASS | 128.16 |

---

## 7. DataFrame Scaling (10K → 10M Rows)

4-column typed table (`id: Int64`, `group: Int64`, `x: Double`, `y: Double`) with inner `joinSIMD` against a 100-row dimension table, plus Parquet and CSV round-trips.

| Rows | Build (ms) | Filter (ms) | Filter (M rows/s) | GroupBy (ms) | GroupBy (M rows/s) | Sort (ms) | JoinSIMD (ms) | Parquet W / R (ms) | Parquet Size | CSV W / R (ms) | Peak Footprint (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.13 | 0.07 | 136.6 | 0.10 | 101.7 | 0.26 | 0.10 | 1.34 / 1.74 | 111 KB | 1.90 / 0.58 | 7.25 |
| 100,000 | 0.75 | 0.34 | 293.9 | 0.51 | 195.6 | 2.09 | 0.61 | 5.18 / 17.44 | 1.08 MB | 16.61 / 2.73 | 45.02 |
| 1,000,000 | 8.38 | 3.37 | 296.6 | 5.07 | 197.4 | 21.82 | 5.82 | 51.07 / 179.09 | 10.75 MB | 164.42 / 21.75 | 373.92 |
| 10,000,000 | 82.98 | 33.81 | **295.8** | 51.80 | **193.0** | 336.01 | 65.22 | 509.79 / 1,794.35 | 107.44 MB | — *(≤1M)* | 3,102.42 |

---

## 8. `Persistable` Serialization Round-Trips (9 Models across 4 Modules)

| Model | Module | Save (ms) | Load (ms) | Artifact Size | Max Abs Diff | Parity |
|---|---|---:|---:|---:|---:|:---:|
| `LinearRegression` | `SwiftML` | 0.256 | 0.071 | 358 B | 0.0 | PASS |
| `LogisticRegression` | `SwiftML` | 0.147 | 0.034 | 349 B | 0.0 | PASS |
| `RandomForestRegressor` | `SwiftML` | 4.682 | 3.861 | 360,501 B | 0.0 | PASS |
| `HistGradientBoostingClassifier` | `SwiftML` | 1.555 | 1.463 | 166,524 B | 0.0 | PASS |
| `KMeans` | `SwiftCluster` | 0.263 | 0.050 | 2,109 B | 0.0 | PASS |
| `PCA` | `SwiftCluster` | 0.377 | 0.059 | 1,927 B | 0.0 | PASS |
| `ETSModel` | `SwiftForecast` | 0.285 | 0.115 | 9,516 B | 0.0 | PASS |
| `KalmanFilter` | `SwiftForecast` | 0.190 | 0.032 | 178 B | 0.0 | PASS |
| `YOLOXDetector-Nano` | `SwiftVision` | 25.395 | 17.973 | 3,718,792 B | 0.0 | PASS |

*Trial totals:* elapsed `0.102 s`, peak footprint `107.49 MB`, **9/9 bit-identical (`max_abs_diff == 0.0`)**.

---

## 9. Visualization (`SwiftVisualization` — LTTB, Pure-Swift SVG, Offscreen SwiftUI PNG)

800×480 @ 2× scale after one-time `ImageRenderer` warmup.

| Points | LTTB Downsample (ms) | SVG Render (ms) | SVG Size | SwiftUI PNG Render (ms) | PNG Size | Implied FPS | Peak Footprint (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 0.006 | 0.348 | 6.7 KB | 11.399 | 68.6 KB | 87.7 | 158.58 |
| 1,000 | 0.006 | 1.483 | 19.3 KB | 10.693 | 84.9 KB | **93.5** | 164.63 |
| 10,000 | 0.034 | 1.409 | 19.2 KB | 12.073 | 221.2 KB | **82.6** | 170.55 |
| 100,000 | 0.334 | 1.342 | 19.2 KB | 15.886 | 532.5 KB | **61.7** | 178.38 |
