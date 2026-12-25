# SwiftSci 4.0.0 — Live On-Device Benchmark Baseline (iPhone 15 Pro)

Real, uninstrumented Release-mode measurements executed live on a physical **iPhone 15 Pro (`iPhone16,1`)** via `Benchmarks/DeviceBench` (`BenchHost.app`, bundle ID `dev.swiftsci.bench.BenchHost`) launched with `xcrun devicectl`. Each mode runs in a fresh isolated app launch so `ledger_phys_footprint_peak`, `os_proc_available_memory`, and `MLX.Memory.peakMemory` belong exclusively to that mode.

Companion baselines: [Benchmarks/RESULTS_4_0_M4_PRO.md](RESULTS_4_0_M4_PRO.md) (Apple M4 Pro macOS) · [Benchmarks/RESULTS_4_0_IPAD_PRO_M2.md](RESULTS_4_0_IPAD_PRO_M2.md) (iPad Pro 11″ M2 iPadOS).

## Environment & Provenance

| Field | Value |
|---|---|
| **Base Commit** | `fa1f36fae79c34a8d17c0350a9c5b129bad986e9` (`release/4.0.0`) |
| **Device** | Physical iPhone 15 Pro (`iPhone16,1`, A17 Pro, `Device(gpu, 0)`) |
| **OS** | iOS 27.3.1 (Build `24C101`) |
| **Physical RAM** | 7,681 MB (~8 GB; ~3,364 MB available to foreground app at launch) |
| **Build Mode** | Release via `xcodebuild` (`MTL_FAST_MATH=NO`, `MTL_MATH_MODE=SAFE`, `MTL_MATH_FP32_FUNCTIONS=PRECISE`) |
| **Power / Thermal** | `lowPower = false`; `thermal = nominal` on modes `a`, `b`, `c-capped`, `f`, `g`, `h`; `nominal → fair` during 60 s sustained mode `e` |
| **Overall Result** | **7 / 7 modes PASSED (`BENCH RESULT DONE`, exit code `0`, zero Jetsam / watchdog kills)** |

### Reproduce on Physical iPhone

```bash
cd Benchmarks/DeviceBench && xcodegen generate
xcodebuild build -project BenchHost.xcodeproj -scheme BenchHost -configuration Release \
  -destination 'id=<device UDID>' -derivedDataPath /tmp/swiftsci-iphone-bench \
  DEVELOPMENT_TEAM=<team ID> -allowProvisioningUpdates \
  MTL_FAST_MATH=NO MTL_MATH_MODE=SAFE MTL_MATH_FP32_FUNCTIONS=PRECISE
xcrun devicectl device install app --device <device UDID> \
  /tmp/swiftsci-iphone-bench/Build/Products/Release-iphoneos/BenchHost.app
# Run each mode (f, g, h, a, b, c-capped, e):
xcrun devicectl device process launch --device <device UDID> --console --terminate-existing \
  dev.swiftsci.bench.BenchHost f
```

---

## 1. CPU / GPU Crossover & `HardwareRouter.Thresholds.iOS` Validation (Mode `a`)

`HardwareRouter.Thresholds.iOS`: `linearModels = 50,000`, `linearSVC = 100,000`, `kMeans = nil` (CPU-only), `pca = 200,000` cells (`rows × features`). During GPU routing, `HardwareRouter` automatically capped MLX buffer cache to **`799 MB`** (`recommendedBufferCacheLimit`).

| Model | Shape (`n × p`) | Cells | Router `.auto` | CPU (ms) | GPU (ms) | GPU Speedup |
|---|---|---:|:---:|---:|---:|---:|
| `LogisticRegression` | 500 × 32 | 16,000 | `cpu` | 17.6 | 56.6 | 0.31× |
| `LinearSVC` | 500 × 32 | 16,000 | `cpu` | 13.6 | 91.3 | 0.15× |
| `KMeans` | 500 × 32 | 16,000 | `cpu` | 2.0 | 65.4 | 0.03× |
| `PCA` | 500 × 32 | 16,000 | `cpu` | 0.2 | 0.8 | 0.25× |
| `LogisticRegression` | 1,000 × 32 | 32,000 | `cpu` | 36.5 | 61.6 | 0.59× |
| `LinearSVC` | 1,000 × 32 | 32,000 | `cpu` | 23.1 | 110.0 | 0.21× |
| `KMeans` | 1,000 × 32 | 32,000 | `cpu` | 4.3 | 101.7 | 0.04× |
| `PCA` | 1,000 × 32 | 32,000 | `cpu` | 0.7 | 1.2 | 0.58× |
| `LogisticRegression` | 5,000 × 32 | 160,000 | `gpu` | 203.9 | 77.2 | **2.64×** |
| `LinearSVC` | 5,000 × 32 | 160,000 | `gpu` | 114.4 | 132.7 | 0.86× |
| `KMeans` | 5,000 × 32 | 160,000 | `cpu` | 65.4 | 535.2 | 0.12× |
| `PCA` | 5,000 × 32 | 160,000 | `cpu` | 6.4 | 2.6 | **2.46×** |
| `LogisticRegression` | 10,000 × 32 | 320,000 | `gpu` | 418.5 | 155.5 | **2.69×** |
| `LinearSVC` | 10,000 × 32 | 320,000 | `gpu` | 225.2 | 155.4 | **1.45×** |
| `KMeans` | 10,000 × 32 | 320,000 | `cpu` | 133.2 | 500.1 | 0.27× |
| `PCA` | 10,000 × 32 | 320,000 | `gpu` | 16.8 | 5.3 | **3.17×** |

*Mode `a` memory:* peak footprint `182 MB`, MLX peak `27 MB`, MLX cache limit lowered to `799 MB`, `available_MB = 3,195 MB`, `thermal = nominal`.

---

## 2. YOLOX-Nano On-Device Training, Inference & Memory Cap (Modes `b` & `c-capped`)

| Mode | Input Size | Batch | Cache Limit | Steady Train Step (median / min / max) | Train Throughput | `YOLOXDetector` Inference | Peak Footprint | MLX Peak | Min Available RAM | Thermal |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|:---:|
| `b 224 8` | 224×224 | 8 | Dynamic (`622 MB` active) | **193 ms** (189–208 ms; first 6,115 ms) | **41.1 img/s** | **250.0 img/s** (128.0 ms / 32 imgs) | 1,146 MB | 721 MB | 2,489 MB | `nominal` |
| `c-capped` | 416×416 | 8 | `841 MB` (¼ free RAM) | **680 ms** (674–706 ms; first 1,340 ms) | **11.8 img/s** | — | 2,730 MB | 2,441 MB | 2,405 MB | `nominal` |

---

## 3. Live `SwiftVisualization` Next to 60 s On-Device Training (Mode `e`)

10 s idle baseline with live `SwiftSciChartView` charts on screen, followed by 60 s of YOLOX-Nano 416×416 (batch 8, capped cache) training updating live step-time and loss charts on `@MainActor`, measured with `CADisplayLink` (`FrameMeter`).

| Phase | Duration | Frames Rendered | Hitches (`dt > 1.5× target`) | Worst Frame (ms) | Training Iterations | Peak Footprint | MLX Peak | Thermal |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| Idle baseline | 10 s | 628 | 5 *(initial view setup)* | 93.9 | — | — | — | `nominal` |
| **Live Training + Charts** | **60 s** | **3,599 (~60 FPS)** | **0** | **16.7** | **87** | **2,772 MB** | **2,441 MB** | `fair` |

---

## 4. `PagedKVCache` Reclamation & Page Reuse Stress (Mode `f`)

Config: `pageSize = 16`, `numHeads = 8`, `headDim = 64`, `numLayers = 4`, `float16`, 4 concurrent sequences × 6 full create/append/reset churn cycles (`24` sequences created & reset per context length).

| Context | Peak Allocated Pages | Free Pages at End | Reused Pages | Reuse Ratio | Tokens Appended | Tokens/s | Step p50 (ms) | Step p95 (ms) | MLX Peak (MB) | Peak Footprint (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 32 | 32 | 160 | **83.33%** | 3,072 | 134,607 | 0.014 | 0.016 | 0.25 | 41.4 |
| 512 | 128 | 128 | 640 | **83.33%** | 12,288 | **178,132** | 0.012 | 0.014 | 1.00 | 45.8 |
| 1,024 | 256 | 256 | 1,280 | **83.33%** | 24,576 | 152,437 | 0.012 | 0.014 | 2.00 | 54.9 |

*Verification:* Zero unbounded page growth (`allocated_pages == 4 × ceil(ctx / 16)`); 100% of cycles 2–6 reclaimed from free list; `mlx_active_MB = 0` at end (`available_MB = 3,321 MB`, `thermal = nominal`).

---

## 5. `DataFrame` Scaling (10K → 1M Rows, Mode `g`)

4-column typed table (`id: Int64`, `group: Int64`, `x: Double`, `y: Double`) with inner `joinSIMD` against a 100-row dimension table and Parquet write/read round-trips.

| Rows | Build (ms) | Filter (ms) | Filter (M rows/s) | GroupBy (ms) | GroupBy (M rows/s) | Sort (ms) | JoinSIMD (ms) | Parquet W / R (ms) | Parquet Size | Peak Footprint (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.16 | 0.11 | 94.9 | 0.21 | 46.7 | 0.63 | 0.19 | 10.61 / 2.42 | 111 KB | 15.1 |
| 100,000 | 0.98 | 0.49 | **204.8** | 0.71 | 140.6 | 3.19 | 0.80 | 7.65 / 24.67 | 1.08 MB | 42.4 |
| 1,000,000 | 11.34 | 7.56 | **132.3** | 6.18 | **161.8** | 33.36 | 9.12 | 71.22 / 260.26 | 10.75 MB | 320.1 |

*End headroom:* `available_MB = 3,121 MB`, `thermal = nominal`.

---

## 6. `Persistable` Serialization Round-Trips (9 Models across 4 Modules, Mode `h`)

| Model | Module | Save (ms) | Load (ms) | Artifact Size | Max Abs Diff | Parity |
|---|---|---:|---:|---:|---:|:---:|
| `LinearRegression` | `SwiftML` | 0.895 | 0.097 | 367 B | 0.00e+00 | PASS |
| `LogisticRegression` | `SwiftML` | 0.312 | 0.057 | 353 B | 0.00e+00 | PASS |
| `RandomForestRegressor` | `SwiftML` | 4.533 | 2.958 | 202,952 B | 0.00e+00 | PASS |
| `HistGradientBoostingClassifier` | `SwiftML` | 2.207 | 1.735 | 150,450 B | 0.00e+00 | PASS |
| `KMeans` | `SwiftCluster` | 0.842 | 0.083 | 2,099 B | 0.00e+00 | PASS |
| `PCA` | `SwiftCluster` | 0.710 | 0.096 | 1,923 B | 0.00e+00 | PASS |
| `ETSModel` | `SwiftForecast` | 1.035 | 0.382 | 9,516 B | 0.00e+00 | PASS |
| `KalmanFilter` | `SwiftForecast` | 0.714 | 0.053 | 178 B | 0.00e+00 | PASS |
| `YOLOXDetector-Nano` | `SwiftVision` | 652.891 | 22.098 | 3,718,784 B | 0.00e+00 | PASS |

*Mode `h` totals:* peak footprint `64 MB`, MLX peak `7 MB`, `available_MB = 3,312 MB`, `thermal = nominal`, **9/9 bit-identical (`max_abs_diff == 0.0`)**.
