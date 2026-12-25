# SwiftSci 4.0.0 — Live On-Device Benchmark Baseline (iPad Pro 11″ M2)

Real, uninstrumented Release-mode measurements executed live on a physical **iPad Pro 11″ (4th generation, Apple M2, `iPad14,3`)** via `Benchmarks/DeviceBench` (`BenchHost.app`, bundle ID `dev.swiftsci.bench.BenchHost`) launched with `xcrun devicectl`. Each mode runs in a fresh isolated app launch so `ledger_phys_footprint_peak`, `os_proc_available_memory`, and `MLX.Memory.peakMemory` belong exclusively to that mode.

Companion baselines: [Benchmarks/RESULTS_4_0_M4_PRO.md](RESULTS_4_0_M4_PRO.md) (Apple M4 Pro macOS) · [Benchmarks/RESULTS_4_0_IPHONE_15_PRO.md](RESULTS_4_0_IPHONE_15_PRO.md) (iPhone 15 Pro A17 Pro).

## Environment & Provenance

| Field | Value |
|---|---|
| **Base Commit** | `e7b4a3a35ac273cef8e298600e5bb92142092dc3` (`feat/4.0-wave3-iphone15pro-benchmarks` on `release/4.0.0`) |
| **Device** | Physical iPad Pro 11″ (4th gen, `iPad14,3`, Apple M2, `Device(gpu, 0)`, 120 Hz ProMotion) |
| **OS** | iPadOS 27.3.1 (Build `24C101`) |
| **Physical RAM** | 7,535 MB (~8 GB; ~5,108 MB available to foreground app at launch) |
| **Build Mode** | Release via `xcodebuild` (`MTL_FAST_MATH=NO`, `MTL_MATH_MODE=SAFE`, `MTL_MATH_FP32_FUNCTIONS=PRECISE`) |
| **Power / Thermal** | `lowPower = false`; **`thermal = nominal` across all 7 modes** (including 60 s sustained mode `e`) |
| **Overall Result** | **7 / 7 modes PASSED (`BENCH RESULT DONE`, exit code `0`, zero Jetsam / watchdog kills)** |

### Reproduce on Physical iPad

```bash
cd Benchmarks/DeviceBench && xcodegen generate
xcodebuild build -project BenchHost.xcodeproj -scheme BenchHost -configuration Release \
  -destination 'id=<device UDID>' -derivedDataPath /tmp/swiftsci-ipad-bench \
  DEVELOPMENT_TEAM=<team ID> -allowProvisioningUpdates \
  MTL_FAST_MATH=NO MTL_MATH_MODE=SAFE MTL_MATH_FP32_FUNCTIONS=PRECISE
xcrun devicectl device install app --device <device UDID> \
  /tmp/swiftsci-ipad-bench/Build/Products/Release-iphoneos/BenchHost.app
# Run each mode (f, g, h, a, b, c-capped, e):
xcrun devicectl device process launch --device <device UDID> --console --terminate-existing \
  dev.swiftsci.bench.BenchHost f
```

---

## 1. CPU / GPU Crossover & `HardwareRouter.Thresholds.iOS` Validation (Mode `a`)

`HardwareRouter.Thresholds.iOS`: `linearModels = 50,000`, `linearSVC = 100,000`, `kMeans = nil` (CPU-only), `pca = 200,000` cells (`rows × features`). During GPU routing, `HardwareRouter` automatically capped MLX buffer cache to **`1,250 MB`** (`recommendedBufferCacheLimit`).

| Model | Shape (`n × p`) | Cells | Router `.auto` | CPU (ms) | GPU (ms) | GPU Speedup |
|---|---|---:|:---:|---:|---:|---:|
| `LogisticRegression` | 500 × 32 | 16,000 | `cpu` | 21.5 | 60.2 | 0.36× |
| `LinearSVC` | 500 × 32 | 16,000 | `cpu` | 14.6 | 85.5 | 0.17× |
| `KMeans` | 500 × 32 | 16,000 | `cpu` | 2.3 | 34.5 | 0.07× |
| `PCA` | 500 × 32 | 16,000 | `cpu` | 0.2 | 0.5 | 0.40× |
| `LogisticRegression` | 1,000 × 32 | 32,000 | `cpu` | 44.0 | 59.9 | 0.73× |
| `LinearSVC` | 1,000 × 32 | 32,000 | `cpu` | 27.5 | 85.2 | 0.32× |
| `KMeans` | 1,000 × 32 | 32,000 | `cpu` | 5.2 | 49.3 | 0.11× |
| `PCA` | 1,000 × 32 | 32,000 | `cpu` | 0.4 | 0.5 | 0.80× |
| `LogisticRegression` | 5,000 × 32 | 160,000 | `gpu` | 229.9 | 102.1 | **2.25×** |
| `LinearSVC` | 5,000 × 32 | 160,000 | `gpu` | 134.0 | 124.0 | **1.08×** |
| `KMeans` | 5,000 × 32 | 160,000 | `cpu` | 75.0 | 134.2 | 0.56× |
| `PCA` | 5,000 × 32 | 160,000 | `cpu` | 1.8 | 1.0 | **1.80×** |
| `LogisticRegression` | 10,000 × 32 | 320,000 | `gpu` | 456.4 | 173.1 | **2.64×** |
| `LinearSVC` | 10,000 × 32 | 320,000 | `gpu` | 272.7 | 188.6 | **1.45×** |
| `KMeans` | 10,000 × 32 | 320,000 | `cpu` | 155.2 | 166.3 | 0.93× |
| `PCA` | 10,000 × 32 | 320,000 | `gpu` | 3.3 | 1.6 | **2.06×** |

*Mode `a` memory:* peak footprint `123 MB`, MLX peak `32 MB`, MLX cache limit lowered to `1,250 MB`, `available_MB = 4,999 MB`, `thermal = nominal`.

---

## 2. YOLOX-Nano On-Device Training, Inference & Memory Cap (Modes `b` & `c-capped`)

| Mode | Input Size | Batch | Cache Limit | Steady Train Step (median / min / max) | Train Throughput | `YOLOXDetector` Inference | Peak Footprint | MLX Peak | Min Available RAM | Thermal |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|:---:|
| `b 224 8` | 224×224 | 8 | Dynamic (`1,000 MB` active) | **129 ms** (126–133 ms; first 4,887 ms) | **62.1 img/s** | **332.6 img/s** (96.2 ms / 32 imgs) | 1,143 MB | 721 MB | 3,979 MB | `nominal` |
| `c-capped` | 416×416 | 8 | `1,277 MB` (¼ free RAM) | **405 ms** (403–410 ms; first 909 ms) | **19.8 img/s** | — | 3,261 MB | 2,441 MB | 3,681 MB | `nominal` |

---

## 3. 120 Hz ProMotion Live `SwiftVisualization` Next to 60 s Training (Mode `e`)

10 s idle baseline with live `SwiftSciChartView` charts on screen, followed by 60 s of YOLOX-Nano 416×416 (batch 8, capped cache) training updating live step-time and loss charts on `@MainActor`, measured with `CADisplayLink` (`FrameMeter`) on the 120 Hz ProMotion display.

| Phase | Duration | Frames Rendered | Hitches (`dt > 1.5× target`) | Worst Frame (ms) | Training Iterations | Peak Footprint | MLX Peak | Thermal |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| Idle baseline | 10 s | 1,262 | 4 *(initial view setup)* | 18.3 | — | — | — | `nominal` |
| **Live Training + Charts** | **60 s** | **7,221 (~120.4 FPS)** | **0** | **8.4** | **150** | **3,221 MB** | **2,441 MB** | **`nominal`** |

---

## 4. `PagedKVCache` Reclamation & Page Reuse Stress (Mode `f`)

Config: `pageSize = 16`, `numHeads = 8`, `headDim = 64`, `numLayers = 4`, `float16`, 4 concurrent sequences × 6 full create/append/reset churn cycles (`24` sequences created & reset per context length).

| Context | Peak Allocated Pages | Free Pages at End | Reused Pages | Reuse Ratio | Tokens Appended | Tokens/s | Step p50 (ms) | Step p95 (ms) | MLX Peak (MB) | Peak Footprint (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 32 | 32 | 160 | **83.33%** | 3,072 | 147,571 | 0.018 | 0.020 | 0.25 | 18.6 |
| 512 | 128 | 128 | 640 | **83.33%** | 12,288 | **152,377** | 0.016 | 0.019 | 1.00 | 22.6 |
| 1,024 | 256 | 256 | 1,280 | **83.33%** | 24,576 | 129,503 | 0.016 | 0.019 | 2.00 | 31.3 |

*Verification:* Zero unbounded page growth (`allocated_pages == 4 × ceil(ctx / 16)`); 100% of cycles 2–6 reclaimed from free list; `mlx_active_MB = 0` at end (`available_MB = 5,089 MB`, `thermal = nominal`).

---

## 5. `DataFrame` Scaling (10K → 1M Rows, Mode `g`)

4-column typed table (`id: Int64`, `group: Int64`, `x: Double`, `y: Double`) with inner `joinSIMD` against a 100-row dimension table and Parquet write/read round-trips.

| Rows | Build (ms) | Filter (ms) | Filter (M rows/s) | GroupBy (ms) | GroupBy (M rows/s) | Sort (ms) | JoinSIMD (ms) | Parquet W / R (ms) | Parquet Size | Peak Footprint (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.13 | 0.16 | 63.0 | 0.15 | 65.3 | 0.65 | 0.21 | 2.01 / 3.92 | 111 KB | 14.8 |
| 100,000 | 1.27 | 0.86 | 116.8 | 1.53 | 65.2 | 3.52 | 1.35 | 10.37 / 31.09 | 1.08 MB | 43.5 |
| 1,000,000 | 15.81 | 7.01 | **142.7** | 8.34 | **119.9** | 45.43 | 13.20 | 81.34 / 289.34 | 10.75 MB | 321.7 |

*End headroom:* `available_MB = 4,863 MB`, `thermal = nominal`.

---

## 6. `Persistable` Serialization Round-Trips (9 Models across 4 Modules, Mode `h`)

| Model | Module | Save (ms) | Load (ms) | Artifact Size | Max Abs Diff | Parity |
|---|---|---:|---:|---:|---:|:---:|
| `LinearRegression` | `SwiftML` | 0.605 | 0.115 | 367 B | 0.00e+00 | PASS |
| `LogisticRegression` | `SwiftML` | 0.409 | 0.099 | 353 B | 0.00e+00 | PASS |
| `RandomForestRegressor` | `SwiftML` | 5.398 | 3.964 | 202,952 B | 0.00e+00 | PASS |
| `HistGradientBoostingClassifier` | `SwiftML` | 2.609 | 2.021 | 150,450 B | 0.00e+00 | PASS |
| `KMeans` | `SwiftCluster` | 0.898 | 0.083 | 2,099 B | 0.00e+00 | PASS |
| `PCA` | `SwiftCluster` | 0.821 | 0.100 | 1,923 B | 0.00e+00 | PASS |
| `ETSModel` | `SwiftForecast` | 0.748 | 0.206 | 9,516 B | 0.00e+00 | PASS |
| `KalmanFilter` | `SwiftForecast` | 0.558 | 0.051 | 178 B | 0.00e+00 | PASS |
| `YOLOXDetector-Nano` | `SwiftVision` | 741.762 | 24.758 | 3,718,784 B | 0.00e+00 | PASS |

*Mode `h` totals:* peak footprint `41 MB`, MLX peak `7 MB`, `available_MB = 5,079 MB`, `thermal = nominal`, **9/9 bit-identical (`max_abs_diff == 0.0`)**.
