---
title: SwiftSci 4.0.0 Engineering Handbook
subtitle: Scientific computing, AutoML, Apache-2.0 YOLOX vision, and on-device AI on Apple Silicon (OS 26)
lang: en
---

The API baseline is [SwiftSci v4.0.0](https://github.com/Nodibell/SwiftSci/tree/v4.0.0) (tag `v4.0.0`, merge commit `0850a068be6d103fe79c99cad5f5b6b82abdd266`). The downloadable editions record their exact documentation revision separately.

# Install and select modules

Use `macOS 26`, `iOS 26` / `iPadOS 26`, or `visionOS 26` (CPU-only) and Swift 6.3 or later (`swift-tools-version: 6.3`, required by `mlx-swift 0.33.0`). The GPU-backed paths use the default-on `MLX` package trait and Metal; pass `--disable-default-traits` for CPU-only builds (for example, Linux CI or `visionOS`). Pin the package when a workflow must reproduce this release:

```swift
.package(url: "https://github.com/Nodibell/SwiftSci.git", exact: "4.0.0")
```

Add only the products your target imports, for example `.product(name: "SwiftForecast", package: "SwiftSci")`. Keep the consumer's resolved dependency file and toolchain version with reproducible experiments. See the [package manifest](https://github.com/Nodibell/SwiftSci/blob/v4.0.0/Package.swift).

All 16 core modules are licensed under MIT (with `YOLOX` in `SwiftVision` under Apache-2.0). The Ultralytics `YOLOv8` / `YOLO11` implementation is isolated in the opt-in **`SwiftYOLO`** product under GNU AGPL-3.0 (see [NOTICE](https://github.com/Nodibell/SwiftSci/blob/v4.0.0/NOTICE), [LICENSE-APACHE-2.0](https://github.com/Nodibell/SwiftSci/blob/v4.0.0/LICENSE-APACHE-2.0), and [LICENSE-AGPL-3.0](https://github.com/Nodibell/SwiftSci/blob/v4.0.0/LICENSE-AGPL-3.0)). Closed-source and commercial apps that depend only on `SwiftVision` stay on MIT/Apache-2.0.

| Product | License | Use it for |
|---|---|---|
| SwiftDataFrame | MIT | Typed tables, joins, grouping, CSV, Parquet, NPY/NPZ, `Fittable` / `Persistable` |
| SwiftStats | MIT | Descriptive statistics, distributions, correlations and hypothesis tests |
| SwiftPreprocessing | MIT | Scaling (`StandardScaler` strict finite checks), encoding, `Imputer` and transforms |
| SwiftML | MIT | Linear models, trees, ensembles, neural networks, calibration and `CoreMLExportable` |
| SwiftCluster | MIT | PCA, clustering (with strict parameter validation) and approximate nearest-neighbor search |
| SwiftNLP | MIT | Tokenization (`Llama 3.2`), text features, embeddings and sentiment |
| SwiftOptimize | MIT | Model scoring, cross-validation, bounded Grid Search and AutoML (`AM1`–`AM4`) |
| SwiftForecast | MIT | ARIMA, SARIMA, GARCH, ETS, Kalman, Koopman, error metrics and backtesting |
| SwiftLLM | MIT | Local MLX model loading, inference, KV-caching and `FoundationModelsLLM` |
| SwiftExplain | MIT | Exact polynomial `TreeSHAP`, permutation importance and local explanations |
| SwiftVisualization | MIT | Interactive, HTML, PNG/SVG and terminal charts |
| SwiftSafeTensors | MIT | Bounds-checked SafeTensors I/O and internal security-scoped file access |
| SwiftVision | MIT / Apache-2.0 | `CVPixelBuffer` image pipelines and Apache-2.0 `YOLOX` detection/training/export |
| SwiftDatabase | MIT | SQLite and supported PostgreSQL/MySQL workflows (fail-closed TLS) |
| SwiftAgent | MIT | Tool interfaces, reasoning loops and retrieval memory |
| SwiftWorkflow | MIT | Persisted preprocessing, PCA and classification pipelines |
| SwiftYOLO *(opt-in)* | GNU AGPL-3.0 | Ultralytics `YOLOv8` / `YOLO11` detection, classification and training |

The [online API reference](https://nodibell.github.io/SwiftSci/) links the module guides (`100.00%` public declarations documented: **`3,548/3,548`** matched declarations, **`255/255`** type-checked DocC code snippets).

# What changed in 4.0.0

1. **OS 26 floor & `MLX` package trait:** Targets `macOS 26+`, `iOS 26+` (`iPadOS 26+`), and `visionOS 26+` (CPU-only; not tested on physical Vision Pro hardware). `MLX` is a default-on package trait; `--disable-default-traits` compiles the full CPU-only baseline.
2. **Apache-2.0 `YOLOX` + isolated AGPL-3.0 `SwiftYOLO`:** Commercial apps can train, evaluate, export Core ML/ONNX, and run live `CVPixelBuffer` camera detection via `YOLOX` inside `SwiftVision` without copyleft obligations.
3. **Unified lifecycle protocols:** Standardized `Fittable`, `Persistable`, and `CoreMLExportable` across `SwiftML`, `SwiftNLP`, `SwiftForecast`, `SwiftCluster`, and `SwiftWorkflow`.
4. **Strict data-integrity hardening:**
   - `NPYReader` enforces exact payload lengths, overflow checks, dtype whitelisting, and rejects big-endian payloads (zero silent padding).
   - `NPZReader` enforces per-entry and aggregate decompressed-byte budgets plus entry-count limits.
   - `ONNXWeightReader` uses throwing bounds/overflow-checked Protobuf parsing and normalizes non-zero `startIndex` slices.
   - `StandardScaler` rejects `NaN` and `±Infinity` with `SwiftMLError.invalidInput` across all overloads — impute missing values first using `Imputer`.
5. **AutoML (`AM1`–`AM4`) & `FoundationModelsLLM`:** Bounded Grid Search via `gridPoints(limit:)`, `ParameterSpace` overflow guards, and system Apple Intelligence runtime integration via `FoundationModelsLLM`.
6. **Known limitations documented explicitly:**
   - `SwiftDatabase`: TLS is not implemented for PostgreSQL/MySQL (`.require` fails closed; `.prefer` does not guarantee encryption), and MySQL supports `mysql_native_password` only (no `caching_sha2_password`).
   - `visionOS 26`: CPU-only; no physical Vision Pro device run.

# Typed tables, preprocessing, and modeling

Split observations before fitting imputers, scalers, encoders, or dimensionality reduction. In `4.0.0`, impute missing values with `Imputer` before passing matrices to `StandardScaler`:

```swift
import SwiftDataFrame
import SwiftPreprocessing
import SwiftStats

let x = TypedColumn<Double>(name: "feature", values: [1, 2, 3, 4])
let y = TypedColumn<Double>(name: "target", values: [2, 4, 6, 8])
let frame = try DataFrame(columns: [x, y])
let target = try frame.toTargetVector("target")
print(try Stats.mean(target))
print(try Stats.variance(target, ddof: 1))

var scaler = StandardScaler()
try scaler.fit([[1, 10], [2, 15], [3, 20]]) // throws SwiftMLError.invalidInput on NaN or ±Infinity
print(try scaler.transform([[4, 25]]))
```

See [Migrating to 4.0](Migrating-to-4.0.md) for the complete `3.x` → `4.0` checklist including removed deprecated APIs (`MultinomialNaiveBayes`, legacy `Predictor`/`Estimator`/`DataTransformer` protocols).

# Benchmarks, hardware baselines, and parity status

Full reproducible methodology and numbers live in [`PERFORMANCE/4.0.0.md`](https://github.com/Nodibell/SwiftSci/blob/v4.0.0/PERFORMANCE/4.0.0.md):

- **4-engine standardized comparisons (`production-default` AC):** `6/6` campaigns passed (`standard`, `extended`, `public-data`, `nist`, `migration`, `tabular-migration`), **`10,300` validated samples, `0` failures** across `swiftsci`, `pandas`, `polars`, and `duckdb`.
- **Scientific validation:** **`39/39`** workloads verified against `scikit-learn`, `statsmodels`, and `SHAP`.
- **Hardware baselines:** [M4 Pro](https://github.com/Nodibell/SwiftSci/blob/v4.0.0/Benchmarks/RESULTS_4_0_M4_PRO.md), [iPhone 15 Pro](https://github.com/Nodibell/SwiftSci/blob/v4.0.0/Benchmarks/RESULTS_4_0_IPHONE_15_PRO.md), and [iPad Pro M2](https://github.com/Nodibell/SwiftSci/blob/v4.0.0/Benchmarks/RESULTS_4_0_IPAD_PRO_M2.md).

**Independent reference parity (`A-022` — `PARTIAL`):** recorded with exact revisions and SHA-256 checksums in [`Documentation/Audit/4.0.0.md`](https://github.com/Nodibell/SwiftSci/blob/v4.0.0/Documentation/Audit/4.0.0.md):

| Lane | Status | Summary |
|---|---|---|
| `YOLOX-Nano` (`SwiftVision`) | **PASS** | `6/6` tests ≤ `1e-3` vs Megvii PyTorch `YOLOX` (`6ddff48243`) |
| `Llama 3.2 Tokenizer` (`SwiftNLP`) | **PASS** | `5/5` exact IDs, BOS handling, byte decoding & chat template cases |
| `Gemma 3 1B QAT 4-bit` (`SwiftLLM`) | **PARTIAL** | Structural & functional **PASS** (top-1 `"Paris"`, `16/16` greedy KV-cached tokens match `mlx-lm 0.32.2`); raw 4-bit/BF16 final logits `maxDiff = 0.078125 > 1e-3` |
| `Ultralytics YOLOv8/v11` (`SwiftYOLO`) | **DOCUMENTED / GATED** | External AGPL-3.0 weights intentionally excluded from repo |

# Downloadable editions

- **Handbook PDF & EPUB:** hosted in [`docs/downloads/`](https://github.com/Nodibell/SwiftSci/tree/main/docs/downloads) and attached to [Release v4.0.0](https://github.com/Nodibell/SwiftSci/releases/tag/v4.0.0).
- **Cookbook PDF & EPUB:** attached to [Release v4.0.0](https://github.com/Nodibell/SwiftSci/releases/tag/v4.0.0).
