# SwiftSci 4.1.0

**SwiftSci** is a native, high-performance, modular scientific computing and machine learning library for Swift. Built from the ground up for Apple Silicon (M-series) Unified Memory Architecture (UMA), SwiftSci is fully compliant with Swift 6 strict concurrency requirements.

It seamlessly blends hardware-accelerated tensor operations on the Apple Silicon GPU via **MLX** (controlled by the default-on `MLX` package trait) with ultra-optimized CPU vector routines from the **Accelerate framework (vDSP / LAPACK / BLAS)**, Apple's **Core ML** / **Vision** / **NaturalLanguage** frameworks, and opt-in on-device **FoundationModels** support.

[![Swift Version](https://img.shields.io/endpoint?url=https%3A%2F%2Fswiftpackageindex.com%2Fapi%2Fpackages%2FNodibell%2FSwiftSci%2Fbadge%3Ftype%3Dswift-versions)](https://swiftpackageindex.com/Nodibell/SwiftSci)
[![Platform Compatibility](https://img.shields.io/endpoint?url=https%3A%2F%2Fswiftpackageindex.com%2Fapi%2Fpackages%2FNodibell%2FSwiftSci%2Fbadge%3Ftype%3Dplatforms)](https://swiftpackageindex.com/Nodibell/SwiftSci)
[![codecov](https://codecov.io/gh/Nodibell/SwiftSci/graph/badge.svg)](https://codecov.io/gh/Nodibell/SwiftSci)
[![Documented Symbols](https://img.shields.io/badge/documented%20symbols-100%25-brightgreen)](https://nodibell.github.io/SwiftSci/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![YOLO: AGPL-3.0](https://img.shields.io/badge/YOLO-AGPL--3.0-orange.svg)](NOTICE)
[![XERJ Corpus Hub contributor](https://hub.xerj.org/contributors/Nodibell/badge.svg)](https://hub.xerj.org/contributors/Nodibell)

---

## ⚡ Key Architectural Advantages

- 🚀 **Apple Silicon Native (UMA)**: Zero-copy tensor and columnar memory sharing between CPU and Metal GPU via MLX on macOS, iOS, and iPadOS, with an opt-out CPU-only trait (`traits: []`).
- 🛡️ **Swift 6 Strict Concurrency**: Designed for Swift 6 strict concurrency, with `Sendable` value-type transformers, lock-synchronized shared state, and actor isolation where required.
- 📦 **17 Integrated Modules**: Full end-to-end data stack from Apache Parquet & Arrow DataFrames and `SwiftSafeTensors` to GBDT, Time Series ARIMA, XAI (TreeSHAP/LIME), Full AutoML (`AM1`–`AM4`), Local LLMs & `FoundationModelsLLM`, MIT Computer Vision (`SwiftVision` YOLOX + `CVPixelBuffer` + Core ML), optional GNU AGPL-3.0 `SwiftYOLO` (YOLOv8/YOLO11), ReAct Agents, and persisted ML Workflows.
- 🔁 **Unified Model Lifecycle & Sandbox I/O**: Consistent `Fittable`, `Persistable`, and `CoreMLExportable` (`.mlmodel` / compiled `.mlmodelc`) protocols backed by `SecurityScopedFileAccess`.
- 🧩 **Zero-Boilerplate Ingestion**: Pure-Swift readers for Apache Parquet, Apache Arrow Feather, SafeTensors, NumPy `.npy`/`.npz`, live `CVPixelBuffer` camera frames, and automatic SQLite schema discovery.

---

## 📦 Installation

Add SwiftSci to your `Package.swift` (requires Swift 6.3+ / Xcode toolchain on OS 26+):

```swift
dependencies: [
    .package(url: "https://github.com/Nodibell/SwiftSci.git", from: "4.1.0")
]
```

For CPU-only builds or smaller app binaries without `mlx-swift`, disable the default-on `MLX` package trait:

```swift
dependencies: [
    .package(
        url: "https://github.com/Nodibell/SwiftSci.git",
        from: "4.1.0",
        traits: []
    )
]
```

On the command line, pass `--disable-default-traits` (for example `swift build --disable-default-traits`).

Or add individual targeted modules to your target dependencies:

```swift
.target(
    name: "MyApp",
    dependencies: [
        .product(name: "SwiftDataFrame", package: "SwiftSci"),
        .product(name: "SwiftML", package: "SwiftSci"),
        .product(name: "SwiftForecast", package: "SwiftSci"),
    ]
)
```

## 🖥️ Platform Support

| Platform | Minimum OS | Hardware / GPU Status | Notes & Limitations |
| :--- | :--- | :--- | :--- |
| **macOS** | macOS 26 | MLX Metal GPU (default `MLX` trait) + Accelerate CPU | All 17 modules supported; disable `MLX` with `traits: []` for CPU-only builds. |
| **iOS** | iOS 26 | MLX Metal GPU on physical devices (**measured on iPhone 15 Pro**) + Accelerate CPU | `HardwareRouter` respects thermal state, Low Power Mode, and available memory. On the **iOS Simulator**, MLX cannot initialize Metal, so `HardwareRouter` routes to `.cpu` and MLX-only types require a physical device. |
| **iPadOS** | iPadOS 26 | MLX Metal GPU on physical devices (**measured on iPad Pro 11″ M2**) + Accelerate CPU | Shares `.iOS` SPM target & `HardwareRouter` memory/thermal caps; simulator routes to `.cpu`. |
| **visionOS** | visionOS 26 | **CPU-only (`MLX` not linked); builds in CI; not tested on a physical Vision Pro device** | MLX-only types (`SwiftYOLO`, `YOLOXDetector` / `YOLOXTrainer` / `UNetSegmentationModel` / `CLIPProjector` in `SwiftVision`, `TransformerDecoder` in `SwiftLLM`) are unavailable; `SwiftVisualization` falls back automatically to SwiftUI `Canvas`. |

> **Database TLS Note (`A-012`):** `SQLiteConnection` runs locally across all supported platforms. Native TLS is not yet implemented for `PostgreSQLConnection` or `MySQLConnection`: passing `sslMode: .require` fails closed by throwing an error rather than connecting in plaintext (use `.disable` only on trusted networks or SSH tunnels).

---

## 💻 Quick Start

```swift
import Foundation
import SwiftDataFrame
import SwiftML
import SwiftPreprocessing
import SwiftExplain
import SwiftNLP

// 1. Columnar DataFrame with zero-copy SIMD operations
let xCol = TypedColumn<Double>(name: "feature", values: [1.0, 2.0, 3.0, 4.0, 5.0])
let yCol = TypedColumn<Double>(name: "target", values: [2.1, 3.9, 6.2, 8.0, 10.1])
let df = try DataFrame(columns: [xCol, yCol])

// 2. High-speed Machine Learning (Linear Regression / GBDT / RF)
let regressor = LinearRegression()
let X = try df.toFeatureMatrix(["feature"])
let y = try df.toTargetVector("target")
// 2. Leak-free split -> Imputer -> StandardScaler -> LinearRegression -> save/load -> predict
let trainX = Array(X.prefix(4)), trainY = Array(y.prefix(4))
let holdoutX = Array(X.suffix(1))

var imputer = Imputer(strategy: .mean)
try imputer.fit(trainX)
var scaler = StandardScaler()
try scaler.fit(try imputer.transform(trainX)) // rejects NaN / ±Infinity

let scaledTrain = try scaler.transform(try imputer.transform(trainX))
let scaledHoldout = try scaler.transform(try imputer.transform(holdoutX))
try await regressor.fit(features: scaledTrain, targets: trainY)

let modelURL = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("linreg.json")
try await regressor.save(to: modelURL)
let restored = try await LinearRegression.load(from: modelURL)
let predictions = try restored.predict(features: scaledHoldout)
print("Holdout prediction:", predictions)

// 3. Categorical encoding (value type in 4.0: `fit` is `mutating`)
var ohe = OneHotEncoder()
try ohe.fit([["engineering"], ["finance"], ["engineering"]])
let encoded = try ohe.transform([["engineering"], ["finance"]])

// 4. Black-Box Model Explainability (TreeSHAP & LIME)
let lime = LIMEExplainer(kernelWidth: 0.75, regularization: 0.01)
let explanation = await lime.explain(model: { $0.reduce(0.0, +) }, instance: [1.0, 2.0, 3.0], numSamples: 300)

// 5. Native Sentiment Analysis
let vader = VADERSentimentAnalyzer()
let score = vader.polarityScores(text: "SwiftSci makes scientific computing accessible in Swift.")
print("Sentiment compound score:", score.compound)
```

---

For a complete CSV-to-predictions workflow with training-only preprocessing, PCA,
classification, saved models and prediction on unlabeled data, run the
[numerical workflow example](Examples/NumericalWorkflow/README.md).

The optional `SwiftWorkflow` module composes these stages through
`PCAClassificationWorkflow`. It saves the fitted parameters and feature schema
in one versioned JSON artifact. The other 16 modules remain independently usable.

## 🧩 The 17 Integrated Modules

| Module | Purpose & Capabilities | Documentation |
| :--- | :--- | :---: |
| **`SwiftDataFrame`** | Zero-copy columnar tables, **pure-Swift Apache Parquet engine**, Arrow Feather with ARC lifetime safety, NumPy `.npy`/`.npz` tensor reader, memory-mapped I/O, SIMD hash joins, out-of-core `ChunkedDataFrame`, `Fittable` / `Persistable` lifecycle protocols, and `SecurityScopedFileAccess`. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftdataframe/) |
| **`SwiftStats`** | Numerically stable two-pass variance via Accelerate vDSP, SIMD sorting, one-sample/two-sample (Welch or pooled)/paired t-tests with Student-t p-values, one-way ANOVA (including exact decimal input), chi-square goodness of fit, Shapiro-Wilk and Kolmogorov-Smirnov normality tests, Pearson/Spearman correlation, drift metrics (PSI, Wasserstein), Kaplan-Meier and Cox survival models. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftstats/) |
| **`SwiftPreprocessing`** | Feature scaling (`StandardScaler`, `MinMaxScaler`, `RobustScaler`), value-type categorical encoders (`OneHotEncoder`, `OrdinalEncoder`, `TargetEncoder`), **`SparseMatrix`** (CSR/CSC) with Apple Accelerate Sparse BLAS, `Pipeline`, `ColumnTransformer`, and thermal/memory-aware `HardwareRouter`. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftpreprocessing/) |
| **`SwiftML`** | OLS linear regression (exact LAPACK solve on every device, with GPU fallback), binary `LogisticRegression` and **`LinearSVC`** (`OneVsRestClassifier` for multiclass), Decision Trees, Random Forests, **HistGradientBoosting** (256 bins), GBDT Quantile Regression, MLP neural nets, unified `Fittable`/`Persistable`/`CoreMLExportable` lifecycle (including one-step compiled `.mlmodelc` export), ONNX export, reproducible Xoshiro256++ PRNG. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftml/) |
| **`SwiftCluster`** | **`HNSWIndex`** graph index for $O(\log N)$ ANN search, in-memory **`VectorStore`** cosine index, randomized SVD / PCA with deterministic `svdFlip`, `KMeans`, `DBSCAN`, `TSNE`, and `IsolationForest` with `Fittable` / `Persistable` support. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftcluster/) |
| **`SwiftForecast`** | **`AutoARIMA`** parallel order search, ARIMA/SARIMA, Exponential Smoothing with 95% confidence intervals, ETS, GARCH, stateful `KalmanFilter` with restart continuity, Prophet-style piecewise trend decomposition, seasonal-residual MAD anomaly detection, and Koopman/EDMD — all conforming to `Fittable` (where applicable) and `Persistable`. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftforecast/) |
| **`SwiftOptimize`** | Full **AutoML (`AM1`–`AM4`)**: `ParameterSpace`, `SearchBudget` (thermal & Low Power Mode aware), Grid/Random/Bayesian (Matérn-5/2 GP + EI/UCB)/Hyperband search, leak-free tabular preprocessing & `AutoML.profile`, and top-k `AutoMLEnsemble` (blending & stacking) with `Persistable` & `CoreMLExportable`; plus CV splitters, ROC-AUC, PR-AUC, and average precision. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftoptimize/) |
| **`SwiftExplain`** | Model interpretability: parallel `KernelSHAP` with zero-division guards and exact paths for $M \le 2$, exact polynomial-time **`TreeSHAP`** (Lundberg path-dependent algorithm) for trees of any width, **`LIMEExplainer`**, Partial Dependence Plots (PDP), Permutation Importance. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftexplain/) |
| **`SwiftNLP`** | Linguistic engine: byte-level UTF-8 invertible **`BPETokenizer`**, lemmatization, Porter stemmer, POS tagger, **`VADERSentimentAnalyzer`**, `NaiveBayesClassifier`, dense embeddings. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftnlp/) |
| **`SwiftSafeTensors`** | Plain-Swift, MLX-free SafeTensors reader/writer with memory-mapped validation (`F32`, `F16`, `BF16`, `F64`), deterministic serialization, and `SecurityScopedFileAccess` across all supported platforms. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftsafetensors/) |
| **`SwiftLLM`** | **`LLMModel`** & **`ContextWindowReportingLLMModel`** protocols, opt-in **`FoundationModelsLLM`** (on-device OS 26 Apple Intelligence), cross-platform `GGUFParser` & `JSONGrammarDecoder`, and MLX Metal `TransformerDecoder` + `QuantizedLinear` (`q4_0`/`q8_0`) + `KVCache` / `PagedKVCache` (macOS/iOS/iPadOS). | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftllm/) |
| **`SwiftVision`** | **MIT** (`YOLOX`: Apache-2.0): **YOLOX** detection and resumable training (`YOLOXTrainer` with `last.training.safetensors`), direct `CVPixelBuffer` camera ingestion, Core ML (`.mlmodel` / `.mlmodelc`) main deployment path and ONNX export, `NeuralObjectDetector`, `UNetSegmentationModel`, `CLIPProjector`, `ImageDataset`. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftvision/) |
| **`SwiftYOLO`** | Optional separate product under **GNU AGPL-3.0** copyleft ([NOTICE](NOTICE)): MLX **YOLOv8** and **YOLO11** (`n`–`x`), `CVPixelBuffer` detection, resumable checkpoints, ONNX/Core ML export, **`BoundingBoxSIMD`** NMS, `YOLOSegHead`. Requires `MLX` trait (macOS/iOS/iPadOS physical devices). | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftyolo/) |
| **`SwiftDatabase`** | Zero-copy SQL ingestion/export: SQLite (`SQLiteConnection` with 1024-row column buffer ingestion, auto-discovery, C-API read-only mode, `SecurityScopedFileAccess`); native PostgreSQL and MySQL wire connectors (`A-012`: native TLS not implemented; `sslMode: .require` fails closed). | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftdatabase/) |
| **`SwiftAgent`** | Omni-module autonomous agents: **`SwiftSciToolbox`**, typed **`StructuredAgentTool`**, **`ReActAgent`** with `ContextWindowReportingLLMModel` history trimming and `.warning` streaming events, **`SemanticVectorMemory`** (HNSW), and SwiftUI **`AgentDialogueController`**. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftagent/) |
| **`SwiftVisualization`** | Adaptive SwiftUI `Canvas` (`SwiftSciChartView`), 11 chart types (`.line`, `.area`, `.bar`, `.scatter`, `.histogram`, `.heatmap`, `.boxPlot`, `.radar`, `.donut`, `.cartesian`, `.polar`), uncertainty bands, LTTB decimation, CC0 colormaps, GPU-batched `SpriteKitChartView` (`Canvas` fallback on visionOS), offline SVG/PNG, and Plotly HTML export. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftvisualization/) |
| **`SwiftWorkflow`** | End-to-end persisted preprocessing, PCA, and classification pipelines (`ClassificationPipeline`, `RegressionPipeline`, `PCAClassificationWorkflow`) conforming to `Persistable` & `CoreMLExportable`, plus leakage-safe `PipelineCrossValidation`. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftworkflow/) |

---

## What’s new in v4.1.0 — Local Adaptive Learning

Strictly additive minor release on top of `4.0.0` (zero breaking changes, `3,762/3,762` documented declarations — `100.00%`):

- **Incremental Lifecycle & Persistence**: `IncrementalFittable` protocol and versioned atomic `OnlineModelStateEnvelope` (`SwiftDataFrame`), plus `OnlineStandardScaler` (Welford/Chan moments, `SwiftPreprocessing`).
- **Online Learners & Drift Detection (`SwiftML` / `SwiftForecast`)**: `RecursiveLeastSquares` (with exact discounted-ridge exponential forgetting via Cholesky solve, bounding `P_t ⪯ (1/α)I`), `OnlineLinearModel` (SGD, PA-I, PA-II), `HoeffdingTreeClassifier`, `OnlineKalmanFilter`, `ADWINDetector`, `PageHinkleyDetector`, `DriftAwareLearner`, and `DriftPolicy`.
- **Prequential Evaluation & Persisted Sessions (`SwiftOptimize` / `SwiftWorkflow`)**: `PrequentialEvaluator` for test-then-train rolling accuracy, `AdaptationSession` actor (debounced atomic checkpointing & `maxStateBytes` cap), `AdaptiveClassificationWorkflow`, `AdaptiveRegressionWorkflow`, and `StreamingAnomalyWorkflow`.
- **Real Benchmarks & Field Verification**: CPU-only M4 Pro Release baselines in [`PERFORMANCE/4.1.0.md`](PERFORMANCE/4.1.0.md) (`RLS` `λ=0.88` `3.78 µs/op`, `OnlineStandardScaler` `0.18 µs/op`, `ADWIN` `0.17 µs/op`, `AdaptationSession` `flush()` `0.018 ms`). See [`Documentation/Handbook-4.1.0.md`](Documentation/Handbook-4.1.0.md) and [CHANGELOG.md](CHANGELOG.md).

## What’s new in v4.0.0

- **Multi-Platform OS 26 & Optional `MLX` Trait**: Minimum targets are **macOS 26**, **iOS 26**, **iPadOS 26**, and **visionOS 26** (Swift 6.3+). GPU acceleration via `mlx-swift` is behind the default-on `MLX` trait (disable with `traits: []` for CPU-only / smaller binaries). MLX runs on macOS and physical iOS/iPadOS devices (measured on iPhone 15 Pro and iPad Pro 11″ M2); the iOS Simulator routes to `.cpu`, and visionOS builds CPU-only in CI (untested on physical Vision Pro hardware).
- **MIT `SwiftVision` + Optional GNU AGPL-3.0 `SwiftYOLO`**: `YOLOXDetector` & `YOLOXTrainer` (Apache-2.0 port of Megvii YOLOX) stay in MIT-licensed `SwiftVision` with `CVPixelBuffer` camera ingestion, resumable `last.training.safetensors` checkpoints, and Core ML (`.mlmodel` / compiled `.mlmodelc`) as the main deployment path. `YOLODetector` / `YOLOClassifier` (Ultralytics YOLOv8/YOLO11 port) move to the separate optional `SwiftYOLO` product under the GNU AGPL-3.0 copyleft license.
- **Unified Model Lifecycle & Sandbox File Access**: `Fittable`, `Persistable`, and `CoreMLExportable` (including one-step `exportCompiledCoreML`) unify training, persistence, and deployment across `SwiftML`, `SwiftCluster`, `SwiftForecast`, `SwiftOptimize`, `SwiftNLP`, `SwiftVision`, `SwiftYOLO`, and `SwiftWorkflow`. URL-based file and directory I/O across all modules uses `SecurityScopedFileAccess` for seamless `.fileImporter` / `.fileExporter` sandboxed workflows.
- **Full AutoML (`AM1`–`AM4`)**: `SwiftOptimize` adds typed `ParameterSpace`, thermal/Low Power Mode-aware `SearchBudget`, concurrent Grid, Random, Bayesian (Matérn-5/2 GP with EI/UCB), and Hyperband search, leak-free tabular preprocessing & `AutoML.profile`, and top-k `AutoMLEnsemble` blending/stacking with `Persistable` and `CoreMLExportable` support.
- **On-Device `FoundationModelsLLM`**: `SwiftLLM` adds opt-in `FoundationModelsLLM` (`#if canImport(FoundationModels)`) with `ContextWindowReportingLLMModel` prompt trimming in `ReActAgent`.
- **Adaptive `SwiftVisualization`**: Adds 6 new chart types (`.area`, `.boxPlot`, `.radar`, `.donut`, `.cartesian`, `.polar`), uncertainty bands, LTTB live decimation, CC0 perceptual colormaps, `SpriteKitChartView` (falling back to `Canvas` on visionOS), and offline SVG/PNG export.
- **Hardened I/O & Swift 6 Concurrency**: `NPYReader` rejects truncated/big-endian payloads; `NPZReader` enforces aggregate decompression budgets; `ONNXWeightReader` uses bounds/overflow-checked parsing; `StandardScaler` rejects `NaN`/`±Infinity` (impute first with `Imputer`). Value-type transformers, lock-backed synchronization, extensible option structs, and `SwiftMLError.resourceLimitExceeded`. See [Migrating to 4.0](Documentation/Migrating-to-4.0.md) and [CHANGELOG.md](CHANGELOG.md).
- **Known limitations**: `SwiftDatabase` TLS is not implemented for PostgreSQL/MySQL (`.require` fails closed) and MySQL supports `mysql_native_password` only (no `caching_sha2_password`). Gate 2 (`A-022`) real-weight parity is **`PARTIAL`** (`YOLOX-Nano` 6/6 PASS, `Llama 3.2 Tokenizer` 5/5 PASS, `Gemma 3 1B QAT 4-bit` structural/functional PASS with raw logits `maxDiff = 0.078125 > 1e-3`, Ultralytics `YOLOv8`/`YOLO11` gated).
- **Verified documentation & benchmarks**: `3,548/3,548` documented declarations (`100.00%`), `255/255` type-checked DocC snippets, `6/6` AC `production-default` comparison campaigns (`10,300` samples, `0` failures), and `39/39` scientific validation workloads. See [PERFORMANCE/4.0.0.md](PERFORMANCE/4.0.0.md) and [Migrating to 4.0](Documentation/Migrating-to-4.0.md).

## What’s new in v3.17.1

- **The YOLO code is licensed under the AGPL-3.0 ([NOTICE](NOTICE))**: SwiftSci's YOLOv8 and YOLO11 implementation is a port of Ultralytics YOLO, which is AGPL-3.0. Earlier releases labelled it MIT by mistake. Nothing else changes: every other module stays MIT, and no code or API changed. A detector under a permissive license, based on YOLOX (Apache-2.0), is planned for closed-source and commercial apps.

## What’s new in v3.17.0

- **Malformed YOLO labels throw (`SwiftVision`)**: dataset scanning used to turn an image whose label file had a bad line into a background image. It now throws and names the file and line; pass `skipMalformedLabels: true` to leave such images out instead.
- **`YOLODetector`, `YOLOClassifier`, `YOLOScale`, `YOLOSize`**: the `YOLOv8…` types also run YOLO11, so they carry version-neutral names. The old names still compile, as deprecated aliases.
- **Ready for 4.0**: everything 4.0 removes is now deprecated. [Preparing for 4.0](Documentation/Preparing-for-4.0.md) lists the warnings to fix and the changes that cannot be deprecated.

## What’s new in v3.16.3

- **Two wrong results fixed (`SwiftML`)**: Core ML exports of decision trees carry the leaf's class distribution instead of a one-hot vote, and `LinearSVC` no longer diverges to `NaN` on unscaled features.
- **`NPZReader` throws instead of skipping (`SwiftDataFrame`)**: unreadable, truncated or unsupported entries name themselves in the error.
- **Honest documentation**: multiclass averages versus scikit-learn, persistence scope, and how YOLO parity was verified.

## What’s new in v3.16.2

- **TreeSHAP matches `shap` by default (`SwiftExplain`, `G-070`)**: `TreeSHAP()` now weights branches by training-sample cover (`.empiricalCover`), so `baseValue` is the expected training prediction and attributions equal the `shap` package. Pass `weighting: .uniformLeaf` to reproduce earlier results.

## What’s new in v3.16.1

- **YOLO classification folders are checked (`SwiftVision`, `G-068`)**: `YOLOClassificationDataset(directory:)` throws for a YOLO detection split (`images/` and `labels/`) and for class folders without images, where it previously trained on classes such as `images` and `labels`. `YOLOClassificationDataset(croppingDetectionSamples:into:)` crops a detection split's labeled boxes into a classification dataset.
- **Public model names (`G-069`)**: `YOLOv8Scale.displayName` (`YOLO11s`) and `modelName` on detectors, classifiers and `YOLOCheckpointInfo` (`YOLO11s-cls`).

## What’s new in v3.16.0

- **YOLO11 (`SwiftVision`)**: the YOLOv8 detector and classifier also run Ultralytics YOLO11 (`n`–`x`, detection and `-cls`) with C3k2, C2PSA attention and depthwise head layers—exact Ultralytics parameter counts (checked in every test run), training, checkpoints, and ONNX / Core ML export. Real-weight parity and bit-identical ONNX output against Ultralytics were verified for 3.16.0 with opt-in reference tests (`YOLOReferenceParityTests`, `YOLOClassifierReferenceParityTests`) that need locally generated reference files and do not run in CI. Create it with `YOLODetector(scale: .detection(.n, architecture: .yolo11))` or let `YOLODetector.load(contentsOf:)` read the architecture from the file.
- **Multiclass ROC and PR (`SwiftOptimize`)**: one-vs-rest curves, per-class AUC / average precision, and macro / weighted / micro averages that match scikit-learn whenever every class has positive samples. A class without positives is skipped in the macro and weighted averages; scikit-learn instead returns `nan` for macro ROC-AUC and counts it as 0 in macro average precision.
- **Every `SwiftML` estimator persists (`G-067`)**: `save(to:)` / `load(from:)` for MLP, one-vs-rest, `LinearSVC`, histogram gradient boosting, `CalibratedClassifier` and both Naive Bayes models, joining the linear, logistic and tree models; fitted `SwiftWorkflow` pipelines save to a versioned format and export to Core ML as one model. Forecasting (`SwiftForecast`) and clustering (`SwiftCluster`) models do not persist yet.
- **Measured LLM memory (`G-056`, `G-057`)**: against 3.14.0, cached generation's process footprint drops from `17.5 GB` to `0.89 GB` over 2,048 tokens (2.2× faster), and loading a 131k-context model from `2.4 GB` to `0.23 GB`.
- **Safer binary classifiers**: `LogisticRegression` and `LinearSVC` throw for multiclass targets and point to `OneVsRestClassifier`.
- **Changed behavior**: `NaiveBayesClassifier.predict` and `ComplementNaiveBayesClassifier.predict` return class labels instead of column indices.

See the [performance report](PERFORMANCE/3.16.0.md) and [accuracy report](ACCURACY/3.16.0.md).

## What’s new in v3.15.1

- **Correct PR-AUC and new average precision (`SwiftOptimize`, `G-065`)**: `Metrics.prAUC` now includes the area below the first threshold's recall (it equals scikit-learn `auc(recall, precision)`), and `Metrics.averagePrecision(yTrue:yScore:)` returns step-wise AP (scikit-learn `average_precision_score`). `rocCurve` / `rocAUC` treat every label other than `1` as negative (`G-066`).

## What’s new in v3.15.0

- **Native YOLOv8 training, all sizes, classification and export (`SwiftVision`)**: Train or fine-tune YOLOv8 detectors and classifiers (`n`/`s`/`m`/`l`/`x`) on Apple Silicon with the Ultralytics recipe ported to MLX—task-aligned assignment with CIoU + DFL + BCE losses (equal to Ultralytics `v8DetectionLoss` within `1e-4`), mosaic/affine/HSV/flip augmentation, warmup and EMA. Fine-tuning `yolov8n` on COCO cars reaches mAP@50 `0.679` / mAP@50:95 `0.452` under Ultralytics `val` (Ultralytics itself: `0.686` / `0.450`). Export to ONNX and Core ML without Python (`exportONNX`, `exportCoreML`), or train in one call with `NeuralObjectDetector.trainYOLO(...)`.
- **Ultralytics-exact YOLO inference**: real-weight detections now match Ultralytics (BatchNorm inference mode, complete weight mapping, OpenCV/Pillow-exact preprocessing), with validated `.onnx` / `.safetensors` loading and class names from export metadata.
- **Exact polynomial `TreeSHAP` (`SwiftExplain`, `G-058`)** for trees of any width, **leaner generation memory** (`KVCache` block growth, `G-056`; no unused position tables, `G-057`), and **leakage-safe model selection** (`PipelineCrossValidation`, `SwiftWorkflow`).
- **Verified documentation**: every DocC code example type-checks in CI; `6/6` AC `production-default` comparison campaigns (`10,300` validated samples across `swiftsci`, `pandas`, `polars`, and `duckdb`), `39/39` scientific validation workloads, `2,863/2,863` documented declarations, and `74/74` Cookbook recipes.

See the [performance report](PERFORMANCE/3.15.0.md) and [accuracy report](ACCURACY/3.15.0.md). The [changelog](CHANGELOG.md) covers earlier releases.

## 📚 Documentation & Resources

- **API Reference**: [Interactive DocC Documentation](https://nodibell.github.io/SwiftSci/)
- **SwiftSci 4.0.0 Handbook & Cookbook:** [Handbook PDF](https://github.com/Nodibell/SwiftSci/releases/download/v4.0.0/SwiftSci_Handbook_4.0.0.pdf) · [Handbook EPUB](https://github.com/Nodibell/SwiftSci/releases/download/v4.0.0/SwiftSci_Handbook_4.0.0.epub) · [Cookbook PDF](https://github.com/Nodibell/SwiftSci/releases/download/v4.0.0/SwiftSci_Cookbook_4.0.0.pdf) · [Cookbook EPUB](https://github.com/Nodibell/SwiftSci/releases/download/v4.0.0/SwiftSci_Cookbook_4.0.0.epub) · [Companion Guide](Documentation/Handbook-4.0.0.md)
- **Benchmarks:** [Performance 4.0.0](PERFORMANCE/4.0.0.md) · [M4 Pro](Benchmarks/RESULTS_4_0_M4_PRO.md) · [iPhone 15 Pro](Benchmarks/RESULTS_4_0_IPHONE_15_PRO.md) · [iPad Pro M2](Benchmarks/RESULTS_4_0_IPAD_PRO_M2.md) · [Performance archive](PERFORMANCE.md) · [Accuracy archive](ACCURACY.md).
- **Release History**: [CHANGELOG.md](CHANGELOG.md)
- **Roadmap**: [ROADMAP.md](ROADMAP/ROADMAP.md)

---

## 📄 License

SwiftSci is available under the MIT License. See [LICENSE](LICENSE) for details.

**Exception: the YOLO implementation is licensed under the GNU AGPL-3.0.** The `SwiftYOLO` module (`Sources/SwiftYOLO/`; before 4.0, `Sources/SwiftVision/YOLO/` and the `YOLODetector` type) is a Swift/MLX port of [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0), so the AGPL applies to it; see [NOTICE](NOTICE) and [LICENSE-AGPL-3.0](LICENSE-AGPL-3.0). This has been true since YOLO arrived in 3.3.0; releases before 3.17.1 labelled it MIT by mistake.

- **Without `SwiftYOLO`:** MIT only across all 16 other modules (YOLOX files in `SwiftVision`: Apache-2.0).
- **With `SwiftYOLO`:** GNU AGPL-3.0 copyleft applies to your app or service (commercial or non-commercial), including publishing its complete source code to its users.
- **Closed-source products:** don't use `SwiftYOLO`. Use `YOLOXDetector` in `SwiftVision` (Apache-2.0) instead.

Complying with the AGPL-3.0 when you use the YOLO code is your responsibility; like all of SwiftSci, it comes without warranty. This is how the maintainer understands the licensing, not legal advice.
