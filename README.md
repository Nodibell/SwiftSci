# SwiftSci 3.17.1

**SwiftSci** is a native, high-performance, modular scientific computing and machine learning library for Swift. Built from the ground up for Apple Silicon (M-series) Unified Memory Architecture (UMA), SwiftSci is fully compliant with Swift 6 strict concurrency requirements.

It seamlessly blends hardware-accelerated tensor operations on the Apple Silicon GPU via **MLX** with ultra-optimized CPU vector routines from the **Accelerate framework (vDSP / LAPACK / BLAS)** and Apple's native **NaturalLanguage** framework.

[![Swift Version](https://img.shields.io/endpoint?url=https%3A%2F%2Fswiftpackageindex.com%2Fapi%2Fpackages%2FNodibell%2FSwiftSci%2Fbadge%3Ftype%3Dswift-versions)](https://swiftpackageindex.com/Nodibell/SwiftSci)
[![Platform Compatibility](https://img.shields.io/endpoint?url=https%3A%2F%2Fswiftpackageindex.com%2Fapi%2Fpackages%2FNodibell%2FSwiftSci%2Fbadge%3Ftype%3Dplatforms)](https://swiftpackageindex.com/Nodibell/SwiftSci)
[![codecov](https://codecov.io/gh/Nodibell/SwiftSci/graph/badge.svg)](https://codecov.io/gh/Nodibell/SwiftSci)
[![Documentation Coverage](https://img.shields.io/badge/API%20Doc%20Coverage-100%25-brightgreen)](https://nodibell.github.io/SwiftSci/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![YOLO: AGPL-3.0](https://img.shields.io/badge/YOLO-AGPL--3.0-orange.svg)](NOTICE)
[![XERJ Corpus Hub contributor](https://hub.xerj.org/contributors/Nodibell/badge.svg)](https://hub.xerj.org/contributors/Nodibell)

---

## ⚡ Key Architectural Advantages

- 🚀 **Apple Silicon Native (UMA)**: Zero-copy tensor and columnar memory sharing between CPU and Metal GPU via MLX.
- 🛡️ **Swift 6 Strict Concurrency**: Designed for Swift 6 strict concurrency, with Sendable-safe APIs and actor isolation where required.
- 📦 **17 Integrated Modules**: Full end-to-end data stack from Apache Parquet & Arrow DataFrames to GBDT, Time Series ARIMA, XAI (TreeSHAP/LIME), Local LLMs, Computer Vision (including native YOLOv8 and YOLO11 training), ReAct Agents, and persisted ML Workflows.
- **Compact numeric storage:** Typed columns and reusable batches reduce intermediate conversions and allocations in supported workflows.
- 🧩 **Zero-Boilerplate Ingestion**: Pure-Swift readers for Apache Parquet, Apache Arrow Feather, NumPy `.npy`/`.npz`, and automatic SQLite schema discovery.

---

## 📦 Installation

Add SwiftSci to your `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/Nodibell/SwiftSci.git", from: "3.17.1")
]
```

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

> **Platform & Toolchain Requirements:** macOS 26+, iOS 26+ or visionOS 26+ on Apple silicon, Swift 6.3+ (an Xcode toolchain that provides Swift 6.3 or later). GPU acceleration through MLX is on by default (the `MLX` package trait) and runs on macOS and on iOS / iPadOS (tested on an iPhone 15 Pro and an iPad Pro M2). **visionOS has not been tested on a device**: it builds in CI, MLX is not linked there, and everything runs on the CPU.
>
> **4.0 in development:** this is the `release/4.0.0` integration branch. Until Phase 2 of the [roadmap](ROADMAP/ROADMAP.md) is complete, the package builds only on macOS with the `MLX` trait on.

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
try await regressor.fit(features: X, targets: y)

// 3. Categorical encoding
let ohe = OneHotEncoder()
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
in one versioned JSON artifact. The other 14 modules remain independently usable.

## 🧩 The 15 Integrated Modules

| Module | Purpose & Capabilities | Documentation |
| :--- | :--- | :---: |
| **`SwiftDataFrame`** | Zero-copy columnar tables, **pure-Swift Apache Parquet engine**, Arrow Feather with ARC lifetime safety, NumPy `.npy`/`.npz` tensor reader, memory-mapped I/O, SIMD hash joins, out-of-core `ChunkedDataFrame`, and `ArrowNullStrategy`. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftdataframe/) |
| **`SwiftStats`** | Numerically stable two-pass variance via Accelerate vDSP, SIMD sorting, one-sample/two-sample (Welch or pooled)/paired t-tests with Student-t p-values, one-way ANOVA (including exact decimal input), chi-square goodness of fit, Shapiro-Wilk and Kolmogorov-Smirnov normality tests, Pearson/Spearman correlation, drift metrics (PSI, Wasserstein), Kaplan-Meier and Cox survival models. The t, χ², F and normal distributions are used internally for p-values and are not public API. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftstats/) |
| **`SwiftPreprocessing`** | Feature scaling (`StandardScaler`, `MinMaxScaler`), categorical encoding (**`OneHotEncoder`** with `handleUnknown: .ignore`, `TargetEncoder`), **`SparseMatrix`** (CSR/CSC) with Apple Accelerate Sparse BLAS, `Pipeline` with deep-copy value semantics, `ColumnTransformer`, `HardwareRouter`. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftpreprocessing/) |
| **`SwiftML`** | OLS linear regression (LAPACK, with gradient-descent fallback), binary `LogisticRegression` and **`LinearSVC`** (CPU or MLX GPU; wrap them in `OneVsRestClassifier` for multiclass targets), Decision Trees, Random Forests, **HistGradientBoosting** (256 bins), GBDT Quantile Regression, **EarlyStopping**, MLP neural nets, Core ML & ONNX exporters, reproducible Xoshiro256++ PRNG. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftml/) |
| **`SwiftCluster`** | **`HNSWIndex`** graph index for $O(\log N)$ ANN search, in-memory **`VectorStore`** cosine index, randomized SVD / PCA with deterministic `svdFlip`, DBSCAN, `IsolationForest` outlier detection, `KMeans`. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftcluster/) |
| **`SwiftForecast`** | **`AutoARIMA`** parallel order search, ARIMA/SARIMA, Exponential Smoothing with 95% confidence intervals, ETS, GARCH, Kalman filtering with Moore-Penrose pseudo-inverse fallback, Prophet-style piecewise trend decomposition, seasonal-residual MAD (robust z-score) anomaly detection, Koopman/EDMD. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftforecast/) |
| **`SwiftOptimize`** | Concurrent cross-validation and grid/randomized search via `TaskGroup`, **`AutoML`** model selection under a time budget (candidates and folds run sequentially for determinism), regression errors (RMSE, MAE, MAPE, R²), ROC-AUC, PR-AUC and average precision, `GridSearchCV` (decision-tree depth/criterion) and `RandomizedSearchCV` (also any estimator via `searchGeneric`). | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftoptimize/) |
| **`SwiftExplain`** | Model interpretability: parallel `KernelSHAP` with zero-division guards and exact paths for $M \le 2$, exact polynomial-time **`TreeSHAP`** (Lundberg path-dependent algorithm) for trees of any width, **`LIMEExplainer`**, Partial Dependence Plots (PDP), Permutation Importance. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftexplain/) |
| **`SwiftNLP`** | Linguistic engine: byte-level UTF-8 invertible **`BPETokenizer`**, lemmatization, Porter stemmer, POS tagger, **`VADERSentimentAnalyzer`**, `NaiveBayesClassifier`, dense embeddings. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftnlp/) |
| **`SwiftLLM`** | **`LLMModel` protocol**, custom Metal `q4_0` / `q8_0` matrix-vector kernels compiled from inline source, 4-bit/8-bit quantized linear layers (`QuantizedLinear`), block-growing `KVCache` and a paged KV-cache allocator (`PagedKVCache`), a JSON grammar decoder that keeps output syntactically valid (no schema enforcement), seeded sampling, streaming generation. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftllm/) |
| **`SwiftVision`** | **YOLOX** detection and training on MLX (Apache-2.0 port of Megvii's YOLOX); letterbox, NMS, YOLO-format dataset parsing and mAP evaluation; `NeuralObjectDetector` with Apple Vision; CLIP projector; U-Net segmentation. MIT. |
| **`SwiftYOLO`** | Native MLX **YOLOv8** and **YOLO11** detection and classification for every size (`n`–`x`) with Ultralytics-matching inference, training, ONNX/Core ML export and checkpoints; zero-heap **`BoundingBoxSIMD`** NMS; a YOLOv8-Seg head module (`YOLOSegHead`, no end-to-end segmentation pipeline). **AGPL-3.0** ([NOTICE](NOTICE)). | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftvision/) |
| **`SwiftDatabase`** | Zero-copy SQL ingestion/export: SQLite with **1024-row column buffer ingestion**, auto-discovery, and C-API read-only query mode; native PostgreSQL (`SCRAM-SHA-256` / `MD5`) and MySQL (`mysql_native_password` SHA-1; unsupported plugins fail closed) wire connectors. Native TLS is not implemented: `sslMode: .require` throws instead of connecting in plain text. | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftdatabase/) |
| **`SwiftAgent`** | Omni-module autonomous agents: **`SwiftSciToolbox`** scientific tools, typed **`StructuredAgentTool`** with JSON parameter schemas (`AgentParameterSchema`), **`ReActAgent`** with real-time async event streaming, **`SemanticVectorMemory`** (HNSW graph recall), and native SwiftUI **`AgentDialogueController`** (`@Observable`). | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftagent/) |
| **`SwiftVisualization`** | Native SwiftUI `Canvas` interactive charts (`SwiftSciChartView`) and HTML-escaped Plotly HTML export (`ChartExporter`; the page loads Plotly.js from a CDN). | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftvisualization/) |
| **`SwiftWorkflow`** | End-to-end persisted preprocessing, PCA, and classification pipelines (`PCAClassificationWorkflow`) with versioned JSON artifact serialization and strict feature schema validation, plus leakage-safe cross-validated model selection (`PipelineCrossValidation`). | [📖 DocC](https://nodibell.github.io/SwiftSci/documentation/swiftworkflow/) |

---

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
- **SwiftSci 3.16.2 Handbook & Cookbook:** [Handbook PDF](https://github.com/Nodibell/SwiftSci/releases/download/v3.16.2/SwiftSci_Handbook_3.16.2.pdf) · [Handbook EPUB](https://github.com/Nodibell/SwiftSci/releases/download/v3.16.2/SwiftSci_Handbook_3.16.2.epub) · [Cookbook PDF](https://github.com/Nodibell/SwiftSci/releases/download/v3.16.2/SwiftSci_Cookbook_3.16.2.pdf) · [Cookbook EPUB](https://github.com/Nodibell/SwiftSci/releases/download/v3.16.2/SwiftSci_Cookbook_3.16.2.epub) · [Companion Guide](Documentation/Handbook-3.16.2.md)
- **Benchmarks:** [Performance](PERFORMANCE/3.16.0.md) · [Accuracy](ACCURACY/3.16.0.md) · [Performance archive](PERFORMANCE.md) · [Accuracy archive](ACCURACY.md).
- **Release History**: [CHANGELOG.md](CHANGELOG.md)
- **Roadmap**: [ROADMAP.md](ROADMAP/ROADMAP.md)

---

## 📄 License

SwiftSci is available under the MIT License. See [LICENSE](LICENSE) for details.

**Exception: the YOLO implementation is licensed under the GNU AGPL-3.0.** The `SwiftYOLO` module (`Sources/SwiftYOLO/`; before 4.0, `Sources/SwiftVision/YOLO/` and the `YOLODetector` type) is a Swift/MLX port of [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0), so the AGPL applies to it; see [NOTICE](NOTICE) and [LICENSE-AGPL-3.0](LICENSE-AGPL-3.0). This has been true since YOLO arrived in 3.3.0; releases before 3.17.1 labelled it MIT by mistake.

- **Without `SwiftYOLO`:** MIT only (YOLOX in `SwiftVision`: Apache-2.0).
- **With `SwiftYOLO`, commercially or not:** allowed, but the AGPL-3.0 then applies to your app or service, including publishing its complete source code to its users.
- **Closed-source products:** don't use `SwiftYOLO`. Use `YOLOXDetector` in `SwiftVision` (Apache-2.0) instead.

Complying with the AGPL-3.0 when you use the YOLO code is your responsibility; like all of SwiftSci, it comes without warranty. This is how the maintainer understands the licensing, not legal advice.
