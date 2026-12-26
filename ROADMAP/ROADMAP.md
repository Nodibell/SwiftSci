# 🗺️ SwiftSci Architectural Roadmap (v1.0 – v4.0)

> **How to read this file.** The version sections below are a historical record of what each release set out to deliver. Some items were later changed, narrowed or replaced; where an item no longer matches the code, it carries a *Correction* note verified against `v3.15.1`. The 4.0.0 section is a plan, not shipped work. The [changelog](../CHANGELOG.md) is the authoritative record of what shipped, and the API reference is at <https://nodibell.github.io/SwiftSci/>. The detailed per-release implementation plans linked in earlier versions of this file are not kept in the repository.

## 📌 Vision & Architecture

**SwiftSci** is a high-performance modular ecosystem for scientific computing, data analysis, and machine learning natively optimized for **Apple Silicon (M-series, UMA)** and **Swift 6 Strict Concurrency**.

The architecture combines two hardware engines:
1. **CPU Engine**: SIMD vectorization via Apple **Accelerate (`vDSP`, `BLAS`, `LAPACK`)**.
2. **GPU Engine**: Unified Memory Architecture (UMA) tensor evaluation via **MLX Metal**.

### 🌐 Platform Compatibility & Multi-Target Deployment

- **macOS 14+ (Apple Silicon M-Series)**: Full support for all 15 library modules leveraging Accelerate (CPU) and MLX Metal (GPU).
- **iOS & visionOS — not yet supported (📋 planned for v4.0.0)**: `Package.swift` currently declares only `.macOS(.v14)`, and no iOS or visionOS build has been verified. The MLX dependency is linked only on macOS via `.when(platforms: [.macOS])`, and 28 source files are wrapped in whole-file `#if os(macOS)` guards. All system frameworks SwiftSci imports exist on iOS, so the CPU modules (`SwiftDataFrame`, `SwiftStats`, `SwiftNLP`, `SwiftForecast`, `SwiftVisualization`, `SwiftDatabase`) are the expected first candidates. See [Version 4.0.0: All Apple Platforms](#version-400-all-apple-platforms-macos-26--ios-26--visionos-26--planned).

---

## 📅 Roadmap Overview

### Version 1.0 – 1.3: Core Foundation *(🟢 Completed)*

- **`SwiftDataFrame`**: Zero-copy Apache Arrow integration, memory-mapped CSV parser, streaming CSV/JSON, hash joins, `pivot`/`melt`.
- **`SwiftStats`**: Vectorized descriptive statistics, probability distributions (Student-t, Chi-Square, F), t-tests, ANOVA. *(Correction, verified against 3.15.1: the distribution functions are internal and used only for p-values.)*
- **`SwiftPreprocessing`**: Scalers (`StandardScaler`, `MinMaxScaler`), Encoders (`OneHotEncoder`, `OrdinalEncoder`, `TargetEncoder`), Imputers (`KNNImputer`), `Pipeline`, `ColumnTransformer`.
- **`SwiftML`**: Vectorized Linear & Logistic Regression, Decision Trees, Random Forests, GBDT, Multi-Layer Perceptrons (MLP), synthetic dataset generators (`makeClassification`, `makeRegression`).
- **`SwiftCluster`**: SVD PCA, DBSCAN, `IsolationForest`, `LocalOutlierFactor`, `KMeans` (KMeans++ initialization).
- **`SwiftOptimize`**: `GridSearchCV`, `RandomizedSearchCV`, `AutoML` engine, cross-validation metrics.
- **`SwiftForecast`**: Exponential Smoothing, ARIMA, SARIMA, GARCH, Kalman Filter, time series decomposition.
- **`SwiftNLP`**: BPE tokenizer, `NGramTokenizer`, `HashingVectorizer`, `TFIDFVectorizer`, text normalization.
- **`SwiftExplain`**: Parallelized `KernelSHAP`, `TreeSHAP`, `PartialDependencePlot`, `PermutationImportance`.
- **`SwiftLLM`**: Causal Transformer Decoder on GPU, SafeTensors & GGUF weight parsers, Top-K/Top-P samplers.
- **`SwiftVisualization`**: Interactive Plotly HTML exporters (`plotCorrelationHeatmap`, `plotROCCurve`, `plotFeatureImportances`, `plotConfusionMatrix`).
- **`SwiftVision`**: Image dataset loading, U-Net segmentation, object detection wrappers, CNN feature extraction.
- **`SwiftDatabase`**: Direct SQLite connector (`SQLiteConnection`) for zero-copy DataFrame ingestion via `DataFrame.fromSQL`.
- **`SwiftAgent`**: RAG Context Summary Generator & execution sandbox.

---

### Version 2.1: Evaluation Metrics, Core API Freeze & MLOps *(🟢 Completed)*

1. **Core API Freeze & Deprecation Governance**
   - Locked public protocols (`AnyColumn`, `SupportedType`, `Estimator`, `Transformer`, `Classifier`, `Regressor`, `MetricEvaluator`).
   - Deprecated v1.x legacy patterns via `@available(*, deprecated, message: "...")`.
   - Guaranteed `Sendable` conformance for Swift 6 strict concurrency.
2. **Unsupervised Learning & Clustering Metrics (`SwiftCluster`)**
   - `Silhouette Score` (\([-1, 1]\)), `Inertia (WCSS)`, `Calinski-Harabasz Index`, `Davies-Bouldin Index`.
   - `Contamination Ratio` for `IsolationForest` anomaly detection, `ARI` and `NMI`.
3. **Advanced Evaluation Metrics (`SwiftOptimize` & `SwiftStats`)**
   - **Classification**: `ROC-AUC`, `PR-AUC`, `MCC`, `Log-Loss`, `Balanced Accuracy`, `F-beta Score`.
   - **Regression**: `R²`, `Adjusted R²`, `MAPE`, `Explained Variance Score`.
4. **Cross-Validation Schemes (`SwiftOptimize`)**
   - `StratifiedKFold`, `TimeSeriesSplit` (expanding-window), `GroupKFold`.
5. **Feature Engineering & Survival Analysis (`SwiftPreprocessing`, `SwiftStats`, `SwiftML`)**
   - `PolynomialFeatures`, time-lagged window functions (`withLaggedColumn`, `withRollingMean`, `withEWMA`), `VarianceThreshold`, `SelectKBest`, `RFE`.
   - `HistGradientBoosting` (256-bin binned splitting), `Kaplan-Meier Estimator`, `Cox Proportional Hazards Model`, `Probability Calibration` (Isotonic/Platt).
6. **MLOps & Model Export (`SwiftML`, `SwiftONNX`)**
   - `CoreMLExporter` (.mlmodel package), `ONNXExporter`, `TaskGroup` acceleration.
7. **Client UI Integration**
   - Dynamic metric column selection in `ModelLeaderboardView.swift`.
8. **DataFrame Engine**
   - Automatic header deduplication in CSV reading (`CSVReader.deduplicateHeaders`).

---

### Version 2.2: Performance, Tree Pre-sorting & OLS *(🟢 Completed Phases 1–16)*

1. **DataFrame & Preprocessing Critical Bug Fixes (Phase 1)**
   - `toFeatureMatrix`: support `Bool` `nil` → `Double.nan`.
   - Rolling & EWMA: preserve `nil` elements.
   - `withEWMA`: replace `precondition` with `DataFrameError.invalidParameter`.
2. **DataFrame API Extensions (Phase 2)**
   - `mapColumn` for functional column transformation.
   - `DataFrameRow` typed subscripts & helpers (`row.double`, `row.string`, `row.int`).
   - `labelEncode` support for `Int64` and `Double`.
   - `GroupedDataFrame.transform`.
3. **MLP Enhancements (Phase 3)**
   - Flat `LayerWeights` layout.
   - Accelerate BLAS `cblas_dgemm` forward pass.
   - Adam optimizer with adaptive learning rate & moment corrections.
4. **Serialization Docs & PERFORMANCE.md (Phase 4)**
   - Honest documentation of JSON specifications for CoreML/ONNX exporters.
5. **SwiftStats vDSP Optimizations (Phase 5)**
   - SIMD `vDSP.sort` for `median` (`Double` & `Float`).
   - `cblas_dasum` for `norm(.l1)`.
6. **DecisionTree Pre-sorted Feature Matrix (Phase 6)**
   - `createPresortedIndices` for $O(N)$ split filtering in `DecisionTree`, `RandomForest`, `GradientBoosting`.
7. **HardwareRouter Expansion (Phase 7)**
   - Compute routing for `MLP`, `RandomForest`, `GBDT`, `DecisionTree`, `IsolationForest`.
   - `requestedDevice` & `resolvedDevice` in `MLPClassifier` / `MLPRegressor`.
8. **LinearRegression LAPACK OLS Backend (Phase 8)**
   - Single-pass analytical solution via LAPACK `dgels_` with automatic fallback to Gradient Descent.
9. **Test Coverage for All Fixes (Phase 9)**
   - Unit tests covering all bugfixes, Adam optimizer, HardwareRouter, and LAPACK OLS backend.
10. **Documentation & CHANGELOG (Phase 10)**
    - Release notes `[2.2.0]` in `CHANGELOG.md` & updated comparisons in `PERFORMANCE.md`.
11. **Performance Gap Fixes (Phase 11)**
    - DataFrame filter: reuse `DataFrameRow` instance (bypassed 100k+ allocations).
    - `parallelGathered(at:)` & `vDSP.sort` for `sortBy` acceleration.
    - Byte-level UTF-8 trim in `VectorizedByteParsers` (bypassed ~500k temporary String allocations).
    - Lazy NaN checks in `Stats.mean` and 1-pass `vDSP_measqvD` in `Stats.variance`.
    - PCA SVD solver accelerated $3-4\times$ via LAPACK `dgesdd_`.
    - `DispatchQueue.concurrentPerform` parallel predictions in `GradientBoostedTreesRegressor.predict`.
12. **SwiftDatabase Real SQL Driver (Phase 12)**
    - Native C-driver `sqlite3_open_v2`/`prepare_v2`/`step` in `SQLiteConnection`.
    - Typed `DatabaseError` and `PostgreSQLConnection.notImplemented`.
13. **SwiftAgent Real Command Parser (Phase 13)**
    - DSL parser in `SwiftAgentEvaluator.parseCommand` for `filter`, `sample`, `select`, `head`, `tail`.
    - Typed error `AgentError.unparseable`.
14. **SwiftVisualization Real ROC & AUC Computation (Phase 14)**
    - Dynamic calculation of FPR and TPR from sorted `(yScores, yTrue)` pairs.
    - Trapezoidal integration of Area Under Curve (AUC) embedded directly into Plotly chart titles.
15. **SwiftVision Deep Learning Inference Governance (Phase 15)**
    - Typed error `VisionError.notImplemented` for `YOLOv8Detector.detect` & `UNetSegmentationModel.predict`.
    - Refactored `ExtensionBenchmarks` to connect `CNNFeatureExtractor` & `VisionMetrics`.
16. **SwiftExplain Model-Aware Explainability (Phase 16)**
    - Permutation Importance measuring feature column shuffling and MSE degradation.
    - Partial Dependence Plot with real grid point substitution.
    - TreeSHAP integrating `KernelSHAP` for black-box model interpretation.

---

### Version 2.3: SIMD Acceleration, FFT Spectral Engines & Enterprise Drivers *(🟢 Completed)*

1. **Phase 1**: SIMD Bitmask Boolean Filtering in `SwiftDataFrame` (`0.02×` → `>1.0× vs Pandas`).
2. **Phase 2**: Primitive Array `vDSP.sort` Radix Indexing in `SwiftDataFrame` (`0.10×` → `>1.0× vs Pandas`).
3. **Phase 3**: `vDSP` 1D FIR Convolution & Real FFT Spectral Engine in `SwiftForecast` (`0.09×` → `>1.0× vs Statsmodels`).
4. **Phase 4**: Real U-Net 2D Segmentation & YOLOv8 Detector in `SwiftVision`.
5. **Phase 5**: PostgreSQL Connection Driver in `SwiftDatabase`.
6. **Phase 6**: SIMD Tree Split Evaluation Vectorization with Accelerate `vDSP` in `SwiftML`.
7. **Phase 7**: Comprehensive Verification, Benchmark Suite & DocC Documentation Update.

---

### Version 2.3.1: Maintenance, Stability & SwiftNotebook Compatibility *(🟢 Completed)*

1. **Core Type Governance**: Fixed typealias ambiguity between `SwiftDataFrame.NLPError` and `SwiftNLP.NLPError`.
2. **Ecosystem Compatibility**: Full compatibility update for `SwiftNotebook` integration (`DataFrame+Plot.swift`).
3. **Memory Safety & Performance**: Optimized zero-copy column buffer passes and SIMD bitmask filter memory bounds.

---

### Version 2.4.0: Complete 14-Module DocC Documentation & NLTK-Equivalent SwiftNLP Engine *(🟢 Completed)*

1. **NLTK-Equivalent SwiftNLP Engine**:
   - **Tokenizers**: `AppleWordTokenizer` (Apple OS multi-lingual boundary detection), `SentenceTokenizer`, `RegexTokenizer`, `BPETokenizer`, `NGramTokenizer`.
   - **Linguistic Processing**: `PorterStemmer` (morphological suffix stripping), `POSTagger` (part-of-speech tagging), `AppleLemmaTagger` (canonical base form lemmatization).
   - **Entity Extraction**: `AppleNamedEntityRecognizer` (Person, Place, Organization).
   - **Sentiment Analysis**: Pure Swift `VADERSentimentAnalyzer` (backed by zero-latency pre-sorted `VADERLexicon` binary search), `NLSentimentAnalyzer` (Apple OS ML model).
   - **Language & Embeddings**: `AppleLanguageDetector`, `AppleNLEmbedding`, `WordEmbeddings` (SIMD Accelerate `vDSP_dotprD` dot product optimization).
   - **Text Classification**: `MultinomialNaiveBayes` & `ComplementNaiveBayes`.
2. **Ecosystem Inter-Module Integration Extensions**:
   - `TextPipeline` (SwiftML actor pipeline).
   - `df.vectorizeTextColumn` (SwiftCluster text clustering).
   - `LLMContextWindow` (SwiftLLM token counting & prompt truncation).
   - `TextExplainer` (SwiftExplain token importance scoring).
3. **Module-by-Module DocC Documentation (100% Coverage across 14 Targets)**:
   - Added comprehensive triple-slash (`///`) docstrings to all 14 targets (`SwiftDataFrame`, `SwiftStats`, `SwiftPreprocessing`, `SwiftML`, `SwiftCluster`, `SwiftNLP`, `SwiftOptimize`, `SwiftForecast`, `SwiftLLM`, `SwiftExplain`, `SwiftVisualization`, `SwiftVision`, `SwiftDatabase`, `SwiftAgent`).
   - Achieved **0 compiler documentation warnings** across all 14 workspace targets.
4. **Unified Static HTML DocC Website**:
   - Executed `./scripts/build_unified_docs.sh` compiling zero-warning static HTML documentation in `./docs/` with unified navigation index (`docs/index/index.json`).

---

### Version 2.5.0: Arrow IPC / Feather Serialization, LazyDataFrame, MultiOutput Models, ETSModel & KVCache *(🟢 Completed)*

1. **Feather / Arrow IPC Serialization (`SwiftDataFrame`)**:
   - High-performance binary file and buffer I/O (`FeatherReader`, `FeatherWriter`, `DataFrame.init(feather:)`, `writeFeather(to:)`).
2. **LazyDataFrame & Query Optimization (`SwiftDataFrame`)**:
   - Deferred execution pipeline (`DataFrame.lazy()`, `.filter()`, `.select()`, `.collect()`) with filter predicate merging and pushdown.
3. **MultiOutput Models & Generalized Hyperparameter Search (`SwiftML` & `SwiftOptimize`)**:
   - Parallel `MultiOutputRegressor` and `MultiLabelClassifier` actors.
   - Generalized `RandomizedSearchCV.searchGeneric` for parameter dictionary optimization across custom estimator factories.
4. **SwiftForecast Models (`SwiftForecast`)**:
   - `ETSModel` state space forecasting with R-equivalent `autoFit` AICc model selection.
   - Prophet-style `PiecewiseTrendDecomposition` (piecewise linear & logistic trends).
5. **SwiftLLM KV-Cache & Streaming (`SwiftLLM`)**:
   - `KVCache` Key-Value tensor cache for autoregressive inference.
   - `generateStream(prompt:options:)` returning `AsyncThrowingStream<String, any Error>`.
6. **Native Charting (`SwiftVisualization`)**:
   - `SwiftSciChartView` native SwiftUI `Canvas` charting component for line, bar, and heatmap visualization.
7. **`swiftsci` CLI Utility (`SwiftSciCLI`)**:
   - Command-line utility for dataset summaries (`swiftsci summary`), CSV/Feather format conversions (`swiftsci convert`), and model export inspection.
8. **Full Test Suite & Documentation Verification**:
   - 100% test pass rate across all 15 workspace targets and updated DocC documentation archives.

---

### Version 2.6.0 & 2.6.1: Swift 6 Strict Concurrency, Memory Safety & Benchmark Rigor *(🟢 Completed)*

1. **Swift 6 Concurrency & Sendability**:
   - Full concurrency audit across all 14 targets. Eliminated data races and unsafe pointer captures in `GradientBoosting`.
2. **Honest Benchmark Governance**:
   - Refactored benchmark suite preventing silent swallowing of benchmark failures or assertions.

---

### Version 2.6.2: Authentic 100.00% Public DocC API Coverage & Automated CI Enforcement *(🟢 Completed)*

1. **Authentic 100.00% DocC API Coverage**:
   - Added rich Markdown `///` docstrings with parameters, return types, exceptions, and runnable usage examples for all 1,176 public/open symbols across all 14 targets (`SwiftDataFrame`, `SwiftStats`, `SwiftPreprocessing`, `SwiftML`, `SwiftCluster`, `SwiftOptimize`, `SwiftForecast`, `SwiftNLP`, `SwiftExplain`, `SwiftLLM`, `SwiftVisualization`, `SwiftVision`, `SwiftDatabase`, `SwiftAgent`).
2. **Automated CI Coverage Verification**:
   - Created `scripts/verify_doc_coverage.py` parsing public/open Swift declarations and failing CI if coverage drops below 100.00%.
3. **Zero Compiler Documentation Warnings**:
   - Verified via `swift package generate-documentation --analyze`, producing 0 compiler documentation warnings across all targets.

---

### Version 2.7.0: Consolidation, Value Semantics & Feature Maturity *(🟢 Completed)*

1. **`SwiftPreprocessing` Value Semantics & Container Composition Fix**:
   - Refactored `MinMaxScaler`, `StandardScaler`, and `RobustScaler` from `final class: @unchecked Sendable` to **`struct: Sendable`**.
   - Updated `PreprocessingTransformer` protocol with `mutating func fit(_ data:) throws`, achieving strict Tier B value-semantics data-race freedom without `@unchecked Sendable`.
   - Fixed container mutation in `Pipeline`, `ColumnTransformer`, `ClassificationPipeline`, and `RegressionPipeline` to mutate elements directly by array index in `fit()`, ensuring fitted state persists in `steps` and `routes` for subsequent `transform()` / `predict()` calls on new data.
2. **`SwiftNLP` WordNet Synset & Semantic Similarity Engine**:
   - Added native WordNet synset lookup (`synsets(for:)`), hypernym/hyponym tree traversal (`hypernyms(of:)`, `hyponyms(of:)`), and shortest path / Wu-Palmer concept similarity metrics (`pathSimilarity`, `wupSimilarity`).
3. **`SwiftML` Binary ONNX Protobuf Exporter**:
   - Added `ONNXExporter.exportBinaryONNX` constructing binary ONNX `ModelProto` wire format bytes for cross-platform model deployment.
4. **`SwiftForecast` Error Handling & `SwiftDataFrame` Type Safety**:
   - Eliminated silent `catch { continue }` in `ExponentialSmoothing.swift` parameter optimization; throws `ForecastError.trainingFailed` on grid search failure.
   - Replaced all 11 instances of forced dynamic downcasting (`as!`) in `TypedColumn.swift` with safe `as?` conditional unwrapping.
5. **Concurrency Decision Matrix & CI Enforcement**:
   - Formalized Concurrency Tiers (A: `actor`, B: `struct`, C: `final class @unchecked Sendable`) and `Estimator` vs `PreprocessingTransformer` design guidelines in `CONTRIBUTING.md`.
   - Added `docc-check` gate (`swift package generate-documentation --warnings-as-errors`) to `.github/workflows/ci.yml`.
   - Configured `.spi.yml` for macOS-only builds.

---

### Version 2.8.0: Real YOLOv8 Object Detection Inference & ONNX Weight Parsing *(🟢 Completed)*

1. **Real YOLOv8n Neural Network Architecture (`SwiftVision`)**:
   - Implemented `YOLOBackbone` (CSPDarknet with `ConvBlock`, `BottleneckBlock`, `C2fBlock`, and `SPPFBlock` spatial pyramid pooling).
   - Implemented `YOLONeck` (PANet feature pyramid with top-down 2x upsampling and bottom-up strided convolutions).
   - Implemented `YOLOHead` (anchor-free decoupled classification and Distribution Focal Loss / DFL regression branches decoding 8,400 predictions).
   - Implemented `YOLOPreprocessor` (aspect-ratio letterbox resizing to 640x640 with `(114, 114, 114)` gray padding).
2. **ONNX Protobuf Binary Weight Reader (`SwiftVision` & `SwiftML`)**:
   - Implemented `ONNXWeightReader` parsing binary `.onnx` model graphs (`ModelProto` -> `GraphProto` -> `TensorProto` initializers) into `[String: MLXArray]`.
   - Integrated `YOLOWeightLoader` mapping PyTorch weight names (`model.0.conv.weight`, `model.0.bn.weight`...) directly into `SwiftVision` layer parameters.
3. **End-to-End Inference Engine (`SwiftVision`)**:
   - Replaced legacy heuristic image contrast placeholder in `YOLOv8Detector` with full, real GPU-accelerated forward pass execution via MLX / MLXNN on Apple Silicon.

---

### Version 3.0.0: API Contract Freeze: Error Unification, Duplication Removal & Concurrency Governance Completion *(🟢 Completed)*

1. **Error Type Consolidation**:
   - Consolidated `MLError`, `DataFrameError`, and `SwiftSciError` into `SwiftMLError`.
   - Deprecated `MLError` and `DataFrameError` typealiases with `@available(*, deprecated, renamed: "SwiftMLError")`.
   - Eliminated `SwiftSciError` across multi-output regressors, multi-label classifiers, estimator protocols, and AutoML.
2. **Shared Numeric Primitives (`Numerics.swift`)**:
   - Extracted clamped `sigmoid(_:)` with numerical overflow protection `min(50.0, max(-50.0, x))` and `Array.argmax()` extension into `Sources/SwiftML/Core/Numerics.swift`.
   - Replaced raw `exp` sigmoid & copy-pasted `argmax` one-liners across `LogisticRegression`, `LinearSVC`, `MLP`, `ImageDataset`, `CalibratedClassifier`, `OneVsRestClassifier`, and `LinearSVCOneVsRest`.
3. **Duplication Removal**:
   - Removed duplicate private `SeededRandom` from `OutlierDetection.swift` in favor of public `SwiftPreprocessing.SeededRandom`.
4. **Tier B Concurrency Migration (`SwiftPreprocessing`)**:
   - Migrated 12 `final class @unchecked Sendable` transformers (`VarianceThreshold`, `SelectKBest`, `RecursiveFeatureElimination`, `FrequencyEncoder`, `Imputer`, `KBinsDiscretizer`, `KNNImputer`, `MissingValueIndicator`, `Normalizer`, `PolynomialFeatures`, `PowerTransformer`, `TargetEncoder`) to `public struct ...: PreprocessingTransformer, Sendable`.
5. **`SwiftNLP` Classifier Protocol Governance**:
   - Introduced actor-based `NaiveBayesClassifier` and `ComplementNaiveBayesClassifier` conforming to `ClassifierEstimator` in `SwiftNLP`.
   - Deprecated struct originals `MultinomialNaiveBayes` and `ComplementNaiveBayes`.
6. **API Signature Cleanups & Protocol Conformance**:
   - Renamed and scoped `predictProbability1D` to internal `binaryPositiveClassProbability` in `LogisticRegression.swift`.
   - Added explicit `async` keyword to `DecisionTree` `fit`/`predict`/`predictProbability` signatures in `DecisionTreeClassifier` and `DecisionTreeRegressor`.
   - Closed `SystemsCSVParser` test gaps for escaped quotes and non-newline-terminated final lines.
   - Replaced manual mean reductions in `SwiftForecast` with `try Stats.mean(...)`.

---

### Version 3.0.1: Compatibility Patch — Dependency Pin, Driver Honesty & Agent DSL *(🟢 Completed)*

1. **FlatBuffers Resolution Pin (`SwiftDataFrame` dependency graph)**:
   - Pinned `FlatBuffers` to `exact: "25.2.10"` in `Package.swift` so downstream consumers resolve a build-safe graph with `arrow-swift` without a local override (G-004).
2. **`MySQLConnection` Stub & Driver Documentation Honesty (`SwiftDatabase`)**:
   - Added `MySQLConnection` symmetric to `PostgreSQLConnection`, throwing `DatabaseError.notImplemented` until native driver integration.
   - Updated `.docc` guides to distinguish implemented SQLite from PostgreSQL/MySQL stubs (G-003).
3. **SwiftAgent Cleaning Command Expansion (`SwiftAgent`)**:
   - Extended `AgentCommand` and `parseCommand` with `rename`, `dropnulls`, `fillnulls`, and `groupby` mapped to existing `SwiftDataFrame` APIs (`renameColumn`, row-null filtering via `gathered(at:)`, `TypedColumn.fillNull`, `GroupedDataFrame` aggregations) (G-002 partial).
4. **CoreMLExporter Documentation Alignment (`SwiftML`)**:
   - Corrected module doc to reflect JSON-only linear export; tree, forest, logistic, and binary `.mlmodel`/`.mlpackage` export remain deferred (G-001 partial).

**Deferred to future releases:**
- Native PostgreSQL (`libpq`) and MySQL wire-protocol drivers.
- Full SwiftAgent DSL (imputation, encoding, outlier treatment, joins, calculated columns).

---

### Version 3.1.0: Binary Core ML Export (G-001 Full Resolution) *(🟢 Completed)*

1. **Shared `ProtobufWriter` (`SwiftML`)**:
   - Extracted zero-dependency protobuf encoder to `ProtobufWriter.swift`, shared across ONNX and Core ML serializers.
2. **Binary `.mlmodel` Export (`SwiftML`)**:
   - `GLMRegressor` for linear regression and `GLMClassifier` for binary logistic regression with logit post-evaluation transform.
   - `TreeEnsembleClassifier` for decision tree and random forest classifiers (with multi-tree encoding).
   - `TreeEnsembleRegressor` for decision tree and random forest regressors.
3. **Unified Export API (`SwiftML`)**:
   - Added `CoreMLExportable` protocol with asynchronous `exportCoreML(featureNames:outputName:)` and `writeCoreML(to:featureNames:outputName:)`.
   - Conformed `LinearRegression`, `LogisticRegression`, `DecisionTreeClassifier`, `DecisionTreeRegressor`, `RandomForestClassifier`, and `RandomForestRegressor`.
   - Deprecated JSON-only `exportLinearModel`.
4. **Gap closure**:
   - G-001 resolved for supported model families; MLP/`NeuralNetwork` and `.mlpackage` directory bundles explicitly deferred beyond 3.1.0.

---

### Version 3.2.0: Full Feature Completeness, Native DB Protocols & Deep Vision *(🟢 Completed)*

1. **Native PostgreSQL & MySQL Wire Protocol Drivers (`SwiftDatabase`)**:
   - Implemented pure-Swift network wire-protocol drivers (`PostgreSQLConnection` v3.0 protocol and `MySQLConnection` Client/Server protocol) with zero external C dependencies, fully eliminating `notImplemented` stubs.
2. **Deep Convolutional U-Net Architecture (`SwiftVision`)**:
   - Built a real deep U-Net semantic segmentation convolutional network (`UNetArchitecture`, `UNetDoubleConv`, `UNetDown`, `UNetUp`, `UNetOutConv`) on Apple Silicon MLX GPU/CPU.
3. **Binary Core ML NeuralNetwork Export (`SwiftML`)**:
   - Implemented native binary Protobuf encoding for Core ML `NeuralNetwork` (field 500) supporting `InnerProduct` and activations (`ReLU`, `Sigmoid`, `Tanh`), conforming `MLPClassifier` and `MLPRegressor` to `CoreMLExportable`.
4. **Binary Feature Scaler Export (`SwiftML`)**:
   - Added native binary `Scaler` Core ML protobuf encoding via `CoreMLExporter.exportBinaryStandardScaler` and `writeStandardScaler`.
5. **Numerical Stability & LAPACK Bounds (`SwiftCluster`)**:
   - Resolved LAPACK `dorgqr_` Householder reflector dimension violation in `RandomizedSVD` on rectangular matrices by clamping sketch dimension $l = \min(k + p, \min(M, N))$.
6. **Ecosystem Build Synchronization (`UkrainianNewsClassification`, `SwiftNLP`)**:
   - Conformed `MultinomialNaiveBayes` and `ComplementNaiveBayes` in `SwiftNLP` to `Codable`, fixing model serialization builds in downstream client pipelines.
7. **Dependency Graph Hardening (`Package.swift`)**:
   - Cleaned unused top-level dependency declaration `google/flatbuffers` from `Package.swift`.

---

### Version 3.3.0: Core ML Pipelines, Database TLS & VectorStore Foundation *(🟢 Completed, except database TLS)*

1. **End-to-End Core ML `Pipeline` Export (`SwiftML`, `SwiftPreprocessing`)**:
   - Chaining preprocessors (`StandardScaler`, `OneHotEncoder`) with estimators (`RandomForestClassifier`, `MLPClassifier`) into composite `PipelineClassifier` / `PipelineRegressor` Core ML messages.
   - Modern `.mlpackage` directory bundle serializer format.
   - FP16 ANE quantization flags (`quantizeFP16: true`).
2. **Enterprise Database Security & Writeback (`SwiftDatabase`)**:
   - Apple `Network.framework` (`NWConnection`) TLS/SSL socket handshakes for remote PostgreSQL and MySQL. *(Correction, verified against 3.15.1: native TLS is not implemented; `sslMode: .require` throws instead of connecting in plain text.)*
   - High-throughput batch `DataFrame.toSQL` bulk insert operations. *(Correction, verified against 3.15.1: `toSQL` supports `SQLWriteMode` `.append`, `.replace` and `.failIfExists`; there is no upsert.)*
3. **In-Memory Vector Store & Local Text Embeddings (`SwiftCluster`, `SwiftNLP`)**:
   - In-memory `VectorStore` index supporting Cosine Similarity, Dot Product, and L2 distance.
   - Native `LocalEmbeddingEngine` for on-device RAG text embeddings.

---

### Version 3.4.0 – 3.5.0: Out-of-Core Data, Parquet Engine & Multimodal Perception *(🟢 Completed)*

1. **Out-of-Core & Large-Scale Data Processing (`SwiftDataFrame`)**:
   - `ChunkedDataFrame` and memory-mapped CSV reading for processing datasets exceeding RAM. *(Correction, verified against 3.15.1: there is no `LazyMemoryMappedCSVReader` type.)*
   - Pure-Swift zero-dependency Apache Parquet reader/writer with Snappy decompression. *(Correction, verified against 3.15.1: Zstandard is not supported.)*
   - Precomputed dictionary maps in `DataFrame._columns` and `Schema.fieldMap` for instantaneous $O(1)$ column resolution.
2. **On-Device LLMs & Quantized Execution (`SwiftLLM`)**:
   - 4-bit / 8-bit quantized execution (GGUF / AWQ) on MLX Metal. *(Correction, verified against 3.15.1: `TransformerDecoder.load(directory:)` supports the `llama`, `mistral`, `gemma2`, `gemma3` and `gemma4` model types; Qwen is not supported.)*
   - Token-level constrained grammar decoding for local LLM output. *(Correction, verified against 3.15.1: `JSONGrammarDecoder` keeps output syntactically valid JSON but does not enforce a schema or `Codable` type.)*
3. **Advanced Vision & Multimodal Perception (`SwiftVision`)**:
   - YOLOv8-Seg instance segmentation with proto mask heads. *(Correction, verified against 3.15.1: only the `YOLOSegHead` module and `decodeMask` exist; there is no end-to-end segmentation detector.)*
   - CLIP-style vision-language feature matching on MLX Metal GPU.
   - Apple Accelerate hardware YOLO resizing via `vImageScale_PlanarF` with high-quality resampling. *(Correction, verified against 3.15.1: replaced in 3.15.0 by OpenCV `INTER_LINEAR`-equivalent resampling to match Ultralytics.)*
4. **Multi-Agent Orchestration (`SwiftAgent`)**:
   - ReAct reasoning loops with multi-tool AST pipelines, dynamic backtracking, and normalized tool matching.
5. **Polynomial TreeSHAP (`SwiftExplain`)**:
   - Implemented $O(T \cdot L \cdot D^2)$ exact Shapley value algorithm on Data-Oriented Design flat tree node buffers. *(Correction, verified against 3.15.1: until 3.14.0 `TreeSHAP` enumerated $2^K$ coalitions for up to 12 split features and used seeded Monte Carlo above that; the polynomial path-dependent algorithm shipped in 3.15.0, G-058.)*
6. **Spatial Indexing & Zero-Copy Clustering (`SwiftCluster`)**:
   - `KDTree` spatial index reducing `DBSCAN` neighbor search to $O(N \log N)$ and `VectorStore` zero-copy bounded heap search.
7. **Flat 1D Accelerate Vectorization (`SwiftPreprocessing`, `SwiftForecast`)**:
   - Migrated scalers and Kalman filter matrices to contiguous 1D row-major buffers vectorized via `vDSP_vsubD`, `vDSP_vsdivD`, and `vDSP.sort`.
8. **Swift 6 Actor-Isolated Database Drivers (`SwiftDatabase`)**:
   - Migrated `SQLiteConnection`, `PostgreSQLConnection`, and `MySQLConnection` to `public actor` types for complete data-race freedom.
9. **Nelder-Mead Simplex Optimizer (`SwiftForecast`)**:
   - Derivative-free simplex optimization for automatic MLE fitting of parameters in exponential smoothing models.
10. **Sequential AutoML Engine (`SwiftOptimize`)**:
    - Automated model selection with 3-fold cross-validation.
11. **Native SwiftUI 2D Charts (`SwiftVisualization`)**:
    - Enhanced `SwiftSciChartView` with 2D Heatmaps, Scatter plots, and Histograms.

---

### Version 3.5.1: Pure-Swift Computer Vision, Anomaly Detection, Out-of-Core Joins & Local Agents *(🟢 Completed)*

Targeted architectural enhancements resolving open issues from the ecosystem audit:

1. **Pure-Swift Non-Maximum Suppression (`NonMaximumSuppression`, `SwiftVision`)**:
   - Implemented 100% native pure-Swift NMS algorithm (`NonMaximumSuppression.filter`) with `BoundingBox.area`, `BoundingBox.iou(with:)` and `BoundingBoxSIMD.intersectionOverUnion(with:)` (IoU), completely eliminating `torchvision.ops.nms` and OpenCV dependencies.
2. **Time Series Anomaly Detection (`TimeSeriesAnomalyDetector`, `SwiftForecast`)**:
   - Implemented native statistical anomaly detection (`TimeSeriesAnomalyDetector`, `TimeSeriesAnomaly`, `AnomalyDetectionResult`) on seasonal-decomposition residuals scored with a Median Absolute Deviation robust z-score, resolving G-008 without `statsmodels`. *(Correction, verified against 3.15.1: earlier versions of this entry called it Seasonal Hybrid ESD; it does not run the generalized ESD test.)*
3. **Out-of-Core Hash Join on Chunked DataFrames (`ChunkedDataFrame.join`, `SwiftDataFrame`)**:
   - Added streaming relational `join(_:on:how:)` supporting inner and left join semantics without full dataset in-memory allocations. *(Correction, verified against 3.15.1: other join kinds throw on `ChunkedDataFrame`.)*
4. **95% Confidence Prediction Bounds (`ExponentialSmoothing`, `SwiftForecast`)**:
   - Extended `ForecastResult` with analytical 95% uncertainty intervals (`lowerBound`, `upperBound`) computed via residual standard error expansion.
5. **Unified `LLMModel` Protocol Conformance (`TransformerDecoder`, `SwiftLLM`)**:
   - Conformed `TransformerDecoder` to the public `LLMModel` protocol for uniform streaming token generation across models.
6. **Local Native LLM Reasoning Overload (`ReActAgent`, `SwiftAgent`)**:
   - Added `run(query:model:options:)` overload executing autonomous ReAct agent reasoning loops directly on Apple Silicon without network latency or external APIs.
7. **Lineage Audit Trail & Syntax Extensions (`SwiftAgentEvaluator`, `SwiftAgent`)**:
   - Added support for parameter-labeled AST syntax (`filter(column:condition:)`, `select(columns:)`, `sample(n:)`, `head(n:)`, `tail(n:)`) and transformation lineage tracking.
8. **100% DocC Public API Documentation**:
   - Maintained 100.00% public documentation coverage across all 1,537 API symbols.

---

### Version 3.5.2: Standard Apache Parquet, Pure-Swift NumPy Reader, SQLite Auto-Discovery & Quantile Regression *(🟢 Completed)*

Critical enhancements enabling zero-dependency reading of industry-standard scientific formats and non-parametric model inference:

1. **Standard Apache Parquet Compliance (`ParquetReader`, `SwiftDataFrame`)**:
   - Complete pure-Swift support for industry-standard Apache Parquet files generated by PyArrow, DuckDB, Pandas, and Hugging Face Hub.
   - Parses uncompressed Thrift `PageHeader` at each page offset, handles dictionary pages (`DICTIONARY_PAGE`), decompresses Snappy payload slices per page, unpacks dynamic bit-width `RLE_DICTIONARY` and `PLAIN_DICTIONARY`, decodes multi-level repetition/definition levels, and aggregates repeated nested list schemas (`list<item>`). Bit-exact verified on Hugging Face `go_emotions` (5,427 rows).
2. **Pure-Swift NumPy NPY & NPZ Multi-Dimensional Tensor Reader (`NPYReader`, `NPZReader`, `SwiftDataFrame`)**:
   - Native zero-dependency reader for `.npy` files and `.npz` archive containers. Supports little-endian multidimensional tensors, ZIP64 extended records (`0x0001`), and Deflate decompression via macOS `Compression` framework. Added convenience initializers `DataFrame(npy:)` and `DataFrame(npz:)`.
3. **Automatic SQLite Table Discovery (`DataFrame(sqlite:)`, `SwiftDatabase`)**:
   - Added `DataFrame(sqlite: URL, table: String? = nil)` in `SwiftDatabase`, auto-discovering user tables from `sqlite_master` and mapping SQL query results directly into typed DataFrame columns without manual SQL boilerplate.
4. **Quantile Regression / Pinball Loss in GBDT (`GBDTLoss`, `GradientBoostedTreesRegressor`, `SwiftML`)**:
   - Added `GBDTLoss` (`.squaredError`, `.absoluteError`, `.quantile(alpha:)`) to `GradientBoostedTreesRegressor`. Calculates asymmetric pinball negative gradients and per-leaf optimal quantile estimates, allowing automated 80% / 95% non-parametric confidence bands.
5. **Extended CLI Format Support (`SwiftSciCLI`)**:
   - Enhanced `swiftsci summary` and `swiftsci convert` to inspect and convert `.parquet`, `.npy`, and `.npz` files alongside CSV and Feather.
6. **Scientific Multi-Round Benchmark Harness (`SwiftSciBenchmarks`)**:
   - Robust statistical runner reporting 95% confidence intervals, trimmed mean, and live Mach RSS memory tracking across 40+ performance benchmarks. *(Correction, verified against 3.15.1: `SwiftSciBenchmarks` was retired in 3.13.2; use `Benchmarks/Tools/bench.py`, see `Benchmarks/README.md`.)*

---

### Version 3.6.0: Next-Generation Scaling, Determinism, Memory Safety & Algorithmic Parity *(🟢 Completed)*

*Primary Focus:* Resolving memory-safety invariants under concurrency, strict Scikit-Learn mathematical parity, and next-generation large-scale structures across 4 prioritized sprints.

#### 🔴 Sprint 1: P0 — Critical Memory & Concurrency Safety

1. **ARC Retention of Backing Arrow Buffer (`ArrowDataBuffer`, `SwiftDataFrame`)**:
   - Add strong reference `owner: AnyObject?` to `ArrowDataBuffer` to retain the backing `ArrowTable` or `ArrowArray`.
   - Guarantees zero use-after-free when buffer slices cross asynchronous task boundaries in Swift Concurrency.
2. **Structured GPU Memory Cleanup & `WiredMemoryTicket` Safety (`SwiftPreprocessing`, `SwiftLLM`)**:
   - Remove unstructured `Task { MLX.Memory.clearCache() }` from `WiredMemoryTicket.deinit`.
   - Introduce scoped closure API `withMemoryTicket` ensuring Apple Silicon GPU graphs are evaluated (`MLX.eval()`) prior to cache clearance, preventing out-of-order GPU memory corruption. *(Correction, verified against 3.15.1: no `withMemoryTicket` API exists.)*
3. **Value Semantics & Data Leakage Prevention in `Pipeline` (`SwiftPreprocessing`, `SwiftOptimize`)**:
   - Extend `PreprocessingTransformer` protocol with `copyTransformer() -> any PreprocessingTransformer`. *(Correction, verified against 3.15.1: not adopted; transformers are value types, so copies are independent.)*
   - Enforce deep-copy value semantics in `Pipeline` so concurrent cross-validation folds (`TaskGroup`) operate on strictly isolated transformer states without state contamination.

#### 🟠 Sprint 2: P1 — Mathematical Robustness & Algorithmic Parity

4. **Moore-Penrose Pseudo-Inverse Fallback in `KalmanFilter` (`SwiftForecast`)**:
   - Implement SVD-based Moore-Penrose pseudo-inverse via LAPACK `dgesdd_`: $S^+ = V \cdot \Sigma^+ \cdot U^T$.
   - Replaces naive LU decomposition for innovation covariance $S = H P H^T + R$ when $S$ is singular or ill-conditioned ($R = 0$), preventing fatal `singularMatrix` crashes.
5. **Deterministic PCA Axis Orientation via `svd_flip` (`SwiftCluster`)**:
   - Implement `svd_flip` forcing positive signs on singular vector elements with maximum absolute magnitude in `PCA` and `RandomizedSVD`.
   - Guarantees 100% deterministic axis parity with `sklearn.decomposition.PCA`.
6. **Numerically Stable Variance via Welford's Algorithm & Strict `checkNaN` (`SwiftStats`)**:
   - Replace naive $E[X^2] - (E[X])^2$ formula in `Stats.variance` with two-pass centered deviation accumulation using Accelerate `vDSP_vsubD` and `vDSP_measqvD`.
   - Change default parameter to `checkNaN: true` in `Stats.describe` to eliminate silent NaN propagation.
7. **Unified Missing Value Semantics & `NullStrategy` (`SwiftDataFrame`)**:
   - Introduce internal `validityBitmap: [UInt8]?` in `TypedColumn` for fast bitmask missingness queries.
   - Provide explicit `NullStrategy` (`.nan`, `.drop`, `.zero`) when exporting columns to contiguous Accelerate/MLX feature matrices (`toFeatureMatrix`). *(Correction, verified against 3.15.1: there is no `NullStrategy`; `toFeatureMatrix(_:)` takes only column names, and Arrow export uses `ArrowNullStrategy`.)*

#### 🟡 Sprint 3: P2 — Security, PRNG & Robustness

8. **Zero-Division Defense in `KernelSHAP` (`SwiftExplain`)**:
   - Guard boundary coalition weights against $k(M - k) = 0$ division.
   - Implement exact analytical Shapley calculation for low dimensions ($M \le 2$) without randomized sampling.
9. **`handleUnknown: .ignore` in `OneHotEncoder` (`SwiftPreprocessing`)**:
   - Add `HandleUnknownStrategy` (`.error`, `.ignore`). Unseen categories at inference time produce all-zero vectors instead of throwing runtime exceptions.
10. **Reversible Byte-Level UTF-8 Decoder in `BPETokenizer` (`SwiftNLP`)**:
    - Implement reverse mapping `byteDecoder: [Character: UInt8]`.
    - Reconstruct byte arrays `[UInt8]` prior to `String(decoding:as: UTF8.self)`, ensuring intact reconstruction of Cyrillic, CJK, and compound emojis.
11. **XSS Prevention & HTML Sanitization in `SwiftVisualization` (`SwiftVisualization`)**:
    - Replace raw string interpolation with `JSONEncoder` for label arrays and apply HTML entity escaping to `<title>` and annotations in interactive Plotly exports.
12. **Execution Timeouts in `ReActAgent` (`SwiftAgent`)**:
    - Guard tool invocations with `toolTimeoutSeconds: Double = 30.0` via `withThrowingTaskGroup`, preventing unresponsive tools from locking the reasoning loop.
13. **Comprehensive Transformation Lineage Audit Trail in `SwiftAgentEvaluator` (`SwiftAgent`)**:
    - Introduce immutable `LineageRecord` structures tracking step index, operation type, input/output row counts, and timestamps.
14. **Zero-Heap Bounding Boxes via `BoundingBoxSIMD` (`SwiftVision`)**:
    - Introduce `BoundingBoxSIMD` using flat `SIMD4<Float>` coordinates and integer `classId`, eliminating heap allocations and ARC retain/release overhead during NMS filtering.
15. **Native Database Type Widening in `DatabaseConnection` (`SwiftDatabase`)**:
    - Extend `AnySendableValue` with native `.int64`, `.bool`, `.date`, `.data` representations and add direct SQLite column BLOB reading.
16. **High-Quality Xoshiro256++ PRNG & `randomState` Propagation (`SwiftPreprocessing`, `SwiftML`, `SwiftCluster`)**:
    - Replace linear congruential generator with Xoshiro256++ (period $2^{256} - 1$, passes BigCrush).
    - Expose `randomState: Int?` across `RandomForestClassifier`, `RandomForestRegressor`, `KMeans`, and `PCA` for reproducible experiments.

#### 🚀 Sprint 4: Features & Next-Gen Scaling (v3.6.0 Core)

17. **HNSW Approximate Nearest Neighbor Graph Index (`SwiftCluster`)**:
    - Hierarchical Navigable Small World (`HNSWIndex`) graph search over high-dimensional vector embeddings, delivering $O(\log N)$ sub-millisecond retrieval on collections $>100,000$ vectors.
18. **256-Bin Histogram Quantization in GBDT (`SwiftML`)**:
    - Fast `HistGradientBoostingClassifier` discretizing continuous features into `UInt8` bins.
    - Accelerates split search from $O(N \log N)$ to $O(K)$ via single-pass gradient/hessian histogram accumulation (LightGBM-style).
19. **Concurrent Cross-Validation & Multi-Class Training (`SwiftOptimize`, `SwiftML`)**:
    - Concurrently evaluate cross-validation folds in `AutoML` and train per-class binary estimators in `OneVsRestClassifier` using `withThrowingTaskGroup`. *(Correction, verified against 3.15.1: `AutoML` now runs candidates and folds sequentially for deterministic ordering and bounded memory; `crossValidate`, `GridSearchCV` and `RandomizedSearchCV` still use task groups.)*
20. **Early Stopping Callback with `patience` (`SwiftML`)**:
    - Add `EarlyStopping` callback (`patience`, `minDelta`, `restoreBestWeights`) for `MLPClassifier`, `MLPRegressor`, and `GradientBoostedTrees`.
21. **Compressed Sparse Matrix Storage — CSR / CSC (`SwiftPreprocessing`, `SwiftNLP`)**:
    - Implement `SparseMatrix<T>` with Apple Accelerate Sparse BLAS routines (`sparse_matrix_vector_multiply`), reducing RAM usage $10\times-50\times$ for high-cardinality one-hot encodings and TF-IDF vocabularies.
22. **Concurrent Order Search in `AutoARIMA` / `SARIMA` (`SwiftForecast`)**:
    - Parallelize hyperparameter grid exploration across $(p, d, q) \times (P, D, Q)_s$ via `TaskGroup` evaluated against AIC/BIC criteria.
23. **Native Metal MSL SIMD Kernels for Q4/Q8 Quantization (`SwiftLLM`)**:
    - Custom Metal Shading Language compute kernels (`QuantizedGEMM.metal`) using `simdgroup_matrix` for hardware-accelerated 4-bit/8-bit dequantization and matrix multiply on Apple Silicon GPUs. *(Correction, verified against 3.15.1: the shipped kernels are `q4_0` / `q8_0` GEMV kernels compiled from inline source in `QuantizedLinear.swift`; `Kernels/QuantizedGEMM.metal` is an unbuilt reference copy excluded from the target.)*
24. **Multi-Agent Orchestration & Communication Channels (`SwiftAgent`)**:
    - Asynchronous message bus (`AgentMessageBus` on `AsyncStream`) orchestrating specialized agents (Analyst, Planner, Critic) with parallel tool dispatch.
25. **Batch-Buffered SQLite Ingestion & SCRAM-SHA-256 Authentication (`SwiftDatabase`)**:
    - Buffer SQLite column reads in 1024-row batches and implement standard SCRAM-SHA-256 password authentication via Apple CryptoKit for PostgreSQL.

#### 🧪 Verification & Quality Gate Matrix (v3.6.0)

1. **Compiler Diagnostics**: Zero errors and zero warnings (`-warnings-as-errors`) under Swift 6 Complete Concurrency Checking.
2. **Swift Testing Coverage**: 100% regression pass rate across all 14 modules of the time with new edge-case tests (singular covariance matrices, $M \le 2$ SHAP, unseen categories).
3. **Mathematical Parity Gate**: Verification against Scikit-Learn / SciPy / FilterPy: $\max |y_{\text{Swift}} - y_{\text{Python}}| < 10^{-4}$; `svd_flip` component orientation parity $< 10^{-6}$.
4. **100% DocC API Compliance**: Clean documentation generation with zero DocC warnings via `swift package generate-documentation`.

---

### Version 3.6.1: WordNet Lexicon Expansion, Princeton Ingestion & Database Health Protocols *(🟢 Completed)*

*Primary Focus:* Expanding semantic NLP coverage with a comprehensive core WordNet taxonomy and standard file loader, and introducing connectivity health checks / endpoint symmetry for relational database drivers.

1. **Comprehensive Offline WordNet Taxonomy (`SwiftNLP`)**:
   - Expanded default synsets baseline to ~120 core synsets spanning all major POS categories, physical entities, living organisms, human roles, artifacts, computing, abstract concepts, actions, and qualitative attributes.
2. **Princeton WordNet File Loader & Tokenizer (`SwiftNLP`)**:
   - Implemented pure-Swift loader (`WordNet.load(fromDataFile:pos:)`, `WordNet.load(fromDirectory:)`) capable of ingesting official Princeton WordNet distribution files (`data.noun`, `data.verb`, `data.adj`, `data.adv`).
3. **Database Connectivity Health Protocol (`SwiftDatabase`)**:
   - Added `ping() async -> Bool` to `DatabaseConnection` protocol with zero-allocation test queries for SQLite, PostgreSQL, and MySQL.
4. **Driver Symmetrical Initialization (`SwiftDatabase`)**:
   - Introduced convenience initializers with explicit endpoint parameters (`host:port:user:password:database:sslMode:`) for `MySQLConnection` and `PostgreSQLConnection`.
5. **DocC Documentation Parity**:
   - Fully aligned DocC catalogs with pure-Swift wire-protocol driver capabilities.

---

### Version 3.7.0: GBDT CoreML Export, Data Drift, Modality Inference & 100% Rich Documentation *(🟢 Completed)*

*Primary Focus:* Bridging the Apple Silicon production inference gap with GBDT CoreML export, distribution drift monitoring, automated DataFrame modality inference, leakage detection, and complete elimination of documentation placeholders.

1. **GBDT CoreML Model Export (`SwiftML`)**:
   - Direct export of `GradientBoostedTreesRegressor` models to binary Core ML `.mlmodel` / `.mlpackage` formats with tree weights, shrinkage parameter (`learningRate`), base initial prediction scalar, and node split criteria.
2. **Statistical Data Drift Monitoring (`SwiftStats`)**:
   - 1D Wasserstein Earth Mover's Distance (`Stats.wassersteinDistance`) via cumulative empirical step functions.
   - Population Stability Index (`Stats.populationStabilityIndex`) with quantile binning and Laplace smoothing.
3. **Tabular Modality Inference & Lexical Profiling (`SwiftDataFrame` & `SwiftNLP`)**:
   - Automated detection of `.tabularNumeric`, `.tabularMixed`, `.pureTextNLP`, and `.timeSeries` archetypes (`DataFrame.inferModality()`).
   - Lexical diversity profiling (`CorpusLexicalProfiler`) computing TTR, Hapax Legomena count, and empirical Shannon entropy.
4. **Target Leakage Diagnostics (`SwiftOptimize`)**:
   - Pre-training feature space audit via `TargetLeakageDetector` flagging high Pearson correlations ($|r| \ge 0.98$), Spearman rank monotonicity, and index order alignment.
5. **100% Rich DocC Documentation Coverage (Zero Placeholders)**:
---

### Version 3.8.0: Autonomous Omni-Module Agent, Streaming, Vector Memory & Reactive SwiftUI Controller *(🟢 Completed)*

*Branch:* `feature/3.8.0-swiftagent`  
*Primary Focus:* Elevating `SwiftAgent` into an industrial-grade autonomous scientific reasoning and execution engine with direct interoperability across all SwiftSci modules, real-time streaming, semantic vector memory, loop guard sentries, human-in-the-loop approvals, and reactive `@Observable` SwiftUI dialogue integration.

1. **Omni-Module Sandboxed Tool Suite (`SwiftSciToolbox`)**:
   - `StatisticsInspectionTool`: On-demand Welch's two-sample t-tests, Pearson/Spearman bivariate correlation, and comprehensive descriptive moments via `SwiftStats`.
   - `DataDriftInspectionTool`: Continuous production distribution monitoring via Wasserstein W1 and Population Stability Index (PSI) with automated drift severity triage.
   - `TimeSeriesForecastingTool`: Autonomous actor-isolated ARIMA model fitting and multi-step forecast generation via `SwiftForecast`.
   - `NLPSentimentTool`: Tokenization and sentiment intensity scoring with polarity confidence via `SwiftNLP`.
   - `SafeDatabaseQueryTool`: Sandboxed analytical SQLite inspection with SQL mutation rejection (`DROP`, `DELETE`, `INSERT`, `UPDATE`, `ALTER`, `TRUNCATE`) via `SwiftDatabase`.
2. **Type-Safe Structured Tool Calling (`StructuredAgentTool`)**:
   - Machine-readable JSON Schema parameter definitions (`AgentParameterSchema`, `AgentParameterProperty`) with OpenAI/Anthropic/Apple function calling export (`toFunctionDeclaration()`).
   - Rich execution payloads (`AgentToolOutput`) capturing wall-clock duration, structured text, and contextual metadata.
3. **Short-Term & Long-Term Semantic Vector Memory (`AgentMemory`)**:
   - `SlidingWindowMemory`: In-memory rolling conversational buffer with configurable FIFO capacity.
   - `SemanticVectorMemory`: Semantic retrieval powered by `SwiftCluster.HNSWIndex` (Hierarchical Navigable Small World graphs) with customizable distance metrics (`cosine`, `euclidean`).
4. **Real-Time Event Streaming & Loop Sentry (`ReActAgent.stream`)**:
   - `AsyncStream<AgentStreamEvent>` yielding live thought tokens, tool scheduling/execution events, and conversational answers.
   - Loop Sentry detecting repeating tool call oscillation ($\ge 3$ repeated identical calls) and injecting self-correction guidance.
   - Human-in-the-loop approval requests (`ApprovalRequest`) for sensitive operations.
5. **Reactive SwiftUI Dialogue Architecture (`AgentDialogueController`)**:
   - `@Observable` and `@MainActor` isolated state controller designed for instant integration with SwiftUI views (such as `AgentDialogueView`).
   - Thread-safe streaming message accumulation, thinking indicators, and asynchronous approval callbacks.
6. **100% DocC API Compliance & Zero Placeholders**:
   - 100.00% public symbol documentation (1,902 symbols) verified via automated scripts.

---

### Versions 3.8.1 – 3.17.0 *(🟢 Released)*

These releases are summarized here; the [changelog](../CHANGELOG.md) has the details.

- **3.10.x**: verified local LLM runtime and chat templates, agent schema validation, SQLite memory-safety hardening, `swiftsci` CLI.
- **3.11.0**: SIMD hash joins, prepared-matrix preprocessing, bounded batch inference and memory admission, native Llama 3.2 inference.
- **3.12.0**: `SwiftWorkflow` (the 15th module) with `PCAClassificationWorkflow`, prepared classification / PCA pipelines, vectorized CSV ingestion.
- **3.13.x**: upstream `mlx-swift`, packed quantized checkpoints, model download, Gemma support, standardized benchmark and accuracy campaigns.
- **3.14.0**: GBDT and per-class probability `TreeSHAP`, `ReActAgent` chat templates and `GenerationConfiguration`, vision dataset loaders, `TrainedVisionClassifier`.
- **3.15.0**: native YOLOv8 training, evaluation, checkpoints and ONNX / Core ML export for every size, YOLOv8 classification, exact polynomial `TreeSHAP`, leaner generation memory, seeded sampling, `PipelineCrossValidation`.
- **3.15.1**: corrected `Metrics.prAUC`, new `Metrics.averagePrecision`, and ROC curves that treat every label other than `1` as negative.
- **3.16.0**: YOLO11 detection and classification, multiclass one-vs-rest ROC / PR metrics, persistence for every remaining estimator (`G-067`), persisted and Core ML-exportable `SwiftWorkflow` pipelines, binary-only checks for `LogisticRegression` / `LinearSVC`, and measured `G-056` / `G-057` memory reductions.
- **3.16.1**: `YOLOClassificationDataset(directory:)` rejects YOLO detection splits and image-less class folders and crops detection splits into classification datasets (`G-068`); public YOLO model names (`G-069`).
- **3.16.2**: `TreeSHAP()` defaults to cover weighting, so `baseValue` is the expected training prediction and attributions equal `shap` (`G-070`).
- **3.16.3**: Core ML decision-tree probabilities and `LinearSVC` divergence fixed, `NPZReader` throws instead of skipping entries, and documentation corrected where it promised more than the code does (Phase 0 audit A-020 – A-022, A-033, A-050, A-051).
- **3.17.0**: malformed YOLO labels throw instead of becoming background images, `YOLOv8…` types renamed to `YOLO…` with deprecated aliases, and every API that 4.0 removes marked deprecated, with a [Preparing for 4.0](../Documentation/Preparing-for-4.0.md) guide (audit A-011, A-023, A-030, A-037, A-071, A-003).

### Version 3.16.0: YOLO11, Multiclass Metrics & Complete Model Persistence *(✅ Released)*

Minor release on top of 3.15.x: no breaking API changes against v3.14 / v3.15 (checked with `swift package diagnose-api-breaking-changes`).

#### 1. YOLO11 Detection & Classification (`SwiftVision`) — ✅ shipped

YOLO11 is the most widely used of the newer Ultralytics versions and the closest to v8 (same TAL + CIoU + DFL + BCE loss), so the 3.15 training loop, augmentation, EMA, checkpoints and export emitter are reused.

1. **Version-agnostic detector**: backbone, neck and head as separate parts selected by the model version. `YOLOv8Detector` / `YOLOv8Classifier` stay API-compatible; the general type is added alongside them.
2. **New blocks**: C3k2, C2PSA (attention), depthwise convolutions in the class branch, with Ultralytics weight mapping.
3. **Exporters**: grouped / depthwise convolutions (currently `group = 1`) and attention operations (matmul, softmax over heads) in the ONNX and Core ML writers.
4. **Parity bar as for v8**: exact parameter counts, layer parity against onnxruntime, fine-tune mAP against Ultralytics `val`.

Other versions (YOLOv5 anchor-based, v9, v10, v12) are larger efforts and not scheduled; the general architecture makes them mostly a matter of new blocks later.

#### 2. Multiclass One-vs-Rest ROC & PR Curves (`SwiftOptimize` Metrics) — ✅ shipped

Requested by Saura during 3.15.1 and deferred as new functionality: per-class one-vs-rest ROC / PR curves and AUC / average precision, plus macro and weighted averages, matching scikit-learn (`roc_auc_score(multi_class="ovr")`, `average_precision_score`).

#### 3. Binary-Only `LogisticRegression` & `LinearSVC` Reject Multiclass Targets (`SwiftML`) — ✅ shipped

Both are binary-only but silently accept targets with more than two classes (documented as a known issue in 3.15.1). Throw a typed error for more than two classes and point to `OneVsRestClassifier`. This changes behavior only for input that was already wrong; it is listed in the CHANGELOG.

#### 4. Complete Model Persistence (`SwiftML`, `SwiftNLP`) — Saura gap G-067 — ✅ shipped

Closes Saura gap **G-067**: every estimator Saura trains for its Predict tab must survive an app relaunch. `Sources/SwiftML/Core/ModelPersistence.swift` already covers `LinearRegression`, `LogisticRegression`, `DecisionTreeClassifier/Regressor`, `RandomForestClassifier/Regressor` and `GradientBoostedTreesRegressor`; three estimators still have no `save`/`load`:

1. **`NaiveBayesClassifier` (`SwiftNLP`)**: `Codable` model state (alpha, classes, class log-priors, feature log-likelihoods) with `save(to:)` / `load(from:)`. Its fitted parameters are not public today, so callers cannot work around this.
2. **`OneVsRestClassifier` (`SwiftML`)**: state holding `numClasses`, `classes` and one `LogisticRegressionModelState` per class.
3. **`MLPClassifier` / `MLPRegressor` (`SwiftML`)**: state holding the architecture and hyperparameters, `trainedLayers` (`LayerWeights` is already `Codable`) and `trainedClasses`. A loaded model must predict without reimplementing the forward pass.

Shipped beyond the gap so that every estimator persists: `LinearSVC`, `ComplementNaiveBayesClassifier`, `HistGradientBoostingClassifier` / `HistGradientBoostingRegressor`, and `CalibratedClassifier` (with its base estimator's state).

**Acceptance criteria:**
- Same pattern as the existing model states: public `Codable, Sendable` `...ModelState`, `save(to:) async throws` throwing `notFitted` for an untrained model, `static func load(from:)`.
- Round-trip tests: `predict` / `predictProbability` after `load` match the original model (`< 1e-12`); errors for untrained models and corrupt JSON.
- 100% DocC coverage for the new public symbols; CHANGELOG entry.

#### 5. SwiftWorkflow Implementation — ✅ shipped (persistence and Core ML export)

Approved scope for 3.16: fitted `ClassificationPipeline` / `RegressionPipeline` values persist in a versioned JSON format (`PipelineArtifact`) and export to Core ML as one `PipelineClassifier` / `PipelineRegressor`. The remaining parts of the design document (new composition APIs) stay unscheduled.

#### 6. SwiftLLM Memory Measurement (`G-056` / `G-057`) — ✅ shipped

Peak memory measured against `3.14.0` on AC power with `Benchmarks/LLMMemory`; see the 3.16.0 changelog.

---

### Version 4.0.0: All Apple Platforms (macOS 26 / iOS 26 / visionOS 26) *(✅ Shipped — `v4.0.0`, `0850a068be6d`)*

**Positioning:** native data science and ML that ships inside your Apple app, on-device — aimed at iOS and macOS developers rather than Python data scientists.

**Goal:** one library for every Apple platform (no separate "Lite" fork). The minimum OS is raised to **macOS 26 / iOS 26 / visionOS 26**, a breaking change and therefore a major version. Apple Silicon only.

**Start:** every prerequisite is closed as of v3.16.2; work starts with Phase 0.

**Gate:** Phases 0 and 1 end in written decisions. No Phase 2 code starts until the audit and the spike report exist and the product layout (below) is decided.

**Execution plan:** [4.0 Execution Plan](../Documentation/Design/4.0-ExecutionPlan.md) — PR sequence, branches (every 4.0 PR targets the `release/4.0.0` integration branch; `main` keeps 3.x) and per-PR gates.

#### ✅ Prerequisites

- v3.15.0 tagged (PR #108 CI green). ✅
- Close **G-056 / G-057** (SwiftLLM memory). ✅ Measured in 3.16.0.
- Close **G-059** (read YOLO checkpoint image size and class names). ✅ Shipped in 3.15.0.
- Close **G-060** (YOLO inference image size). ✅ Shipped in 3.15.0.

#### Phase 0 — Honest Code Audit

Before any 4.0 code changes, audit the whole codebase for compromises: places where the code, its documentation or its release history do less than they claim. 4.0 is the one release where breaking fixes are allowed, so the findings feed Phase 3. The audit only records findings; fixes are planned from it.

1. **Semver and API evolution.**
   - New public API shipped in patch releases: `Metrics.averagePrecision` in 3.15.1; `YOLOClassificationDataset(croppingDetectionSamples:into:)` and `modelName` in 3.16.1.
   - Public enums that clients may switch over exhaustively, such as `AutoMLStrategy`. Without library evolution, adding a case is source-breaking.
   - Write down a release policy for what may go into a patch, a minor and a major version, and decide which enums become extensible structs in 4.0.
2. **Features narrower than their names.**
   - `AutoML` only selects among fixed baseline models; hyperparameter search is "intentionally not offered yet".
   - `YOLOv8*` type names also cover YOLO11.
   - Every other API whose documentation says "not yet", "only" or "approximation".
3. **Documentation versus code.** Check every "every", "all", "exact" and "equal to scikit-learn / Ultralytics" claim against code and tests. Resolve the *Correction* notes in this file.
4. **Silent failure paths.**
   - `try?` that turns I/O errors into empty results, for example directory listings.
   - `fatalError`, force unwraps, `@unchecked Sendable`, and preconditions reachable from public input.
5. **Known failures and gaps.**
   - Untriaged benchmark conformance failures from the 3.16 follow-up: Core ML probabilities and `LinearSVC` NaN weights.
   - `known-failures` in `Benchmarks/Specs` (pandas NIST Wampler).
   - Open gaps in Saura's `SWIFTSCI_GAPS.md`.
6. **Platform compromises.** The whole-file `#if os(macOS)` guards (28 counted when this plan was written; recount them exactly), `#available` checks, and macOS-only behavior without a CPU fallback. This feeds Phase 2.
7. **Deprecations and leftovers.** 3.x deprecated parameters, duplicated code paths, `TODO` / `FIXME` markers, and test-only workarounds such as long timeouts or skipped tests.
8. **Model lifecycle consistency.** For every estimator and model family, record how it does training, evaluation, persistence, inference and Core ML export: method names, sync versus `async`, error types, which steps are missing. This decides whether Phase 3 introduces one shared lifecycle.

**Output:** [`Documentation/Audit/4.0.0.md`](../Documentation/Audit/4.0.0.md) — ✅ done (3 P0, 18 P1, 17 P2; A-035 withdrawn); Phase 3 below is finalized from it. Each finding records severity, evidence (file and line, test, or release), and a decision: fix in 4.0 (breaking or not), document honestly, or keep with a reason. Phase 3 is finalized from it.

**Input:** [Parallelism audit](../Documentation/Audit/PARALLELISM_AUDIT.md). It covers every estimator's fit and predict paths and compute backends, and proposes a worker-scaling benchmark. Its findings feed items 2, 3 and 6.

#### Phase 1 — Spike

**Status:** ✅ [spike report](../Documentation/Design/4.0-Spike.md) done; decisions D1 – D3 approved 2026-12-05. Measured: compile survey on iOS, visionOS and both simulators; MLX on the iOS simulator (does not start); app size; Foundation Models on macOS. On a physical iPhone 15 Pro (2026-12-05): MLX runs on the GPU, YOLOv8n takes 21.5 ms at 640×640, and the app's peak footprint is 185 MB (spike §2a).

1. Build for `generic/platform=iOS` and the iOS / visionOS simulators; record every compile error.
2. Check that MLX builds and runs on the iOS simulator.
3. Measure the app size added by MLX and peak memory on a physical iPhone.
4. Build the CPU-capable modules for iOS **with MLX excluded**, to show the CPU path stands on its own.
5. Evaluate Apple Foundation Models as an on-device LLM backend for `SwiftAgent`.

**Decisions this phase must make** (not defer to Phase 2):

- **Product layout.** Whether a separate MLX-free core product is needed, based on the measured MLX app size. If yes, define which modules and types belong to it.
- **MLX on iOS / visionOS: go or no-go.** If no-go, 4.0 still ships on iOS and visionOS with the CPU paths only, and MLX stays macOS-only.
- **Foundation Models** as a `SwiftAgent` backend: adopt, defer or drop.

**Output:** `Documentation/Design/4.0-Spike.md` with the measurements, the compile-error list and these decisions.

#### Phase 2 — Platform Enablement

1. ✅ **`Package.swift`** (#130): `platforms: [.macOS(.v26), .iOS(.v26), .visionOS(.v26)]`. MLX sits behind a default-on package trait `MLX` (spike decision D1), linked through `.when(platforms: [.macOS], traits: ["MLX"])` until 2-D; code guards use `#if canImport(MLX)` (see the [execution plan](../Documentation/Design/4.0-ExecutionPlan.md)). CI builds iOS, visionOS and CPU-only macOS on every PR, non-blocking until item 2 is done. Fix A-080 (`SwiftVision` declares MLX) and A-081 (unguarded `ScopedGPURead`). MLX is enabled on iOS / visionOS only after a device smoke test passes (D2). CI iOS and visionOS build jobs land in the same PR.
2. **Replace the 27 whole-file `#if os(macOS)` guards** (exact list in audit §6.1) with the `MLX` trait plus Accelerate CPU paths:
   - `SwiftML`: `LinearRegression`, `LogisticRegression`, `LinearSVC`, `Losses`.
   - `SwiftCluster`: `KMeans`, `PCA`, `PCAComputation`, `TSNE`, `RandomizedSVD`.
   - `SwiftLLM` core (format parsers split from MLX array construction, A-061), `SwiftPreprocessing` `HardwareRouter`, `SwiftVision` `CLIPProjector` and `YOLOSegHead`, `SwiftWorkflow` `PCAClassificationWorkflow`.

   The CPU path is the baseline, not a fallback added after MLX works: each module above must build and pass its tests with the `MLX` trait off.
3. **Memory and thermal awareness in `HardwareRouter`**: `os_proc_available_memory()` and `ProcessInfo.thermalState`.
4. Mark truly macOS-only APIs with `@available(iOS, unavailable)` / `@available(visionOS, unavailable)`.
5. Remove the 7 now-redundant `#available(macOS 14/15)` checks.

**Spike decisions (approved 2026-12-05):** D1 MLX behind a package trait; D2 MLX on iOS / visionOS after a device smoke test, CPU baseline regardless; D3 Foundation Models as an opt-in `SwiftAgent` backend in Phase 4. See the [spike report](../Documentation/Design/4.0-Spike.md).

#### Phase 3 — Breaking API Changes

Finalized from the [Phase 0 audit](../Documentation/Audit/4.0.0.md) §10. One PR per item, in this order; each adds its entries to the migration guide.

1. **Remove 3.x deprecations** (A-070, A-071, A-023): the 14 `@available(*, deprecated)` declarations, including `DataFrameError` / `MLError`, JSON-only `CoreMLExporter.exportLinearModel`, `WiredMemoryTicket` / `WiredMemoryManager`, and the `LLMGenerationOptions` sampling aliases; the TreeSHAP legacy `maxExactFeatures`, `approximationSamples`, `permutationSeed`; `TextPipeline` and `MultinomialNaiveBayes`. All of these are deprecated since 3.17.0 at the latest; [Preparing for 4.0](../Documentation/Preparing-for-4.0.md) is the starting point for the migration guide.
2. **Typed errors instead of crashes** (A-039): typed resource-limit errors (memory, model size, input size), and thrown errors in place of `precondition`s reachable from public input (`SparseMatrix`, `RoPEEmbedding`, `TransformerDecoder`, CSV parsing, `HNSWIndex`).
3. **Value types for unsynchronized `@unchecked Sendable` classes** (A-038): `LabelEncoder`, `OneHotEncoder`, `OrdinalEncoder`, `ColumnTransformer`, `HashingVectorizer`, `PlattScaling`, `IsotonicRegression`, `CoxProportionalHazards`, `KDTree`. The remaining `@unchecked` types document what makes them safe, checked in CI.
4. **Extensible option types** (A-002): option-like public enums (`AutoMLStrategy`, `GBDTLoss`, `AutoARIMACriterion`, `TreeNodeWeighting`, `YOLOSize`, and the rest of the audit's list) become structs with static members. Error enums stay enums.
5. ✅ **Honest names** (A-011): shipped early in 3.17.0. `YOLOv8Detector` / `YOLOv8Classifier` / `YOLOv8ClassificationModel` / `YOLOv8Scale` / `YOLOv8Size` are now `YOLO…`, with deprecated `YOLOv8…` typealiases kept through 4.x. 4.0 needs no change here.
6. **No silent results** (A-031, A-032, A-034, A-036): `GroupedDataFrame.agg` / `transform` throw; silhouette becomes `Double?`; silent `try?` paths surface as `nil` or diagnostics.
7. ✅ **One model lifecycle** (A-040, A-003): shipped in `v4.0.0`. `fit` is `async throws` everywhere; `save(to:)` / `load(from:)` for every `SwiftML`, `SwiftForecast` and `SwiftCluster` model; shared `Fittable` / `Persistable` protocols (`Sources/SwiftDataFrame/Core/ModelLifecycle.swift`) with `CoreMLExportable`; the unused `Estimator` / `Predictor` / `DataTransformer` protocols are removed. YOLO keeps `train` and adopts `save` / `load`. Two requirements landed to prepare for 4.1 (Local Adaptive Learning, below):
   - **Room for incremental learning.** `Fittable` (`associatedtype FitInput: Sendable`) and `Persistable` leave room for `IncrementalFittable` to be added in 4.1 with zero breaking changes.
   - **Saved state, not only parameters.** `KalmanState` (`Sources/SwiftForecast/Results/ForecastResults.swift:123`) already conforms to `Sendable, Codable, Equatable` in `v4.0.0`, and `KalmanFilter` persists both `(x0, P0)` and running `(x, P)` across restarts. 4.1 generalizes this with a versioned validated state envelope and restart-equivalence tests for all incremental models and drift detectors.
8. **One enum shape on every platform** (A-082).
9. **Sandbox-friendly, security-scoped file access** for all readers and writers.
10. **Adaptive `SwiftVisualization` views** for compact and regular size classes.
11. **Migration guide 3.x → 4.0**, started by item 1 and extended by each later item.

#### Phase 4 — Mobile Features

1. **Camera ingestion**: `CVPixelBuffer` input for `YOLODetector`.
2. **Resumable training**: resume from a checkpoint with optimizer state, epoch counter, scheduler position and EMA. Per-epoch, best and periodic checkpoints already shipped in 3.15.0 (`G-064`); see audit A-016.
3. **Core ML export** as the main deployment path.
4. **YOLO training throughput and memory** (`SwiftVision/YOLO`). Halving activation memory matters on iPhone as much as speed on a Mac. Today's training step:
   - runs every convolution, activation and gradient in `Float32`;
   - runs `valueAndGrad` without `compile()`, and pads targets to each batch's own box maximum (`YOLODetectionBatch.targets()`), so array shapes change from batch to batch;
   - decodes, letterboxes, builds mosaics and applies affine, HSV and flip transforms in per-pixel Swift loops over `[Float]` (`YOLODetectionAugmentation.swift`);
   - prefetches one batch and reads the losses with `.item(Float.self)` every batch, which waits for the GPU (`YOLODetectionTraining.swift`).

   Planned changes, each measured on its own:
   1. **Mixed precision**: `bfloat16` forward and backward; master weights, optimizer state, EMA, BatchNorm statistics and the loss stay `Float32`. Opt-in at first; the default is chosen from the measurements, including on M1 / M2, which have no native `bfloat16`.
   2. **Compiled training step**: `compile()` with BatchNorm running statistics as explicit state, and the target box count padded to fixed buckets (16, 32, 64, 128) so shapes stay stable.
   3. **Augmentation**: decode to `UInt8` and use `vImage` warps, or move normalization, HSV and flip onto the GPU for the whole batch.
   4. **Pipeline**: a prefetch queue of several batches, `asyncEval`, and losses kept on the GPU and read only when progress is reported.

   **Acceptance:** a recorded `Float32` baseline (images per second, peak memory) on a named Mac before any change; mAP after fine-tuning within the tolerance of that baseline; seeded determinism tests still pass. The release notes report measured speedups only. The same changes apply to classification training. These changes are additive, so they may ship in a 3.x minor release if they are ready before 4.0.

5. **Foundation Models backend** (spike decision D3): `FoundationModelsLLM` conforming to `LLMModel` under `#if canImport(FoundationModels)`, with a runtime availability check, delta streaming from cumulative snapshots, and context-size reporting (8,192 tokens measured). Native `Tool` / `@Generable` integration comes after 4.0.

6. **AutoML hyperparameter search** (`SwiftOptimize`, in scope for 4.0 by the maintainer's decision of 2026-12-06). Today `AutoML` only ranks a fixed set of baseline models with default hyperparameters (`AutoMLStrategy.modelSelection`); tuning needs a separate `GridSearchCV` or `RandomizedSearchCV` per estimator.
   - **Design note first** (`Documentation/Design/AutoML-Search.md`), approved before code: typed search spaces per model family (integer, real and log-scale ranges, categorical choices), how a candidate is built from a sampled point, the search budget (trials, time, cancellation), seeding and determinism, and how results enter the existing leaderboard.
   - **Strategies:** grid and random search over those spaces, added as new `AutoMLStrategy` members. This builds on Phase 3 item 4, which turns `AutoMLStrategy` into an extensible struct, so later strategies (successive halving, Bayesian search) are additive in 4.x.
   - **Preprocessing search:** scaler and imputer choices as part of a candidate, fitted inside each cross-validation fold so no fold sees another fold's statistics.
   - **Mobile:** runs on the CPU path on iOS and iPadOS; respects `ComputeConditions` (thermal state, Low Power Mode) through a budget the caller can lower.
   - **Acceptance:** on the existing benchmark datasets, tuned candidates score at least as well as the baseline `modelSelection` leaderboard under the same folds; a fixed seed reproduces the same leaderboard; cancellation stops within one trial.

#### Phase 5 — Quality

1. **CI matrix**: macOS tests; iOS and visionOS builds; iOS simulator tests for the CPU modules.
2. On-device benchmarks (iPhone, iPad, Vision Pro). Together with step 13 (MLX on iOS), measure on a physical device:
   - training time per epoch on the GPU (MLX) against the CPU path;
   - peak memory footprint;
   - thermal state and throttling over a long run;
   - stability of training for an extended time;
   - training while an interactive chart updates at the same time.
3. `.spi.yml` for Swift Package Index platform badges and documentation.
4. DocC platform-availability annotations.

#### Phase 6 — Proof & Release

1. **iOS demo app** in `Examples/`: offline CSV analysis, forecasting, camera object detection.
2. Cookbook chapter **"On-device on iPhone"**.
3. `4.0.0-beta.N` tags tested with Saura (macOS) and the demo app, then **4.0.0**.

#### ⚠️ Risks

- **MLX binary size** — may require a separate non-MLX core product; decided in Phase 1.
- **MLX on the iOS simulator** — GPU paths may be limited or unavailable there.
- **MLX on iOS / visionOS at all** — if the spike says no-go, iOS and visionOS ship CPU-only; the release does not wait for MLX.
- **LLMs on iPhone** — only small quantized models are realistic.
- **Minimum OS 26** — an accepted trade-off: it simplifies the code but excludes devices and users that cannot update. Clients that need older systems stay on 3.x.

### Version 4.1.0: Local Adaptive Learning *(📋 Planned — Additive Minor Release, Zero Breaking Changes to `4.0.0`)*

SwiftSci `4.0.0` (`v4.0.0`, `0850a068be6d`) shipped cross-platform OS 26 support, unified `Fittable` / `Persistable` / `CoreMLExportable` lifecycles, and verified `KalmanState: Sendable, Codable, Equatable` (`Sources/SwiftForecast/Results/ForecastResults.swift:123`). However, SwiftSci cannot yet build a model that keeps learning inside an app: taking each new observation, checking its previous error, updating its state, detecting distribution drift, verifying prequential improvement, and resuming identically after restart. `4.1.0` adds this as one cohesive, strictly additive capability with **zero breaking changes** to `4.0.0` public APIs.

**What is missing today** (verified against shipped `v4.0.0`, `0850a068be6d`):
- No `IncrementalFittable` protocol or single-observation `update(_:)` API on `SwiftML` / `SwiftForecast` models.
- No online linear/logistic learners (`RLS`, `SGD`, `PassiveAggressive`), Hoeffding tree, or adaptive online forecasting wrappers.
- No drift detectors (`ADWIN`, `PageHinkley`) or opt-in drift-reactive learner composition.
- No prequential (test-then-train) evaluator.
- No thin per-user `AdaptationSession` actor for serialized on-device predict/update/checkpoint lifecycles.
- *(Correction vs earlier draft: `KalmanState` is **already** `Sendable, Codable, Equatable` at `Sources/SwiftForecast/Results/ForecastResults.swift:123` and `KalmanFilter` already persists running `(x, P)` in `v4.0.0`; `4.1.0` extends versioned validated persistence + restart-equivalence guarantees to all new incremental models and drift detectors.)*

**Audited Architectural Decisions (5 core contracts):**
1. **Incremental Protocol (`SwiftDataFrame/Core/ModelLifecycle.swift`):** Add a base synchronous `IncrementalFittable: Sendable` protocol (`associatedtype Observation: Sendable`, `mutating func update(_ observation: Observation) throws`, `var observationCount: Int { get }`) mirroring `Fittable.FitInput`, plus an async batch convenience extension (`update(contentsOf:)`). Contextual bandits do **not** conform (bandits update on `(context, action, reward)` rather than supervised observations).
2. **2-Layer Drift Detection (`ADWIN`, `PageHinkley`):** Strict separation between pure value-type `DriftDetector` state machines (`mutating func update(_ error: Double) throws -> DriftStatus`, never auto-resetting) and an opt-in `DriftAwareLearner<Model, Detector>` wrapper configured with an extensible `DriftPolicy` struct.
3. **Versioned Persistence & Restart Equivalence:** Every incremental model and drift detector persists through a versioned, validated state envelope (`schemaVersion`, `modelKind`, `featureCount`, `observationCount`, `rngState`, `isFinite`, SPD/covariance checks, `FlatTreeValidation`) via `SecurityScopedFileAccess` atomic writes. Mandatory restart-equivalence test for every conforming type: `update(0..<N) -> save -> load -> update(N..<M)` must match continuous `update(0..<M)` within tight numerical tolerance.
4. **Scope Discipline (`4.1.0` vs `4.2.0`):** Keep `4.1.0` focused on core online learning, drift detection, prequential evaluation, and sessions. Defer `ContextualBandit` (`LinUCB`, `ThompsonSampling`) out of mandatory `4.1.0` core into `4.2.0` alongside `AdaptiveRandomForest`, RL, and multi-agent learning.
5. **Thin Per-User Sessions:** Provide a thin `actor AdaptationSession<Model: IncrementalFittable & Persistable>` handling serialized `predict`/`update`/`save`, atomic checkpointing via `SecurityScopedFileAccess`, debounced autosave, and a configurable state-size cap. User identity, CloudKit sync, and retention policy remain in the host app.

**Phased Delivery (`4.1.0` — Phases 0–5):**
- **Phase 0 — Spec & Guardrails:** Finalize `Documentation/Design/4.1-AdaptiveLearning.md` and lock zero-breaking-change invariants against `v4.0.0`.
- **Phase 1 — Shared Foundation (`SwiftDataFrame`, `SwiftOptimize`):** `IncrementalFittable`, `OnlineModelStateEnvelope`, `DriftDetector` (`ADWIN`, `PageHinkley`), `DriftStatus`, `DriftPolicy`, `DriftAwareLearner`, and `PrequentialEvaluator` (predict-then-update).
- **Phase 2 — Incremental Models (`SwiftML`, `SwiftForecast`):** Online linear & logistic regression (`AdaptiveLinear` — Welford/Chan moments, RLS with forgetting factor $\lambda$ & SPD conditioning, SGD/Passive-Aggressive with strict non-finite rejection), `HoeffdingTree` (tie-breaking $\tau$ + `FlatTreeValidation`), and `IncrementalFittable` conformance + restart-equivalence tests for `KalmanFilter` and adaptive exponential smoothing.
- **Phase 3 — Sessions & Hardening (`SwiftML` / `SwiftDataFrame`):** `actor AdaptationSession<Model>` (serialized access, debounced atomic checkpoints, state-size caps, task cancellation, adversarial corrupt-envelope tests).
- **Phase 4 — Proof of Concept (`Examples/`):** Small Mac & iPhone/iPad game whose opponent learns player tactics online, detects mid-game style shifts via `ADWIN`/`PageHinkley`, and adapts without restart — measured by win rate before/after shift and recovery time vs a static baseline.
- **Phase 5 — Quality & Release (`4.1.0`):** 100% DocC coverage & snippet verification, CPU-only (`--disable-default-traits`) + MLX CI green, restart-equivalence & adversarial persistence suites green, and `4.1.0` changelog/migration notes.

Code lands in existing modules (`SwiftDataFrame`, `SwiftML`, `SwiftForecast`, `SwiftOptimize`); no new module is added unless shared infrastructure justifies one.

**Version 4.2.0 and later:** `ContextualBandit` (`LinUCB`, `ThompsonSampling`), `AdaptiveRandomForest`, reinforcement learning, multi-agent learning, adaptive simulation, expanded on-device GPU training, and interactive visualization.

---

## 🏛 Integration Guidelines for Client Applications

Thanks to its modular design, SwiftSci seamlessly integrates into applications following clean architecture:

* **View Models:** All model initialization, dataset loading (`SwiftDataFrame`), and preprocessing pipeline configurations reside in the View Model layer.
* **Background Tasks:** Method calls like `.fit()` for compute-heavy algorithms (e.g. Random Forest or `MLX` graph evaluations) should be executed inside isolated background tasks (`Task.detached { }`) to prevent main thread blocking and maintain smooth 120Hz UI rendering.
* **Complexity Encapsulation:** Low-level Arrow memory buffers are internal, and most APIs take and return Swift arrays and value types. Some public APIs do expose `MLXArray` (for example `LinearSVC.weights`, `LogisticRegression.predictProbability(X:)` and the YOLO and LLM modules); keep `MLXArray` values inside the task or actor that created them.


