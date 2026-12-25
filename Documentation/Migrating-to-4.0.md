# Migrating to SwiftSci 4.0

SwiftSci 4.0 is in development on `release/4.0.0`. This guide grows with each 4.0 pull request: every
source-breaking change gets an entry here and in the `CHANGELOG` `[4.0.0]` section. For what you can do on 3.17
before 4.0 ships, see [Preparing for 4.0](Preparing-for-4.0.md).

Start on 3.17.x and fix every SwiftSci deprecation warning first. Each warning names the replacement, and the
removed APIs below are exactly the ones those warnings point at.

## Platforms

- **Minimum OS:** macOS 26, iOS 26 (including iPadOS) and visionOS 26. Apps that support older systems stay on 3.x.
- **MLX is a package trait,** `MLX`, on by default. It links on macOS and iOS / iPadOS. To build without it, set
  `traits: []` on the SwiftSci package dependency.
- **visionOS has not been tested on a device.** It builds, MLX is not linked there, and every route runs on the CPU.
  Types that always run on MLX (YOLOX, YOLOv8/11, `TransformerDecoder`, `UNetSegmentationModel`, `CLIPProjector`)
  are not available on visionOS.
- **iOS simulator:** MLX cannot start there, so `HardwareRouter` resolves every request to `.cpu`.

## Removed APIs

All of these were deprecated in 3.17.0 or earlier.

| Removed | Use instead |
| --- | --- |
| `DataFrameError`, `MLError` | `SwiftMLError`. They were typealiases of it, so `catch` clauses and `throws:` checks change only in name. |
| `MultinomialNaiveBayes` | `NaiveBayesClassifier`, an actor with `async` `fit` / `predict`. It takes integer class labels, so map string labels to indices (for example with `LabelEncoder`). `ComplementNaiveBayes` is unchanged. |
| `TextPipeline` | The two steps it wrapped: `TFIDFVectorizer` (`fit`, then `transform` the documents) and `NaiveBayesClassifier` on the resulting matrix. |
| `TreeSHAP(permutationSeed:weighting:)` | `TreeSHAP(weighting:)`. The seed had no effect since 3.15.0. |
| `TreeSHAP.permutationSeed`, `TreeSHAP.maxExactFeatures`, `TreeSHAP.approximationSamples` | Nothing. TreeSHAP is exact and deterministic. |
| `AutoARIMA.maxIterations`, `AutoARIMA(…, maxIterations:, …)` | `maxCandidates`, with the same meaning. |
| `LLMOptions.temperature`, `.topP`, `.topK`, `.repetitionPenalty` | `LLMOptions.sampling.temperature` and the other fields on `sampling` (`Float` instead of `Double` for temperature and top-p). The `LLMOptions(temperature:topP:topK:repetitionPenalty:maxTokens:)` initializer stays. |
| `Predictor`, `Estimator`, `DataTransformer` | No SwiftSci type conformed to them. Use `ClassifierEstimator` or `RegressorEstimator`. |
| `CoreMLExporter.exportLinearModel`, `CoreMLExporter.CoreMLModelSpec` | They wrote JSON metadata, not a model Core ML can load. Use `model.exportCoreML()` or `CoreMLExporter.exportBinaryLinearModel`. |
| `ZeroShotImageClassifier` | `VisionImageClassifier`. It was a typealias. |
| `WiredMemoryManager`, `WiredMemoryTicket` (SwiftPreprocessing) | They only limited how many tasks held a ticket. For byte admission use `MemoryBudget` and `MemoryReservation`. For MLX wired-memory limits use MLX's own `MLX.WiredMemoryManager` and `MLX.WiredMemoryTicket`. Their policies differ, so test the replacement. |

Kept: the `YOLOv8Detector`, `YOLOv8Classifier`, `YOLOv8ClassificationModel`, `YOLOv8Scale` and `YOLOv8Size`
aliases in `SwiftYOLO` stay, still deprecated, through 4.x.

## YOLOv8 and YOLO11 move to `SwiftYOLO`

The Ultralytics port is AGPL-3.0, so it leaves `SwiftVision`, which is now MIT (its YOLOX files: Apache-2.0). Add the
`SwiftYOLO` product and `import SwiftYOLO` to keep using `YOLODetector`, `YOLOClassifier` and the other YOLO types.
`NeuralObjectDetector`'s `.yolo(detector)` engine becomes `.model(detector)`. For a detector without the AGPL, use
`YOLOXDetector` in `SwiftVision`; the DocC article "Moving from YOLODetector to YOLOXDetector" maps each call.

## Routing on `.auto`

`HardwareRouter` compares cells (rows × features) against thresholds measured per platform, instead of row counts.
On a Mac, medium-sized linear models now stay on the CPU. `MLPClassifier` and `MLPRegressor` report `.cpu`, the device
they always trained on. Pass `.cpu` or `.gpu` explicitly where a workflow needs a fixed numerical path.

## Errors instead of crashes

Preconditions that public input could reach now throw typed errors instead of trapping, and overflow / backend-limit
guards use a dedicated `SwiftMLError` case.

| Before (3.x) | Now (4.0) |
| --- | --- |
| `SparseMatrix(rowCount:colCount:values:colIndices:rowPointers:)`, `SparseMatrix(rowCount:colCount:format:values:innerIndices:outerPointers:)`, `SparseMatrix(dense:format:tolerance:)` trapped on negative sizes, mismatched lengths, non-monotonic outer pointers, or out-of-range indices (or ignored ragged dense rows). | All three initializers are `throws` (`SwiftMLError.invalidInput` for invalid sparse components, `SwiftMLError.dimensionMismatch` for ragged dense rows). Add `try`. Subscript indexing remains an `Array`-style trap on out-of-bounds indices. |
| `RoPEEmbedding(dimensions:base:scale:traditional:scaling:)` trapped in `precondition` when scaling was configured with invalid values. | `throws` (`SwiftMLError.invalidParameter`) for odd or non-positive `dimensions`, non-finite or non-positive `base` or `scale`, or invalid `scaling`. Add `try`. |
| `Llama3RoPEScaling(...)` and `LLMConfig(...)` trapped on invalid scaling or head layouts via `precondition`. | Both keep non-throwing value initializers and add `validate() throws` (`SwiftMLError.invalidParameter`). `TransformerDecoder` runs `try config.validate()` before building layers. |
| `TransformerDecoder(config:tokenizer:)` and `TransformerDecoder(vocabSize:tokenizer:dimensions:numHeads:maxSeqLen:)` trapped on invalid configurations. | Both are `throws` (`SwiftMLError.invalidParameter`). Add `try`. |
| `HNSWIndex(metric:M:efConstruction:efSearch:seed:)` trapped on invalid `M`, `efConstruction`, or `efSearch`; `search` trapped on `topK <= 0`. | `init` is `throws` (`HNSWError.invalidParameter(name:value:requirement:)`); add `try`. `searchValidated(query:topK:efSearch:)` throws on non-positive `topK` or `efSearch`, while `search` returns `[]` for `topK <= 0`. Exhaustive `switch` statements over `HNSWError` must handle `.invalidParameter`. |
| Overflow and backend-limit guards threw `SwiftMLError.invalidParameter` or `SwiftMLError.invalidInput`. | `SwiftMLError.resourceLimitExceeded(resource: ResourceLimit, detail: String)` with `ResourceLimit` (`.inputSize`, `.modelSize`, `.backendWorkspace`) replaces 17 limit guards across `PCA`, `PCAComputation`, `PCAFullSVDLayout`, `RandomizedSVD`, `ChunkedDataFrame`, `DataFrame+Matrix`, `DataFrame+Pivot`, `IndexedNumericBatch`, `PreparedNumericBatch`, `GGUFParser`, `LinearRegression`, `LogisticRegression`, `ScopedGPURead`, and `StandardPreprocessingPlan`. Caller-set byte budgets still report `MemoryAdmissionError`. Exhaustive `switch` statements over `SwiftMLError` (and its typealiases) must handle `.resourceLimitExceeded`. |

The remaining preconditions in `SystemsCSVParser` and `CSVEagerReader` are internal invariants that public input
cannot reach, because public entry points validate `maxRows` and `chunkSize` before calling them.

## Adaptive `SwiftVisualization`

`ChartType` adds `.area`, `.boxPlot`, `.radar`, `.donut`, `.cartesian`, and `.polar`, so exhaustive `switch` statements
over `ChartType` must handle the six new cases. `SwiftSciChartView` adapts to size classes and Dynamic Type, supports
uncertainty bands (`lowerBound` / `upperBound`), LTTB decimation (`ChartDecimator` / `ChartOptions.maxRenderedPoints`),
`ChartMathSampler` (`ChartSeries.function` / `.parametric` / `.polar`), CC0 `ChartColormap` and `ChartTheme` styling,
`ChartRenderer` / `SpriteKitChartView` (with `Canvas` fallback on visionOS), `renderPNGData`, and offline
`ChartExporter.renderSVG`.

## Value types for transformers and models

Nine types that were previously `@unchecked Sendable` reference classes without synchronization (`LabelEncoder`,
`OneHotEncoder`, `OrdinalEncoder`, `ColumnTransformer`, `HashingVectorizer`, `PlattScaling`, `IsotonicRegression`,
`CoxProportionalHazards`, and `KDTree`) are now `Sendable` value-type `struct`s. For the types with `fit` / `fitTransform`
(`LabelEncoder`, `OneHotEncoder`, `OrdinalEncoder`, `ColumnTransformer`, `PlattScaling`, `IsotonicRegression`, and
`CoxProportionalHazards`), those methods are `mutating`, so bindings must use `var` rather than `let`, and assigning
or passing an instance produces an independent copy:

```swift
// 3.x
let encoder = OneHotEncoder()
try encoder.fit(categories)
let alias = encoder // shared reference

// 4.0
var encoder = OneHotEncoder()
try encoder.fit(categories)
var copy = encoder // independent copy
```

`HashingVectorizer` and `KDTree` are immutable after initialization and gain `Sendable` value semantics directly.

Remaining mutable reference types that retain `@unchecked Sendable` now enforce internal `NSLock` synchronization:
- `RegressionPipeline` shares `ClassificationPipeline`'s `NSLock` state coordinator (concurrent fits and fits overlapping predictions are rejected).
- `JSONGrammarDecoder`, `KVCache`, and `PagedKVCache` synchronize all mutable state under internal `NSLock`s.
- `TransformerDecoder` serializes weight loading, `forward`/`prefill`, compile cache lookups, and `generationConfiguration` updates under an acyclic `moduleLock` → `cacheLock` / `configLock` lock hierarchy.
- `YOLOXTrainer` keeps `requestStop()` non-blocking via `stopLock` while synchronizing `ema`, `bestParameters`, and single-flight `train()` exclusion (`VisionError.invalidInput` on overlapping calls) via `stateLock`.

## No silent failures

Operations that previously hid errors behind default values, empty outputs, or skipped columns now throw typed errors
or surface explicit diagnostics:

| API | 3.x behavior | 4.0 behavior |
| --- | --- | --- |
| `GroupedDataFrame.agg(_:)` / `transform(_:)` | Skipped missing or non-numeric columns and swallowed table errors | Both are `throws` (`SwiftMLError.columnNotFound`, `SwiftMLError.typeMismatch`, or `DataFrame` error); add `try` |
| `ClusterLeaderboardMetrics.silhouette` | Non-optional `Double` (`0.0` fallback on errors or single clusters, producing `compositeScore == 0.5`) | `Double?`; `ClusteringMetrics.evaluateClustering` propagates `SilhouetteScore.compute` errors and sets `silhouette = nil` and `compositeScore = 0.0` when undefined |
| `ChartExporter.plotCorrelationHeatmap` | Substituted `0.0` for `< 2` overlapping rows or constant columns | Throws `StatsError.insufficientData(minimum: 2, got:)` or propagates `Stats.pearsonCorrelation` errors (`StatsError.divisionByZero`) |
| `DataFrame.detectLanguage` / `extractEntities` | Substituted `nil` or `""` when per-document NLP calls threw | Propagates recognizer errors with `try` |
| `SelectKBest.fit(features:targets:)` | Fell back to raw variance on single-class targets or any ANOVA error | Throws `StatsError.invalidGroupCount` for `< 2` classes, propagates unexpected ANOVA errors, and assigns `Double.infinity` (with `ssBetween > 0`) or `0.0` (constant feature) on `StatsError.divisionByZero` |
| `ReActAgent.stream` & `AgentStreamEvent` | Swallowed `AgentMemory` failures with `try?` | Adds `AgentStreamEvent.warning(String)` (breaks exhaustive switches); emits `.warning` on memory errors and propagates `CancellationError` when cancelled |

## Extensible option types (`A-002`)

Seven option-like `enum` types that are expected to grow in 4.x are now `struct`s with static members (`YOLOScale` already followed this pattern). Dotted call-site syntax (such as `.modelSelection`, `.auto`, `.squaredError`, `.aic`, `.empiricalCover`, `.s`, `.yolo11`) continues to compile unchanged, while exhaustive `switch` statements over these types now require a `default:` case (or `if`/`else` equality checks):

| Type | Module | Key details |
| --- | --- | --- |
| `AutoMLStrategy` | `SwiftOptimize` | `Sendable, Equatable, Hashable, CustomStringConvertible` with `rawValue: String`, `description`, and `.modelSelection`. |
| `AutoMLTaskType` | `SwiftOptimize` | `Sendable, Equatable, Hashable, CustomStringConvertible` with `rawValue: String`, `description`, `.auto`, `.classification`, and `.regression`. |
| `GBDTLoss` | `SwiftML` | `Sendable, Equatable, Hashable, Codable` with `alpha: Double?`, `.squaredError`, `.absoluteError`, and `.quantile(alpha:)`. Decodes both the new `{"kind": ..., "alpha": ...}` format and legacy 3.x synthesized enum JSON (`{"squaredError":{}}`, `{"absoluteError":{}}`, `{"quantile":{"alpha":...}}`). |
| `AutoARIMACriterion` | `SwiftForecast` | `RawRepresentable, Sendable, Equatable, Hashable, Codable` (`"aic"`, `"bic"`), preserving single-string JSON wire compatibility. |
| `TreeNodeWeighting` | `SwiftExplain` | `Sendable, Equatable, Hashable, Codable` with `rawValue: String`, `.uniformLeaf`, and `.empiricalCover`. Decodes both single-string JSON and legacy 3.x synthesized enum JSON (`{"uniformLeaf":{}}`, `{"empiricalCover":{}}`). |
| `YOLOSize` | `SwiftYOLO` | `RawRepresentable, CaseIterable, Sendable, Equatable, Hashable, Codable` (`"n"`, `"s"`, `"m"`, `"l"`, `"x"`), preserving single-string JSON and the deprecated `YOLOv8Size` alias. |
| `YOLOArchitecture` | `SwiftYOLO` | `RawRepresentable, CaseIterable, Sendable, Equatable, Hashable, Codable` (`"yolov8"`, `"yolo11"`), preserving single-string JSON. |

Closed-set enums, caseless namespace enums, and error enums remain `enum`s per the 4.0 release policy (`Documentation/Audit/4.0.0.md` §1.1: new error cases ship in minor releases only).

## Security-scoped file access (Phase 3.5)

All public `URL`-based file and directory readers and writers across `SwiftDataFrame`, `SwiftDatabase`, `SwiftML`, `SwiftNLP`, `SwiftSafeTensors`, `SwiftLLM`, `SwiftVision`, `SwiftYOLO`, and `SwiftWorkflow` now manage `startAccessingSecurityScopedResource()` / `stopAccessingSecurityScopedResource()` internally with balanced `defer` cleanup.

Callers passing URLs from SwiftUI `.fileImporter` / `.fileExporter`, `UIDocumentPickerViewController`, `NSOpenPanel`, or security-scoped bookmarks no longer need manual `startAccessingSecurityScopedResource()` boilerplate around SwiftSci I/O calls. For file writes (including creating new files inside a security-scoped folder), SwiftSci requests access on the target URL first and falls back to its parent directory when needed. Non-security-scoped and temporary file URLs behave identically to 3.x.

## One model lifecycle (`A-040`, Phase 3.4)

`SwiftDataFrame` defines two shared lifecycle protocols (re-exported by `SwiftPreprocessing`, `SwiftML`, `SwiftForecast`, and `SwiftCluster`):

- `Fittable: Sendable` with `associatedtype FitInput` and `mutating func fit(_ input: FitInput) async throws`. `ClassifierEstimator` and `RegressorEstimator` now refine `Fittable` where `FitInput == PreparedSupervisedBatch`.
- `Persistable: Sendable` with `func save(to url: URL) async throws` and `static func load(from url: URL) async throws -> Self` (using `SecurityScopedFileAccess` internally).
- `CoreMLExportable` (`SwiftML`) now refines `Sendable`.

Conforming types in Sub-PR 1/2:
- `SwiftML`: `LinearRegression`, `LogisticRegression` (adds an `async throws` `load(from:)` overload delegating to `.auto` alongside `load(from:device:)`), `LinearSVC`, `DecisionTreeClassifier`, `DecisionTreeRegressor`, `RandomForestClassifier`, `RandomForestRegressor`, `GradientBoostedTreesRegressor`, `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor`, `MLPClassifier`, `MLPRegressor`, `OneVsRestClassifier`, and `CalibratedClassifier`.
- `SwiftNLP`: `NaiveBayesClassifier` and `ComplementNaiveBayesClassifier`.
- `SwiftWorkflow`: `ClassificationPipeline`, `RegressionPipeline`, and `PCAClassificationWorkflow`.
- `SwiftOptimize`: `AutoMLFittedModel` gains `save(to:)` and `load(from:)` using `EstimatorModelState` JSON.
- `SwiftYOLO` (`#if canImport(MLX)`): `YOLODetector` and `YOLOClassifier` conform to `Persistable` (`save(to:)` delegates to `saveWeights(to:)`; `load(from:)` delegates to `load(contentsOf:)` while keeping the existing methods working).
- `SwiftVision` (`#if canImport(MLX)`): `YOLOXDetector` conforms to `Persistable`, embedding detector configuration metadata in SafeTensors files written by `save(to:)` so `load(from:)` restores configuration and weights without breaking official weight compatibility.

Conforming types & breaking changes in Sub-PR 2/2:
- `SwiftForecast`:
  - `ARIMAModel.fit(series:exog:)`, `SARIMAModel.fit(series:)`, and `GARCHModel.fit(series:)` are now explicitly `async throws` (matching `AutoARIMA`, `ETSModel`, `ExponentialSmoothing`, `KoopmanOperator`, and `PiecewiseTrendDecomposition`). Callers outside each actor already used `await`.
  - `ARIMAModel`, `SARIMAModel`, `AutoARIMA`, `ETSModel`, `ExponentialSmoothing`, `GARCHModel`, `KoopmanOperator`, and `PiecewiseTrendDecomposition` conform to `Fittable` (`FitInput == [Double]`).
  - All nine `SwiftForecast` models (`ARIMAModel`, `SARIMAModel`, `AutoARIMA`, `ETSModel`, `ExponentialSmoothing`, `GARCHModel`, `KalmanFilter`, `KoopmanOperator`, and `PiecewiseTrendDecomposition`) conform to `Persistable` with full running-state serialization (`SecurityScopedFileAccess` + versioned JSON).
  - `KalmanState` conforms to `Codable` and `Equatable`, and `KalmanFilter.filter(observations:)` continues from the filter's current running state (`x`, `P`) across calls and `save(to:)` / `load(from:)` restarts (call `setInitialState(mean:covariance:)` to reset to initial conditions; `smooth(observations:)` still runs from `x0`, `P0`).
  - Supporting configuration types (`ARIMAEstimationMethod`, `AutoARIMAOrder`, `ETSModel.ErrorType` / `TrendType` / `SeasonalType`, `SmoothingMethod`, `DecompositionModel`, `ObservableDictionary`, `GrowthType`) now conform to `Codable`.
- `SwiftCluster`:
  - `PCA.Parameters` conforms to `Codable` and `Equatable`, and `SVDSolver` conforms to `Codable`.
  - `KMeans`, `DBSCAN`, `PCA`, and `TSNE` conform to `Fittable` (`FitInput == [[Double]]`) and `Persistable`; `IsolationForest` conforms to `Persistable`. `KMeans.save(to:)` extracts portable CPU `[[Double]]` centroids even when fitted on MLX GPU.

See [4.0-ModelLifecycle.md](Design/4.0-ModelLifecycle.md) for the full design note.

## `StandardScaler` strict `NaN` / `±Infinity` rejection

In 3.x, `StandardScaler` could silently propagate `NaN` values through scaling. In 4.0, `StandardScaler` strictly rejects `NaN` and `±Infinity` with `SwiftMLError.invalidInput` across all `fit` and `transform` overloads (`[[Double]]`, `PreparedNumericBatch`, `PreparedNumericMatrix`, `transform(consuming:)`, and `DataFrame`).

If your inputs may contain missing or non-finite values, impute them before scaling (for example, by placing `SimpleImputer` ahead of `StandardScaler`):

```swift
var imputer = SimpleImputer(strategy: .mean)
let imputed = try imputer.fitTransform(features)

var scaler = StandardScaler()
let scaled = try scaler.fitTransform(imputed)
```

In `ClassificationPipeline` / `RegressionPipeline`, list `SimpleImputer()` before `StandardScaler()` in `transformers`.

## `SwiftDatabase` limitations (`MySQLConnection` & TLS)

- Native TLS is not yet implemented for `PostgreSQLConnection` or `MySQLConnection`; `sslMode: .require` fails closed by throwing rather than connecting in plaintext (use `.disable` only over trusted networks or an SSH tunnel).
- `MySQLConnection` currently supports `mysql_native_password` and does **not** yet implement `caching_sha2_password` (MySQL 8.0+'s default authentication plugin).

## Still to come

Later 4.0 pull requests add their entries here. [Preparing for 4.0](Preparing-for-4.0.md) lists them in advance.
