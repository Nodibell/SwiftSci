# Changelog

All notable changes to the **SwiftSci** ecosystem will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [4.1.0] - 2026-12-29

Strictly additive minor release (**Local Adaptive Learning**) merged into `main` via PR `#204` (`caed3885006e1b4db290577b014a4b461ba345c9`). Zero breaking changes to `4.0.0`.

### Added
- **Phase 1 — Foundation (`#201`):** `IncrementalFittable`, `OnlineModelStateEnvelope` (`SwiftDataFrame`), `OnlineStandardScaler` (`SwiftPreprocessing`), `ADWINDetector`, `PageHinkleyDetector`, `DriftStatus`, `DriftPolicy`, `DriftAwareLearner` (`SwiftML`), and `PrequentialEvaluator` (`SwiftOptimize`).
- **Phase 2 — Incremental Models (`#202`):** `RecursiveLeastSquares`, `OnlineLinearModel` (SGD, PA-I, PA-II), `HoeffdingTreeClassifier` (`SwiftML`), and `OnlineKalmanFilter` (`SwiftForecast`).
- **Phase 3 — Adaptation Sessions & Streaming Workflows (`#203`):** `AdaptationSession` actor, `AdaptiveClassificationWorkflow`, `AdaptiveRegressionWorkflow`, and `StreamingAnomalyWorkflow` (`SwiftWorkflow`).
- **Benchmarks & Docs:** Added `Benchmarks/AdaptiveLearning`, `Benchmarks/RESULTS_4_1_ADAPTIVE_M4_PRO.md`, `PERFORMANCE/4.1.0.md`, `Documentation/Handbook-4.1.0.md`, and `4.1.0` Handbook/Cookbook editions.

### Fixed
- **P0 `RecursiveLeastSquares` Covariance Wind-Up (`#202`):** Replaced unregularized `(1/lambda)` exponential forgetting with exact discounted-ridge exponential forgetting via lower-triangular Cholesky solve of `M = λI + (1 − λ)αP`, bounding `P_t ⪯ (1/α)I` for all `t ≥ 0` while preserving the `O(d²)` fast path when `λ == 1.0`. Verified over 1,000 collinear + 1,000 unexcited ticks (`tol: 1e-10`) and 744 live iPhone ticks in `AetherDrift`.

## [4.0.0] - 2026-12-26

Integration branch `release/4.0.0`. Every 4.0 change lands here through its own pull request; this section collects their entries, and `release/4.0.0` merges into `main` when 4.0.0 is tagged. Breaking changes are listed under **Breaking** and in the 3.x → 4.0 migration guide.

### Breaking

- **`PagedKVCache` throwing validation (`SwiftLLM`)**: `PagedKVCache.init(pageSize:numHeads:headDim:numLayers:)`, `append(sequenceId:layer:key:value:)`, and `getKeysAndValues(sequenceId:layer:)` now throw `SwiftMLError.invalidParameter` when given non-positive dimensions or out-of-bounds `layer` indices (`0..<numLayers`).
- **`SwiftForecast` unified `async throws` `fit` and stateful `KalmanFilter.filter(observations:)` (`A-040`, Phase 3.4, Sub-PR 2/2)**:
  - `ARIMAModel.fit(series:exog:)`, `SARIMAModel.fit(series:)`, and `GARCHModel.fit(series:)` are now explicitly `async throws` to match `AutoARIMA`, `ETSModel`, `ExponentialSmoothing`, `KoopmanOperator`, and `PiecewiseTrendDecomposition`.
  - `KalmanFilter.filter(observations:)` advances from the filter's current running state (`x`, `P`) across calls and `save(to:)` / `load(from:)` restarts instead of resetting to `(x0, P0)` on every call (call `setInitialState(mean:covariance:)` to reset; `smooth(observations:)` continues to run from `x0`, `P0`).
- **Extensible option structs (`A-002`, Phase 3.3, Sub-PR 3/3)**: converted seven option-like `enum` types that are expected to grow into `struct`s with static members so new options can be added in 4.x minor releases without breaking client `switch` statements (exhaustive `switch` statements over these types now require `default:`):
  - `AutoMLStrategy` and `AutoMLTaskType` (`SwiftOptimize`): `struct: Sendable, Equatable, Hashable, CustomStringConvertible` with `rawValue: String`, `description`, and static members (`.modelSelection`; `.auto`, `.classification`, `.regression`).
  - `GBDTLoss` (`SwiftML`): `struct: Sendable, Equatable, Hashable, Codable` with `alpha: Double?`, `.squaredError`, `.absoluteError`, and `.quantile(alpha:)`. Encodes `{"kind": ..., "alpha": ...}` and decodes both that format and legacy 3.x synthesized enum JSON (`{"squaredError":{}}`, `{"absoluteError":{}}`, `{"quantile":{"alpha":...}}`).
  - `AutoARIMACriterion` (`SwiftForecast`): `struct: RawRepresentable, Sendable, Equatable, Hashable, Codable` (`"aic"`, `"bic"`) with single-string JSON wire compatibility.
  - `TreeNodeWeighting` (`SwiftExplain`): `struct: Sendable, Equatable, Hashable, Codable` with `rawValue: String`, `.uniformLeaf`, and `.empiricalCover`, decoding both single-string JSON and legacy 3.x synthesized enum JSON (`{"uniformLeaf":{}}`, `{"empiricalCover":{}}`).
  - `YOLOSize` and `YOLOArchitecture` (`SwiftYOLO`): `struct: RawRepresentable, CaseIterable, Sendable, Equatable, Hashable, Codable` (`"n"`…`"x"`; `"yolov8"`, `"yolo11"`) with single-string JSON wire compatibility and deprecated `YOLOv8Size` alias preserved.
  - Closed-set, caseless namespace, and error enums remain `enum`s per `Documentation/Audit/4.0.0.md` §1.1 (new error cases ship in minor releases only).
- **No silent failures (`A-031`, `A-032`, `A-034`, `A-036`, Phase 3, item 3)**: operations that previously skipped invalid columns or swallowed failures now throw or surface diagnostics.
  - **`GroupedDataFrame.agg(_:)` and `transform(_:)` throw (`A-031`, `A-032`)**: missing columns throw `SwiftMLError.columnNotFound`, non-numeric columns throw `SwiftMLError.typeMismatch`, and result-table construction errors propagate. (`sum()`, `mean()`, `count()`, `min()`, and `max()` stay non-throwing.)
  - **`ClusterLeaderboardMetrics.silhouette` is now `Double?` (`A-034`)**: `ClusteringMetrics.evaluateClustering(features:labels:)` propagates errors from `SilhouetteScore.compute` and returns `silhouette: nil` and `compositeScore: 0.0` when `n <= 1`, fewer than 2 non-noise clusters exist, or every non-noise cluster is a singleton.
  - **Removed silent fallbacks (`A-036`)**:
    - `ChartExporter.plotCorrelationHeatmap(df:title:)` throws `StatsError.insufficientData(minimum: 2, got:)` when fewer than 2 finite paired observations exist and propagates `Stats.pearsonCorrelation` errors (including `StatsError.divisionByZero` on constant columns).
    - `DataFrame.detectLanguage(column:targetColumn:)` and `extractEntities(fromColumn:targetColumn:)` propagate recognizer errors instead of falling back to `nil` or `""`.
    - `SelectKBest.fit(features:targets:)` requires at least 2 target classes (`StatsError.invalidGroupCount`), propagates unexpected `Stats.oneWayANOVA` errors, and handles zero within-group variance (`StatsError.divisionByZero`) by ranking `ssBetween > 0` as `+infinity` (tie-broken by `ssBetween`) and `ssBetween == 0` as `0.0`.
    - `AgentStreamEvent` adds `case warning(String)` (breaking exhaustive `switch` statements); `ReActAgent.stream` emits `.warning` on non-cancellation `AgentMemory` failures while rethrowing `CancellationError` when `Task.isCancelled`, and `AgentDialogueController` appends `.system` warnings.
- **Value-type transformers, encoders, models, and `KDTree` & hardened `@unchecked Sendable` concurrency (`A-038`, Phase 3, item 3)**:
  - Converted 9 unlocked `@unchecked Sendable` classes (`LabelEncoder`, `OneHotEncoder`, `OrdinalEncoder`, `ColumnTransformer`, `HashingVectorizer`, `PlattScaling`, `IsotonicRegression`, `CoxProportionalHazards`, and `KDTree`) to `struct: Sendable` value types. Mutating `fit` / `fitTransform` methods are now `mutating`, requiring `var` instead of `let` for mutating callers and giving copies independent value semantics.
  - Added lock-backed concurrency guarantees to the remaining mutable public `@unchecked Sendable` classes: `RegressionPipeline` shares `ClassificationPipeline`'s `NSLock`-backed execution state coordinator (fits exclude predictions and competing fits); `JSONGrammarDecoder`, `KVCache`, and `PagedKVCache` synchronize mutable state with `NSLock`; `TransformerDecoder` enforces an acyclic `moduleLock` → `cacheLock` / `configLock` hierarchy; and `YOLOXTrainer` pairs its independent `stopLock` with an `NSLock`-guarded `stateLock` enforcing single-flight `train()` exclusion (throwing `VisionError.invalidInput` on concurrent `train()`). Audited all remaining `@unchecked Sendable` declarations in `Sources/` with `// SAFETY:` comments.
- **`ChartType` gains six new cases (`SwiftVisualization`, Phase 3, item 6)**: adding `.area`, `.boxPlot`, `.radar`, `.donut`, `.cartesian`, and `.polar` breaks exhaustive `switch` statements over `ChartType`.
- **Typed errors instead of crashes and resource-limit errors (Phase 3, item 2)**: preconditions reachable by public input now throw typed errors, and overflow and backend-limit guards report a dedicated `SwiftMLError` case.
  - **New throwing initializers**:
    - `SparseMatrix`: `init(rowCount:colCount:values:colIndices:rowPointers:)`, `init(rowCount:colCount:format:values:innerIndices:outerPointers:)`, and `init(dense:format:tolerance:)` are now `throws` (`SwiftMLError.invalidInput` for malformed sparse components; `SwiftMLError.dimensionMismatch` for ragged dense rows).
    - `RoPEEmbedding.init(dimensions:base:scale:traditional:scaling:)` is now `throws` (`SwiftMLError.invalidParameter`).
    - `TransformerDecoder.init(config:tokenizer:)` and `TransformerDecoder.init(vocabSize:tokenizer:dimensions:numHeads:maxSeqLen:)` are now `throws` (`SwiftMLError.invalidParameter`).
    - `HNSWIndex.init(metric:M:efConstruction:efSearch:seed:)` is now `throws` (`HNSWError.invalidParameter(name:value:requirement:)`).
  - **Configuration and search validation**: `LLMConfig.validate()` and `Llama3RoPEScaling.validate()` validate sizes, head and KV-head divisibility, rotary base and scaling parameters, even rotary head dimensions, and Gemma 3/4 RoPE parameters (`SwiftMLError.invalidParameter`); `TransformerDecoder` calls `config.validate()` during initialization. `HNSWIndex.searchValidated(query:topK:efSearch:)` also throws `HNSWError.invalidParameter` when `topK` or `efSearch` is not positive, while `HNSWIndex.search` returns `[]` for nonpositive `topK`. `HNSWError.invalidParameter(name:value:requirement:)` is a new enum case, which breaks exhaustive `switch` statements over `HNSWError`. CSV preconditions in `SystemsCSVParser` and `CSVEagerReader` remain internal invariants because public entry points guard `maxRows` and `chunkSize` beforehand.
  - **Resource-limit error case and migrated sites**: `SwiftMLError.resourceLimitExceeded(resource: ResourceLimit, detail: String)` and `public enum ResourceLimit` (`.inputSize`, `.modelSize`, `.backendWorkspace`) are new; adding a case to `SwiftMLError` breaks exhaustive `switch` statements over `SwiftMLError` and its aliases (`PreprocessingError`, `ForecastError`, `StatsError`, `ClusterError`). Seventeen overflow and backend-limit guards across `PCA`, `PCAComputation`, `PCAFullSVDLayout`, `RandomizedSVD`, `ChunkedDataFrame`, `DataFrame+Matrix`, `DataFrame+Pivot`, `IndexedNumericBatch`, `PreparedNumericBatch`, `GGUFParser`, `LinearRegression`, `LogisticRegression`, `ScopedGPURead`, and `StandardPreprocessingPlan` now throw `SwiftMLError.resourceLimitExceeded` instead of `invalidParameter` or `invalidInput`.
- **YOLOv8 and YOLO11 move to the new `SwiftYOLO` module**: the Ultralytics port is licensed under the GNU AGPL-3.0, so it leaves `SwiftVision`, which is now MIT throughout (its YOLOX files: Apache-2.0). An app that imports only `SwiftVision` no longer links AGPL code. To keep using `YOLODetector`, `YOLOClassifier`, their training, checkpoints, ONNX and Core ML export, `YOLOPreprocessor`, `ONNXWeightReader` and `YOLOSegHead`, add the `SwiftYOLO` product and `import SwiftYOLO`. `NonMaximumSuppression.filter(boxes:iouThreshold:scoreThreshold:)`, `BoundingBox.area` and `BoundingBox.intersectionOverUnion(with:)` also move to `SwiftYOLO`; in `SwiftVision` use `NonMaximumSuppression.apply(_:iouThreshold:classAware:)` and `BoundingBox.iou(with:)`. `NeuralObjectDetector.Engine.yolo(_:)` becomes `.model(_:)`, which takes any `ObjectDetectionModel` (`YOLOXDetector` conforms, and `YOLODetector` does in `SwiftYOLO`); `NeuralObjectDetector(yoloDetector:)` and `NeuralObjectDetector.trainYOLO(...)` are in `SwiftYOLO`, and `NeuralObjectDetector(yoloxDetector:)` is new.
- **APIs deprecated in 3.x are removed (Phase 3, item 1)**: each one had a deprecation warning naming its replacement in 3.17.0 or earlier. Removed: the `DataFrameError` and `MLError` typealiases (use `SwiftMLError`); `MultinomialNaiveBayes` and `TextPipeline` (use `NaiveBayesClassifier`, after `TFIDFVectorizer` for text; `ComplementNaiveBayes` stays); `TreeSHAP(permutationSeed:weighting:)`, `TreeSHAP.permutationSeed`, `maxExactFeatures` and `approximationSamples`, which had no effect (use `TreeSHAP(weighting:)`); `AutoARIMA.maxIterations` and the initializer taking it (use `maxCandidates`); `LLMOptions.temperature`, `topP`, `topK` and `repetitionPenalty` (use the same fields on `LLMOptions.sampling`); the `Predictor`, `Estimator` and `DataTransformer` protocols, which no type conformed to; `CoreMLExporter.exportLinearModel` and `CoreMLExporter.CoreMLModelSpec`, which wrote JSON rather than a loadable model (use `model.exportCoreML()` or `CoreMLExporter.exportBinaryLinearModel`); `ZeroShotImageClassifier` (use `VisionImageClassifier`); `WiredMemoryManager` and `WiredMemoryTicket`, a task-count limiter (use `MemoryBudget` / `MemoryReservation` for byte admission, or MLX's own `WiredMemoryManager` for wired limits). The `YOLOv8…` aliases in `SwiftYOLO` stay, still deprecated, through 4.x. See `Documentation/Migrating-to-4.0.md`.
- **Minimum OS is macOS 26, iOS 26 and visionOS 26 (Phase 2-A)**: `Package.swift` declared macOS 14 only. Apps that support older systems stay on SwiftSci 3.x. Version-specific caveats in the documentation (Float16 Core ML on macOS 15, `MLComputePlan` on macOS 14.4) are removed, because the minimum now covers them.

### Added

- **AutoML `AM4`: Top-k Ensembles (Blending & Stacking), Persistence, Core ML & DocC Guide (`SwiftOptimize`)**:
  - Added `Sources/SwiftOptimize/Search/AutoMLEnsemble.swift` with extensible `AutoMLEnsembleStrategy` (`.weightedAverage`, `.stacking`), `AutoMLEnsemble: Persistable, Sendable` (`predict`, `predictProbability`, and versioned JSON envelope `save(to:)` / `load(from:)` embedding member and meta-learner `AutoMLFittedModel` / pipeline archives via `SecurityScopedFileAccess`), and `AutoML.buildEnsemble(features:targets:topK:strategy:)` / `AutoML.buildEnsemble(dataFrame:targetColumn:featureColumns:topK:strategy:)` using normalized positive CV weights for blending and strictly out-of-fold predictions for stacking (`LogisticRegression` / `OneVsRestClassifier` for classification; `LinearRegression` for regression).
  - Added DocC guide `Sources/SwiftOptimize/SwiftOptimize.docc/AutoMLGuide.md` linked from `SwiftOptimize.md`, updated `Documentation/Design/AutoML-Search.md`, and added ensemble, persistence, `DataFrame`, and `includePreprocessingSearch` Core ML parity tests in `Tests/SwiftOptimizeTests/AutoMLSearchAM4Tests.swift`.
- **AutoML `AM3`: Leak-Free Tabular AutoML, `DataFrame` Profiling & Extensible Domain Core (`SwiftOptimize`)**:
  - Added `Sources/SwiftOptimize/Search/AutoMLPreprocessing.swift` with extensible `AutoMLScalerChoice` (`.none`, `.standard`, `.minMax`, `.robust`), `AutoMLImputerChoice` (`.mean`, `.median`, `.mostFrequent`), and `AutoMLPreprocessingConfiguration`, fitting transformers strictly on training folds (`fitTransform(train)` then `transform(val)`) and wrapping refitted winners inside `ClassificationPipeline` / `RegressionPipeline` (supporting raw-feature inference, `Persistable`, and `CoreMLExportable`).
  - Added `Sources/SwiftOptimize/Search/AutoMLTabular.swift` with `AutoMLDataProfile`, `AutoML.profile(dataFrame:targetColumn:featureColumns:)`, `AutoML.fit(dataFrame:targetColumn:featureColumns:checkLeakage:)`, `AutoML.refitBestModel(dataFrame:targetColumn:featureColumns:)`, and `AutoML.lastDataProfile`, integrating `TargetLeakageDetector` pre-flight audits, missingness counts, constant-column detection, and task inference.
  - Added `Sources/SwiftOptimize/Search/AutoMLDomain.swift` with `AutoMLCandidateFactory`, `AutoMLDomainLeaderboardEntry`, and `AutoML.searchDomain(candidates:strategy:iterations:seed:budget:)` across `.gridSearch`, `.randomSearch`, `.bayesian`, and `.hyperband`, and expanded `AutoML`'s candidate pool to include `LinearSVC`, `MLPClassifier`, `HistGradientBoostingRegressor`, and `MLPRegressor`, with tests in `Tests/SwiftOptimizeTests/AutoMLSearchAM3Tests.swift`.
- **AutoML `AM2`: Bayesian Optimization (GP + EI/UCB) & Successive Halving / Hyperband (`SwiftOptimize`)**:
  - Added `Sources/SwiftOptimize/Search/BayesianOptimization.swift` with extensible `AcquisitionFunction` (`.expectedImprovement(xi:)`, `.upperConfidenceBound(kappa:)`), `UnitCubeEncoder` (linear, log-linear, and categorical one-hot encoding), Matérn-5/2 `GaussianProcessSurrogate` with Cholesky solve and automatic diagonal jitter escalation (`1e-6` → `1e-4` → `1e-2`), and `HyperparameterSearch.bayesianSearch(space:iterations:initialRandomTrials:acquisition:seed:budget:evaluator:)`.
  - Added `Sources/SwiftOptimize/Search/HyperbandSearch.swift` with `MultiFidelityTrialResult`, `HyperparameterSearch.successiveHalving`, and Li et al. (2018) `HyperparameterSearch.hyperband`, sharing `SearchBudget` limits, thermal/Low Power Mode concurrency throttling, deterministic `trialIndex` tie-breaking, and cooperative `Task` cancellation.
  - Added `.bayesian` and `.hyperband` to `AutoMLStrategy` and wired both into `AutoML` (with deterministic stratified/seeded training-fold subsampling at intermediate Hyperband rungs and full-fold evaluation at `maxResource`), with tests in `Tests/SwiftOptimizeTests/AutoMLSearchAM2Tests.swift`.
- **AutoML `AM1`: `ParameterSpace`, `SearchBudget`, `HyperparameterSearch`, and `AutoML` grid/random search (`SwiftOptimize`)**:
  - Added design note `Documentation/Design/AutoML-Search.md` outlining the four-PR AutoML plan (`AM1`–`AM4`).
  - Added `Sources/SwiftOptimize/Search/ParameterSpace.swift` with `ParameterValue`, `ParameterDimension` (`.int`, `.double`, `.logDouble`, `.categorical`), `ParameterPoint`, and ordered deterministic `ParameterSpace` (`validate()`, lexicographic `gridPoints(limit:)`, and SplitMix64 `samplePoints(count:seed:)`).
  - Added `Sources/SwiftOptimize/Search/SearchBudget.swift` with `SearchBudget` (`maxTrials`, `maxDuration`, `maxConcurrency`, `respectComputeConditions` querying `ProcessInfo` thermal state and Low Power Mode) and extensible `SearchTerminationReason` (`.completed`, `.trialLimitReached`, `.timeLimitReached`, `.cancelled`).
  - Added `Sources/SwiftOptimize/Search/HyperparameterSearch.swift` with `HyperparameterTrialResult`, `HyperparameterSearchResult`, and bounded-concurrency `HyperparameterSearch.gridSearch` / `randomSearch` with deterministic `trialIndex` tie-breaking and cooperative cancellation.
  - Added `.gridSearch` and `.randomSearch` to `AutoMLStrategy` and wired `budget`, `searchIterations`, and `seed` into `AutoML` across `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `HistGradientBoostingClassifier`, `LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor`, and `GradientBoostedTreesRegressor`, with `Tests/SwiftOptimizeTests/AutoMLSearchAM1Tests.swift`.
- **`FoundationModelsLLM` on-device Apple Foundation Models backend (`SwiftLLM`, `SwiftAgent`, Phase 4 #5)**:
  - Added `FoundationModelsLLM` (`#if canImport(FoundationModels)`) conforming to `LLMModel` and the new `ContextWindowReportingLLMModel` protocol, backed by `SystemLanguageModel` and per-call `LanguageModelSession` instances with no model downloads or MLX dependency.
  - Added runtime availability inspection (`FoundationModelsLLM.isAvailable`, `FoundationModelsLLM.checkAvailability(useCase:)`, `FoundationModelsLLM.Availability`, `FoundationModelsLLMError`), `contextSize` reporting (defaulting to `8_192` tokens), `LLMOptions` mapping (`.greedy`, `.random(top:seed:)`, `.random(probabilityThreshold:seed:)`, `temperature`, `maximumResponseTokens`), stop-sequence holdback (`StopSequenceBuffer`), and pure-Swift cumulative-snapshot delta extraction (`SnapshotDeltaExtractor`).
  - Added `ContextWindowReportingLLMModel` prompt-history trimming in `ReActAgent` so multi-step agent trajectories stay within the model's reported context window.
  - Added `Tests/SwiftLLMTests/FoundationModelsLLMTests.swift`, context-trimming coverage in `Tests/SwiftAgentTests/ReActAgent3140Tests.swift`, and updated `SwiftLLM.md`.
- **Core ML export as main deployment path (`SwiftML`, `SwiftOptimize`, `SwiftVision`, Phase 4-C)**:
  - Conformed `LinearSVC` (`SwiftML`), `HistGradientBoostingClassifier` (binary and multiclass `TreeEnsembleClassifier` with `Classification_SoftMax`), and `HistGradientBoostingRegressor` (`TreeEnsembleRegressor`) to `CoreMLExportable`, and added `CoreMLExporter.exportBinaryLinearSVC`, `writeLinearSVC`, `exportBinaryHistGradientBoostingClassifier`, `writeHistGradientBoostingClassifier`, `exportBinaryHistGradientBoostingRegressor`, and `writeHistGradientBoostingRegressor` plus pipeline (`ClassificationPipeline`, `RegressionPipeline`) and Vision classifier pipeline (`exportVisionClassifierPipeline`) support.
  - Conformed `AutoMLFittedModel` (`SwiftOptimize`) to `CoreMLExportable`, delegating to the wrapped classifier/regressor and throwing `SwiftMLError.exportFailed` for non-exportable custom estimators.
  - Added one-step on-device Core ML compilation (`CoreMLExportable.exportCompiledCoreML(to:featureNames:outputName:author:description:)`, `CoreMLExporter.exportCompiledCoreML(modelData:to:author:description:)`, and `YOLOXDetector.writeMLPackage` / `YOLOXDetector.exportCompiledCoreML`), staging a temporary `.mlpackage`, compiling via `MLModel.compileModel(at:)`, and copying the `.mlmodelc` bundle through `SecurityScopedFileAccess.withWriteAccess(to:)`.
  - Added DocC guide `Sources/SwiftML/SwiftML.docc/DeployingWithCoreML.md` linked from `SwiftML.md`, updated `MLOpsExport.md` and `ExportingYOLOX.md`, and added Core ML compilation & inference parity tests in `Tests/SwiftMLTests/CoreMLMainPathTests.swift` and `Tests/SwiftOptimizeTests/AutoMLTests.swift`.
- **Resumable training checkpoints (`SwiftVision` & `SwiftYOLO`, Phase 4-B, `A-016`)**:
  - `YOLOXTrainer` (`SwiftVision`): `YOLOXTrainingConfiguration` adds optional defaulted `checkpointDirectory`, `checkpointPeriod`, and `resumeFrom`, and `YOLOXTrainingResult` adds `lastCheckpoint`, `bestCheckpoint`, and `trainingCheckpoint`. When `checkpointDirectory` is set, writes `last.safetensors`, `best.safetensors`, `epoch_<N>.safetensors` (per `checkpointPeriod`), and `last.training.safetensors` (`format = "swiftsci-yolox-training-v1"`) via `SafeTensorsFile` + `SecurityScopedFileAccess` containing raw model parameters, EMA parameters and update count, `YOLOXOptimizer` velocity buffers, `bestFitness`, `bestEpoch`, `globalStep`, `completedEpoch`, `rngState` (InfiniteSampler order/permutations + multiscale generator state), `modelSize`, and `numClasses`. Resuming validates format, model size, and class count, restores full training/scheduler/RNG state, and returns cleanly with 0 additional epochs when `completedEpoch >= configuration.epochs`.
  - `YOLODetector` and `YOLOClassifier` (`SwiftYOLO`): `YOLODetectionTrainingConfiguration` and `YOLOClassificationTrainingConfiguration` add `resumeFrom: URL?`, and `YOLODetectionTrainingReport` and `YOLOClassificationTrainingReport` add `trainingCheckpoint: URL?`. Training writes `last.training.safetensors` (`format = "swiftsci-yolo-training-v1"`) alongside inference checkpoints with raw weights, EMA weights/updates, `YOLOOptimizer` momentum/AdamW buffers (`m`, `v`, `step`, `optimizerKind`) and gradient accumulation state, `completedEpoch`, `globalStep`, `bestFitness`, `bestEpoch`, `rngState`, `task`, `size`, `architecture`, and `numClasses`.
  - Added `Tests/SwiftVisionTests/YOLOX/YOLOXResumeTests.swift` and `Tests/SwiftYOLOTests/YOLOResumeTests.swift` verifying stop-and-resume parity against uninterrupted runs and error handling on corrupt/mismatched checkpoints.
- **`CVPixelBuffer` camera ingestion (`SwiftVision` & `SwiftYOLO`, Phase 4-A)**:
  - Added `ImageDataset(pixelBuffer:orientation:)` and `ImageDataset.from(pixelBuffer:orientation:)` (`#if canImport(CoreVideo) && canImport(ImageIO)`) with fast locked-buffer reading and `bytesPerRow` stride handling for `kCVPixelFormatType_32BGRA` / `kCVPixelFormatType_32RGBA` (including all `CGImagePropertyOrientation` transforms) and shared-`CIContext` conversion for bi-planar YUV camera formats (`420YpCbCr8BiPlanarVideoRange` / `420YpCbCr8BiPlanarFullRange`) without disk I/O or image encoding.
  - Added `YOLOXDetector.detect(pixelBuffer:orientation:)` (`#if canImport(MLX) && canImport(CoreVideo) && canImport(ImageIO)`), `NeuralObjectDetector.detect(pixelBuffer:orientation:)` and `detect(pixelBuffer:orientation:targetClasses:)` (dispatching to `VNImageRequestHandler(cvPixelBuffer:orientation:)` for `.systemVision` and `YOLOXDetector.detect(pixelBuffer:orientation:)` or `ImageDataset(pixelBuffer:orientation:)` for `.model(_:)`), and `YOLODetector.detect(pixelBuffer:orientation:)` in `SwiftYOLO`.
  - Added `Tests/SwiftVisionTests/PixelBufferDetectionTests.swift` and `Tests/SwiftYOLOTests/YOLOPixelBufferTests.swift`.
- **Forecast & Cluster lifecycle and full-state persistence (`A-040`, Phase 3.4, Sub-PR 2/2)**:
  - Conformed `ARIMAModel`, `SARIMAModel`, `AutoARIMA`, `ETSModel`, `ExponentialSmoothing`, `GARCHModel`, `KoopmanOperator`, and `PiecewiseTrendDecomposition` (`SwiftForecast`) to `Fittable` (`FitInput == [Double]`), and conformed all nine `SwiftForecast` models (the eight `Fittable` models plus `KalmanFilter`) to `Persistable` using `SecurityScopedFileAccess` and versioned JSON state (`formatVersion = 1`).
  - Conformed `KalmanState` to `Codable` and `Equatable`, and conformed `ARIMAEstimationMethod`, `AutoARIMAOrder`, `ETSModel.ErrorType`, `ETSModel.TrendType`, `ETSModel.SeasonalType`, `SmoothingMethod`, `DecompositionModel`, `ObservableDictionary`, and `GrowthType` to `Codable`.
  - Conformed `PCA.Parameters` to `Codable` and `Equatable` (`SVDSolver: Codable`), conformed `KMeans`, `DBSCAN`, `PCA`, and `TSNE` (`SwiftCluster`, adding `TSNE.fit(_:)`) to `Fittable` (`FitInput == [[Double]]`) and `Persistable`, and conformed `IsolationForest` to `Persistable`. `KMeans.save(to:)` extracts portable CPU `[[Double]]` centroids from `MLXArray` when fitted on GPU.
  - Added `Tests/SwiftForecastTests/ForecastLifecycleTests.swift` (including the 4.1 `KalmanFilter` restart-continuity acceptance test) and `Tests/SwiftClusterTests/ClusterLifecycleTests.swift`.
- **One model lifecycle core (`A-040`, Phase 3.4, Sub-PR 1/2)**:
  - Added `Fittable` (`associatedtype FitInput`, `mutating func fit(_ input: FitInput) async throws`) and `Persistable` (`func save(to url: URL) async throws`, `static func load(from url: URL) async throws -> Self`) in `SwiftDataFrame` (`ModelLifecycle.swift`), with design note `Documentation/Design/4.0-ModelLifecycle.md`.
  - Refined `ClassifierEstimator` and `RegressorEstimator` (`SwiftML`) to inherit `Fittable where FitInput == PreparedSupervisedBatch`, and added `Sendable` conformance to `CoreMLExportable`.
  - Conformed all persisted supervised estimators in `SwiftML` (`LinearRegression`, `LogisticRegression` with `async throws` `load(from:)` overload delegating to `device: .auto`, `LinearSVC`, `DecisionTreeClassifier`, `DecisionTreeRegressor`, `RandomForestClassifier`, `RandomForestRegressor`, `GradientBoostedTreesRegressor`, `HistGradientBoostingClassifier`, `HistGradientBoostingRegressor`, `MLPClassifier`, `MLPRegressor`, `OneVsRestClassifier`, `CalibratedClassifier`), `SwiftNLP` (`NaiveBayesClassifier`, `ComplementNaiveBayesClassifier`), and `SwiftWorkflow` (`ClassificationPipeline`, `RegressionPipeline`, `PCAClassificationWorkflow`) to `Persistable`.
  - Conformed `AutoMLFittedModel` (`SwiftOptimize`) to `Persistable`, persisting `EstimatorModelState` JSON via `SecurityScopedFileAccess` for both `.classifier` and `.regressor` variants.
  - Conformed `YOLODetector` and `YOLOClassifier` (`SwiftYOLO`, `#if canImport(MLX)`) to `Persistable` (`save(to:)` / `load(from:)` delegating to `saveWeights(to:)` / `load(contentsOf:)`), and conformed `YOLOXDetector` (`SwiftVision`, `#if canImport(MLX)`) to `Persistable` with SafeTensors weight and detector-metadata round-trip.
- **Sandbox-friendly security-scoped file access (Phase 3.5)**: all public `URL`-based file and directory readers and writers across `SwiftDataFrame` (`CSV`, `JSON`, `Feather`, `Parquet`, `NPY`, `NPZ`, `MemoryMappedReader`, `CSVReadCursor`), `SwiftDatabase` (`DataFrame.readSQLite(url:)` / `init(sqlite:)`), `SwiftML` (`ModelPersistence`, `AdditionalModelPersistence`, `CoreMLExportable`, `CoreMLExporter`, `CoreMLPredictionSession`), `SwiftNLP` (`NaiveBayesClassifier`, `ComplementNaiveBayesClassifier`, `WordNet`), `SwiftSafeTensors` (`SafeTensorsFile`), `SwiftLLM` (`GGUFParser`, `GenerationConfiguration`, `TransformerDecoder.load(directory:)`, `ModelDownloader`), `SwiftVision` (`VisionImageClassifier`, `TrainedVisionClassifier`, `ImageDataset`, `NeuralObjectDetector`, `YOLOAnnotationParser`, `YOLOXExport`, `YOLOXTrainer`), `SwiftYOLO` (`YOLODetector`, `YOLOClassifier`, `YOLOCheckpointInfo`, `YOLOClassificationDataset`, training checkpoints, ONNX & Core ML export), and `SwiftWorkflow` (`PipelineArtifact`, `PCAClassificationWorkflow`) now bracket I/O with balanced `startAccessingSecurityScopedResource()` / `stopAccessingSecurityScopedResource()` calls (falling back to the parent directory for writes into a security-scoped folder). Callers can pass URLs from `.fileImporter`, `.fileExporter`, document pickers, or security-scoped bookmarks directly without manual boilerplate.
- **Adaptive `SwiftVisualization` views, math planes, colormaps, and SpriteKit backend (Phase 3, item 6)**:
  - **Adaptive `SwiftSciChartView`**: responds to SwiftUI size classes and Dynamic Type, wraps multi-series legends via `ChartLegendFlowLayout`, renders uncertainty bands (`ChartSeries` `lowerBound` / `upperBound`), applies LTTB live decimation (`ChartDecimator.downsampleLTTB` via `ChartOptions.maxRenderedPoints`), provides interactive crosshair/inspection readouts, and renders offscreen PNG bytes with `SwiftSciChartView.renderPNGData`.
  - **Six new chart types and math sampling**: `.area`, `.boxPlot` (with `ChartBoxPlotStats` / `ChartLayoutEngine.computeBoxPlotStats`), `.radar`, `.donut`, `.cartesian` (origin axes with arrowheads and `ChartOptions.equalAspect`), and `.polar` (circular grid with `ChartPolarAngleUnit` `.radians` / `.degrees`), backed by `ChartMathSampler` (`sampleFunction`, `sampleParametric`, `samplePolar`) and `ChartSeries.function(...)`, `.parametric(...)`, and `.polar(...)`.
  - **Perceptual colormaps and themes**: CC0 `ChartColormap` (`.viridis`, `.plasma`, `.inferno`, `.cividis`, `.blues`, `.seriesColor`), `ChartTheme` (`.scientific`, `.vibrant`), and `ChartRGBA`.
  - **Hybrid rendering backend**: `ChartRenderer` (`.automatic`, `.canvas`, `.spriteKit`) with GPU-batched `SpriteKitChartView` for dense scatter plots (`>= 500` points under `.automatic`) and automatic `Canvas` fallback on visionOS.
  - **Offline SVG export**: pure-Swift `ChartExporter.renderSVG` with `ChartSVGOptions`, light/dark `prefers-color-scheme` CSS, uncertainty polygons, and `ChartColormap` heatmaps.
- **MLX on iOS (step 13, decision D2)**: with the `MLX` trait on (the default), iOS apps link mlx-swift and get GPU training and inference: `LinearRegression`, `LogisticRegression`, `LinearSVC`, `KMeans`, `PCA` through `HardwareRouter`, and YOLOX, YOLOv8/11, `TransformerDecoder`, `UNetSegmentationModel` and `CLIPProjector`. This covers iPadOS. Measured on an iPhone 15 Pro and an iPad Pro 11″ (M2): YOLOX-Nano trains at 167 / 127 ms per batch of 8 at 224 px and 699 / 409 ms at 416 px; sustained training slowed by 13% (iPhone, 10 minutes) and 18% (iPad, 3 minutes) from heat (`Documentation/Design/4.0-Spike.md` §2b, §2c). Apps that want the CPU path only set `traits: []` on the package dependency.
  - The iOS simulator builds with MLX but MLX cannot create its Metal device there and aborts on first use. `HardwareRouter` resolves every request to `.cpu` on the simulator; types that always run on MLX (YOLOX, YOLOv8/11, `TransformerDecoder`, `UNetSegmentationModel`, `CLIPProjector`) need a device.
  - visionOS: not tested on a device (none available). It builds for visionOS and the visionOS simulator in CI, but MLX is not linked there and every route runs on the CPU. Types that always run on MLX are unavailable on visionOS.
- **`MLX` package trait (Phase 2-A, decision D1)**: GPU acceleration through mlx-swift is a default-on trait. With it off, mlx-swift is not compiled at all (`traits: []` on the package dependency, or `swift build --disable-default-traits`). MLX links on macOS and, since step 13, iOS; visionOS uses the CPU path (decision D2). The CPU-only build compiles once Phase 2-B – 2-D give every MLX-only type a CPU path.
- **Every module builds without MLX (Phase 2-D)**: on iOS 26, visionOS 26 and on macOS with the `MLX` trait off. The CI builds for these three now fail the workflow instead of only reporting.
  - The types that run on MLX are behind `canImport(MLX)` and exist only where MLX is linked:
    - `TransformerDecoder`, its layers and `SafeTensorsParser` in `SwiftLLM`;
    - `UNetSegmentationModel`, `CLIPProjector` and the YOLOX network, detector, trainer and export in `SwiftVision`;
    - all of `SwiftYOLO`.
  - `SwiftLLM` without MLX still has `LLMConfig`, `GGUFParser`, `QuantizedTensor.dequantizedFloats()`, `ModelLoading` and `JSONGrammarDecoder`. `LLMConfig` moves out of `TransformerDecoder.swift` (A-061).
  - `TrainedVisionClassifier`'s `.logisticRegression` backend and its Core ML pipeline export work on every platform; they were macOS-only (A-062). `PCAClassificationWorkflow` is no longer macOS-only.
  - Without MLX, `HardwareRouter` sends every model to the CPU.
  - `NeuralObjectDetector` runs Apple Vision's detectors and any `ObjectDetectionModel` you supply. `YOLOXDetector` conforms where MLX is linked.
  - The benchmark worker needs the `MLX` trait and macOS; built without them, it exits with a message. On-device measurements use `Benchmarks/DeviceBench`.
- **No OS-version checks below the 4.0 minimum (Phase 2-F)**: the `#available(macOS 14/15, *)` checks for Core ML Float16 arrays and Vision's ScenePrint v2 are gone, with the errors they guarded ("Core ML Float16 arrays require macOS 15 or later"), because macOS 26, iOS 26 and visionOS 26 always have both. No public API is macOS-only after Phase 2-D, so none needs `@available(iOS, unavailable)`; the MLX types are behind `canImport(MLX)` instead.
- **Device conditions in `HardwareRouter` (Phase 2-E)**: `HardwareRouter.conditions` returns a `ComputeConditions` snapshot with the thermal state, Low Power Mode and, on iOS and visionOS, the memory the process can still allocate. `isConstrained` is `true` when the device is hot (`.serious`, `.critical`) or in Low Power Mode. The route itself does not depend on the conditions; the size thresholds were measured on devices in step 13 (see the router thresholds entry).
  - When `resolveDevice` returns `.gpu` and available memory is known, the MLX buffer cache limit is lowered to a quarter of it, so cached buffers do not get the app terminated. A lower limit you set is kept; on macOS nothing changes.
  - `YOLOXTrainer` and the YOLOv8/11 trainers in `SwiftYOLO` cap their buffer cache limit the same way (`ComputeConditions.cappedBufferCacheLimit(_:)`); `YOLOXTrainer` re-checks before every iteration and lowers the limit as available memory shrinks. Measured on an iPhone 15 Pro: training YOLOX-Nano at 416 px, batch 8, with `YOLOXTrainingConfiguration`'s default 4 GiB limit (or MLX's own limit) got the app terminated; with a quarter of available memory (842 MB) it trained at the same speed (708 ms per iteration).
- **CI builds for iOS, visionOS and CPU-only macOS (Phase 2-A)**: they report on every pull request; since Phase 2-D a failure fails the workflow.
- **Migration guide from `YOLODetector` to `YOLOXDetector` (YOLOX plan, X9)**: a DocC article in `SwiftVision`. It maps creating, detecting, evaluating, fine-tuning and exporting from the AGPL detector to YOLOX, and lists what does not carry over: classification, segmentation heads and Ultralytics checkpoints. `scripts/verify_docc_snippets.py` now also links `SwiftSafeTensors`.
- **YOLOX Core ML and ONNX export (YOLOX plan, X8)**: `YOLOXModel.exportCoreML(to:inputWidth:inputHeight:input:decode:classNames:)` writes a Core ML NeuralNetwork model (`.mlmodel`), and `YOLOXModel.exportONNX(to:inputWidth:inputHeight:decode:)` writes ONNX (IR 8, opset 13). `YOLOXDetector.exportCoreML(to:input:)` and `exportONNX(to:)` export at the detector's input size, with its class names in the Core ML metadata.
  - The writers are new code in `SwiftVision` (Apache-2.0, like the rest of YOLOX). They do not use the AGPL YOLO exporters in `SwiftYOLO`.
  - The input is a letterboxed BGR image with values 0–255: an image of the export size (Core ML, the default) or a `Float32` array `[1, 3, height, width]` named `images`. The output `output` is `[1, anchors, 5 + classes]`. With `decode` (the default), boxes are `(cx, cy, w, h)` in input pixels, as `YOLOXModel` returns them; without it, the rows hold raw offsets, as YOLOX's `export_onnx.py` writes. Objectness and class scores are after the sigmoid. Thresholds and NMS stay outside the model.
  - BatchNorm is folded into the convolutions.
  - Checked against the MLX network on random inputs. Core ML, on the CPU: within `1e-3` for random-weight models (standard and depthwise, decoded and raw, array and BGR image input), and the official YOLOX-Nano and YOLOX-S weights are within `1e-4` (opt-in with `SWIFTSCI_YOLOX_WEIGHTS`). ONNX with onnxruntime: within `1e-6`, and `onnx.checker` passes (`scripts/yolox/check_onnx_export.py`).
- **`YOLOXTrainer` (YOLOX plan, X7b)**: trains or fine-tunes a `YOLOXModel` on a YOLO-format dataset with YOLOX's recipe.
  - Each iteration follows YOLOX's trainer: an augmented batch, a new multiscale input size every 10 iterations, `YOLOXLoss`, an SGD step at the scheduled rate and an update of the weight average. For the last `noAugmentationEpochs` epochs Mosaic and MixUp stop and the L1 loss starts, at the same epoch as in YOLOX.
  - `YOLOXTrainingConfiguration(size:)` takes YOLOX's settings for each model size, such as input 416 and no MixUp for Nano and Tiny.
  - The averaged weights are evaluated on the validation samples every `evaluationInterval` epochs, and every epoch once augmentation stops. `trainedModel(best:)` and `detector(best:)` return the last or the best weights. `requestStop()` ends training after the current iteration.
  - `YOLOXModel.loadPretrainedWeights(_:)` starts from COCO weights and skips class predictions of another size. `saveWeights(to:)` writes SafeTensors in the official state-dict layout.
  - Augmentation runs on the CPU one batch ahead of the GPU.
  - `YOLOXOptimizer` and `YOLOXModelEMA` now update each parameter with one compiled kernel.
  - `bufferCacheLimit` (default 4 GiB) bounds MLX's buffer cache during training and restores the previous limit afterwards. Multiscale sizes otherwise fill the cache with buffers that rarely fit again.
  - Compared with PyTorch YOLOX on MPS with the same recipe (Nano from COCO weights, 2,000 training images, 5 epochs, batch 16, seeds 0–2, release build, M4 Pro), scored by the same evaluator:
    - cars at 416 px with multiscale: mAP50 0.630 ± 0.001 against 0.616 ± 0.012, mAP50:95 0.409 against 0.397; training takes 260 s against 149 s, so Swift is about 1.75 times slower at these sizes;
    - 9 facial expressions at 224 px: mAP50 0.282 ± 0.006 against 0.272 ± 0.006; 57 s against 80 s.
  - Debug builds are about 4 times slower, because SimOTA's label assignment runs on the CPU. `scripts/yolox/finetune_reference.py` and the opt-in `SWIFTSCI_YOLOX_FINETUNE` test repeat the comparison.
- **YOLOX optimization and augmentation (YOLOX plan, X7a)**: the parts of YOLOX's training recipe around the loss.
  - `YOLOXLearningRateSchedule` is YOLOX's `yoloxwarmcos` schedule: a quadratic warm-up, a cosine decay, and a constant minimum for the final epochs. `baseRate(batchSize:)` gives YOLOX's `0.01 × batch / 64`.
  - `YOLOXOptimizer` is SGD with Nesterov momentum and YOLOX's three parameter groups: weight decay applies to convolution weights only, not to BatchNorm weights or biases.
  - `YOLOXModelEMA` keeps YOLOX's moving average of the weights and BatchNorm statistics; its decay ramps up over the first few thousand updates.
  - `YOLOXModel.initializeBiases(prior:)` sets the class and objectness biases for training from scratch.
  - The YOLOX network's BatchNorm now updates its running variance like PyTorch, with the unbiased batch variance. MLX's `BatchNorm` uses the biased one, which drifts from PyTorch in training. Inference is unchanged.
  - Data augmentation follows YOLOX: Mosaic, random affine, MixUp, HSV jitter, horizontal flip and the letterbox `TrainTransform`, with the same random draws in the same order. It is internal for now; the trainer in X7b uses it.
  - Checked against PyTorch YOLOX and OpenCV 5.1:
    - the schedule matches for every iteration;
    - two optimizer steps match on the weights, BatchNorm statistics and moving average;
    - replayed with YOLOX's own random draws, every augmented box matches;
    - warping matches OpenCV to a grey level, and HSV conversion matches exactly.
- **YOLOX training loss (YOLOX plan, X6)**: `YOLOXLoss` computes YOLOX's training objective for a `YOLOXModel` in training mode, for use inside `valueAndGrad`. Labels are assigned with SimOTA: anchors within 1.5 strides of an object centre are candidates, the cost combines class score and IoU, and each object takes as many of the cheapest anchors as its top-10 IoUs sum to. The loss adds the IoU loss (×5), objectness and classification cross-entropy and, optionally, the L1 loss on raw box offsets; each part is divided by the number of foreground anchors. `YOLOXTarget` describes one ground-truth box in input pixels, and `YOLOXLossOutput` returns each part. On a fixed batch the assignment, every loss term and the parameter gradients match PyTorch YOLOX (fixtures from `scripts/yolox/make_training_fixtures.py`). Augmentation, the learning-rate schedule and a training loop follow in X7.
- **`YOLOXDetector` (YOLOX plan, X5)**: object detection with YOLOX in `SwiftVision`. The YOLOX files are Apache-2.0, not AGPL-3.0 (see `NOTICE`).
  - `YOLOXDetector(size:weightsURL:)` loads converted official weights. `detect(imageURL:)`, `detect(image:)` and the batched `detect(images:)` return `BoundingBox` values in image pixels, clipped to the image.
  - The preprocessing and postprocessing follow YOLOX: top-left letterbox with grey 114, BGR input from 0 to 255, `objectness × class score`, and per-class or class-agnostic NMS.
  - `evaluate(samples:targetClasses:)` scores a YOLO-format dataset with YOLOX's evaluation settings (confidence 0.01, NMS 0.65).
  - `yoloxCOCOClassNames` lists the 80 COCO classes.
- **`Letterbox` and `NonMaximumSuppression`** (SwiftVision, MIT): aspect-preserving resize with padding and a `LetterboxGeometry` that maps boxes back; greedy NMS, per class or class-agnostic, for `SIMD4<Float>` boxes or `BoundingBox` values.
- **YOLOX network (YOLOX plan, X4)**: `YOLOXModel` in `SwiftVision` is a Swift/MLX port of Megvii's YOLOX (Apache-2.0): CSPDarknet backbone with Focus, CSP and SPP blocks, PAFPN neck and decoupled head, with depthwise convolutions for Nano. `YOLOXModelSize` covers Nano, Tiny, S, M, L and X; `YOLOXConfiguration` sets a custom depth, width and number of classes. `loadWeights(_:)` reads the official state-dict layout from SafeTensors and reports missing, extra or mis-shaped weights with `YOLOXError`. On the six official models, every feature map and output matches PyTorch YOLOX within 3e-5 relative error. Detection (letterboxing, thresholds, NMS) follows in X5. `LICENSE-APACHE-2.0` and a YOLOX section in `NOTICE` are added.
- **`SwiftSafeTensors` module (YOLOX plan, X3)**: reads and writes SafeTensors files in plain Swift on every platform, without MLX. `SafeTensorsFile` memory-maps a file and validates every entry: dtype, shape, byte count, offsets and overlaps. `SafeTensor.floats()` decodes `F32`, `F16`, `BF16` and `F64`. Writing is deterministic. All 15 dtypes of the format are recognised.
- **YOLOX weight conversion**: `scripts/yolox/convert_yolox_weights.py` converts the official YOLOX checkpoints (Megvii, Apache-2.0) to `.safetensors`. It loads them with `torch.load(weights_only=True)`, checks that every tensor survives the round trip, and writes a manifest of per-tensor SHA-256 digests. `SWIFTSCI_YOLOX_WEIGHTS` makes the test suite check SwiftSci's reader against those manifests.
- **`ImageDataset.supportedFileExtensions` (YOLOX plan, X2)**: the image file extensions that dataset loading accepts. `VisionImageClassifier.supportedExtensions` now returns it.

### Documentation

- **Phase 5 Polish — `.spi.yml`, DocC Platform Availability & 4.0 `README.md` (`A-025`)**:
  - Updated `.spi.yml` (`version: 1`) under `platform: macos` to list all 17 library targets (adding `SwiftSafeTensors` and `SwiftYOLO`).
  - Added `@Metadata` `@Available` annotations for `macOS 26.0`, `iOS 26.0`, `iPadOS 26.0`, and `visionOS 26.0` across all 17 module `.docc` root catalogs, plus honest platform-support and licensing notes in `SwiftVision.md`, `SwiftYOLO.md`, `SwiftLLM.md`, `SwiftDatabase.md` (`A-012` TLS), and `SwiftVisualization.md` (visionOS `Canvas` fallback, untested on physical Vision Pro hardware).
  - Updated `README.md` for SwiftSci `4.0.0` (installation with `traits: []` CPU-only option, `documented symbols` `100%` badge per `A-025`, OS 26 platform-support table including iPhone 15 Pro / iPad Pro M2 / simulator `.cpu` / visionOS CPU-only & untested on hardware / `A-012` TLS note, complete 17-module table, and 4.0.0 highlights).

### Changed

- **`HardwareRouter` adaptive thermal, Low Power Mode, and memory-pressure routing (`SwiftPreprocessing`)**: `.auto` routing now consults live `ComputeConditions` and dynamically falls back to `.cpu` when `thermalState` is `.serious` or `.critical`, `isLowPowerModeEnabled` is `true`, or reported `availableMemory` falls below `HardwareRouter.minimumAvailableMemoryForGPU` (512 MiB), while preserving explicit `.cpu`, `.gpu`, and `.ane` overrides (`HardwareRouterTests`).
- **CI `build-cpu-only` job executes CPU-only unit tests (`.github/workflows/ci.yml`)**: after `swift build --build-tests --disable-default-traits`, CI now runs `swift test --skip-build --disable-default-traits` so MLX-off builds verify runtime behavior in addition to compilation.
- **`LinearRegression` solves exactly on every device (Phase 2-B, audit A-085)**: with `device: .gpu` (or `.auto` on 1,000+ rows) it ran 1,000 steps of Float32 gradient descent on the GPU, which stopped short of the solution: on two well-conditioned features its prediction was off by 0.067, on a Mac and on an iPhone. Every fit now solves the least-squares problem exactly with LAPACK in Double first. GPU gradient descent remains the fallback when that is impossible (fewer rows than columns plus one). `resolvedDevice` reports `.cpu` and `solverUsed` reports `.analyticalOLS` for such fits (`LinearRegressionExactSolveTests`).
- **`HardwareRouter` thresholds are measured, in cells, per platform (step 13)**: `.auto` compared row counts against untested starting points (LinearRegression and LogisticRegression from 1,000 rows, LinearSVC from 50,000 cells, PCA from 2,000 rows or 500 features). Measured on an M4 Pro Mac and an iPhone 15 Pro, the rules now compare cells (rows × features) with `HardwareRouter.Thresholds.current`:
  - macOS: linear models from 100,000 cells, LinearSVC from 250,000, KMeans from 500,000 (unchanged), PCA from 200,000;
  - iOS and iPadOS: linear models from 50,000 cells, LinearSVC from 100,000, PCA from 200,000, and KMeans always on the CPU. On visionOS MLX is not linked, so `.auto` always runs on the CPU.
  - On a Mac, medium-sized linear models now stay on the faster CPU. For example, `LogisticRegression` with 2,000 rows × 32 features took 49 ms on the CPU and 55 ms on the GPU, and `.auto` used to pick the GPU. Explicit `.cpu` and `.gpu` requests are unchanged.
- **`SwiftML` works without MLX (Phase 2-B)**: `LinearRegression`, `LogisticRegression`, `LinearSVC`, `LinearSVCOneVsRest`, `OneVsRestClassifier`, their persistence and Core ML export no longer require macOS. Without MLX (iOS and visionOS for now, or the `MLX` trait off), they train and predict on the CPU, `HardwareRouter` resolves every request to `.cpu`, and the MLX-typed members (`weights` / `bias` as `MLXArray`, `predict(X:)`, `predictProbability(X:)`) are not available; the Double accessors (`getWeights()`, `getBias()`, `getWeightsAndBias()`) are.
- **`SwiftCluster` works without MLX (Phase 2-C)**: `KMeans`, `PCA`, `TSNE` and `RandomizedSVD` no longer require macOS. Without MLX they fit on the CPU (`PCA` and `KMeans` already had Accelerate paths; `TSNE` and `RandomizedSVD` never used MLX). `KMeans.centroids` (`MLXArray`) and `KMeans.fit(X:)` / `predict(X:)` exist only where MLX is linked; `getCentroids()` works everywhere.
- **`SwiftVision` declares its MLX dependency (audit A-080)**: it imported MLX and MLXNN through `SwiftML` without declaring them.
- **`SafeTensorsParser` (SwiftLLM)** now reads files with `SwiftSafeTensors`. A malformed header entry, such as a missing `shape`, a non-string `__metadata__` value or overlapping byte ranges, now throws `SwiftMLError.invalidInput`; it used to be skipped silently. The returned arrays are the same.

### Fixed

- **Wave 2d-3 Round 5 hardening across `SwiftDataFrame`, `SwiftVision`, `SwiftYOLO`, `SwiftOptimize`, and `SwiftML` (`R5-DF-01`–`05`, `NPZ-01`, `MM-01`, `R5-VIS-01`, `R5-YOLO-01`, `ONNX-02`, `R5-OPT-1`–`5`, `PIPE-01`)**:
  - **`SwiftDataFrame`**: made `ThriftCompact.Reader` read directly from `Data` at explicit offsets without copying remaining file tails per Parquet page (`R5-DF-01`); enforced a 64-level nesting cap and unknown `TypeId` rejection in `ThriftCompact.Reader.skip` (`R5-DF-02`); threw `SwiftMLError.parseError` on missing Parquet dictionaries and truncated `PLAIN` payloads (`R5-DF-05`); normalized `Data.startIndex`, rejected ZIP bit-3 streaming data descriptors, and enforced aggregate decompressed-byte (256 MiB) and entry-count (4,096) caps in `NPZReader` (`R5-DF-03`, `NPZ-01`); clamped out-of-bounds `data(in:)` ranges and added `max(1, targetChunkByteSize)` + `addingReportingOverflow` guards in `MemoryMappedReader` (`R5-DF-04`, `MM-01`).
  - **`SwiftVision` & `SwiftYOLO`**: computed resume iteration `total = startIteration + (c.epochs - startEpoch) * iterationsPerEpoch` and added `defer { group.wait() }` in `YOLOXTrainer.train` (`R5-VIS-01`); validated `rngState` (`accumulate > 0`, `lastStep >= -1`, finite `momentum` in `[0, 1)`) in `YOLOTrainingCheckpoint.load` (`R5-YOLO-01`); promoted `ONNXWeightReader.parseValidated(data:) throws` to `public` (`ONNX-02`).
  - **`SwiftOptimize` & `SwiftML`**: made `AutoML.fitInternal` transactional via snapshot/restore (`R5-OPT-1`); validated `AutoMLEnsemble.load` weights (`>= 0`, finite), strategy, classification classes, and member/meta-learner task parity (`R5-OPT-2`); switched `HyperbandSearch` to lazy bracket sampling bounded by remaining `budget.maxTrials` (`R5-OPT-3`); enforced `autoMLPipelineVersion == 1` in `AutoMLFittedModel` archive decoding (`R5-OPT-4`); added overflow-safe max-magnitude scaling in `GaussianProcessSurrogate.fit` (`R5-OPT-5`); guarded `EstimatorPipeline` against concurrent `transformers` mutation during `fit` and on restored pipelines (`PIPE-01`).
- **Wave 2d-2 Round 5 audit hardening for `SwiftML` (`R5-ML-1`–`R5-ML-10`)**:
  - Added shared `validateFlatTree` / `validateFlatForest` (non-empty trees, `numFeatures > 0`, split `featureIndex` in `0..<numFeatures`, child indices strictly after their parent and in bounds so cycles are impossible, finite thresholds/values, `Int`-range classifier leaves) and class-label/count validation to `DecisionTreeClassifier`/`Regressor`, `RandomForestClassifier`/`Regressor`, and `GradientBoostedTreesRegressor` `load(from:)` plus `EstimatorModelState.makeClassifier()` / `makeRegressor()`; those also enforce non-empty finite `LinearRegression` / `LogisticRegression` weights and bias (`R5-ML-1`, `R5-ML-6`).
  - Made fits transactional: `GradientBoostedTreesRegressor.fit` validates before mutating and commits `numFeatures`, `initialPrediction`, and `trees` together (`R5-ML-2`); `RandomForestRegressor.fit` commits `numFeatures` with `trees` after training (`R5-ML-4`); `LinearRegression.fit` and `LinearSVC.fit` commit `resolvedDevice` / `fallbackReason` only after training succeeds (`R5-ML-5`); failed refits no longer mark a fitted `ClassificationPipeline` / `RegressionPipeline` as unfitted (`R5-ML-3`).
  - `LinearRegression.fitCPUGradientDescent` checks cancellation each epoch and rejects weights that overflow to `±Infinity` (`R5-ML-7`); `OneVsRestClassifier`, `MLPClassifier`, `LinearSVCOneVsRest`, `CalibratedClassifier`, and `HistGradientBoostingClassifier` reject class labels outside `Int` range instead of trapping later (`R5-ML-8`).
  - `LinearSVC` GPU training uses the CPU path's curvature-bounded decayed step, evaluates periodically, and falls back to the CPU when features overflow `Float` (`R5-ML-9`); `MLPClassifier` and `HistGradientBoostingClassifier` softmax no longer returns `NaN` probabilities for overflowed logits (`R5-ML-10`).
- **Wave 2d-1 Round 5 audit hardening for `SwiftForecast` (`R5-FC-1`–`R5-FC-10`)**:
  - Returned `[1.0]` early for `maxLag == 0` in `TimeSeriesDecomposition.acf` / `pacf` instead of trapping on `1...0` (`R5-FC-1`).
  - Strengthened persistence validation in `ARIMAModel` (`series.count == diffSeries.count + d` and `diffSeries.count >= max(p, q)`, `R5-FC-2`), `SARIMAModel` (checked `series.count == diffSeries.count + d + D * s`), `ExponentialSmoothing` (minimum length `2 * period` for `.holtWinters`, `2` for `.simple`, `3` for `.double`, plus `(0, 1)` parameter bounds, `R5-FC-3`/`R5-FC-8`), `GARCHModel` (`series.count >= max(p, q, 1)` and non-negative `alpha`/`beta`, `R5-FC-4`), `KoopmanOperator` (RBF center dimensions and `dictionary.evaluate(x: lastFittedState).count == observableDimension`, `R5-FC-5`), `KalmanFilter` (overflow-safe `multipliedReportingOverflow` matrix-size checks and non-negative covariance diagonals, `R5-FC-6`), `ETSModel` (`alpha`/`beta`/`gamma` in `(0, 1)` and `phi` in `(0, 1]`, `R5-FC-9`), and `PiecewiseTrendDecomposition` (logistic `capacity > 0`).
  - Made `AutoARIMA.fit` (`R5-FC-7`) and `ExponentialSmoothing.fit` (`R5-FC-8`) transactional via snapshot/restore on failure or cancellation.
  - Returned `Double.nan` instead of `0.0` for pooled `mase` in `TimeSeriesBacktester.backtest` when all fold MASEs are undefined (`R5-FC-10`).
- **Wave 2c audit hardening across `SwiftDataFrame`, `SwiftYOLO`, `SwiftOptimize`, and `SwiftVision` (`DF-15`, `YOLO-01`, `OPT-01`, `OPT-02`, `YOLOX-02`)**:
  - **`SwiftDataFrame`**: enforced exact checked payload byte-length validation (`elementCount * elementSize`, rejecting truncation and trailing bytes) and an explicit little-endian/native dtype whitelist (rejecting big-endian e.g. `>f8` and unsupported dtypes with `SwiftMLError.unsupportedFormat`) in `NPYReader.read(data:)` and `NPYArray.toDataFrame` (`DF-15`).
  - **`SwiftYOLO`**: converted `ONNXWeightReader` protobuf wire helpers to throwing validation (`readVarint` 10-byte/overflow/EOF guards, `Int(exactly:)` lengths/offsets, `addingReportingOverflow`, strict `end <= data.count` bounds checks, and `multipliedReportingOverflow` tensor dimension checks) behind `internal static func parseValidated(data:) throws` while keeping `parse(data:)` and `metadata(data:)` non-throwing (`YOLO-01`).
  - **`SwiftOptimize`**: bounded `HyperparameterSearch.gridSearch` and `AutoML.searchDomain` grid generation directly via `space.gridPoints(limit: budget.maxTrials)` instead of materializing the full Cartesian product (`OPT-01`); added finite-span validation `(upper - lower).isFinite` for `ParameterDimension.double` and overflow-safe unsigned rejection sampling for `ParameterDimension.int` wide ranges (`OPT-02`).
  - **`SwiftVision`**: added `YOLOXTrainingConfiguration.validate() throws` covering structural, numeric, probability (`0...1`), and scale range (`> 0`, finite, ordered) hyperparameters, called in both `YOLOXTrainer.init` and `YOLOXTrainer.train(...)` (`YOLOX-02`).
- **Wave 2 audit hardening across `SwiftML`, `SwiftForecast`, `SwiftCluster`, and `SwiftPreprocessing` (`ML-1`–`ML-8`, `ML-09`–`ML-10`, `FC-1`–`FC-7`, `FC-08`–`FC-09`, `CL-1`–`CL-4`, `PP-1`–`PP-4`)**:
  - **`SwiftML`**: added rectangular/finite/hyperparameter & predict-width validation in `RandomForest` (`ML-1`), `MLP` (`ML-2`, plus single-class `[1.0, 0.0]` probabilities matching the G-044 contract in `ML-3`), `HistGradientBoosting` (`ML-4`), `LinearSVCOneVsRest` & `CalibratedClassifier` (`ML-5`), and `LinearSVC` with cooperative cancellation (`ML-6`); short-circuited constant-target single leaves in `DecisionTreeRegressor` (`ML-7`); serialized `CoreMLExporter.writeMLPackage` `Manifest.json` via `JSONSerialization` with `.withoutEscapingSlashes` (`ML-8`); made `MLPClassifier.fit` (`ML-09`) and `RandomForestClassifier.fit` (`ML-10`) commit state atomically after training succeeds so failed/cancelled refits preserve the prior model; validated non-empty finite weights and bias in `LinearRegression.load` / `LogisticRegression.load` and documented 0-feature (`[[], []]`) vs `PreparedNumericBatch` behavior.
  - **`SwiftForecast`**: capped `ARIMAModel` Hannan-Rissanen Step-1 order `k` (`FC-1`) and added checked overflow multiplication for design-matrix allocations, validated `ETSModel` smoothing parameters and guarded `phi == 1.0` (`FC-2`), added `ForecastValidation.ensureFinite` to `acf`/`pacf` (`FC-3`), fixed `PiecewiseTrendDecomposition` changepoint continuity offset `-cp * delta`, logistic `baseGrowth <= 0`, `capacity > 0`, pre-mutation validation, and `.notFitted` (`FC-4`), excluded warmup zeros from `ARIMAModel`/`SARIMAModel` `informationCriterionInputs` (`FC-5`) and exposed `SARIMAModel.refinementApplied` / `refinementSkippedReason` diagnostics, checked `dpotri_wrapper` `infoInv == 0` in `adfTest` (`FC-6`), added finiteness checks & uniform short-series prefix stats in `RollingWindow.transform` (`FC-7`), and made `ARIMAModel.fit` (`FC-08`) and `SARIMAModel.fit` (`FC-09`) transactional so failed refits preserve prior fitted state and forecasts.
  - **`SwiftCluster`**: stored and persisted `fittedSubsampleSize` & `fittedFeatureCount` in `IsolationForest` (`CL-1`, `CL-3`), guarded `KDTree` `init` (`dim > 0`, uniform finite rows) and `queryRadius`/`queryKNN` (dimension & finiteness) and moved `DBSCAN.fit` validation before `KDTree` construction (`CL-2`), used `Int(truncatingIfNeeded: seed)` in `IsolationForest` & `TSNE` (`CL-3`), and validated `KMeans` `tolerance` and GPU `Float` overflow (`CL-4`).
  - **`SwiftPreprocessing`**: switched `StandardScaler` to strictly reject `NaN` and `±Infinity` with `SwiftMLError.invalidInput` across all `fit` and `transform` overloads (`[[Double]]`, `PreparedNumericBatch`, `PreparedNumericMatrix`, `transform(consuming:)`, and `DataFrame`) (`PP-1`), validated `RobustScaler` `quantileRange` and filtered `NaN` before sorting (`PP-2`), added `window > 0` guards to `withRollingMean`/`withRollingStd` (`PP-3`), and sorted `classIndices.keys` with `Int(truncatingIfNeeded: seed)` in `TrainTestSplit` & `ImbalancedLearning` (`PP-4`) while documenting `totalCount == 1` and single-sample stratified class split semantics.
- **Wave 2b audit hardening across `SwiftAgent`, `SwiftLLM`, `SwiftDatabase`, and `SwiftVisualization` (`AG-01`, `AG-02`, `LLM-01`, `DB-01`, Rounds 2–4)**:
  - **`SwiftAgent`**: registered `approvalContinuation` atomically with `pendingApproval` (`AG-01`), added request-ID-bound `respondToApproval(requestID:approved:)` ignoring stale responses (`AG-02`), and cancelled active `send()` tasks with `sessionGeneration` gating inside `AgentDialogueController.clear()`.
  - **`SwiftLLM`**: tightened `JSONGrammarDecoder` to RFC 8259 number lexing (rejecting `01`, `1.`, `1.e2`) and strict string escapes (`\"`, `\\`, `\/`, `\b`, `\f`, `\n`, `\r`, `\t`, `\uXXXX`) (`LLM-01`); added `multipliedReportingOverflow` guards for `PagedKVCache` slot/page sizes; added `Sampler.validate(config:)` / `validateLogits(_:)` with defensive non-throwing clamping; added metadata/tensor count caps, duplicate-name rejection, `dimsCount <= 16`, and overflow-safe `totalBytes`/offset math in `GGUFParser`; guarded `FoundationModels.GenerationOptions` parameter label (`samplingMode:` on Swift 6.4+, `sampling:` on earlier compilers).
  - **`SwiftDatabase`**: added `try Task.checkCancellation()` immediately before `COMMIT;` in `DataFrame.toSQL` (`DB-01`); added configurable `maxResponseBytes` (default 64 MiB) in `PostgreSQLConnection` `recvAll()`; updated `SSLMode.prefer` docs and added `SSLMode.providesTLSGuarantee` (`false` while native TLS wire negotiation is unimplemented).
  - **`SwiftVisualization`**: guarded `ChartLayoutEngine.generateTicks` `Double -> Int` conversions and capped tick counts on extreme spans; added extreme-coordinate `LTTB` and `SwiftSciChartView`/`SpriteKitChartView` lifecycle regression tests.
- **Wave 1B audit hardening across `SwiftAgent`, `SwiftDatabase`, `SwiftLLM`, and `SwiftVisualization` (`AI-SYS-01`, `04`, `05`, `06`, `07`, `08`, `10`, `11`)**:
  - **`SwiftAgent`**: added fail-closed async `approvalHandler` gating for `requiresApproval == true` tools in `ReActAgent` and `MultiAgentOrchestrator` plus `AgentDialogueController.makeApprovalHandler()` / `respondToApproval(approved:)` (`AI-SYS-01`); recreated `HNSWIndex` inside `SemanticVectorMemory.clear()` and awaited `embedder(content)` before inserting records (`AI-SYS-08`); encoded `AgentTool.toFunctionDeclaration()` schemas via `JSONSerialization` (`AI-SYS-11`).
  - **`SwiftDatabase`**: parsed SSL query parameters via `URLComponents` in `PostgreSQLConnection` and `MySQLConnection` mapping `verify-ca`, `verify-full`, `verify_ca`, `verify_identity`, `required`, and `ssl=1` to `.require` (`AI-SYS-05`); framed PostgreSQL v3 messages by `[type(1)][len(4)]` in `recvAll()` so `'Z'` bytes in payloads never truncate responses (`AI-SYS-06`); wrapped `DataFrame.toSQL` in `BEGIN`/`COMMIT`/`ROLLBACK` with per-batch `Task.checkCancellation()`, serialized non-finite `Double`/`Float` as `NULL`, and used backtick identifiers + backslash escaping for `MySQLConnection` (`AI-SYS-07`).
  - **`SwiftLLM`**: replaced `JSONGrammarDecoder` with a stack-based JSON lexical state machine handling object/array nesting, `\\` string escapes, multi-token `true`/`false`/`null` literals, and character-by-character token validation (`AI-SYS-04`).
  - **`SwiftVisualization`**: shared `ChartSpriteScene.sharedCircleTexture` as a `static let` and lazily initialized `SpriteKitChartView`'s scene (`AI-SYS-10`).
- **`SwiftDataFrame` Wave 1A audit hardening (`DF-1`–`DF-14`)**:
  - Fixed `TypedColumn.gatheredJoinKey` infinite recursion on `TypedColumn<Int>` vs `TypedColumn<Int64>` joins (`DF-1`), `makeColumn(.int64)` dropping `Int`/`Int32` values in `concat`/`pivot`/`melt` (`DF-4`), and `DataFrame+SIMDJoin` suffix collisions on chained joins + `Int`/`Int64` inner join matching (`DF-11`).
  - Fixed `SnappyDecompressor.emitLiteral` 3-byte/4-byte encoding for `>64 KiB` literals (`DF-2`) and added 32-bit varint/length caps against copy bombs (`DF-7`).
  - Fixed `ParquetWriter`/`ParquetReader` `.date32` round-trip using `INT32` + `DATE` converted type `6` (`DF-3`), added checked arithmetic / bounds / `bitWidth` / allocation guards across `ParquetReader` & `ThriftCompactProtocol` (`DF-5`), and rejected unsupported compression codecs with `SwiftMLError.unsupportedFormat` (`DF-12`).
  - Hardened `NPZReader` ZIP64 bounds, `Int(exactly:)`, and deflate decompression caps (`DF-6`), and hardened `NPYReader` negative/overflowing shape rejection, `fortranOrder` indexing in `toDataFrame`, and finite/range-safe `toInt64s()` (`DF-8`).
  - Fixed `FilterCondition.compare` `NaN`/type-mismatch handling and `TypedColumn<Double>.mask(.notEquals)` `nil` exclusion (`DF-9`), added duplicate-name checking to `DataFrame.renameColumn` (`DF-10`), added numeric dtype promotion / type-mismatch validation and overflow-checked row counting to `DataFrame.concat` (`DF-13`), and made `.min`/`.max` order-independent on `NaN` plus deduplicated synthetic `"count"` column names in `GroupedDataFrame` (`DF-14`), with regression tests in `DataFrameAuditWave1Tests`.
- **`PagedKVCache` physical page reclamation, per-layer length tracking, and validation (`SwiftLLM`)**: implemented a real free-list of reclaimed physical page indices so `reset(sequenceId:)` releases `MLXArray` tensor references across all layers and returns pages for reuse by `allocatePageLocked()`, tracked sequence lengths per `(sequenceId, layer)`, validated `key`/`value` tensor element counts before reshaping, added `clear()` and read-only diagnostics (`allocatedPageCount`, `freePageCount`, `reusedPageCount`, `activeSequenceCount`), and added 1,100-cycle reclamation stress, per-layer, and bounds-check tests (`PagedKVCacheTests`).
- **`SwiftVisualization` offscreen PNG export and regression coverage (`SwiftVisualization`, `SwiftVisualizationTests`)**: forced `.canvas` rendering inside `SwiftSciChartView.renderPNGData()` so dense `.automatic` (`>= 500` points) and `.spriteKit` scatter charts rasterize points into PNGs, and added `VisualizationRegressionTests` covering all 11 chart types, compact vs regular viewport layouts, empty/single-point/NaN data handling, LTTB decimation with and without uncertainty bounds, theme/colormap switching, PNG/SVG export, and `SpriteKitChartView` / `ChartSpriteScene` geometry and camera guards.
- **Swift 6.3 CPU-only build and CodeQL deployment target (`SwiftDataFrame`, `.github/workflows/codeql.yml`)**: constrained `Fittable.FitInput: Sendable` in `ModelLifecycle.swift` for Swift 6.3 strict concurrency compatibility under `--disable-default-traits`, and aligned `codeql.yml`'s `MACOSX_DEPLOYMENT_TARGET` to `"26.0"`.
- **`KMeans` refits across backends report the right centroids (Phase 2-C)**: after a CPU fit, a refit on the GPU (`fit(X:)`, or `.auto` on a larger input) kept returning the CPU centroids from `getCentroids()`, because the GPU path copied them through `getCentroids()`, which prefers the stored CPU result. A CPU refit after a GPU fit left the old GPU centroids in `centroids` and in `predict(X:)`. Each fit now clears the other backend's result (`KMeansRefitTests`).
- **`MLPClassifier` and `MLPRegressor` report the device they train on (Phase 2-E, audit A-065)**: with 5,000+ rows, or `device: .gpu`, `resolvedDevice` said `.gpu`, but MLP has no GPU path and always trained with Accelerate on the CPU. `resolvedDevice` is now always `.cpu`, and `HardwareRouter` routes MLP variants to the CPU at every size.
- **`PCA` on the GPU no longer runs a full SVD (step 13)**: the MLX path computed every singular vector, including the n × n `U`, on MLX's CPU stream. It was slower than the CPU path at every size (258 ms vs 6 ms at 5,000 × 32 on an iPhone 15 Pro), and at 20,000 rows on the iPhone the GPU command buffer waiting on it tripped iOS's GPU watchdog, which ends the app. The GPU now forms the p × p covariance matrix and LAPACK eigen-decomposes it in Double: 2.6 ms at 5,000 rows, 6.5 ms at 20,000 and 15 ms at 100,000 on the iPhone, faster than the CPU from 5,000 rows. Results match the CPU fit (`PCARoutingTests`).
- **Non-macOS builds no longer fail on `ScopedGPURead` (audit A-081)**, and the benchmark worker and `ExporterTests` no longer call `Process` outside macOS (audit A-083).

## [3.17.1] - 2026-12-05

Patch release: licensing only. No code or API changes.

### Fixed

- **The YOLO implementation is licensed under the GNU AGPL-3.0, not MIT**: `Sources/SwiftVision/YOLO/` and the `YOLODetector` type are a Swift/MLX port of Ultralytics YOLO (AGPL-3.0): network architecture, detection loss, target assignment, augmentation, training recipe and export follow the Ultralytics source. A derived work carries the same license, so this code has been AGPL-3.0 since YOLO arrived in 3.3.0 (inference) and 3.15.0 (training); releases before 3.17.1 labelled it MIT by mistake. Added `NOTICE`, `LICENSE-AGPL-3.0` and an SPDX header in each covered file; the README's License section explains what this means for apps. Every other module stays MIT, and reading YOLO-format datasets (`YOLOAnnotationParser`) is SwiftSci's own MIT code. A permissively licensed detector based on YOLOX (Apache-2.0) is planned for closed-source apps.

## [3.17.0] - 2026-12-05

Minor release: one behavior fix, new names and overloads, and deprecations that prepare for 4.0. Existing code still compiles; it may show new deprecation warnings. [Preparing for 4.0](Documentation/Preparing-for-4.0.md) lists every API that 4.0 removes or changes.

### Changed behavior

- **Malformed YOLO labels throw instead of becoming background images (`SwiftVision`, audit A-030)**: `YOLOAnnotationParser.parseDataset` and `parseDatasetSamples` read each label file leniently and, when it could not be read, kept the image with no boxes, so a broken label trained the model that the object is absent. Every label line is now validated: 5 or 6 fields (polygon / segmentation labels are rejected), finite numbers, an integer class index that is not negative and is inside the known classes, and centre, width and height inside `0…1`. A malformed line or unreadable file throws `VisionError.invalidInput` naming the file and line, for example `labels/img1.txt:3`. Empty label files are still negative examples and missing label files still mean an unannotated image. `parse(text:)` and `parse(fileURL:)` stay lenient (`YOLOLabelValidationTests`).
- **`YOLOClassificationDataset(directory:)` reports read errors (`SwiftVision`, audit A-037)**: a directory that cannot be read threw "No class subdirectories"; it now throws `VisionError.invalidInput` with the file-system reason.

### Added

- **`skipMalformedLabels:` overloads (`SwiftVision`)**: `parseDataset(imagesDirectory:labelsDirectory:classLabels:skipMalformedLabels:)` and `parseDatasetSamples(imagesDirectory:labelsDirectory:classLabels:maxImages:seed:skipMalformedLabels:)`. `true` leaves images with a malformed label out of the result; it never returns them as background images.
- **`YOLOAnnotationParser.validatedBoxes(text:classLabels:source:)`**: parses one label file with the dataset validation above.
- **`TreeSHAP(weighting:)`**: the initializer without the unused seed.
- **[Preparing for 4.0](Documentation/Preparing-for-4.0.md)**: what to change before 4.0, including the breaks that cannot be deprecated.

### Renamed

- **`YOLOv8…` → `YOLO…` (`SwiftVision`, audit A-011)**: these types also run YOLO11 since 3.16.0. `YOLODetector`, `YOLOClassifier`, `YOLOClassificationModel`, `YOLOScale` and `YOLOSize` are now the types; `YOLOv8Detector`, `YOLOv8Classifier`, `YOLOv8ClassificationModel`, `YOLOv8Scale` and `YOLOv8Size` are deprecated typealiases with fix-its. Before 3.17.0 `YOLODetector` and `YOLOClassifier` were aliases of the `YOLOv8` types, so code that used them is unchanged. Encoded values (`YOLOScale` / `YOLOSize` JSON, checkpoints) are unchanged.

### Deprecated (removed in 4.0)

- **`MultinomialNaiveBayes` (`SwiftNLP`, audit A-023)**: use `NaiveBayesClassifier`. `TextPipeline`, already deprecated, used it.
- **TreeSHAP legacy members (`SwiftExplain`, audit A-071)**: `maxExactFeatures`, `approximationSamples`, `permutationSeed` and `init(permutationSeed:weighting:)`. They have had no effect since 3.15.0.
- **`Predictor`, `Estimator`, `DataTransformer` (`SwiftML`, audit A-003)**: no type conforms to them. Use `ClassifierEstimator` or `RegressorEstimator`; 4.0 replaces both with one model lifecycle.

## [3.16.3] - 2026-12-05

Patch release: bug fixes and documentation corrections only; no new public API.

### Fixed

- **`NPZReader` no longer skips entries silently (`SwiftDataFrame`, audit A-033)**: an entry with a compression method other than stored or deflate, an entry that is not a readable `.npy` array, and an entry or header cut off by the end of the archive used to be dropped or end reading early, returning only the arrays read so far. Each now throws `SwiftMLError.unsupportedFormat` naming the entry. Directory entries are still ignored (`NPZReaderStrictnessTests`).
- **Decision tree Core ML probabilities (`SwiftML`)**: `DecisionTreeClassifier.exportCoreML`, `CoreMLExporter.exportBinaryDecisionTreeClassifier`, classification pipelines ending in a decision tree, and the vision decision-tree stage exported one vote for each leaf's majority class, so Core ML reported probability `1` where `predictProbability` returns the leaf's class distribution (for example `0.6` / `0.4`). Leaves now carry their class distribution, equal to `predictProbability` within one ULP. On an exactly tied leaf the export raises SwiftSci's predicted class by one ULP, because Core ML resolves ties toward the highest class index and SwiftSci toward the smallest label; exported labels stay identical. Random forests keep one hard vote per tree, matching their default `.hardVote` probabilities (`PipelineCoreMLExportTests`).
- **`LinearSVC` diverged on unscaled CPU features (`SwiftML`)**: the CPU solver used a fixed gradient step of `0.1` on the squared hinge loss, which overshoots once features reach magnitudes of about 10. Weights became `inf`/`NaN`, predictions were meaningless, and `save(to:)` and `CalibratedClassifier` failed while encoding them. The solver now estimates the loss curvature `L` and uses the step `1/L` when the requested step would be unstable (`lr·L ≥ 2`); fits with a stable step are unchanged. A fit that still diverges throws `SwiftMLError.trainingFailed`, as the GPU path already did (`LinearSVCTests`).

### Documentation

- **Multiclass averages versus scikit-learn (`SwiftOptimize`, audit A-020)**: the README and `rocAUC` / `averagePrecision` DocC said the macro and weighted averages equal scikit-learn. They do only when every class has positive samples (and, for ROC-AUC, negative ones). SwiftSci skips a class without them; scikit-learn returns `nan` for macro ROC-AUC and counts the class as 0 in macro average precision. The behavior is unchanged; the documentation now says so.
- **Persistence scope (audit A-021)**: the 3.16.0 note "Every estimator persists" now reads "Every `SwiftML` estimator"; forecasting and clustering models have no `save` / `load` yet.
- **YOLO parity claims (audit A-022)**: real-weight parity and bit-identical ONNX output were verified with opt-in reference tests that need locally generated reference files and do not run in CI; the README now says so. Parameter-count checks run in every test run.

### Verification

- **Benchmark conformance for 3.16 features**: three new CPU acceptance profiles. `metric-conformance` checks multiclass one-vs-rest ROC-AUC, average precision and ROC curves against exact rationals. `persisted-classification` checks an imputing, scaling decision-tree `ClassificationPipeline` against an exact reference, including fresh-process `PipelineArtifact` and Core ML reloads. `persisted-estimators` checks bit-identical fresh-process reloads of all eight estimators made persistable in 3.16.0. Both fixes above were found by these profiles.

## [3.16.2] - 2026-12-04

### Changed behavior

- **`TreeSHAP()` defaults to cover weighting (`SwiftExplain`, `G-070`)**: the default `weighting` is now `.empiricalCover` instead of `.uniformLeaf`. Uniform leaf weights made `baseValue` the unweighted mean of the leaf values rather than the expected training prediction that the efficiency axiom `f(x) = E[f(X)] + Σφ` and the Lundberg path-dependent algorithm describe, so default attributions differed from the `shap` package (on a 3-class iris random forest, `baseValue` was about `0.16` instead of `0.33`). With cover weighting they equal `shap`, as verified for G-036. Trees without `cover` (models serialized by `<= 3.13.3`) still fall back to uniform weights. `TreeSHAP(weighting: .uniformLeaf)` reproduces the previous results; the benchmark worker uses it explicitly for its uniform-weight coalition oracle.

## [3.16.1] - 2026-12-04

### Added

- **Public YOLO model names (`SwiftVision`, `G-069`)**: `YOLOv8Scale.displayName` is public (`YOLOv8n`, `YOLO11s`). `YOLOv8Detector.modelName`, `YOLOv8Classifier.modelName` and `YOLOCheckpointInfo.modelName` add the task, so classifiers read `YOLOv8n-cls` / `YOLO11s-cls`.
- **Classification crops from detection splits (`SwiftVision`, `G-068`)**: `YOLOClassificationDataset(croppingDetectionSamples:into:classNames:padding:minimumSize:)` cuts every labeled box of `[YOLODatasetSample]` into `<output>/<class>/…png` without resampling and returns the dataset, so objects annotated for detection (faces labeled by expression, for example) train a `YOLOv8Classifier` directly. `classNames` fixes label indices across splits; `padding` adds a clamped margin; crops below `minimumSize` pixels are skipped.

### Fixed

- **`YOLOClassificationDataset(directory:)` rejects folders that are not image-folder classes (`SwiftVision`, `G-068`)**: every subdirectory used to become a class, so a YOLO detection split opened as a classification dataset trained on two classes, `images` and `labels`. A directory holding exactly `images/` and `labels/` now throws `VisionError.invalidInput` naming the detection layout and the cropping initializer, and class folders with no images throw an error that lists them, as torchvision's `ImageFolder` does. Images in nested subfolders still count for their class.

## [3.16.0] - 2026-12-04

### Added

- **YOLO11 detection and classification (`SwiftVision`)**: `YOLOv8Detector` and `YOLOv8Classifier` run Ultralytics YOLO11 (`yolo11{n,s,m,l,x}` and `-cls`) when created with a YOLO11 scale, `YOLOv8Scale.detection(_:architecture:)` / `classification(_:architecture:)` with `YOLOArchitecture.yolo11`. New blocks are `C3kBlock`, `YOLOAttention`, `PSABlock`, and `C2PSABlock`. `C2fBlock` builds YOLO11 `C3k2`, and the detection head's class branch gains depthwise `ConvBlock`s (`YOLOHead.cv3_*_dw`). `ConvBlock.init(cIn:cOut:k:s:p:g:activates:)` adds convolutions without SiLU. Every size has exactly the Ultralytics parameter count (`2,624,080` for `yolo11n`, `2,812,104` for `yolo11n-cls`). Ultralytics ONNX exports and converted `.pt` state dicts load with the same validation as YOLOv8. Training, `loadPretrainedWeights(contentsOf:)`, `saveWeights(to:)`, and checkpoints work for both families. ONNX and Core ML export express attention with `MatMul`, `Softmax`, and grouped convolutions. `YOLODetector` and `YOLOClassifier` are version-neutral aliases.
- **Checkpoint architecture (`SwiftVision`)**: `YOLOCheckpointInfo.architecture` and `YOLOCheckpointInfo.scale` come from `architecture` metadata or YOLO11-only layers. `YOLOv8Detector.load(contentsOf:)` and `YOLOv8Classifier.load(contentsOf:)` build the matching architecture. SwiftSci checkpoints and exports record `architecture` and `size`.
- **Multiclass one-vs-rest ROC and PR metrics (`SwiftOptimize`)**:
  - `Metrics.rocCurve(yTrue:probabilities:classIndex:classes:)` and `prCurve(...)`.
  - `rocAUCPerClass` and `averagePrecisionPerClass`, which return `NaN` for classes without positives or negatives.
  - `rocAUC(yTrue:probabilities:classes:average:)` and `averagePrecision(...)` with `MulticlassAveraging` (`macro`, `weighted`, `micro`). Macro and weighted averages skip classes whose score is undefined.

  Results equal scikit-learn's `roc_auc_score(multi_class="ovr")` and `average_precision_score` on `label_binarize` targets within `1e-12`. Columns follow the sorted class labels, the same order as every SwiftSci `predictProbability`.
- **Every estimator persists (`SwiftML`, `SwiftNLP`, `G-067`)**:
  - New model states: `MLPClassifierModelState`, `MLPRegressorModelState`, `OneVsRestModelState`, `LinearSVCModelState`, `HistGradientBoostingClassifierModelState`, `HistGradientBoostingRegressorModelState`, `CalibratedClassifierModelState` (holding its base estimator's `EstimatorModelState`), `NaiveBayesModelState`, and `ComplementNaiveBayesModelState`. `HistTreeNode` is `Codable`.
  - Each type gets `modelState()`, `init(modelState:)`, `save(to:)`, and `load(from:)`.
  - Restored models predict without retraining and match the original within `1e-12`. Inconsistent weights, and histogram trees whose child links could loop or leave the tree, throw `SwiftMLError.invalidInput`.
- **Fitted pipeline persistence (`SwiftWorkflow`)**: `PipelineArtifact` is a versioned JSON format (`formatVersion` 1) for fitted `ClassificationPipeline` and `RegressionPipeline` values, with `save(to:)` and `load(from:)` on both. Saving supports `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `Imputer`, `Normalizer` and nested `Pipeline` steps, and every estimator above, including histogram gradient boosting, `LinearSVC` and `CalibratedClassifier`. `TransformerState` (`SwiftPreprocessing`) and `EstimatorModelState` (`SwiftML`) capture the fitted steps and estimators. `MinMaxScaler` and `RobustScaler` gain restoring initializers, and pipelines gain restoring initializers plus `fittedFeatureNames` / `preparedFeatureNames`.
- **Pipeline Core ML export (`SwiftML`)**: `ClassificationPipeline` and `RegressionPipeline` conform to `CoreMLExportable`. Each exports one `PipelineClassifier` / `PipelineRegressor` whose `Scaler` and `Imputer` stages precede a logistic regression, one-vs-rest, decision tree, or random forest classifier, or a linear, tree, random forest, or gradient-boosted regressor. MLP estimators and `Normalizer` throw `SwiftMLError.unsupportedOperation`. Compiled models match SwiftSci predictions within `1e-6` on continuous inputs. Core ML's `Scaler` multiplies by a reciprocal, so a value exactly on a tree split may fall on the other side.
- **LLM memory harness (`Benchmarks/LLMMemory`)**: reproducible peak-memory measurement of `TransformerDecoder` loading and cached decoding on synthetic checkpoints.

### Fixed

- **Ultralytics classification state dicts load with the right BatchNorm epsilon (`SwiftVision`)**: Ultralytics classification models use BatchNorm epsilon `1e-5`, while SwiftSci `ConvBlock`s use `1e-3`. SafeTensors converted from `-cls` `.pt` files therefore gave probabilities up to `0.01` away from the ONNX export of the same model. The loader now folds the source epsilon into the running variances (`bn_eps` metadata, written by `Benchmarks/Python/yolo_checkpoint_to_safetensors.py`, defaulting to `1e-5` for classification). Agreement is now within `2e-6`. ONNX exports were not affected.

### Changed behavior

- **`LogisticRegression` rejects targets outside `[0, 1]`** and **`LinearSVC` rejects more than two distinct targets**. Both throw `SwiftMLError.invalidInput` pointing to `OneVsRestClassifier`, where they previously trained a meaningless binary model.
- **`NaiveBayesClassifier.predict` and `ComplementNaiveBayesClassifier.predict` return class labels** (values from `classes`) instead of column indices. Results differ only when the labels are not `0, 1, …, k−1`.

### Performance

- **Generation and loading memory measured (`G-056`, `G-057`)**: against `3.14.0` on AC power (Apple M4 Pro, `Benchmarks/LLMMemory`, three runs per cell):
  - Loading a 131,072-token RoPE model drops its MLX peak from `2,272 MB` to `224 MB` and its process footprint from `2,432 MB` to `230 MB`.
  - 2,048 cached decode steps drop the process footprint peak from `17.5 GB` to `0.89 GB`; MLX's buffer cache no longer fills with one stale buffer per step. Throughput rises from `200–239` to `499–502` tokens/s.

### Verification

- **YOLO11 against Ultralytics**:
  - Real-weight parity on `yolo11n` and `yolo11n-cls`: detections, boxes, and scores, and the classifier's top-1 and probabilities, match Ultralytics' own pipeline (`YOLOReferenceParityTests`, `YOLOClassifierReferenceParityTests`).
  - SwiftSci's ONNX re-export of `yolo11n` and of `yolo11n-cls` is bit-identical to Ultralytics' export under onnxruntime 1.32 (max difference `0.0`).
  - Fine-tuning `yolo11n`: on 2,000 COCO car images (10 epochs, batch 16, 640 px, AC power), SwiftSci scores mAP@50 `0.645` / mAP@50:95 `0.426` against Ultralytics' own fine-tune at `0.644` / `0.422`, both measured with Ultralytics `val` on the exported ONNX models. Training takes about `77 s` per epoch in SwiftSci and `78 s` in Ultralytics (MPS) on the same Mac.

## [3.15.1] - 2026-12-03

### Added

- **Average precision (`SwiftOptimize`, `G-065`)**: `Metrics.averagePrecision(yTrue:yScore:)` returns the step-wise area under the precision-recall curve, `Σₙ (Rₙ − Rₙ₋₁) · Pₙ` with `R₋₁ = 0` over distinct scores, equal to scikit-learn `average_precision_score` (`PrecisionRecallAreaTests`, six reference cases including ties, within `1e-12`).

### Fixed

- **`Metrics.prAUC` left out the area below the first threshold (`G-065`)**: the trapezoidal integration started at the first point of `prCurve`, whose recall is already above 0, so a ranking that puts positives first was scored too low (`yTrue [1, 0, 1, 0]`, `yScore [0.9, 0.8, 0.7, 0.1]` gave `0.292`). The curve now starts at recall 0 with precision 1, which equals scikit-learn `auc(recall, precision)` on `precision_recall_curve` (`0.792` for that example; its average precision is `0.833`). A single distinct score no longer returns `0`.

- **`Metrics.rocCurve` / `rocAUC` with labels other than 0 and 1 (`G-066`)**: the loop counted every label other than `1` as a false positive, but the negative total counted only `0`, so a label such as `2` or `-1` pushed the false-positive rate above 1 and made the AUC wrong. Every label other than `1` is now negative in both, as `prCurve` already did (equal to scikit-learn on `y == 1`). Inputs with only `0` and `1` are unaffected.

### Changed behavior

- `Metrics.rocCurve` / `rocAUC` return different values only when `yTrue` contains labels other than `0` and `1`.
- `Metrics.prAUC` returns larger values than 3.15.0 for every input whose first threshold has recall above 0. Use `averagePrecision` for the step-wise summary that does not interpolate between points.

## [3.15.0] - 2026-12-03

### Added

- **YOLO dataset samples, sampling cap & stratified splits (`G-054`)**: `YOLOAnnotationParser.parseDatasetSamples(imagesDirectory:labelsDirectory:classLabels:maxImages:seed:)` returns `YOLODatasetSample` values with `labelURL`, `hasLabelFile`, and `isNegativeExample`, so empty `.txt` background images are distinguished from images without a label file. `maxImages` draws a seeded uniform sample before any annotation file is read. `YOLOAnnotationParser.splitDataset(_:validationFraction:seed:)` returns a deterministic `YOLODatasetSplit` stratified by positive, negative, and unannotated images. `parseDataset(imagesDirectory:labelsDirectory:classLabels:)` output is unchanged.
- **Detector class filtering (`G-055`)**: `NeuralObjectDetector.detect(imageURL:targetClasses:)`, `detect(image:targetClasses:)`, `evaluate(dataset:targetClasses:)`, and `evaluate(samples:targetClasses:)` keep only boxes whose label is in `targetClasses` (`nil` keeps all), so off-domain detections such as `person` on a `car` dataset are dropped before mAP evaluation.
- **Validated YOLOv8 weight loading (`G-055`)**: `YOLOv8Detector.loadWeights(contentsOf:)` loads an ONNX export, converts convolution kernels from ONNX `[out, in, kH, kW]` to MLX `[out, kH, kW, in]`, and throws `VisionError.invalidInput` instead of keeping random weights when the backbone, neck, or head receives no tensors or any tensor shape mismatches. `YOLOv8Detector.loadWeights(validating:)` applies the same checks to a `YOLOWeightLoader`. Nothing is applied unless every check passes. SwiftSci still does not bundle pretrained YOLO weights.
- **All YOLOv8 sizes and YOLOv8 image classification (`SwiftVision`)**: `YOLOv8Scale` (`.detection(_:)`, `.classification(_:)` for `YOLOv8Size` `n`/`s`/`m`/`l`/`x`) derives Ultralytics channel and depth multipliers; `YOLOBackbone(scale:)`, `YOLONeck(scale:)`, `YOLOHead(numClasses:regMax:inputChannels:)`, and `YOLOv8Detector(scale:...)` build any size (existing initializers keep `n`). `YOLOv8Classifier` runs `yolov8{n,s,m,l,x}-cls` exports with validated loading, class names from ONNX metadata, and top-K results (`YOLOv8ClassificationModel`, `YOLOClassificationHead`, `YOLOClassificationPreprocessor`). Parameter counts equal Ultralytics for all ten models; outputs match onnxruntime within `1.2e-4` px (detection) and `4e-10` (classification probabilities) for every size, and real `yolov8s` / `yolov8n-cls` weights reproduce Ultralytics predictions (`YOLOClassifierReferenceParityTests`, `SWIFTSCI_YOLO_CLS_REFERENCE_JSON`). `ONNXWeightReader.metadata(data:)` and `classNames(fromNamesMetadata:)` read export metadata.
- **Native YOLOv8 classifier training on MLX (`SwiftVision`)**: `YOLOv8Classifier.train(on:validation:configuration:progress:batchProgress:)` fine-tunes or trains any size following the Ultralytics recipe (auto optimizer selection, nominal-batch accumulation, warmup, linear/cosine decay, no decay on biases and BatchNorm weights, gradient clipping, weight EMA, best-epoch selection) with `YOLOClassificationAugmentation` (random resized crop, flips, color jitter, random erasing). `YOLOClassificationDataset(directory:)` reads image-folder splits; `evaluate(on:)` reports loss and top-1/top-5; `loadPretrainedWeights(contentsOf:)` transfers matching tensors (re-initializing the classification layer for a new class count); `saveWeights(to:)` / `loadWeights(contentsOf:)` round-trip SafeTensors and also read Ultralytics state dicts converted with `Benchmarks/Python/yolo_checkpoint_to_safetensors.py`. Fused ONNX weights are trainable too: their BatchNorm layers are re-estimated exactly before training. On a 3,000-image car/background set, 5 epochs from `yolov8n-cls` reach top-1 `0.937` (Ultralytics `0.938`) with matching per-epoch losses and learning rates.
- **Native YOLOv8 detector training on MLX (`SwiftVision`)**: `YOLOv8Detector.train(on:validation:configuration:progress:batchProgress:)` trains or fine-tunes any size on YOLO-format datasets (`YOLODatasetSample`) with the Ultralytics recipe: task-aligned assignment with CIoU, distribution focal and BCE losses (equal to Ultralytics `v8DetectionLoss` within `1e-4`, `YOLODetectionLossParityTests` with `Benchmarks/Python/yolo_loss_reference.py`), `YOLODetectionAugmentation` (mosaic, random affine, HSV, flips; mosaic closed for the last epochs), the shared optimizer schedule and EMA, and per-epoch mAP validation. `evaluate(on:)` reports mAP@50, mAP@50:95, precision and recall with Ultralytics validation settings; `loadPretrainedWeights(contentsOf:)` transfers ONNX or SafeTensors weights to a new class count; `saveWeights(to:)` and `loadWeights(contentsOf:)` round-trip SafeTensors. Like Ultralytics 8.4, transfer keeps the checkpoint's class-branch width so its hidden layers carry over, and SwiftSci loads Ultralytics-trained state dicts with any class count. Fine-tuning `yolov8n` on 2,000 coco_car images for 10 epochs (same settings in both) ends with box/cls/dfl losses `1.13/1.19/1.28` vs Ultralytics `1.17/1.22/1.31`; scored by Ultralytics `val`, the SwiftSci-trained model (exported to ONNX) reaches mAP@50 `0.679` / mAP@50:95 `0.452` vs `0.686` / `0.450` for the Ultralytics-trained one (SwiftSci's evaluator: `0.682`/`0.502` vs `0.678`/`0.490`).
- **YOLO export to ONNX and Core ML without Python (`SwiftVision`)**: `YOLOv8Detector.exportONNX(to:imageSize:)` / `exportCoreML(to:imageSize:)` and `YOLOv8Classifier.exportONNX(to:)` / `exportCoreML(to:)` write Ultralytics-layout models (`images` → `output0`, BatchNorm fused, `names`/`imgsz`/`task` metadata). Exporting Ultralytics' own `yolov8n` and `yolov8n-cls` reproduces their ONNX exports exactly under onnxruntime; SwiftSci reloads its exports; Core ML models (NeuralNetwork spec 4, RGB image input) compile and match MLX outputs.
- **`NeuralObjectDetector.trainYOLO(...)`**: one-call training that returns a ready `NeuralObjectDetector` and the training report.
- **Leakage-safe model selection (`SwiftWorkflow`)**: `PipelineCrossValidation.evaluate(classifiers:data:folds:seed:scoring:progress:)` and `evaluate(regressors:...)` cross-validate `PipelineCandidate` factories (typically `ClassificationPipeline` / `RegressionPipeline`) on a `PreparedSupervisedBatch`. Every fold builds a fresh model and fits preprocessing on training rows only; folds are seeded and stratified for classification; runs check cancellation before every fit and report `CrossValidationProgress`. Results are `CandidateReport` values sorted best-first (`ClassificationScore`: accuracy, balanced accuracy, macro-F1; `RegressionScore`: RMSE, MAE, R²). `SwiftWorkflow` now depends on `SwiftOptimize` for metrics.
- **DocC snippet type-checking**: `scripts/verify_docc_snippets.py` compiles every Swift code block in the 15 DocC catalogs (220 blocks) against the current sources and maps compiler errors to `article.md:line`. Hidden `<!-- docc-snippet-setup -->` comments supply context that DocC does not render; it runs in CI (`docc-check`) and `scripts/ci_local.sh`, with unit tests in `scripts/tests`.
- **YOLOv8 reference parity on real weights**: `Benchmarks/Python/yolo_reference.py` records Ultralytics detections for an ONNX export, and the env-gated `YOLOReferenceParityTests` (`SWIFTSCI_YOLO_REFERENCE_JSON`) requires SwiftSci to reproduce every detection with confidence ≥ 0.5 (same class, IoU ≥ 0.85, confidence within 0.05).

- **Batch-level YOLO training progress (`G-062`)**: `YOLOv8Detector.train`, `YOLOv8Classifier.train` and `NeuralObjectDetector.trainYOLO` take an optional `batchProgress` callback receiving `YOLOTrainingBatchProgress` after every batch (epoch and batch position, running losses, images per second, learning rate, MLX active and cache memory, `fractionComplete`). An unlabeled trailing closure still binds to the per-epoch `progress`.
- **Bounded MLX cache during YOLO training and evaluation (`G-063`)**: `YOLODetectionTrainingConfiguration.mlxCacheLimit` / `YOLOClassificationTrainingConfiguration.mlxCacheLimit` (1 GiB by default, `nil` keeps the current limit) set MLX's buffer-cache limit exactly while training and validating, raising a lower limit left by earlier work as well as lowering a higher one; overlapping runs use the smallest requested limit, standalone `evaluate(on:…, mlxCacheLimit:)` takes its own limit (1 GiB by default), `train` / `evaluate` clear the cache when they return, and the original limit is restored once no other run is active. On 488 COCO car images (YOLOv8n, 640 px, batch 16, one epoch) the cache peaks at `1.11 GiB` with the default bound against `13.87 GiB` unbounded, and is empty after `train` returns (`YOLOMemoryMeasurementTests`, `SWIFTSCI_YOLO_MEMORY_DATASET`); Saura measured `16.8 GB` unbounded over longer runs. MLX trims the cache when it next allocates, so it can briefly exceed the limit.

- **Training checkpoints and cancellation (`G-064`)**: `checkpointDirectory` on both training configurations writes `last.safetensors` after every epoch, `best.safetensors` whenever validation fitness improves, and `epoch_<N>.safetensors` every `checkpointPeriod` epochs (Ultralytics `save_period`); epoch reports carry `isBest` and `checkpoint`, training reports `bestCheckpoint` / `lastCheckpoint`. Checkpoints hold the evaluated (EMA) weights and reopen with `load(contentsOf:)`. When training is cancelled or fails, the model keeps the best epoch completed so far (or its starting weights if no epoch finished) before the error is rethrown.
- **Reopen YOLO models from the file alone (`G-059`)**: `YOLOCheckpointInfo.read(contentsOf:)` reports a checkpoint's task, model size (inferred from the first convolution), class names and input size for Ultralytics ONNX exports, SwiftSci SafeTensors and converted Ultralytics state dicts; `YOLOv8Detector.load(contentsOf:confidenceThreshold:iouThreshold:)` and `YOLOv8Classifier.load(contentsOf:)` build a correctly configured model and load its weights.
- **Detection at the trained input size (`G-060`)**: `YOLOv8Detector(scale:confidenceThreshold:iouThreshold:classLabels:imageSize:)` and `YOLOv8Detector.imageSize` set the letterbox size used by `detect` (rounded up to a multiple of 32; default 640). `train` switches the detector to its training size, `saveWeights` records it, `load(contentsOf:)` restores it, and `exportONNX` / `exportCoreML` / `evaluate` default to it. `detect` reads the anchor count from the network instead of assuming 8,400.
- **Reproducible sampling (`G-061`)**: `SamplingConfiguration.seed` (new `init(temperature:topK:topP:repetitionPenalty:seed:)`) makes `temperature > 0` generation repeatable: the decoder draws from its own MLX random key, split per token, independent of the global random state. `Sampler.sample(logits:config:pastTokens:key:)` accepts an explicit key.

### Changed

- **Polynomial path-dependent `TreeSHAP` (`G-058`)**: `TreeSHAP` now solves every finite tree exactly with Lundberg's path-tracking recursion (`extend`/`unwind`) in `O(T · L · D²)`, replacing `2^K` coalition enumeration (`K ≤ 12`) and the seeded `2,048`-permutation Monte Carlo fallback (`K > 12`). Wide one-hot encoded forests no longer hang. Applies to `DecisionTreeClassifier`, `DecisionTreeRegressor`, `RandomForestClassifier`, `RandomForestRegressor`, `GradientBoostedTreesRegressor`, per-class probability explanations, and both `TreeNodeWeighting` modes. No public symbols were added, removed, or changed.
- **Generation memory (`G-056`)**: `KVCache` stores four-dimensional attention keys and values in buffers that grow in `256`-token blocks instead of concatenating the full history on every step (amortized `O(T)` instead of `O(T²)` copying). `keys`, `values`, `count`, and the tensors returned by `update(keys:values:axis:)` are unchanged; other layouts still concatenate. `TransformerDecoder` generation releases MLX's buffer cache after prefill, every `256` decoded tokens, and at the end of generation, wraps each decoding step in `autoreleasepool`, and prefills in `512`-token chunks instead of `2048`. `Sampler` finds the top-K threshold by partial selection instead of a full sort and masks with a broadcast `-inf` scalar instead of `[vocab_size]` tensors; masked logits are identical to `3.14.0`.
- **Model loading memory (`G-057`)**: `TransformerDecoder.load(directory:)` no longer evaluates the learned position table of RoPE models, which never read it; the random `maxSeqLen × hiddenDim` initialization (about 2 GB at 131,072 × 4,096 in Float32) stays lazy and unallocated. The table keeps its `[maxSeqLen, hiddenDim]` shape, so saved parameter sets remain loadable. `SafeTensorsParser` reads the header and tensor payloads through slices of the memory-mapped file instead of `subdata(in:)` heap copies.
- **Untrained YOLO detection heads start from the Ultralytics prior**: `YOLOv8Detector` initializes box biases to 2 and class biases to `log(5 / classes / (640 / stride)²)` (`Detect.bias_init`), so a detector without weights no longer reports confident random boxes and training of new class heads starts stable.

### Fixed

- **YOLOv8 inference on real weights**: SwiftSci now reproduces Ultralytics YOLOv8n detections (verified with `yolov8n.onnx`, Ultralytics 8.x / onnxruntime: all network stages within `~1e-5`, boxes within `1e-3` px, identical detections on the reference images). Three defects made real checkpoints produce meaningless boxes:
  - BatchNorm layers stayed in training mode, normalizing each image with its own batch statistics and overwriting running statistics on every `detect`. `YOLOv8Detector` now switches the backbone, neck, and head to inference mode.
  - Weight mappers skipped convolution biases and BatchNorm statistics in C2f, Bottleneck, and SPPF blocks and wrote running statistics under `runningMean` / `runningVar` instead of MLXNN's `running_mean` / `running_var`, so most BatchNorm layers kept their initial values. Every `ConvBlock` now maps the same complete parameter set.
  - Exported checkpoints fuse BatchNorm into the convolution (`conv.bias`, no `bn.*`); loading them trapped inside MLXNN on the unknown key. Fused biases are now expressed as an identity BatchNorm in both `loadWeights(_:)` and `loadWeights(validating:)`; `loadWeights(_:)` skips parameters the architecture does not have instead of trapping, and the validated loaders report them as `VisionError.invalidInput`.
- **YOLO preprocessing matches Ultralytics**: `YOLOPreprocessor` resized with vImage's high-quality (Lanczos-type) filter, while YOLO weights expect OpenCV `INTER_LINEAR` letterboxing; it now samples like OpenCV (mean pixel difference to Ultralytics `0.0005`). On COCO cars (`coco_car_min16_yolo`, 488 validation images) `yolov8n` reaches mAP@50 `0.591` / mAP@50:95 `0.456` against `0.592` / `0.456` for Ultralytics' own predictions under the same evaluator.
- **Unfitted `IsolationForest` predictions**: `IsolationForest(nEstimators:maxSamples:contamination:)` builds no trees, and `predict` on it returned NaN scores with every row labelled an inlier. It now throws `SwiftMLError.modelNotFitted`; fitted forests come from `IsolationForest.fit(data:...)`.
- **DocC examples across all modules**: dozens of examples used APIs that do not exist (for example `GridSearchCV(estimator:paramGrid:)`, `DataFrame.fillNulls`, `KalmanFilter(stateDim:...)`, `PlannerAgent`, `AgentToolV2`, `SwiftSciChartView(type:data:labels:)`, `UNetMetrics.diceScore`) and now use the real APIs. Articles no longer claim Dropout / BatchNorm in `MLPClassifier`, schema-checked output from `JSONGrammarDecoder`, or arbitrary-estimator search in `GridSearchCV` / `RandomizedSearchCV` (they tune `DecisionTreeClassifier` only), and PostgreSQL examples no longer use `sslMode: .require`, which throws because native TLS is not implemented.
- **`Sampler` no longer modifies the caller's logits**: with a repetition penalty, `Sampler.sample(logits:config:pastTokens:)` wrote penalized values into a one-dimensional `logits` argument because `MLXArray` has reference semantics. The penalty is now applied to a new array.
- **SwiftVision DocC**: the YOLO article used a nonexistent `YOLOv8Detector(weightsURL:)`, `detect(imageURL:confidenceThreshold:iouThreshold:)`, `YOLOPreprocessor.preprocess(imageURL:targetSize:)`, and `ImageDataset(directoryURL:targetSize:normalize:)`; examples now use the real APIs.
- **SwiftExplain DocC**: `ModelInterpretability` now describes the exact `O(T · L · D²)` algorithm.
- **Package manifest warnings**: `SwiftLLM` excludes the reference copy `Kernels/QuantizedGEMM.metal` (the quantized kernel is compiled from inline source), and `SwiftWorkflow` declares `SwiftWorkflow.docc` as a resource like the other modules, removing two "unhandled file" warnings.
- **SwiftLLM DocC**: generation examples used a nonexistent `KVCache(config:)`, `TransformerDecoder(config:)`, `forward(tokens:cache:isPrefill:)`, `LLMConfig.llama3_8B`, and `RoPEEmbedding` `positionOffset`, and decoded the last prompt token twice; examples now use `TransformerDecoder.load(directory:)`, `forward(_:caches:offset:)`, and `KVCache.count` as the position offset.

### Changed behavior

- For trees that split on more than `12` distinct features, `TreeSHAP` attributions are now exact instead of Monte Carlo approximations, so they differ from `3.14.0` output. Results for trees with `K ≤ 12` are unchanged up to floating-point rounding.
- `TreeSHAP.isExact(tree:numFeatures:)` now returns `true` for every non-empty tree.
- `TreeSHAP.maxExactFeatures`, `TreeSHAP.approximationSamples`, and `permutationSeed` are retained for source compatibility but no longer affect results.
- `KVCache.keys` and `KVCache.values` are now computed properties (still read-only to clients).
- `YOLOv8Detector` runs BatchNorm in inference mode, so detections with real weights change (they now match Ultralytics) and repeated `detect` calls no longer alter model state.
- `IsolationForest.predict` on an instance created with `init` throws `SwiftMLError.modelNotFitted` instead of returning NaN scores.

### Benchmarks and verification

- **Exact `TreeSHAP` is also faster (`G-058`)**: in the AC scientific suite the `16`-feature decision tree (`explain_treeshap_dt_k16_mc`) takes `0.202 ms` exact vs `147.764 ms` for the `3.14.0` Monte Carlo fallback (**`731×`**), and the `8`-feature random forest (`explain_treeshap_rf_k8`) `0.200 ms` vs `0.583 ms`.
- **AC-powered `production-default` comparison & scientific suite**: Passed `6/6` profiles (`standard`, `extended`, `public-data`, `nist`, `migration`, `tabular-migration`) across `swiftsci`, `pandas`, `polars`, and `duckdb` with `10,300` validated measurements (`0` failures), plus `39/39` scientific validation workloads, `3/3` rolling-origin backtests, `2/2` expected-error checks, `400/404` CPU acceptance cases (`0` SwiftSci failures), and pretrained inspection and workflow mutation controls. The `standard` campaign overlapped another workload on the same machine; its timings are inflated for every engine and are reported as upper bounds.
- **YOLOv8 against Ultralytics**: inference stages within `~1e-5` of onnxruntime on real weights; detection loss within `1e-4` of `v8DetectionLoss`; fine-tuned `yolov8n` mAP@50 `0.679` / mAP@50:95 `0.452` vs `0.686` / `0.450` under Ultralytics `val`; ONNX re-export of Ultralytics models identical under onnxruntime. These were measured separately from the AC release gate.
- **Verification & docs**: GitHub CI passed (Debug/Release builds, unit tests, benchmark conformance, DocC coverage, CodeQL); `verify_doc_coverage.py` reports `100.00%` (`2,863/2,863` declarations, `0` placeholders); `15/15` DocC archives build with `--warnings-as-errors`; all DocC snippets type-check; `CookbookVerification` passes `74/74` recipes. Added release-specific [performance](PERFORMANCE/3.15.0.md) and [accuracy](ACCURACY/3.15.0.md) reports and the [evidence index](Benchmarks/Reports/v3.15.0/README.md).

### Known limitations

- Four pandas Wampler 4/5 comparator cases still fail their original tolerances across `numerical-binary64` and `numerical-conformance`; SwiftSci passes all of them.
- Peak-memory reductions from `G-056` / `G-057` have not yet been measured against `3.14.0` on AC power.
- Real-weight YOLO parity is verified on `yolov8n`, `yolov8s` and `yolov8n-cls`; the other sizes are verified with exact Ultralytics parameter counts and onnxruntime parity on random weights. Mosaic training decodes four images per sample, so a detection epoch is about 1.3× slower than Ultralytics on the same Mac (65 s vs 50 s for 2,000 images at 640 px).
- Core ML exports contain no NMS stage; apply `NonMaximumSuppression` to `output0` (or decode it in a Vision request).
- `StratifiedKFold` is declared in both `SwiftPreprocessing` and `SwiftOptimize`; files importing both must module-qualify it. Renaming either is a breaking change deferred to 4.0.

## [3.14.0] - 2026-11-27

### Added & Fixed

- **`TreeSHAP` for `GradientBoostedTreesRegressor` & node cover weighting (`G-035`)**: Added `explain`, `explainDetailed`, and `explainBatch` for `GradientBoostedTreesRegressor` in `SwiftExplain`, introduced `TreeNodeWeighting` (`.uniformLeaf` and `.empiricalCover`), populated `FlatTreeNode.cover` across `DecisionTreeRegressor`, `DecisionTreeClassifier`, `RandomForestRegressor`, `RandomForestClassifier`, and `GradientBoostedTreesRegressor`, and preserved `cover` and loss metadata in `GradientBoostedTreesModelState` (`ModelPersistence`). Verified against `2^K` coalition enumeration across `.squaredError`, `.absoluteError`, and `.huber`, plus Python `shap.TreeExplainer` (`shap 0.54.1`) with `maxShapDiff = 1.332e-15`.
- **Per-class probability `TreeSHAP` & `ForestProbabilityMode` (`G-036`)**: Added `explainClassDetailed`, `explainAllClassesDetailed`, and `explainBatchClass` for `DecisionTreeClassifier` and `RandomForestClassifier`, populated `FlatTreeNode.classDistribution`, and added `RandomForestClassifier.predictProbability(features:mode:)` supporting `.softLeafDistribution` and `.hardVote` (`ForestProbabilityMode`). Verified against `2^K` coalition enumeration across `C = 2, 3, 5` and Python `shap.TreeExplainer` (`DecisionTreeClassifier` `maxShapDiff = 1.665e-16`; `RandomForestClassifier` `maxShapDiff = 1.110e-16`).
- **`ReActAgent` chat templates, `ChatTemplate` stop sequences & `GenerationConfiguration` (`G-038`)**: Added chat-template formatting to `ReActAgent.stream(query:chatTemplate:...)` and `run`, exposed `ChatTemplate.defaultStopSequences` across all 6 template families (`.llama3`, `.llama32Instruct`, `.chatML`, `.mistral`, `.gemma`, `.gemma4`), added `stopSequences` and `stopTokenIDs` to `LLMOptions`, introduced `GenerationConfiguration` (`generation_config.json` parsing and `makeLLMOptions`), and added chat-templated `TransformerDecoder.generate` / `generateDetails` with stop-sequence and stop-token halting.
- **`SwiftVision` dataset metadata, cropping & split `ImageFolder` loaders (`G-039`)**: Added `YOLODatasetMetadata` (`data.yaml` parsing), bounding-box and background cropping (`ImageDataset.crop`, `cropAll`, `sampleBackgroundCrop`), and `ImageDataset.loadFolder` / `loadSplitFolder` (`ImageFolderDataset`, `SplitImageDataset`).
- **`TrainedVisionClassifier`, `OneVsRestClassifier` & Core ML Vision pipeline export (`G-040`)**: Conformed `OneVsRestClassifier` to `ClassifierEstimator` (`getBias`, `getWeights`, `getWeightsAndBias`, `decisionFunction`, and vectorized `predictProbability`), added `CoreMLExporter.exportBinaryMLPClassifier`, `exportBinaryVisionFeaturePrint`, and `exportVisionClassifierPipeline` (`VisionScenePrintRevision`), and added the `TrainedVisionClassifier` actor (`.oneVsRest`, `.mlp`, `.randomForest`) with compiled Core ML `VisionFeaturePrint.Scene` numerical parity.
- **CLI & release documentation**: Updated `SwiftSciCLI` to `3.14.0`, rebuilt the unified 15-module DocC site, and published `3.14.0` accuracy, performance, and deep audit reports alongside the `3.14.0` Engineering Handbook and Practical Cookbook.

### Benchmarks and documentation

- **`OneVsRestClassifier.predictProbability` & `TreeSHAP` benchmarks (`v3140_bench`, Release)**: `OneVsRestClassifier.predictProbability` (`500 × 16`, `4` classes) ran in `0.069 ms` median vs scikit-learn `0.203 ms` (**SwiftSci 2.94×** faster), while `OneVsRestClassifier.fit` (`1000 × 16`, `4` classes) ran in `192.265 ms` vs `3.820 ms`. GBDT batch `TreeSHAP` (`50` trees, `depth=4`, `50` instances) completed in `3.709 ms` vs `shap.TreeExplainer` `1.045 ms`, and `RandomForestClassifier` multiclass per-class `TreeSHAP` (`30` trees, `depth=5`, `3` classes, `50` instances) completed in `21.727 ms` vs `1.316 ms`.
- **AC-powered `production-default` comparison & scientific suite**: Passed `6/6` profiles (`standard`, `extended`, `public-data`, `nist`, `migration`, `tabular-migration`) across `swiftsci`, `pandas`, `polars`, and `duckdb` with `10,300` validated measurements (`0` failures), plus `39/39` scientific validation workloads, `3/3` rolling-origin backtests, `2/2` expected-error checks, `202/202` SwiftSci CPU acceptance cases, `60/60` pretrained inspection controls, and `100/100` workflow mutation controls.
- **Verification & docs**: `xcodebuild test` + `swift test -c release` recorded `1,919` total tests (`1,912` passed / `2,814` dynamic runs, `0` failures, `7` env-gated skips), `15/15` DocC archives built with `--warnings-as-errors`, `verify_doc_coverage.py` reported `100.00%` (`2,641/2,641` matched declarations documented, `0` placeholders), `TreeSHAPOracle` (`shap 0.54.1`) passed `5/5` models (`<= 1.776e-15`), and `CookbookVerification` passed `71/71` recipes. Added release-specific [performance](PERFORMANCE/3.14.0.md) and [accuracy](ACCURACY/3.14.0.md) reports.

### Known limitations

- Four pandas Wampler 4/5 comparator cases failed their original tolerances across `numerical-binary64` and `numerical-conformance`. SwiftSci passed all `202/202` CPU acceptance executions (`0` regression blockers).
- Seven environment-gated Swift tests (external HuggingFace checkpoint / live network / optional fixture checks) were skipped.

## [3.13.3] - 2026-11-26

### Fixed

- **MLP BLAS mini-batch training, numerical stability, and wide-layer prediction (`G-042`, `G-043`, `G-044`)**: Replaced scalar inner training loops in `MLPClassifier` and `MLPRegressor` with Accelerate (`cblas_dgemm` / `vDSP`) mini-batch forward/backward passes, log-sum-exp softmax and binary cross-entropy stability under extreme logits (`±1000`), and normalized partial-batch gradients (`< 1e-6` central finite-difference error across ReLU, Sigmoid, and Tanh). Expanded batched prediction width support up to `8,192` within a strict `256 KiB` per-call scratch budget, enforced rectangularity/validation pairing checks, and preserved single-class label consistency.
- **HistGradientBoosting multiclass & rectangularity (`G-045`)**: Added multiclass softmax gradient boosting (`K > 2`) with arbitrary non-zero-based integer class label support in `HistGradientBoostingClassifier` alongside rectangular feature validation in both `HistGradientBoostingClassifier` and `HistGradientBoostingRegressor`.
- **LinearSVC & probability calibration (`G-046`, `G-047`)**: Guarded zero/negative epoch counts (`max(0, epochs)`) and added rectangularity checks across CPU and GPU `LinearSVC` paths. Updated `PlattScaling` to start with positive slope `a = 1.0` and overflow-safe `sigmoid`; enforced `modelNotFitted` and binary-only guards while preserving arbitrary binary class labels (e.g., `[-1, 1]`) in `CalibratedClassifier`.
- **SwiftVision YOLOv8 geometry, annotation clamping, and IoU safety (`G-048`)**: Fixed `YOLOv8Detector.detect(image:)` non-square un-letterboxing to normalized `[0, 1]` original image coordinates, independent edge clamping and degenerate-box skipping in `YOLOAnnotationParser.parse`, and non-negative area clamping for inverted boxes in `BoundingBox.iou(with:)`.
- **SwiftVision threshold preservation and folder profiling (`G-049`)**: Preserved custom `confidenceThreshold` and `iouThreshold` in `NeuralObjectDetector(yoloDetector:)`, and fixed `VisionImageClassifier.profileFolder` symlink/split-layout traversal, relative-path filename collision disambiguation, and valid decoded image count averaging.
- **Core ML export documentation polish**: Updated `CoreMLExportable` and `CoreMLExporter` DocC documentation tables to reflect supported `GradientBoostedTreesRegressor`, `MLPClassifier`, `MLPRegressor`, and `.mlpackage` exports.
- **Gemma 4 BOS deduplication & `generation_config.json` EOS union (`G-050`, `G-051`)**: Prevented duplicate `<bos>` / `<s>` emission in `ChatTemplate.gemma4.encode` and `TransformerDecoder.generationPrompt` for `SentencePieceBPETokenizer`; fetched optional `generation_config.json` in `ModelDownloader` and unioned scalar/array `eos_token_id` values in `TransformerDecoder.load(directory:)`.
- **ReActAgent thinking tags & turn parsing (`G-038`, `G-052`)**: Added Gemma 4 `<|channel>thought...<channel|>` and XML `<think>...</think>` block extraction (`G-038`), halted `Action Input` capture at `Observation:` lines, and executed `Action` when it precedes a hallucinated `Final Answer` in the same turn (`G-052`).
- **CLI & release unification (`G-053`, `G-039`)**: Updated `SwiftSciCLI` to `3.13.3` and unified the two-tier `ACCURACY/` and `PERFORMANCE/` reports alongside `Benchmarks/Reports/` deep audits across `3.10.3`–`3.13.3`.

### Benchmarks and documentation

- **768-D `MLPClassifier` mini-batch BLAS speedup**: `N=512, D=768, C=5, batchSize=32, maxIter=20` fit completed in `40.312 ms` median vs scikit-learn `103.639 ms` (**2.57×** faster fit; `train_accuracy = 1.0000` on both).
- **AC-powered `production-default` comparison suite**: Passed `6/6` profiles (`standard`, `extended`, `public-data`, `nist`, `migration`, `tabular-migration`) across `swiftsci`, `pandas`, `polars`, and `duckdb` with `10,300` validated measurements (`0` failures), plus `39/39` scientific validation workloads, `3/3` rolling-origin backtests, `2/2` expected-error checks, `202/202` SwiftSci CPU acceptance cases, `60/60` pretrained inspection controls, and `100/100` workflow mutation controls.
- **Verification & docs**: Passed `1,874` Swift tests (`0` failures; `7` env-gated skips), `100.00%` (`2,551/2,551`) DocC declaration coverage, and `71/71` verified Cookbook recipes. Added release-specific [performance](PERFORMANCE/3.13.3.md) and [accuracy](ACCURACY/3.13.3.md) reports and updated the Engineering Handbook & Cookbook.

### Known limitations

- Four pandas Wampler 4/5 comparator cases failed their original tolerances across `numerical-binary64` and `numerical-conformance`. SwiftSci passed all `202/202` CPU acceptance executions (`0` regression blockers).
- Seven environment-gated Swift tests (external HuggingFace checkpoint / live network / optional fixture checks) were skipped.
- Gradient-boosted tree regressors (`G-035`) and class-targeted probability `TreeSHAP` (`G-036`) remain deferred.

## [3.13.2] - 2026-11-16

### Fixed

- ARIMA/SARIMA reject non-finite intermediate results and invalid moving-average polynomials and clear fitted state after failed fits.
- AutoARIMA uses the corrected coefficient convention in Schur–Cohn validation.
- G-037 aligns one-step fitted values and innovations on the original scale. ARIMA and SARIMA use observed levels to reverse differencing. ARIMAX includes the exogenous component.

### Benchmarks and documentation

- Replaced retired research runners with the standardized harness and scientific validation suite. Provenance regression tests use isolated Git repositories.
- Verified 39 scientific workloads, three rolling-origin backtests and six benchmark campaigns. Added release-specific [performance](PERFORMANCE/3.13.2.md) and [accuracy](ACCURACY/3.13.2.md) reports.
- Clarified SwiftStats sample moments and TreeSHAP scope and complexity. Updated the installation guide and Handbook.

### Known limitations

- Four pandas Wampler 4/5 comparator cases failed their original tolerances. SwiftSci passed all 202 CPU acceptance executions.
- Conditional external Llama tokenizer and MLX checkpoint parity checks were skipped.
- Gradient-boosted tree regressors (G-035) and class-targeted probability TreeSHAP (G-036) remain deferred.

## [3.13.1] - 2026-11-14

### Native Model Support (`SwiftLLM`, `SwiftNLP`)
- **Mistral** uses grouped-query attention with a configurable sliding window, RMSNorm, and a SiLU feed-forward network. Tests compare cached decoding against a full forward pass, including beyond the sliding window.
- **Gemma 2** uses offset RMSNorm, GELU, alternating local and global attention, and soft caps for both attention scores and output logits. Tests cover the attention window and check that cached decoding matches a full forward pass.
- **Gemma 3 text decoding** reads nested `text_config` and explicit attention head dimensions. It applies query and key normalization, uses separate rotary position settings for local and global layers, and loads a separate output head when the checkpoint provides one.
- **Gemma 4 text decoding** supports proportional rotary embeddings, shared key/value states, per-layer token inputs, and sparse mixture-of-experts routing. Tests cover the E2B configuration and mixed-bit MLX weights with packed 4-bit experts and an 8-bit router.
- **Checkpoint loading** selects the decoder and tokenizer from the local Hugging Face configuration. The loader normalizes checkpoint tensor names across shards and can keep supported MLX weights packed during inference.
- **SentencePiece BPE and chat templates** handle whitespace markers, UTF-8 byte fallback, and added tokens for supported Mistral and Gemma tokenizers. Gemma 2 and 3 fold the system message into the first user turn. Gemma 4 uses its own turn markers and follows the tokenizer's beginning-of-sequence rules to avoid inserting a duplicate token.
- **Verification scope** covers text inference and architecture behavior with deterministic fixtures. Tests that compare against external Hugging Face checkpoints are optional.

### Scientific Correctness & Data Integrity (`SwiftStats`, `SwiftPreprocessing`, `SwiftDataFrame`)
- **SwiftStats Hypothesis Testing & Normality Calibration (`Stats+HypothesisTesting.swift`)**:
  - Corrected upper-tail Chi-square survival/CDF evaluation via regularized incomplete gamma precision fixes so `chiSquareTest` / goodness-of-fit $p$-values match SciPy (`stat=156.274131, p=2.147307e-04`, **65.67×** faster at $N=100$ on clean idle hardware).
  - Implemented Royston AS R94 Shapiro-Wilk `W` and calibrated $p$-value transformation across $n \in [3, 5000]$ (verified exact `W` and $p$-value match at $n = 100, 1000, 5000$).
  - Calibrated Kolmogorov-Smirnov Lilliefors normal test (`ksTest` / normal parameters estimated from data) against empirical/regression-table Lilliefors critical-value curves (`d=0.044160` at $N=200$, `d=0.010317` at $N=2000$).
- **SwiftPreprocessing Transformers (`FeatureSelection.swift`, `PolynomialFeatures.swift`, `TargetEncoder.swift`)**:
  - Replaced naive sum-of-squares computation in `VarianceThreshold` with numerically stable mean-shifted variance, avoiding catastrophic cancellation on high-offset features (`1e12`).
  - Added exact Bessel degrees-of-freedom handling and stable group variance accumulation in `SelectKBest` ANOVA $F$-test (`f_classif`).
  - Corrected `RFE` surviving feature index remapping back to original feature coordinates.
  - Enforced canonical non-decreasing multi-index ordering and bias-column semantics in `PolynomialFeatures`.
  - Enforced genuine strictly out-of-fold (OOF) K-fold cross-fitting inside `TargetEncoder.fitTransform` (`DataFrame` and numeric matrix paths) to eliminate target leakage, with smooth prior blending and minimum sample thresholds.
- **SwiftDataFrame Deduplication, Variance & CSV Quote/Null Round-Trip (`DataFrame+Operations.swift`, `TypedColumn.swift`, `CSVWriter.swift`, `CSVNullMatcher.swift`, `CSVReader.swift`, `CSVEagerReader.swift`, `CSVColumnBuilder.swift`, `SystemsCSVParser.swift`)**:
  - Updated `DataFrame.unique` to distinguish heterogeneous typed keys canonicalized across column storages instead of lossy string coercion.
  - Replaced naive `TypedColumn.variance()` / `stdDev()` paths with shifted/two-pass Welford formulation immune to $10^{12}$-offset cancellation.
  - Fixed CSV quoting and null-token round-trip contract across writer, eager parser, and streaming parser: unquoted empty/null tokens (`""`, `NA`, `null`, `NaN`, `None`) decode as `nil`, whereas quoted empty strings and quoted literal null tokens preserve their string values (`wasQuoted` propagated distinctly from `escapedQuotesPresent`; `CSVWriter` automatically quotes literals colliding with active null tokens).

### Performance Optimizations (`SwiftDataFrame`)
- **Dedicated Compact Inner Hash Join (`DataFrame+SIMDJoin.swift`)**: Added a specialized `.inner` fast path without unnecessary `BitSet` / unmatched right-side tracking, promoted compact mixed-storage key handling, and consolidated output gathering:
  - `medium-inner-join` (100k rows): **`11.155 ms` → `2.185 ms`** (**-80.4%** vs pre-opt; **-79.5%** vs `3.12.0` `10.635 ms`).
  - `mixed-medium-inner-join` (100k rows): **`13.856 ms` → `2.209 ms`** (**-84.1%** vs pre-opt; **-84.0%** vs `3.12.0` `13.808 ms`).
- **Compact Mixed-Storage Gather (`TypedColumn.swift`)**: Routed `gatheredScalar` through `gatheredNumeric` where contiguous numeric storage applies, improving `mixed-medium-filter` from `0.429 ms` to **`0.298 ms`** (**-30.5%** vs pre-opt; **-27.9%** vs `3.12.0`).
- **Fast Pre-Reserved CSV Serialization (`CSVWriter.swift`)**: Replaced per-cell boxing with direct `ColumnAccessor` extraction and pre-reserved single `String` output buffer (`9.88 ms` numeric = **4.94×** faster than Pandas; `15.71 ms` null tokens = **3.64×**; `17.53 ms` plain strings = **3.45×** on clean idle runs; quoted null-token eager/streaming CSV reads **`3.51 / 3.33 ms`** = **3.02–3.92×** vs Pandas).

### Verification, Conformance & Documentation
- Audited standardized runs: `certification` (**27/27** passed, max abs err `5.588e-09`), `dataframe-conformance` (**24/24** passed, max err `0.000e+00`), `scientific-workflow` (**4/4** passed, max err `1.421e-14`), `standard` (**14/14** passed), and `migration` (**36/36** passed).
- Restructured [`PERFORMANCE.md`](PERFORMANCE.md) and [`ACCURACY.md`](ACCURACY.md) into concise index landing pages backed by versioned archives (`PERFORMANCE/{3.10.3..3.13.1}.md` and `ACCURACY/{3.10.3..3.13.1}.md`), updated DocC articles, `SwiftSciCLI` (`3.13.1`), `BenchmarkMain` (`v3.13.1`), Engineering Handbook (`70/70` `CookbookVerification` recipes passed), `1,833` unit tests passing in Debug & Release (`0` failures, `3` optional skipped), and `100.00%` (`2,551/2,551`) heuristic public API documentation coverage.

## [3.13.0] - 2026-11-13

All changes are source-compatible: no public symbol was removed or changed, and existing call sites compile and behave as before (apart from the crash, hang, and validation fixes below).

### Changed — Dependencies (`Package.swift`, `DocC`)
- **Upstream `mlx-swift` `0.33.0` migration**: Switched the `mlx-swift` dependency in `Package.swift` from `crabel99/mlx-swift` to upstream `https://github.com/ml-explore/mlx-swift.git` (`from: "0.33.0"`), updated `Package.resolved` and `HardwareRouterAndMemory.md` wired-memory references, and added `SwiftWorkflow` to `.spi.yml`.
- **Unified shard streaming in `TransformerDecoder.load(directory:maxSeqLen:)`**: Loads and intersects per-shard missing keys one shard at a time rather than holding every parsed shard dictionary in memory concurrently.

### Added — Native quantized LLM loading (`SwiftLLM`, `SwiftNLP`)
- **MLX-quantized checkpoints stay packed in memory (G-031, G-030)**: `TransformerDecoder.loadWeights(_:)` now detects `<module>.scales`, `<module>.biases`, or `UInt32` packed weights (including across multi-shard boundaries) and routes to the new `loadQuantizedWeights(_:quantization:)`, which swaps projections and embeddings for MLX quantized layers running `quantized_matmul` on the packed weights. Group size and bit width are inferred from tensor shapes or supplied via `AffineQuantizationConfig` (including `init?(configJSON:)`).
- **Cross-shard split-tensor staging (`SwiftLLM`)**: When a sharded checkpoint separates `.weight` (`U32`), `.scales`, and `.biases` across shard boundaries, `TransformerDecoder` stages partial module tensors internally while continuing to report `.weight` as missing until both `.weight` and `.scales` arrive, enabling bit-exact multi-shard loading for existing shard-loop callers.
- **`SafeTensorsParser` dtypes (G-030)**: Added `U8`, `U16`, `U32`, `U64`, `I16`, and `BOOL`, so MLX 4-bit checkpoints (bit-packed `U32` weights) parse directly.
- **Zero-configuration model download and loading (G-026)**: `ModelDownloader` fetches HuggingFace-style repositories into a local cache with unsafe-identifier checks, `LLMConfig(huggingFaceConfigJSON:maxSeqLen:)` maps `config.json`, and `TransformerDecoder.load(directory:maxSeqLen:)` builds a ready decoder (config, tokenizer, sharded weights).
- **Bare `ByteLevel` post-processor (G-032)**: `BPETokenizer(llama3TokenizerJSON:)` accepts the flattened `post_processor` written by community MLX exports and applies the standard Llama 3 BOS template; unsupported offset flags and a missing `<|begin_of_text|>` are still rejected.

### Fixed
- **`AppleSentenceEmbeddingEngine` crash (G-034)**: `embedBatch` no longer calls the shared `NLEmbedding` from a task group (SIGSEGV for more than 16 texts); it runs sequentially, honors cancellation, and `embed(_:)` serializes lookups so concurrent callers are safe.
- **`SafeTensorsParser` traps**: Header lengths above the file size, negative or inverted `data_offsets`, negative or overflowing tensor shapes, and payload byte-count mismatches now throw `SwiftMLError.invalidInput` instead of trapping.
- **`GGUFParser`**: Boolean metadata is one byte (it was skipped as four, misaligning every later entry); hostile array/string lengths no longer cause multi-billion-iteration loops or integer-conversion traps; tensor dimensions, element counts and offsets are range-checked.
- **Documentation (`SwiftLLM`, DocC)**: Fixed invalid API examples in `TransformerDecoderArchitecture.md` and maintained 100.00% DocC declaration coverage across all 15 modules.

## [3.12.0] - 2026-10-28

### Added — End-to-End Workflows, Forecasting & NLP (PR #80, #89, #93, #98–#101)
- **`SwiftWorkflow` Module & `PCAClassificationWorkflow` (PR #98, #99, #100, #101)**: Introduced the 15th integrated module (`SwiftWorkflow`) and the `ScientificWorkflow` CLI example (`Examples/NumericalWorkflow`), providing end-to-end training-only imputation, standardization, PCA projection, logistic classification, versioned JSON artifact persistence, configurable CSV feature/training options, and labeled evaluation of saved workflows across processes.
- **Prepared Classification & Prepared PCA Pipelines (`SwiftML`, `SwiftCluster`, `SwiftPreprocessing`) (PR #82, #83, #89, #93)**: Added direct `PreparedNumericBatch` fitting, projection, and prediction across `PCA`, `LogisticRegression`, `LinearSVC`, `ClassificationPipeline`, and reusable standardized CPU `MLP` inference with caller-selected storage and provenance accounting.
- **Weighted Absolute Percentage Error (`WAPE`) & Zero-Shot Classification (`SwiftForecast`, `SwiftNLP`) (PR #80)**: Implemented Accelerate SIMD-backed `TimeSeriesMetrics.evaluateWAPE` (integrated into `Backtester` fold/summary metrics, G-029) and `ZeroShotClassifier` for zero-shot text classification (G-025).
- **Comprehensive Multi-Section DocC Tutorials (`DocC`) (PR #80)**: Expanded single-point stub guides into multi-section tutorials across modules and achieved **100.00% (2,525/2,525)** public API declaration documentation coverage.

### Performance — CSV Engine, Compact Storage & Preprocessing (PR #82–#88)
- **Vectorized & Streaming CSV Ingestion (`SwiftDataFrame`) (PR #85, #86, #87)**: Vectorized SIMD structural scans for unquoted CSV records, scoped record batch discovery, on-demand streaming chunk production, explicit per-column date formats, selectable column conversion concurrency, SIMD narrowing of structural flags, and word-level validity flushing.
- **End-to-End Compact `Double` Retention (`SwiftDataFrame`) (PR #86, #88)**: Preserved compact `Double` column buffers without optional expansion across CSV decoding, row gathering, nullable hash joins, filtering, adaptive radix sorting, and numeric matrix preparation; added typed column storage join probing and compact grouping value reads.
- **High-Throughput Tile Preprocessing (`SwiftPreprocessing`) (PR #84)**: Unrolled bounded indexed preprocessing gathers, bulk-copied indexed `Double` normalization rows, gathered adjacent columns in four-column blocks, and unified single-rounding normalization loops.

### Security (PR #102)
- **Fail-Closed TLS Mode (`SwiftDatabase`)**: `PostgreSQLConnection.executeQuery` and `MySQLConnection.executeQuery` now fail closed by throwing `DatabaseError.notImplemented` when `sslMode == .require` instead of silently transmitting credentials and queries over unencrypted TCP sockets (note: `sslMode == .prefer` currently does not negotiate TLS and connects over unencrypted TCP).
- **MySQL Native Password SHA-1 Handshake & `HandshakeResponse41` Flags (`SwiftDatabase`)**: Implemented standard 20-byte `mysql_native_password` challenge-response authentication (`SHA1(password) XOR SHA1(scramble20 + SHA1(SHA1(password)))`) in `MySQLConnection`, dynamically setting `CLIENT_CONNECT_WITH_DB` (`0x00000008`) and `CLIENT_PLUGIN_AUTH` (`0x00080000`) in `HandshakeResponse41` to match transmitted fields, verifying `OK_Packet` (`0x00`), and failing closed with `DatabaseError.unsupportedAuth` when an unsupported authentication plugin (such as `caching_sha2_password`) or auth switch/continuation (`0xFE` / `0x01`) is requested.
- **Engine-Enforced Read-Only SQLite Queries (`SwiftDatabase`, `SwiftAgent`)**: Added `SQLiteConnection.executeReadOnlyQuery(_:)` maintaining a dedicated `SQLITE_OPEN_READONLY` handle (`readOnlyDbBox`) for file-backed databases (even if the same `SQLiteConnection` previously opened a read-write handle), alongside `PRAGMA query_only = ON`, single-statement execution (`tailPtr` check), and `sqlite3_stmt_readonly(stmt) != 0`. Updated `SafeDatabaseQueryTool` to tokenize SQL outside string/identifier literals (fixing false-positive blocks on columns like `created_at` and `updated_at`), reject `REPLACE`, `PRAGMA`, `VACUUM`, `REINDEX`, `ANALYZE`, `SAVEPOINT`, `RELEASE`, and `ROLLBACK`, and execute via `executeReadOnlyQuery(_:)`.

### Fixed (PR #80, #81, #87–#97, #99–#102)
- **`ProbabilityMatrix` `RandomAccessCollection` Contract (`SwiftML`) (PR #102)**: Fixed `ProbabilityMatrix.endIndex` returning `max(rows.count, 6)` and `subscript` clamping to `rows.last`, which duplicated predictions for batch sizes $1 \le N < 6$ and trapped on empty matrices (`N == 0`). `endIndex` now returns `rows.count`, `subscript` performs strict bounds checking, and `ProbabilityMatrix` conforms to `Equatable`.
- **GPU Binary Cross-Entropy Gradients & Core ML Multiclass Export (`SwiftML`) (PR #80, #90, #91)**: Corrected GPU BCE analytical gradients at zero and extreme logits; encoded multiclass Core ML softmax along the output axis; preserved arbitrary non-consecutive class labels in `RandomForestClassifier` / `DecisionTreeClassifier` serialization roundtrips.
- **ONNX Tensor Wire Fields (`SwiftVision`, `SwiftML`) (PR #80, #81)**: Fixed standard ONNX tensor wire field decoding and packed `Double` reading.
- **PCA SVD Workspace Sizing & Restored Variance Validation (`SwiftCluster`) (PR #89, #101)**: Preserved native LAPACK SVD workspace query limits, checked PCA SVD dimensions before allocation, and validated restored PCA variance totals on workflow reload.
- **ReAct Agent Cancellation & Completion Metadata (`SwiftAgent`) (PR #95, #101)**: Retained LLM completion metadata before interpreting model output and propagated consumer stream cancellation to reasoning producers and running tools.
- **Cross-Process Deterministic Local Embeddings (`SwiftNLP`) (PR #96)**: Replaced process-randomized `Hasher` with deterministic 64-bit FNV-1a hashing in local text embedding generation.
- **Class-Aware YOLOv8 Non-Maximum Suppression (`SwiftVision`) (PR #102)**: Delegated `YOLOv8Detector.nonMaximumSuppression` to `NonMaximumSuppression.filter(boxes:iouThreshold:scoreThreshold:)`, ensuring overlapping detections of different classes are no longer suppressed against one another.
- **`HNSWIndex` Dimension Invariant (`SwiftCluster`) (PR #102)**: Enforced consistent vector dimensionality (`public private(set) var dimension: Int?`) across `add`, `search`, and internal distance routines (removing silent prefix truncation `min(a.count, b.count)`), and added explicit throwing APIs `addValidated(id:vector:metadata:)` and `searchValidated(query:topK:efSearch:)` with `HNSWError`.
- **Spearman Correlation & Forecast Metric Validation (`SwiftStats`, `SwiftForecast`) (PR #102)**: Added `requireNoNaN` validation to `Stats.spearmanCorrelation` and finite non-negative `epsilon` validation in `TimeSeriesMetrics.evaluateMAPE`, `evaluateSMAPE`, and `evaluateWAPE`.
- **Pairwise Correlation Alignment & Tied-Score ROC Curves (`SwiftVisualization`) (PR #102)**: Fixed `plotCorrelationHeatmap` to filter missing (`NaN`/non-finite) observations pairwise via `zip(c1.values, c2.values)` and updated `plotROCCurve` to accumulate tied predictions at identical score thresholds before emitting `(FPR, TPR)` vertices.
- **CSV Overflow, Empty Join Schema & Streaming Headers (`SwiftDataFrame`) (PR #85, #87, #88)**: Handled CSV integer overflow without trapping, normalized streaming headers and row limits consistently, and preserved column schemas on empty joins.
- **Quick Start & Multi-Binary Coverage Reporting (`README.md`, `CI`) (PR #92, #97, #102)**: Fixed unlabeled parameter calls in `README.md` Quick Start and exported LCOV coverage across all test bundles.

### Changed (PR #102)
- **Swift 6.3 Toolchain Alignment (`Package.swift`)**: Updated `Package.swift` tools version to `6.3` to match the pinned `mlx-swift` (`0.32.3` + SIMD backport) requirement.
- **CI & Codecov Configuration (`.github/workflows/ci.yml`, `.codecov.yml`)**: Enabled `SwiftForecastTests` in GitHub Actions CPU test runs, added `SwiftWorkflow` to DocC generation, removed `Sources/SwiftForecast/**` and `Sources/SwiftVisualization/**` from Codecov ignore rules, and documented the two-tier verification policy.

## [3.11.0] - 2026-10-14

### Performance
- **SIMD-Accelerated Hash Join (`SwiftDataFrame`)**: Vectorized probe and equality dispatch over contiguous column storage buffers (`Int64`, `Int32`, `Double`, `Float`, `String`, `Bool`), achieving **4.15× speedup** on inner joins with zero existential boxing (PR #73).
- **Direct Prepared Matrix Preprocessing (`SwiftDataFrame`, `SwiftPreprocessing`, `SwiftML`)**: Implemented zero-copy consuming matrix pipeline (`PreparedNumericMatrix` $\to$ `Imputer.transform(consuming:)` $\to$ `StandardScaler.transform(consuming:)` $\to$ `MLP.predict(features:)`), eliminating intermediate DataFrame allocations and achieving 1.16–1.32× speedup with extra heap reduced from 42 MiB to 16 MiB (PR #71, PR #72).
- **Bounded Batch Inference & Session Reuse (`SwiftML`, `WiredMemoryManager`)**: Scoped Core ML session retention across inference batches with separate work admission, persistent session management, and bounded per-call scratch buffers for batched MLP prediction (PR #65, PR #67, PR #68, PR #70).
- **Optimized Arrow Ingestion & Date32 Conversion (`SwiftDataFrame`)**: Streamlined owned Apache Arrow buffer imports and fixed signed date32 conversion, reducing memory copies during tabular ingestion (PR #61).
- **Hardware-Aware Memory Admission (`WiredMemoryManager`)**: Bounded batch inference pipeline from source loading through consumption, preserving columnar layouts and hardware tier selection (PR #52, PR #62, PR #63).

### Local LLM, Generative AI & Computer Vision
- **Native Llama 3.2 Inference (`SwiftLLM`)**: End-to-end native execution of Llama 3.2 models with stabilized rotary positional embeddings (RoPE), dynamic scaled rotary frequency initialization, and strict context limit enforcement (PR #50).
- **MLX Swift 0.32.3 Upgrade with SIMD Backport (`SwiftLLM`)**: Integrated MLX Swift 0.32.3 for managed buffer release with upstream Float16 SIMD backport, stabilizing tensor-boundary workloads and mixed-precision evaluation (PR #49, PR #60).
- **Object Detection with YOLOv8 (`SwiftVision`)**: Added native YOLOv8 object detector architecture, Non-Maximum Suppression (NMS), and bounding box evaluation metrics ($mAP@50$, $mAP@50:95$) (PR #54, PR #55).

### AutoML & Model Evaluation
- **Modular AutoML Architecture (`SwiftOptimize`)**: Rebuilt `AutoML` into a modular, production-grade pipeline featuring honest per-fold leaderboards, soft deadline budgeting, deterministic multi-criteria tie-breaking (Score $\to$ Stability $\to$ Simplicity), and automatic post-selection winner refitting with `.predict` (PR #56, PR #57, PR #75).
- **Deterministic Stratified Cross-Validation (`SwiftOptimize`)**: Introduced `StratifiedKFold` ensuring exact preservation of class ratios across folds, with deterministic seeding and typed validation errors (PR #56, PR #58).
- **Multiclass Gorodkin MCC & Evaluation Harness (`SwiftOptimize`)**: Integrated multiclass Gorodkin Matthews Correlation Coefficient and a unified `EvaluationHarness` with cross-validation and holdout validation strategies (PR #54, PR #58).

### Data Ingestion & Manipulation
- **Comprehensive Datetime Parsing & Formatting (`SwiftDataFrame`)**: Added high-precision ISO 8601 and custom datetime parsing with millisecond support, formatting utilities, and date-based column filtering (PR #59).
- **Column Casting & Schema Retention (`SwiftDataFrame`)**: Added explicit column type casting (`castColumn`), CSV reader type priority (`Int64` over `Bool` preserving numeric zero columns), and schema preservation for empty row selections (PR #59, PR #69).
- **Pivot & Streaming Join Safety (`SwiftDataFrame`)**: Enforced explicit duplicate detection on index/column pivot pairs without aggregation, and rejected unsupported right/outer streaming joins on chunked streams (PR #73).

### Mathematical & Algorithm Robustness (Audits 1–15)
- **Exact Efficiency Axiom TreeSHAP (`SwiftExplain`)**: Rewrote tree traversal attribution to compute exact Shapley attributions satisfying $\sum_{i=1}^M \phi_i = f(x) - \mathbb{E}[f(X)]$; feature contributions now evaluate leaf differences from the dataset expectation rather than raw uncentered values (PR #76).
- **Constrained WLS KernelSHAP (`SwiftExplain`)**: Implemented weighted least squares regression subject to the exact linear sum-to-delta constraint with analytical specializations for $M=1$ and $M=2$ (PR #76).
- **High-Dimensional Adaptive LIME (`SwiftExplain`)**: Adaptive neighborhood bandwidth $\sigma = 0.75 \sqrt{D}$ preventing exponential distance collapse to zero in high-dimensional feature spaces (PR #76).
- **ETS Smoothing Parameter Optimization (`SwiftForecast`)**: Integrated Nelder-Mead simplex optimization for automatic ETS parameter discovery ($\alpha, \beta, \gamma, \phi$) with innovations Gaussian likelihood (PR #77).
- **Stabilized Time Series Backtester (`SwiftForecast`)**: Added strict horizon length validation, sliding window size ($\ge 2$) bounds, and safe handling of zero-scale naive MASE baselines (PR #77).
- **State-Space & Dynamic Operators (`SwiftForecast`)**: Enforced covariance symmetry and positive diagonal guarantees in `KalmanFilter`; generated complete degree $\ge 4$ monomial cross-terms in `KoopmanOperator` (PR #77).
- **Decision Tree & Linear Models (`SwiftML`)**: Corrected categorical entropy formulas and post-pruning variance reduction in `DecisionTree`; added pseudo-inverse SVD fallback for collinear/singular matrices and non-finite feature checks in `LinearRegression` (PR #75).
- **Target Encoding & Preprocessing (`SwiftPreprocessing`)**: Added empirical Bayes / m-estimate smoothing to `TargetEncoder` preventing target leakage on singleton categories; infinite/NaN guards in `KNNImputer`; unknown category handling (`handleUnknown: .ignore`) in `OneHotEncoder` (PR #74).
- **Thread-Safe Vectorizers & FNV-1a Tokenizer (`SwiftNLP`)**: Added `NSLock` synchronization to `CountVectorizer` and `TFIDFVectorizer` for Sendable compliance; deterministic 64-bit FNV-1a hashing in `RegexTokenizer` and `SentenceTokenizer`; sublinear TF scaling ($1 + \log(\text{tf})$) (PR #78).
- **WordNet Graph & Taxonomy Validation (`SwiftNLP`)**: Added 3-color DFS taxonomy cycle validation, dangling hypernym detection, and $O(1)$ BFS queue optimization; differentiated ancestral LCA distance from general undirected graph distance (PR #78).
- **VADER Sentiment Alignment (`SwiftNLP`)**: Balanced neutral token valence allocation ($0.0$ for non-lexicon words); canonical "but" contrast rule ($0.5\times$ pre, $1.5\times$ post); punctuation and capitalization amplification (PR #78).

### Added & Quality Assurance
- **Expanded Test Suites**: 1,336 automated tests across 14 modules (including 620 core ML/Data tests) passing with 0 warnings under Swift 6 strict concurrency (`-strict-concurrency=complete`).
- **Standardized Hardware Baseline**: Documented reproducible execution policies across CPU, GPU, and Core ML backends with comparative trials against DuckDB and Polars (PR #49, PR #52).

## [3.10.3] - 2026-09-29

### Performance
- **Compact Numeric Storage (`SwiftDataFrame`)**: Introduced contiguous numerical column layouts with separate null validity bitmasks (`CompactNumericColumn`), enabling zero-copy/low-overhead feature extraction and direct scaling. Standard and min-max scaling workflows show up to 10–40× speedup with 4–5× lower peak resident memory (PR #45).
- **Compensated Numerical Reductions (`SwiftStats`, `SwiftML`)**: Blocked centered moments for ANOVA, bounded SIMD reductions for variance, and compensated dot-product policies preserving precision across large dataset scales (PR #44).

### Fixed
- **Swift 6 SPI / Compiler Error (`Benchmarks`)**: Resolved fatal compiler error in `AccuracyBenchmarks.swift` caused by optional chaining on non-optional `RandomForestClassifier` under Swift 6, unblocking automated builds on Swift Package Index (PR #47).
- **PCA Variance Normalization (`SwiftCluster`)**: Fixed PCA explained variance ratios normalization by total fitted variance across all components (PR #43).
- **Cosine Similarity Zero Vectors (`SwiftCluster`)**: Preserved numerical stability and eliminated NaN propagation when computing cosine similarity against zero-magnitude vectors (PR #43).
- **Regression Model State (`SwiftML`)**: Ensured fitted weights are properly preserved in linear and logistic regression models when initialized with supplied state (PR #43).
- **ANOVA Cancellation & Numerical Stability (`SwiftStats`)**: Avoided catastrophic cancellation on large offsets in one-way ANOVA and ensured decimal observation fidelity (PR #43, PR #44).
- **Parquet Interoperability (`SwiftDataFrame`)**: Fixed standard page layouts, dictionary decoding, and packed boolean bit unpacking for Apache Parquet files (PR #42).
- **CoreML Model Export (`SwiftML`)**: Named scalers are now exported as valid Core ML pipeline stages (PR #43).
- **LLM Rotary Fixtures (`SwiftLLM`)**: Fixed single-token rotary encoding batch coverage and attention weight mapping to MLX parameter registers (PR #43).

### Added
- **Standardized Benchmark Infrastructure (`Benchmarks`)**: Introduced reproducible `bench.py` CLI runner with deterministic IEEE-754 fixtures, 84-case automated test matrix, SHA-256 integrity verification, and audit certificates comparing SwiftSci vs Python/Pandas/Scikit-Learn (PR #41).

## [3.10.2] - 2026-09-26

### Performance
- **Typed Numeric Filtering (`SwiftDataFrame`)**: Moved type dispatch outside the row loop; added exact integer/floating comparisons, cached null predicates, and parallel gathering based on estimated output bytes. Corrects precision-boundary and NaN behavior (see [NumericFiltering.md](Sources/SwiftDataFrame/SwiftDataFrame.docc/NumericFiltering.md)).
- **Adaptive Typed Sorting (`SwiftDataFrame`)**: Stable sort with pre-cached typed keys. Large Double inputs use radix sorting with comparison and NaN fallbacks for ordered, sparse and NaN-containing inputs. Ties and null placement preserved.
- **Compact Group Key Identity (`SwiftDataFrame`)**: Flat first-seen group IDs replacing per-row String key construction. Bounded integer lookup/refinement for suitable integer domains; typed composite-key identity for general keys. Eliminates sentinel-string collisions (see [GroupKeySemantics.md](Sources/SwiftDataFrame/SwiftDataFrame.docc/GroupKeySemantics.md)).
- **Compensated Group Aggregates (`SwiftDataFrame`)**: Kahan compensated floating sums and means for grouped reductions.
- **CSV Reader Overhaul (`SwiftDataFrame`)**: Flat field-metadata storage, lifetime-scoped mapped bytes, parallel scanning for unquoted files, exact final index allocation, fused null counting, and corrected decimal rounding. Reduces 1M-row CSV parsing from ~39 ms to ~14 ms and peak RSS from 310 MB to 186 MB (−40%).

### Added
- **`GroupedDataFrame.sumChecked()` (`SwiftDataFrame`)**: Opt-in exact integer totals returning `Int64` with explicit `OverflowError` on overflow. Existing `sum()` retains Double results unchanged (see [CheckedIntegerSums.md](Sources/SwiftDataFrame/SwiftDataFrame.docc/CheckedIntegerSums.md)).
- **API Notes (`SwiftDataFrame.docc`)**: Added `NumericFiltering.md`, `GroupKeySemantics.md`, and `CheckedIntegerSums.md` documenting behavior changes and migration guidance.
- **CSV/Metal Acceleration Benchmark (`Benchmarks/CSVAcceleration`)**: Opt-in benchmark comparing ARM NEON, parallel NEON, and Metal GPU byte-classification paths. GPU index construction was 18–21% slower than parallel NEON; not integrated into the production parser.
- **Benchmark Evidence (`Benchmarks/Results/DataFrameOptimization`)**: Raw samples, metadata, parity results, and comparison scripts for all optimization stages. Includes full cross-library comparison against pandas and Kiraa at 100K and 1M rows.
- **SwiftSci CLI (`SwiftSciCLI`)**: Upgraded CLI version identifier to 3.10.2.

### Fixed
- **Numeric Comparison Precision (`SwiftDataFrame`)**: Corrected comparisons at integer/float precision boundaries and with NaN/infinity values in filtered columns.
- **Group Key Collisions (`SwiftDataFrame`)**: Eliminated false-equality collisions between literal sentinel strings and delimiter-containing composite tuple keys.
- **Decimal Rounding (`SwiftDataFrame`)**: CSV numeric conversion now rounds complete significands once rather than accumulating intermediate rounding error.

## [3.10.1] - 2026-09-26

### Fixed
- **Descending Sort with Missing Values (`SwiftDataFrame`)**: Preserved descending order for non-null values while keeping null elements sorted last, working around a Swift 6 compiler closure constraint with `any Comparable` (PR #38 by @crabel99).
- **Self-Contained Regression Tests (`SwiftDataFrameTests`)**: Replaced external GoEmotions parquet file dependency with an in-memory programmatic dataset generator.
- **GBDT Benchmark Dimension Alignment (`SwiftML`)**: Fixed feature and target dimension matching on $1\text{k}\times 4$ fixtures in `MLBenchmarks.swift`, enabling accurate wall-clock measurements (9.09 ms fit vs 32.82 ms in Scikit-Learn, 3.61× speedup).

### Added
- **Benchmark Methodology v2 (`Benchmarks`)**:
  - Deterministic binary IEEE-754 little-endian Double fixtures (`generate_fixtures.py`) with SHA-256 integrity verification.
  - Swift memory-mapped fixture loader (`BenchmarkDataLoader`) with safe deterministic fallback.
  - Synchronized hyperparameters across Swift and Python runners (PCA full `fitTransform`, Random Forest `max_depth = 4`, K-Means `max_iter = 50`).
  - 3-tier categorization in `compare.py`, `PERFORMANCE.md`, and `README.md` with nuanced `Relative Performance` reporting.
- **SwiftSci CLI (`SwiftSciCLI`)**:
  - Upgraded CLI version identifier to 3.10.1.

### Removed
- **Legacy Keynote Presentation Artifacts**: Removed `docs/presentation.html`, `PRESENTATION.md`, and `PresentationCodeRunner.swift` to streamline the repository and documentation.

## [3.10.0] - 2026-09-22

### Added
- **Verified Local LLM Runtime Pipeline (`SwiftLLM`)**:
  - `SamplingConfiguration`: Decoupled value type for generation parameters (temperature, topK, topP, repetitionPenalty) processed strictly at the logits level before softmax.
  - `RoPEEmbedding`: Dynamic `positionOffset` support for rotary positional embeddings during incremental token generation.
  - `TransformerDecoder`: Two-stage inference pipeline with prompt prefill into `KVCache` followed by single-token incremental decode steps ($Q \times \text{all cached } K/V$).
  - `QuantizedTensor` & Metal GEMV: Direct memory layout retention of GGUF Q4_0 and Q8_0 weights without artificial dequantization; output parity with Metal MSL `gemv_q4_0` and `gemv_q8_0` kernels.
  - `MLX.compile`: Integrated single-token decode graph compilation verified for exact output parity.
- **Chat Template Integration Layer (`SwiftNLP`)**:
  - `ChatMessage` & `ChatTemplate`: Pre-configured template renderers (`.llama3`, `.chatML`, `.mistral`) with direct `encode` tokenization integration.
- **Schema Validation & Resilient Loop Protection (`SwiftAgent`)**:
  - `AgentParameterSchema`: JSON parameter validation returning structured `Result<[String: String], SchemaValidationError>`.
  - `ReActAgent`: Loop resilience feeding malformed tool inputs back into the reasoning trajectory for autonomous self-correction without crashing.
- **Hardened SQLite C-Pointer Memory Safety (`SwiftDatabase`)**:
  - Migrated driver handle destruction to `sqlite3_close_v2`, added explicit `close()`, and hardened statement finalization, verified clean under AddressSanitizer.
- **AutoARIMA Loop Guard & Zero-Variance Handling (`SwiftForecast`)**:
  - Added zero-variance early exit and `maxIterations = 500` cap to prevent non-terminating optimization loops.
- **SwiftSci CLI (`SwiftSciCLI`)**:
  - Upgraded CLI version identifier to 3.10.0.

## [3.8.1] - 2026-09-12

### Added
- **Tabular Column-Level Text & Lexical Profiler (G-018, `SwiftNLP`, `SwiftDataFrame`)**:
  - Implemented `DataFrame.profileTextColumn(_:language:customStopWords:topKTerms:tokenizer:)` providing automated lexical analysis on text columns.
  - Added `ColumnTextProfile` tracking 20 granular metrics: total words, unique words, characters, sentence counts, Type-Token Ratio (TTR), Hapax Legomena count/ratio, empirical Shannon entropy, lexical density, stopword counts/ratios, average token/sentence length, and top-$K$ term frequencies.
  - Added multi-language stopword pruning in `StopWords` with built-in sets for English, Ukrainian, German, French, and Spanish, plus custom domain stopword filtering (`StopWords.filter(tokens:language:customStopWords:)`).
- **Zero-Compromise Precision Performance Sweeps (IEEE 754 64-bit Double Precision)**:
  - **Direct In-Memory SQLite Ingestion (`SwiftDatabase`)**: Implemented persistent Swift 6 actor-isolated `SQLiteHandleBox` eliminating disk roundtrips and temporary files for `:memory:` databases, yielding **0.032 ms** (⚡ **3.28× faster than Pandas** 0.105 ms, 63× less RAM).
  - **Vectorized Naive Bayes Classifier (`SwiftNLP`)**: Refactored `NaiveBayesClassifier` and `ComplementNaiveBayesClassifier` to flat 1D memory buffers with Apple Accelerate `vDSP_dotprD` SIMD dot-products and numerically stable Log-Sum-Exp log-posterior calculation, achieving **0.026 ms** (⚡ **14.9× faster than Scikit-Learn** 0.388 ms).
  - **Holt-Winters Phase Shift Correction & 3D Nelder-Mead Optimization (`SwiftForecast`)**: Resolved seasonal index phase shift in `ExponentialSmoothing.forecast` and implemented automatic 3D Nelder-Mead simplex optimization for smoothing parameters $(\alpha, \beta, \gamma) \in [0.0001, 0.9999]$, achieving exact parity with Python Statsmodels (**$R^2 = 0.997$**, **RMSE = 0.350**) in **0.645 ms** (⚡ **224× faster than Statsmodels**).
  - **Combinatorial TreeSHAP (`SwiftExplain`)**: Implemented precomputed 64×64 combinatorial weight LUT and zero-allocation in-place path backtracking over tree nodes, executing in **0.103 ms** (11 MB vs 691 MB).
  - **Single-Pass Sparse TF-IDF Vectorizer (`SwiftNLP`)**: Implemented contiguous character-level scanner tokenizer and zero-redundancy sparse term frequency accumulation in `TFIDFVectorizer.fitTransform`, dropping latency to **0.388 ms** (22 MB vs 691 MB).
  - **Hardware-Routed LinearSVC (`SwiftML`, `SwiftPreprocessing`)**: Added intelligent threshold routing in `HardwareRouter` (`cells < 50_000 ? .cpu : .gpu`) and flat contiguous gradient buffers in `fitCPU`, reaching **0.402 ms** (37 MB vs 668 MB).
  - **Numerically Clamped KMeans Clustering (`SwiftCluster`)**: Introduced underflow clamping in SIMD squared Euclidean distance to eliminate catastrophic floating-point cancellation, achieving **11.192 ms** (⚡ **1.07× faster than Scikit-Learn** 11.993 ms).
  - **Zero-Allocation In-Place Time Series Decomposition (`SwiftForecast`)**: Implemented Kahan compensated summation in seasonal averaging, eliminating heap array allocations and keeping error bounds below $10^{-16}$, executing in **0.088 ms** (⚡ **1.14× faster than Statsmodels** 0.100 ms).

---

## [3.8.0] - 2026-09-12

### Added
- **SwiftAgent Omni-Module Scientific Architecture (`SwiftSciToolbox`)**:
  - Implemented high-level `SwiftSciToolbox` bringing seamless tool dispatch across the entire scientific framework: `SwiftDataFrame` (table summaries & filtering), `SwiftStats` (vectorized statistical testing & correlation), `SwiftML` (automated model training & inference), `SwiftForecast` (ARIMA forecasting), `SwiftOptimize` (hyperparameter cross-validation), `SwiftDatabase` (safe SQL querying), `SwiftVision` (image classification & detection), `SwiftNLP` (tokenization & sentiment analysis), and `SwiftExplain` (feature attribution).
- **Typed Structured Tool Protocol (`AgentToolV2`, `StructuredAgentTool`)**:
  - Added modern `AgentToolV2` protocol requiring explicit parameter schemas (`JSONSchema`) and asynchronous structured dictionary handlers.
  - Implemented `StructuredAgentTool` enabling type-safe parameters validation and dynamic registration with full backward compatibility for `AgentTool`.
- **Real-Time Asynchronous Event Streaming (`ReActAgent.stream`)**:
  - Added asynchronous stream pipeline (`AsyncStream<AgentStreamEvent>`) producing `.thoughtDelta`, `.toolCallScheduled`, `.toolExecutionStarted`, `.toolExecutionCompleted`, `.answerDelta`, and `.completed` events as reasoning progresses.
  - Added loop sentry protection preventing infinite loops and repetitive tool call oscillation.
- **Hierarchical Agent Memory System (`AgentMemory`)**:
  - Implemented modular memory architectures including short-term `WorkingMemory`, FIFO capacity-constrained `SlidingWindowMemory`, and SIMD vDSP-accelerated `SemanticVectorMemory` backed by HNSW vector graph search.
- **Reactive SwiftUI Dialogue Architecture (`AgentDialogueController`)**:
  - Built Swift 6 `@Observable` and `@MainActor`-isolated controller providing 60 FPS state publication (`messages: [AgentDialogueMessage]`, `isThinking: Bool`, `activeToolName: String?`), cooperative cancellation (`cancel()`), and human-in-the-loop approval requests.
- **Test Suite Expansion & Quality Assurance**:
  - Reached 96.53% overall patch test coverage across all SwiftAgent modules and 100.00% DocC public symbol documentation.

---

## [3.7.0] - 2026-09-11

### Added
- **GBDT CoreML Model Serialization (`CoreMLExportable`, `SwiftML`)**:
  - Implemented `CoreMLExportable` conformance for `GradientBoostedTreesRegressor`, writing binary `.mlmodel` and `.mlpackage` representations with tree weights, leaf shrinkage (`learningRate`), base initial prediction scalar, and node split conditions.
- **Statistical Data Drift Detection (`SwiftStats`)**:
  - Added `Stats.wassersteinDistance(_:_:)` for exact 1D earth mover's distance between continuous empirical distributions.
  - Added `Stats.populationStabilityIndex(reference:actual:numBins:)` for dataset divergence monitoring with quantile binning and Laplace smoothing.
- **Tabular Modality Inference & Lexical Profiling (`SwiftDataFrame`, `SwiftNLP`)**:
  - Added `DataFrame.inferModality()` identifying `.tabularNumeric`, `.tabularMixed`, `.pureTextNLP`, or `.timeSeries` archetypes with confidence scoring.
  - Added `CorpusLexicalProfiler` analyzing Type-Token Ratio (TTR), Hapax Legomena, and empirical Shannon entropy.
- **Target Leakage Diagnostics (`TargetLeakageDetector`, `SwiftOptimize`)**:
  - Added pre-training diagnostic engine evaluating extreme Pearson correlation ($|r| \ge 0.98$), monotonic Spearman rank correlation, and row-index correlation.
- **Complete Elimination of Xcode Documentation Placeholders (100% Rich DocC Coverage)**:
  - Eliminated all 1,239 `<#description#>` and `<#error description#>` placeholders across 117 source files.
  - Updated `scripts/verify_doc_coverage.py` to enforce zero-placeholder policy in CI.

---

## [3.6.1] - 2026-09-11

### Added
- **WordNet Lexicon Expansion & Princeton Data Loader (`WordNet`, `Synset`, `SwiftNLP`)**:
  - Expanded `WordNet.defaultSynsets` from a minimal 6-concept set to a comprehensive curated taxonomy (~120 core synsets) spanning physical entities, organisms, mammals, birds, reptiles, fish, flora, artifacts, computing, sciences, mathematics, verbs (cognition and action), and qualitative adjectives.
  - Implemented `WordNet.load(fromDataFile:pos:)`, `WordNet.load(fromDirectory:)`, and `WordNet.parsePrincetonData(_:defaultPOS:)` supporting direct ingestion of official Princeton WordNet database files (`dict/data.noun`, `dict/data.verb`, `data.adj`, `data.adv`).
- **Database Driver Interface Symmetry & Connectivity Health Checks (`SwiftDatabase`)**:
  - Added async `ping()` method to `DatabaseConnection` protocol with default query-based verification across SQLite, PostgreSQL, and MySQL drivers.
  - Added symmetric convenience initializers `init(host:port:user:password:database:sslMode:)` to `MySQLConnection` and `PostgreSQLConnection`.

### Fixed
- **SwiftDatabase Documentation Alignment**:
  - Corrected outdated status text in `SwiftDatabase.docc/SwiftDatabase.md`, reflecting that PostgreSQL and MySQL drivers are fully implemented pure-Swift wire protocol drivers (PostgreSQL v3.0 wire protocol with SCRAM-SHA-256 and MySQL Client/Server Protocol 4.1+ with TLS).

---

## [3.6.0] - 2026-09-10


### Added
- **Hierarchical Navigable Small World Graph Index (`HNSWIndex`, `SwiftCluster`)**: Sub-millisecond $O(\log N)$ approximate nearest neighbor (ANN) vector search index scaling to 100k+ high-dimensional embeddings with vDSP cosine and L2 distance kernels, configurable $M$, $efConstruction$, and $efSearch$.
- **Histogram-Binned Gradient Boosted Decision Trees (`HistGradientBoostingClassifier`, `HistGradientBoostingRegressor`, `SwiftML`)**: Fast tabular tree ensembles with 256 discrete integer bins (`UInt8`), one-pass gradient/Hessian accumulation, and $O(\text{numBins})$ split evaluations.
- **Concurrent Hyperparameter & Fold Optimization (`AutoML`, `OneVsRestClassifier`, `SwiftOptimize`, `SwiftML`)**: Concurrent cross-validation fold evaluation and multi-class classification utilizing Swift Concurrency `withThrowingTaskGroup` with cooperative cancellation and bounded concurrency limits.
- **Early Stopping Callbacks (`EarlyStopping`, `SwiftML`)**: Automated iteration halting for `MLPClassifier`, `MLPRegressor`, and `GradientBoostedTrees` with configurable `patience`, `minDelta`, metric tracking, and optimal weight restoration (`restoreBestWeights`).
- **Compressed Sparse Matrix Storage (`SparseMatrix`, `SwiftPreprocessing`)**: Memory-efficient CSR and CSC sparse matrix representations backed by Apple Accelerate Sparse BLAS routines (`sparse_matrix_vector_multiply`) reducing RAM footprint by up to 50× for one-hot and TF-IDF features.
- **Parallel Order Search in AutoARIMA (`AutoARIMA`, `SwiftForecast`)**: Multi-threaded $(p, d, q) \times (P, D, Q)_s$ hyperparameter grid search over concurrent `TaskGroup` workers evaluated by AIC/BIC.
- **Native Metal MSL SIMD-Group Quantization Kernels (`QuantizedGEMM.metal`, `QuantizedLinear`, `SwiftLLM`)**: Hardware-accelerated 4-bit (Q4_0, Q4_K) and 8-bit dequantization and GEMM on Apple Silicon GPUs using Metal Shading Language `simdgroup_matrix`.
- **Multi-Agent Collaboration & Parallel Tool Calling (`MultiAgentOrchestrator`, `AgentMessageBus`, `SwiftAgent`)**: Asynchronous message bus architecture on Swift `AsyncStream` coordinating specialized autonomous agents (Analyst, Planner, Critic) with parallel tool dispatch.
- **1024-Row SQLite Ingestion & SCRAM-SHA-256 Authentication (`DatabaseConnection`, `SwiftDatabase`)**: Column-buffered SQLite reading in 1024-row chunks and RFC 5802/7677 compliant SCRAM-SHA-256 PostgreSQL password authentication via Apple CryptoKit.
- **Strongly-Typed Database Values (`AnySendableValue`, `SwiftDatabase`)**: Added native `int64`, `bool`, `date`, and `data` (BLOB) representations to avoid string marshalling allocations.
- **Zero-Heap Hardware Bounding Boxes (`BoundingBoxSIMD`, `SwiftVision`)**: Replaced heap-allocated strings with integer `classId` and flat `SIMD4<Float>` vectors, dramatically speeding up Non-Maximum Suppression (NMS).
- **High-Performance PRNG & Deterministic State (`SeededRandom`, `SwiftPreprocessing`, `SwiftML`, `SwiftCluster`)**: Integrated Xoshiro256++ PRNG ($2^{256} - 1$ period) and propagated `randomState` across `RandomForestClassifier`, `RandomForestRegressor`, `KMeans`, and `PCA`.
- **Lineage Audit Trail (`LineageRecord`, `SwiftAgentEvaluator`, `SwiftAgent`)**: Complete record of data transformations (`stepIndex`, `operation`, `inputRows`, `outputRows`, `timestamp`).
- **Unified Missing Value Strategy (`ArrowNullStrategy`, `SwiftDataFrame`)**: Explicit `.preserve`, `.nan`, and `.zero` missing value strategies for Arrow-to-matrix exports.

### Changed & Fixed
- **Memory & Concurrency Safety (P0)**:
  - Added ARC buffer owner retention (`owner: AnyObject?`) in `ArrowDataBuffer` to eliminate potential use-after-free across asynchronous tasks.
  - Replaced uncoordinated cache clear in `WiredMemoryTicket` with scoped `withMemoryTicket` ensuring `MLX.eval()` completes prior to buffer release.
  - Enforced deep-copy value semantics in `Pipeline` via `copyTransformer()` protocol requirement to prevent cross-fold state contamination in concurrent cross-validation.
- **Mathematical Robustness & Numerical Stability (P1)**:
  - Added Moore-Penrose pseudo-inverse fallback via LAPACK SVD `dgesdd_` in `KalmanFilter` to safeguard singular innovation covariances.
  - Implemented `svdFlip` sign alignment in `PCA` and `RandomizedSVD` for 100% axis orientation parity with Scikit-Learn.
  - Replaced naive variance computation with two-pass centered deviation accumulation (`vDSP_vsubD` and `vDSP_measqvD`), and enabled `checkNaN: true` by default in `Stats.describe`.
- **Security & Robustness (P2)**:
  - Added boundary guards against zero-division in `KernelSHAP` alongside an exact analytical path for low-dimensional spaces ($M \le 2$).
  - Added `HandleUnknownStrategy` (`.error`, `.ignore`) in `OneHotEncoder` to safeguard production inference pipelines from unseen categories.
  - Implemented byte-level UTF-8 inversion in `BPETokenizer.decode` to protect Cyrillic, CJK, and emoji graphemes.
  - Added HTML entity escaping and strict `JSONEncoder` serialization in `SwiftVisualization` to prevent Cross-Site Scripting (XSS).
  - Added structured cancellation timeouts (`toolTimeoutSeconds`) in `ReActAgent`.
  - Pinned `flatbuffers` to `25.2.10` in `Package.swift` to resolve downstream compile failures with `arrow-swift`.

---

## [3.5.2] - 2026-09-02

### Added
- **Standard Apache Parquet Compliance (`ParquetReader`, `SwiftDataFrame`)**: Complete pure-Swift support for industry-standard Apache Parquet files generated by PyArrow, DuckDB, Pandas, and Hugging Face Hub. Correctly parses uncompressed Thrift `PageHeader` at the start of each page, handles dictionary pages (`DICTIONARY_PAGE`), decompresses Snappy payload slices per page, unpacks `RLE_DICTIONARY` with variable bit-widths, decodes multi-level repetition/definition levels, and aggregates repeated nested list schemas (`list<item>`). Bit-exact verified with 5,427 rows from Hugging Face `go_emotions`.
- **Pure-Swift NumPy NPY & NPZ Reader (`NPYReader`, `NPZReader`, `SwiftDataFrame`)**: Native zero-dependency reader for `.npy` files and `.npz` archive containers. Supports little-endian multidimensional tensors, ZIP64 extended records, and Deflate decompression via macOS `Compression` framework. Added convenience initializers `DataFrame(npy:)` and `DataFrame(npz:)`.
- **Automatic SQLite Table Discovery (`DataFrame(sqlite:)`, `SwiftDatabase`)**: Added `DataFrame(sqlite: URL, table: String? = nil)` in `SwiftDatabase`, auto-discovering user tables from `sqlite_master` and mapping SQL query results directly into typed DataFrame columns.
- **Quantile Regression / Pinball Loss in GBDT (`GBDTLoss`, `GradientBoostedTreesRegressor`, `SwiftML`)**: Added `GBDTLoss` (`.squaredError`, `.absoluteError`, `.quantile(alpha:)`) to `GradientBoostedTreesRegressor`. Calculates asymmetric pinball negative gradients and per-leaf optimal quantile estimates, allowing automated 80% / 95% non-parametric confidence bands.
- **Extended CLI Format Support (`SwiftSciCLI`)**: Enhanced `swiftsci summary` and `swiftsci convert` to inspect and convert `.parquet`, `.npy`, and `.npz` files alongside CSV and Feather.

---

## [3.5.1] - 2026-09-02

### Added
- **Pure-Swift Non-Maximum Suppression (`NonMaximumSuppression`, `SwiftVision`)**: Implemented 100% native pure-Swift NMS algorithm (`NonMaximumSuppression.filter`) with `BoundingBox.area` and `BoundingBox.intersectionOverUnion(with:)` (IoU), completely eliminating `torchvision.ops.nms` and OpenCV dependencies.
- **Seasonal ESD Time Series Anomaly Detection (`TimeSeriesAnomalyDetector`, `SwiftForecast`)**: Implemented native statistical anomaly detection (`TimeSeriesAnomalyDetector`, `TimeSeriesAnomaly`, `AnomalyDetectionResult`) based on Seasonal Hybrid ESD (S-ESD) and Median Absolute Deviation (MAD), fully resolving G-008 without `statsmodels`.
- **Out-of-Core Hash Join on Chunked DataFrames (`ChunkedDataFrame.join`, `SwiftDataFrame`)**: Added streaming relational `join(_:on:how:)` supporting inner, left, and outer join semantics without full dataset in-memory allocations.
- **95% Confidence Prediction Bounds (`ExponentialSmoothing`, `SwiftForecast`)**: Extended `ForecastResult` with analytical 95% uncertainty intervals (`lowerBound`, `upperBound`) computed via residual standard error expansion.
- **Unified `LLMModel` Conformance (`TransformerDecoder`, `SwiftLLM`)**: Conformed `TransformerDecoder` to the public `LLMModel` protocol for uniform streaming token generation across models.
- **Local Native LLM Reasoning Overload (`ReActAgent`, `SwiftAgent`)**: Added `run(query:model:options:)` overload executing autonomous ReAct agent reasoning loops directly on Apple Silicon without network latency or external APIs.
- **Lineage Audit Trail & Syntax Extensions (`SwiftAgentEvaluator`, `SwiftAgent`)**: Added support for parameter-labeled AST syntax (`filter(column:condition:)`, `select(columns:)`, `sample(n:)`, `head(n:)`, `tail(n:)`) and transformation lineage tracking.
- **100% DocC Public API Documentation**: Added rich DocC comments (`///`) to all new public structs, initializers, and properties across `SwiftForecast` and `SwiftVision`.

---

## [3.5.0] - 2026-09-01

### Added
- **Flat 1D Buffer Accelerate Vectorization (`SwiftPreprocessing`, `SwiftForecast`)**: Migrated scaler and Kalman filter matrices to contiguous 1D row-major buffers vectorized via `vDSP_vsubD`, `vDSP_vsdivD`, and `vDSP.sort`.
- **Swift 6 Actor-Isolated Database Drivers (`SwiftDatabase`)**: Migrated `SQLiteConnection`, `PostgreSQLConnection`, and `MySQLConnection` to `public actor` types for complete data-race freedom.
- **Exact Polynomial TreeSHAP (`SwiftExplain`)**: Implemented $O(T \cdot L \cdot D^2)$ exact Shapley value algorithm on Data-Oriented Design flat tree node buffers.
- **Spatial Indexing & Zero-Copy Clustering (`SwiftCluster`)**: Implemented `KDTree` spatial index reducing `DBSCAN` neighbor search to $O(N \log N)$ and added `VectorStore` zero-copy bounded heap search.
- **Nelder-Mead Simplex Optimizer (`SwiftForecast`)**: Added derivative-free simplex optimization for parameter estimation in exponential smoothing models.
- **Apple Accelerate Hardware YOLO Resizing (`SwiftVision`)**: Reimplemented `YOLOPreprocessor` using Apple Accelerate `vImageScale_PlanarF` with high-quality resampling.
- **Sequential AutoML Engine (`SwiftOptimize`)**: Added automated model selection with 3-fold cross-validation.
- **O(1) DataFrame & Schema Lookup (`SwiftDataFrame`)**: Added precomputed dictionary field maps for instantaneous column resolution.
- **Native SwiftUI 2D Charts (`SwiftVisualization`)**: Enhanced `SwiftSciChartView` with 2D Heatmaps, Scatter plots, and Histograms.

---

## [3.4.0] - 2026-08-25

### Added
- **Out-of-Core Data Engine & Parquet Engine (`SwiftDataFrame`)**: Introduced `ChunkedDataFrame` and `MemoryMappedReader` with built-in pure-Swift Apache Parquet reader and writer supporting Snappy decompression and Thrift Compact Protocol parsing.
- **On-Device LLM Primitives (`SwiftLLM`)**: Added GGUF and SafeTensors parsing, quantized linear layers (Q4/Q8), and constrained JSON grammar decoding.
- **Autonomous Reasoning Loops (`SwiftAgent`)**: Implemented `ReActAgent` multi-step reasoning trajectory (`Thought -> Action -> Observation`).

---

## [3.3.0] - 2026-08-21

### Added
- **Core ML `Pipeline` Serialization (`CoreMLExporter`, `SwiftML`)**: Added native binary protobuf export for composite pipelines (`exportBinaryPipelineClassifier` and `exportBinaryPipelineRegressor`, fields 200/201 in Apple `Model.proto`) enabling chaining of preprocessors (e.g. `StandardScaler`) with classifiers and regressors in a single Core ML artifact.
- **Modern `.mlpackage` Directory Bundle Exporter (`SwiftML`)**: Implemented `CoreMLExporter.writeMLPackage` and added default `writeMLPackage` conformance to `CoreMLExportable` protocol, exporting models as standard `.mlpackage` directory bundles with `Manifest.json`.
- **In-Memory `VectorStore` Index (`SwiftCluster`)**: Implemented high-throughput in-memory vector database (`VectorStore`, `VectorEntry`, `VectorSearchResult`) with SIMD Accelerate-optimized similarity metrics (`.cosineSimilarity`, `.dotProduct`, `.euclideanDistance`) and Top-K search.
- **Batch Database Ingestion (`DataFrame.toSQL`, `SwiftDatabase`)**: Added `toSQL(table:connection:mode:batchSize:)` on `DataFrame` for high-speed bulk ingestion into SQLite, PostgreSQL, and MySQL with `.append`, `.replace`, and `.failIfExists` modes and automatic schema inference.
- **Database TLS/SSL Security (`SSLMode`, `SwiftDatabase`)**: Added configurable `SSLMode` (`.disable`, `.prefer`, `.require`) with query string parsing (`?sslmode=require`, `?ssl=true`) for secure PostgreSQL and MySQL connections.
- **Local Dense Text Embedding Engine (`LocalEmbeddingEngine`, `SwiftNLP`)**: Implemented offline subword N-gram character hashing projection with Accelerate $L_2$ unit normalization producing 128-D/256-D dense embeddings directly compatible with `SwiftCluster.VectorStore`.
- **100% DocC Public API Coverage**: Maintained 100.00% public documentation coverage across all 1,356 API symbols.

---

## [3.2.0] - 2026-08-21

### Added
- **Native PostgreSQL & MySQL Wire Protocol Drivers (`SwiftDatabase`)**: Implemented pure-Swift network wire-protocol drivers (`PostgresWireClient` v3.0 protocol and `MySQLWireClient` Client/Server protocol) with zero third-party C dependencies, completely eliminating `DatabaseError.notImplemented`.
- **Deep Convolutional U-Net Architecture (`SwiftVision`)**: Implemented a real deep U-Net semantic segmentation network on Apple Silicon MLX (`UNetArchitecture`, `UNetDoubleConv`, `UNetDown`, `UNetUp`, `UNetOutConv`) replacing spatial heuristics with deep neural forward passes.
- **Binary Core ML NeuralNetwork Export (`CoreMLExporter`, `SwiftML`)**: Implemented native Core ML `NeuralNetwork` (field 500) Protobuf export with `InnerProduct` and activation layers (`ReLU`, `Sigmoid`, `Tanh`, `Linear`), adding `exportBinaryMLPClassifier` and `exportBinaryMLPRegressor` along with `CoreMLExportable` conformance for `MLPClassifier` and `MLPRegressor`.
- **Binary Standard Scaler Export (`CoreMLExporter`, `SwiftML`)**: Added `exportBinaryStandardScaler` and `writeStandardScaler` generating valid `Scaler` message protobuf binary `.mlmodel` artifacts (v4 specification).
- **Codable Naive Bayes (`SwiftNLP`)**: Added `Codable` conformance to `MultinomialNaiveBayes` and `ComplementNaiveBayes` for JSON/binary persistence in downstream pipelines.
- **100% DocC Public API Coverage**: Reached 100.00% verified DocC documentation coverage across all 14 modules (1,320 symbols) enforced via automated CI pipeline.
- **Expanded Test Suite (380+ Unit Tests)**: Added comprehensive test suites across `SwiftVision` (`YOLOComponentTests`, `ONNXWeightReaderTests`, `UNetArchitectureTests`), `SwiftNLP` (`NGramHashingTests`, `DataFrameNLPExtensionTests`), `SwiftStats` (`StatResultsTests`), `SwiftDatabase` (`SwiftDatabaseTests`), and `SwiftDataFrame` (`TypedColumnCoverageTests`).
- **4 Ecosystem Showcase Repositories Published**: Published dedicated standalone showcase projects solving real-world applications on GitHub:
  - [`EnergyGridForecaster`](https://github.com/Nodibell/EnergyGridForecaster): Smart grid load forecasting (Holt-Winters) + anomaly detection (Isolation Forest).
  - [`CreditRiskScoring-MLOps`](https://github.com/Nodibell/CreditRiskScoring-MLOps): Borrower risk assessment + binary Core ML ANE export.
  - [`SwiftDataAnalyst-Agent`](https://github.com/Nodibell/SwiftDataAnalyst-Agent): Autonomous data analytics AI agent with sandboxed DSL execution.
  - [`SingleCellClustering`](https://github.com/Nodibell/SingleCellClustering): Transcriptomic scRNA-seq PCA dimensionality reduction and KMeans/DBSCAN clustering.

### Fixed
- **LAPACK Dimension Bounding (`RandomizedSVD`, `SwiftCluster`)**: Bounded sketch size $l = \min(k + p, \min(M, N))$, eliminating illegal parameter errors in LAPACK `dorgqr_` Householder reflector extraction on small or rectangular matrices.
- **Ecosystem Build Synchronization (`UkrainianNewsClassification`)**: Fixed model pipeline serialization compilation error by ensuring model structures conform to `Codable`.
- **Dependency Graph Cleanup (`Package.swift`)**: Removed unused top-level `flatbuffers` dependency declaration, resolving SPM compiler warnings.
- **Hardware Router (`SwiftPreprocessing`)**: Finalized hardware routing documentation and removed placeholder markers for Apple Neural Engine execution.

---

## [3.1.0] - 2026-08-19

### Added
- **Binary Core ML Exporter (`CoreMLExporter`, `SwiftML`)**: Implemented native Protocol Buffer wire-format serializers conforming to Apple's `Model.proto` specification (v4), outputting loadable binary `.mlmodel` files directly (G-001 full resolution):
  - `exportBinaryLinearModel` / `writeLinearModel` for `LinearRegression` (`GLMRegressor`).
  - `exportBinaryLogisticModel` / `writeLogisticModel` for `LogisticRegression` (`GLMClassifier` with logit transform).
  - `exportBinaryDecisionTreeClassifier` / `writeDecisionTreeClassifier` for `DecisionTreeClassifier` (`TreeEnsembleClassifier`).
  - `exportBinaryDecisionTreeRegressor` / `writeDecisionTreeRegressor` for `DecisionTreeRegressor` (`TreeEnsembleRegressor`).
  - `exportBinaryRandomForestClassifier` / `writeRandomForestClassifier` for `RandomForestClassifier` (`TreeEnsembleClassifier`, multi-tree).
  - `exportBinaryRandomForestRegressor` / `writeRandomForestRegressor` for `RandomForestRegressor` (`TreeEnsembleRegressor`, multi-tree).
- **`CoreMLExportable` Protocol (`SwiftML`)**: Universal asynchronous protocol for fitted estimators providing `exportCoreML(featureNames:outputName:)` and `writeCoreML(to:featureNames:outputName:)`.
- **Shared `ProtobufWriter` (`SwiftML`)**: Reusable zero-dependency protobuf binary wire-format encoder supporting packed repeated fields.
- **`SwiftMLError.exportFailed` (`SwiftDataFrame`)**: Unified error case for Core ML / ONNX serialization and I/O write failures.
- **MLOps DocC Guide (`SwiftML`)**: Comprehensive guide on exporting models to Core ML and ONNX (`MLOpsExport.md`).

### Deprecated
- `CoreMLExporter.exportLinearModel(...)` JSON specification method in favor of `exportBinaryLinearModel` / `CoreMLExportable.exportCoreML()`.

---

## [3.0.1] - 2026-08-12

### Added
- **`MySQLConnection` stub (`SwiftDatabase`)**: Typed MySQL connection class that throws `DatabaseError.notImplemented` until a native driver is integrated (G-003).
- **SwiftAgent cleaning commands (`SwiftAgent`)**: Added `rename`, `dropnulls`, `fillnulls`, and `groupby` DSL commands mapped to existing `SwiftDataFrame` APIs (G-002).

### Changed
- **Driver documentation honesty (`SwiftDatabase`)**: Updated `.docc` guides to distinguish implemented SQLite from PostgreSQL/MySQL stubs (G-003).
- **`CoreMLExporter` documentation (`SwiftML`)**: Module doc now reflects JSON-only linear export scope; tree, forest, logistic, and binary `.mlmodel` export remain unimplemented (G-001).

### Fixed
- **FlatBuffers resolution pin (`SwiftDataFrame` dependency graph)**: Pinned `FlatBuffers` to `exact: "25.2.10"` so downstream consumers resolve a build-safe version with `arrow-swift` (G-004).

---

## [3.0.0] - 2026-08-11

### Added
- **Actor-based Naive Bayes Classifiers (`SwiftNLP`)**: Added `NaiveBayesClassifier` and `ComplementNaiveBayesClassifier` actors conforming to `ClassifierEstimator`, bringing `SwiftNLP` classifiers under the unified `SwiftML` estimator protocol hierarchy.
- **Shared Numeric Primitives (`SwiftML`)**: Added `sigmoid(_:)` with numerical overflow clamping protection and `Array.argmax()` in `Sources/SwiftML/Core/Numerics.swift`.

### Changed / Refactored
- **Error Type Consolidation (`SwiftMLError`)**: Consolidated `MLError`, `DataFrameError`, and `SwiftSciError` into `SwiftMLError`. Deprecated legacy aliases with `@available(*, deprecated, renamed: "SwiftMLError")`.
- **Tier B Concurrency Governance (`SwiftPreprocessing`)**: Migrated all 12 preprocessing transformers (`VarianceThreshold`, `SelectKBest`, `RecursiveFeatureElimination`, `FrequencyEncoder`, `Imputer`, `KBinsDiscretizer`, `KNNImputer`, `MissingValueIndicator`, `Normalizer`, `PolynomialFeatures`, `PowerTransformer`, `TargetEncoder`) to `public struct ...: PreprocessingTransformer, Sendable`.
- **`DecisionTree` Protocol Signature Consistency (`SwiftML`)**: Added explicit `async` to `DecisionTreeClassifier` and `DecisionTreeRegressor` fit/predict signatures.
- **Scoped `predictProbability1D` (`SwiftML`)**: Scoped internal method to `binaryPositiveClassProbability`.
- **`SwiftForecast` Refactoring**: Replaced manual reduction loops with `Stats.mean`.

### Deprecated
- Struct originals `MultinomialNaiveBayes` and `ComplementNaiveBayes` in `SwiftNLP` in favor of actor-based `NaiveBayesClassifier` and `ComplementNaiveBayesClassifier`.
- `MLError` and `DataFrameError` typealiases in favor of `SwiftMLError`.

---

## [2.8.2] - 2026-08-11

### Added
- **`KoopmanOperator` (`SwiftForecast`)**: Infinite-dimensional linear operator forecasting for nonlinear dynamical systems via Extended Dynamic Mode Decomposition (EDMD). Supports `ObservableDictionary` (Polynomial, Radial Basis Functions / RBF, Fourier trigonometric, identity, and combined dictionaries), Hankel time-delay embedding, multi-step state trajectory prediction, and spectral stability analysis via LAPACK `dgeev` eigenvalues decomposition.

---

## [2.8.1] - 2026-08-10


### Added
- **Real YOLOv8 Object Detection Inference (`SwiftVision`)**: Implemented `YOLOBackbone` (CSPDarknet with `ConvBlock`, `BottleneckBlock`, `C2fBlock`, `SPPFBlock`), `YOLONeck` (PANet feature pyramid), `YOLOHead` (anchor-free decoupled classification and Distribution Focal Loss / DFL regression branches over 8,400 cells), and `YOLOPreprocessor` (640x640 letterbox).
- **ONNX Binary Protobuf Weight Reader (`SwiftVision` & `SwiftML`)**: `ONNXWeightReader` parses `.onnx` binary initializers directly into `[String: MLXArray]`, mapped via `YOLOWeightLoader`.
- **`RandomForest` Progress Callbacks (`SwiftML`)**: Added `onProgress: (@Sendable (Int, Int) -> Void)?` support to `RandomForestClassifier.fit()` and `RandomForestRegressor.fit()`.
- **`VisionBenchmarks` (`SwiftSciBenchmarks`)**: Added real GPU YOLOv8 and UNet inference speed benchmarks.

### Fixed
- **`MultinomialNaiveBayes` Prediction Protection (`SwiftNLP`)**: Added fallback handling preventing empty predictions on single-sample inputs.

---

## [2.8.0] - 2026-08-09

### Added
- **`LinearSVC` & `LinearSVCOneVsRest` (`SwiftML`)**: L2-regularized Hinge-loss Support Vector Classifier with dual CPU and Apple Silicon Metal GPU backends via `mlx-swift`. `LinearSVCOneVsRest` wraps binary `LinearSVC` into a parallel One-Vs-Rest multi-class strategy.
- **`DataFrame.unique` / `AnyColumn.unique` / `TypedColumn.unique` (`SwiftDataFrame`)**: Deduplication API preserving first-occurrence row order across all column types.
- **Binary ONNX `TensorProto` Initializers (`SwiftML`)**: `ONNXExporter.exportBinaryONNX` now embeds `TensorProto` weight and bias initializers, producing standard binary `.onnx` files compatible with `onnxruntime`.

### Fixed
- **`RandomizedSearchCV` Seeded Sampling (`SwiftOptimize`)**: Replaced non-deterministic `Array.randomElement()` with `SeededRandom`-based sampling in `searchGeneric`, ensuring reproducible hyperparameter search results.
- **`LogisticRegression` CPU–GPU Sync (`SwiftML`)**: Eliminated redundant CPU↔GPU synchronization barriers during training forward/backward passes, reducing per-epoch overhead.
- **`SurvivalAnalysisTests` Timeline Points (`SwiftStats`)**: Fixed incorrect expected timeline point count in `KaplanMeier` test assertions.

---

## [2.7.0] - 2026-08-07

### Refactored & Consolidated (Architecture & Concurrency)
- **`SwiftPreprocessing` Value Semantics**: Refactored `MinMaxScaler`, `StandardScaler`, and `RobustScaler` from `final class: @unchecked Sendable` to `struct: Sendable`. Updated `PreprocessingTransformer` protocol with `mutating func fit(_ data:)`, achieving strict Tier B value-semantics data-race freedom.
- **Container Pipeline Element Mutation (`SwiftPreprocessing` & `SwiftML`)**: Fixed `Pipeline`, `ColumnTransformer`, `ClassificationPipeline`, and `RegressionPipeline` to mutate transformers directly by array index during `fit()`, ensuring fitted state persists in `steps` and `routes` for subsequent `transform()` / `predict()` calls on new data.
- **`ExponentialSmoothing` Grid-Search Error Propagation (`SwiftForecast`)**: Eliminated silent `catch { continue }` swallowing in parameter optimization across all 3 method branches (`.simple`, `.double`, `.holtWinters`). Now tracks candidate errors and throws `ForecastError.trainingFailed` if all grid search candidates fail.
- **`TypedColumn` Type-Safe Downcasting (`SwiftDataFrame`)**: Replaced all 11 instances of forced dynamic downcasting (`as!`) with safe conditional unwrapping (`as?`) and generic fallback loops (0 `as!` in file).
- **Concurrency Decision Matrix (`CONTRIBUTING.md`)**: Formalized Concurrency Tiers (A: `actor`, B: `struct`, C: `final class @unchecked Sendable`) and `Estimator` vs `PreprocessingTransformer` design guidelines.
- **DocC CI Gate (`.github/workflows/ci.yml`)**: Integrated `docc-check` step (`swift package generate-documentation --warnings-as-errors`) in GitHub Actions CI.

### Added
- **`WordNet` Semantic Engine (`SwiftNLP`)**: Added native WordNet synset lookup (`synsets(for:)`), hypernym/hyponym tree traversal (`hypernyms(of:)`, `hyponyms(of:)`), and shortest path / Wu-Palmer concept similarity metrics (`pathSimilarity`, `wupSimilarity`).
- **Binary ONNX Protobuf Exporter (`SwiftML`)**: Added `ONNXExporter.exportBinaryONNX` constructing binary ONNX `ModelProto` wire format bytes for `.onnx` model deployment.

---

## [2.6.2] - 2026-08-02

### Added & Verified
- **100% Authentic DocC Public API Documentation Coverage**: Completed rich Markdown DocC annotations (`///`) for all 1,176 public/open symbols across all 14 targets, including `SwiftVisualization`, `SwiftNLP`, `SwiftOptimize`, `SwiftForecast`, `SwiftLLM`, `SwiftDataFrame`, `SwiftML`, `SwiftStats`, etc.
- **Automated CI DocC Coverage Enforcement**: Added `scripts/verify_doc_coverage.py` to parse public/open Swift declarations during CI runs and fail builds if documentation coverage drops below 100.00%.
- **DocC Badge Updated**: Updated documentation badge in `README.md` and `docs/index.html` to **100% DocC Coverage**.

---

## [2.6.1] - 2026-08-02

### Fixed & Accelerated
- **Zero-Allocation Buffer Gather (`SwiftDataFrame`)**: Rewrote `vGather` and generic `gathered(at:)` in `TypedColumn` to use direct C-pointer `UnsafeBufferPointer` memory indexing, eliminating intermediate 100k element `compactMap` heap array allocations during row filtering.
- **`FilterOp` Branch Coverage (`SwiftDataFrame`)**: Added full branch coverage tests for all `FilterOp` sugar cases (`.greaterThan`, `.lessThan`, `.equals`, `.notEquals`, etc.) and fallback scalar mask paths.
- **Codecov CI Configuration**: Added `Tests/**` to `.codecov.yml` ignore list to isolate product code coverage metrics.

---

## [2.6.0] - 2026-08-02

### Added & Accelerated
- **`DataFrame.filterFast` (`SwiftDataFrame`)**: SIMD vectorised single-column predicate evaluation operating directly on contiguous buffers via `SIMD4<Double>` / `SIMD4<Int64>` bitmasks (`vDSP_vcmprsD` / `vDSP_vthresDp`), eliminating per-row closure allocations.
- **Radix Primitive Sort (`SwiftDataFrame`)**: Accelerate `vDSP_vsortD` fast path in `sortIndicesPrimitiveFast` for Double columns.
- **Randomized SVD & Fast PCA (`SwiftCluster`)**: Halko et al. (2011) $O(MNk)$ `RandomizedSVD` implementation (`RandomizedSVD.compute`) and `SVDSolver` strategy enum (`.auto`, `.randomized`, `.full`) in `PCA`.
- **MLX Compute Graph Compilation (`SwiftLLM`)**: Sequence-length bucketed (16, 32, 64, 128, 256) `MLX.compile` forward pass caching in `TransformerDecoder`, amortising Metal GPU graph compilation cost across autoregressive steps.

---

## [2.5.0] - 2026-08-01

### Added
- **`FeatherReader` & `FeatherWriter` (`SwiftDataFrame`)**: High-performance Feather / Arrow IPC File and Data buffer serialization (`init(feather:)`, `readFeather(from:)`, `writeFeather(to:)`).
- **`LazyDataFrame` (`SwiftDataFrame`)**: Deferred execution pipeline with predicate pushdown and filter merging optimization (`DataFrame.lazy()`, `.filter()`, `.select()`, `.collect()`).
- **`MultiOutputRegressor` & `MultiLabelClassifier` (`SwiftML`)**: Parallel multi-target regression and multi-label binary classification actors.
- **Generalized `RandomizedSearchCV` (`SwiftOptimize`)**: Generalized hyperparameter search for generic estimator factories via `searchGeneric`.
- **`ETSModel` & `PiecewiseTrendDecomposition` (`SwiftForecast`)**: Error-Trend-Seasonal state space model with `autoFit` AICc selection and Prophet-style piecewise linear/logistic trend decomposition.
- **`KVCache` & `generateStream` (`SwiftLLM`)**: Key-Value tensor cache for autoregressive inference and `AsyncThrowingStream` streaming output.
- **`SwiftSciChartView` (`SwiftVisualization`)**: Native SwiftUI `Canvas` charting component for line, bar, and heatmap visualization.
- **`swiftsci` CLI (`SwiftSciCLI`)**: Command-line interface tool providing dataset summaries, CSV/Feather format conversions, and model export inspection.

---

## [2.3.1] - 2026-07-30

### Fixed & Refactored
- **`PostgreSQLConnection` (`SwiftDatabase`)**: Resolved critical silent fallback where PostgreSQL queries executed against a temporary local SQLite database. `PostgreSQLConnection.executeQuery(_:)` now throws `DatabaseError.notImplemented` with a clear explanation that `libpq` integration is required for native PostgreSQL wire protocol connections.
- **`YOLOv8Detector` & `UNetSegmentationModel` (`SwiftVision`)**: Updated DocC documentation to explicitly state their heuristic adaptive spatial placeholder scope (simulating NMS and grid predictions without neural network weights), guiding users to `CoreMLExporter`/`ONNXExporter` for deep learning models.
- **`Package.swift`**: Added explicit `linkerSettings: [.linkedFramework("Accelerate")]` to `SwiftML` target for robust LAPACK `dgels_` linking across all build environments.
- **`ExponentialSmoothing` (`SwiftForecast`)**: Cleaned up empty `catch {}` blocks in grid search routines, replacing with explicit `catch { continue }`.

---

## [2.2.0] - 2026-07-29

### Fixed
- **`toFeatureMatrix`**: Bool `nil` values now correctly map to `Double.nan` instead of `0.0`, preventing silent data corruption in ML pipelines.
- **`withRollingMean`, `withRollingStd`, `withEWMA`**: `nil` values are now propagated correctly instead of being silently replaced with `0.0`.
- **`withEWMA`**: Replaced `precondition` with a throwing `DataFrameError` for invalid `alpha` values — prevents crashes in production.
- **`labelEncode`**: Now accepts `Int64` and `Double` columns in addition to `String`, with a clear error message on unsupported types.

### Added
- **`DataFrame.mapColumn(_:as:transform:)`**: Functional column transformation.
- **`DataFrameRow` typed subscripts**: `.double(_:)`, `.string(_:)`, `.int(_:)` for ergonomic multi-column filtering.
- **`GroupedDataFrame.transform(_:)`**: Group-aware aggregation that preserves original DataFrame row count (analogous to pandas `.transform()`).
- **`HardwareRouter` expansion**: Added hardware routing rules for `DecisionTree`, `RandomForest`, `GradientBoostedTrees`, `MLP`, `IsolationForest`.

### Changed
- **`MLPClassifier` / `MLPRegressor`**: Weights now stored as flat `LayerWeights` (`[Double]` row-major buffer); forward pass uses `cblas_dgemm` via Accelerate BLAS. `solver: .adam` now implements true Adam with $\beta_1, \beta_2, \epsilon$ parameters and bias-corrected moment estimates. Integrated `HardwareRouter` device resolution (`requestedDevice` / `resolvedDevice`).
- **`LinearRegression` CPU backend**: Replaced gradient descent with exact OLS via LAPACK `dgels_` — analytical 1-pass solution with fallback to GD.
- **`Stats.median`**: Now uses Accelerate `vDSP.sort` instead of Swift `.sorted()`, and added `Float` overload.
- **`Stats.norm(.l1)`**: Now uses Accelerate BLAS `cblas_dasum` instead of `.reduce`.
- **`DecisionTree` pre-sorting**: Added `createPresortedIndices(X:)` and $O(N)$ filtering in `bestSplit` to avoid $O(N \log N)$ sorting at every node in `DecisionTree`, `RandomForest`, and `GradientBoosting`.

---

## [2.1.0] - 2026-07-24

### Added
- **Core API Freeze & Governance**: Formalized public protocols (`AnyColumn`, `SupportedType`, `Estimator`, `Transformer`, `Classifier`, `Regressor`, `MetricEvaluator`), added `@available(*, deprecated, message: "...")` warnings for older v1.x unversioned APIs, and guaranteed Swift 6 `Sendable` strict concurrency compliance.
- **Unsupervised Learning & Clustering Metrics (`SwiftCluster`)**: Added `SilhouetteScore.swift` (Cohesion/Separation score with vDSP acceleration), `ClusteringMetrics.swift` (`inertia`, `calinskiHarabaszIndex`, `daviesBouldinIndex`, `contaminationRatio`, `adjustedRandIndex`), and DataFrame extensions (`computeSilhouetteScore`, `computeClusteringMetrics`).
- **Supervised Evaluation Metrics (`SwiftOptimize`)**: Extended `Metrics.swift` with `fBetaScore`, `prAUC` (Area under PR curve), `adjustedR2Score`, `mape` (Mean Absolute Percentage Error), and `explainedVarianceScore`.
- **Advanced Cross-Validation Folds (`SwiftOptimize`)**: Added `StratifiedKFold` (class ratio preserving), `TimeSeriesSplit` (expanding-window time-series split), and `GroupKFold` (group-isolated fold generator).
- **Time Series Features (`SwiftPreprocessing`)**: Added `withRollingMean`, `withRollingStd`, and `withEWMA` (Exponentially Weighted Moving Average) methods to `DataFrame`.
- **Probability Calibration (`SwiftML`)**: Added `PlattScaling` (sigmoid logit calibration) and `IsotonicRegression` (PAVA non-parametric calibration).
- **Survival Analysis (`SwiftStats`)**: Added `KaplanMeier` survival estimator and `CoxProportionalHazards` semi-parametric regression model.
- **MLOps Exporters (`SwiftML`)**: Added `CoreMLExporter` (.mlmodel bundle exporter) and `ONNXExporter` (ONNX model graph builder).
- **Automatic CSV Header Deduplication (`SwiftDataFrame`)**: Added `CSVReader.deduplicateHeaders` to automatically resolve duplicate or blank CSV column headers into unique column names (`col_1`, `col_2`, `col_N`) without throwing column collision errors.
- **SPI Platform Compatibility**: Updated `.spi.yml` with explicit `platform_compatibility` for macOS, iOS, and visionOS.


---

## [2.0.0] - 2026-07-23 (Official Stable Release 🚀)


### Added
- **Direct Remote Dataset Loading (`SwiftDataFrame`)**: `DataFrame.readURL(_ url: URL)` and `DataFrame(remoteURL: URL)` for streaming and parsing remote CSV/JSON datasets directly into zero-copy DataFrames over HTTP/HTTPS.
- **Ukrainian News NLP Benchmark (`FIdo-AI/ua-news`)**: Added `19_UkrainianNewsClassification.swift` tutorial demonstrating Ukrainian text normalization, TF-IDF vectorization, and multi-class classification (`OneVsRestClassifier`). Added Ukrainian NLP parity requirements spec to `implementation_plan_20.md`.
- **LLM Architecture & Sampling Tutorial (`SwiftLLM`)**: Fully populated `13_LLM.swift` with `BPETokenizer`, `TransformerDecoder` forward pass, `Sampler` (greedy argmax & top-K temperature sampling), and zero-copy `GGUFParser` / `SafeTensorsParser` demonstrations.
- **Tutorial Suite Expansion (`SwiftAnalyticsDemo`)**: Added interactive tutorials 14-19 covering Computer Vision (`SwiftVision`), Relational Database Connectors (`SwiftDatabase`), Execution Sandbox (`SwiftAgent`), AutoML & Explainability (`SwiftExplain`), and Versioning & Diffs (`SwiftDataFrame`).

---

## [1.7.0] - 2026-07-23

### Added
- **`TargetEncoder` (`SwiftPreprocessing`)**: Bayesian target encoding with smoothing parameter to prevent data leakage. Conforms to `PreprocessingTransformer`.
- **`FrequencyEncoder` (`SwiftPreprocessing`)**: Category frequency ratio encoder with normalized output. Conforms to `PreprocessingTransformer`.
- **`KNNImputer` (`SwiftPreprocessing`)**: Weighted k-nearest-neighbours imputation using Euclidean distance on non-missing features. Conforms to `PreprocessingTransformer`.
- **`SwiftVisualization` module**: New module with interactive HTML chart exporters powered by embedded Plotly.js: `plotCorrelationHeatmap`, `plotROCCurve`, `plotFeatureImportances`, `plotConfusionMatrix`.
- **Full DocC Static Site**: Generated and deployed unified DocC documentation for all 11 modules to GitHub Pages (`--transform-for-static-hosting`). Custom landing page at `https://nodibell.github.io/SwiftSci/`.

### Performance
- **KMeans 13.8× speedup**: Replaced `vDSP_distancesq` with manually unrolled `distanceSquared` for short vectors and switched to GCD chunking (512 items/chunk), reducing context-switch overhead.
- **CSV Read 1.7× speedup**: Added 1 000-row sampling heuristic for column type inference, avoiding full-file scan on large CSVs.
- **LLM Forward Pass restored**: Resolved MLX device scheduling regression; forward pass latency returned to baseline.

### 📊 Benchmark Performance Summary (v1.7.0 vs Python)
| Benchmark Test | Swift (ms) | Python (ms) | Speedup | Winner |
| :--- | :---: | :---: | :---: | :---: |
| **ARIMA(1,1,1) Fit** (50k pts) | 2.36 ms | 201.62 ms | 85.4× | 🟢 Swift |
| **Holt-Winters Fit** (50k pts, period=12) | 6.72 ms | 133.76 ms | 19.9× | 🟢 Swift |
| **KernelSHAP Explain** (5 feats, 100 coalitions) | 0.084 ms | 0.426 ms | 5.1× | 🟢 Swift |
| **Random Forest Fit** (1k×4, 50 trees) | 4.84 ms | 24.03 ms | 5.0× | 🟢 Swift |
| **KMeans fit** (10k×4, 3 clusters) | 30.87 ms | 11.87 ms | 0.38× | 🔴 Python |
| **CSV Read** (100k rows, 5 cols) | 98.39 ms | 18.05 ms | 0.18× | 🔴 Python |
| **Kalman Filter 1D** (10k obs) | 64.52 ms | 80.45 ms | 1.25× | 🟢 Swift |

* **CI Status**: **PASSED** ✅ (*0 regressions detected*).

---

## [1.6.1] - 2026-07-23

### Fixed
- **`DataFrame.debugPrint()` non-throwing**: Removed spurious `try` call-sites across Demo tutorials (`HousePriceRegression`, `CustomerSegmentationAnalysis`, `StockTimeSeriesAnalysis`).
- **Unused `trueLabels` warning**: Replaced with `_` in `CustomerSegmentationAnalysis`.
- **CI workflow cleanup**: Streamlined `ci.yml` steps; removed redundant resolve step.

---

## [1.6.0] - 2026-07-22

### Added
- **`DataFrame.toFeatureMatrix(_:)` / `toTargetVector(_:)`**: Direct ML extraction helpers that convert named columns into `[[Double]]` feature matrix and `[Double]` target vector without manual column iteration.
- **`columnTypeOverrides` (`CSVReadOptions`)**: Allows callers to override inferred column types at read time (e.g. force `Int64` for boolean-encoded columns).
- **`StopWords` & `TextNormalizer` (`SwiftNLP`)**: English stop-word filter and Unicode NFKC text normalization pipeline.
- **Dataset Generators (`SwiftML`)**: Added `makeClusters` and `makeCircles` to `DatasetUtilities` for unsupervised learning demos.
- **SPM dependency cleanup**: Removed unused `SwiftPrivacy` target; pruned transitive `Package.swift` dependencies.
- **DataFrame ↔ ML extensions**: Added `fit(_ df:features:target:)` and `predict(_ df:features:)` convenience overloads on `LinearRegression`, `LogisticRegression`, `RandomForestClassifier`, `RandomForestRegressor`, `GradientBoostedTreesRegressor`.

### 📊 Benchmark Performance Summary (v1.6.0 vs Python)
| Benchmark Test | Swift (ms) | Python (ms) | Speedup | Winner |
| :--- | :---: | :---: | :---: | :---: |
| **ARIMA(1,1,1) Fit** (50k pts) | 2.24 ms | 201.62 ms | 90.0× | 🟢 Swift |
| **Holt-Winters Fit** (50k pts, period=12) | 6.65 ms | 133.76 ms | 20.1× | 🟢 Swift |
| **Random Forest Fit** (1k×4, 50 trees) | 4.82 ms | 24.03 ms | 4.99× | 🟢 Swift |
| **CSV Read** (100k rows, 5 cols) | 144.9 ms | 18.05 ms | 0.12× | 🔴 Python |
| **KMeans fit** (10k×4, 3 clusters) | 413.4 ms | 11.87 ms | 0.03× | 🔴 Python |

* **CI Status**: **PASSED** ✅ (*0 regressions detected*).

---

## [1.5.0] - 2026-07-22

### Added
- **Column-Parallel CSV Reader (`SwiftDataFrame`)**: Redesigned `CSVReader` to construct typed columns in parallel using `withTaskGroup`, reducing wall-clock parse time on multi-core hardware.
- **`DataFrame.join` hash joins (`SwiftDataFrame`)**: Implemented inner, left, right, and full-outer hash joins (`join(_:on:how:)`).
- **`DataFrame.pivot` / `melt` (`SwiftDataFrame`)**: Wide ↔ long matrix reshaping operators.
- **`MLPClassifier` / `MLPRegressor` (`SwiftML`)**: Multi-Layer Perceptron estimators with configurable hidden layers, learning rate, and `maxIter`. CPU gradient descent via Accelerate `cblas_dgemm`.
- **Bitmap-free filtering (`SwiftDataFrame`)**: Replaced boolean bitmask filter with `filteredIndices` producing an `[Int]` index array; downstream `gathered(at:)` uses vectorized `vDSP_vgathr` gather.
- **DocC catalog articles & landing page**: Added `SwiftSci.docc` catalog with hand-written Getting Started, Architecture, and Performance articles.

### 📊 Benchmark Performance Summary (v1.5.0 vs Python)
| Benchmark Test | Swift (ms) | Python (ms) | Speedup | Winner |
| :--- | :---: | :---: | :---: | :---: |
| **ARIMA(1,1,1) Fit** (50k pts) | 2.32 ms | 201.62 ms | 86.9× | 🟢 Swift |
| **Holt-Winters Fit** (50k pts, period=12) | 6.71 ms | 133.76 ms | 19.9× | 🟢 Swift |
| **Random Forest Fit** (1k×4, 50 trees) | 4.56 ms | 24.03 ms | 5.27× | 🟢 Swift |
| **CSV Stream Read** (chunk=10k) | 161.5 ms | 20.36 ms | 0.13× | 🔴 Python |

* **CI Status**: **PASSED** ✅ (*0 regressions detected*).

---

## [1.4.0] - 2026-07-22

### Added
- **`SystemsCSVParser` (`SwiftDataFrame`)**: High-performance zero-copy memory-mapped RFC 4180 DFA byte parser (`SystemsCSVParser`), speeding up CSV ingestion by ~10× on large datasets.
- **Vectorized Byte Parsers (`SwiftDataFrame`)**: Added zero-allocation ASCII parsers (`VectorizedByteParsers`) for fast `Double`, `Int`, and string decoding from unmanaged byte buffers.
- **vDSP Reductions (`SwiftDataFrame`)**: Accelerated `TypedColumn<Double>` `mean()`, `variance()`, and `stdDev()` using Apple Accelerate `vDSP` reductions.
- **DataFrame Index Filtering & Argsort (`SwiftDataFrame`)**: Added `filterRows(by:)` index-based boolean mask filtering and `argsort()` column index sorting.
- **Recursive Feature Elimination RFE (`SwiftPreprocessing`)**: Added `RecursiveFeatureElimination` (RFE) for iterative feature selection based on estimator feature importances.
- **Feature Importances & Model Persistence (`SwiftML`)**: Added Gini `featureImportances` property to `DecisionTreeClassifier`, `DecisionTreeRegressor`, `RandomForestClassifier`, `RandomForestRegressor`, and added `Codable` serialization (`save(to:)` / `load(from:)`) across classical estimators.
- **NLP Text Tokenizers & Feature Extraction (`SwiftNLP`)**: Added `NGramTokenizer` (word & char n-grams) and `HashingVectorizer` (MurmurHash3 memory-bounded token hashing).
- **Time Series Windowing (`SwiftForecast`)**: Added `ExpandingWindow` feature transformer for cumulative time-series feature generation.
- **Swift DocC Integration & Multi-Module Site**: Integrated `swift-docc-plugin` (`v1.5.0`) in `Package.swift` and deployed unified 10-module static web documentation to GitHub Pages with `.nojekyll` and route auto-redirects.

### Fixed & Refactored
- **GradientBoostedTrees Bounds Check (`SwiftML`)**: Uncommented and enforced bounds checking in `GradientBoostedTreesRegressor`.
- **Seeded Random Number Generators (`SwiftPreprocessing`)**: Fixed deterministic seeding in `SMOTE` and `RandomUndersampler` using `LCG`.
- **SelectKBest ANOVA Scoring (`SwiftPreprocessing`)**: Fixed ANOVA F-statistic calculation in `SelectKBest` and added explicit `SwiftStats` dependency to `SwiftPreprocessing` target.
- **CalibratedClassifier Actor Concurrency (`SwiftML`)**: Converted `CalibratedClassifier` to `actor` to guarantee thread safety under Swift 6 strict concurrency rules.
- **Wired Memory Scaling (`SwiftPreprocessing`)**: Dynamically scaled `WiredMemoryManager` default limits using `ProcessInfo.processInfo.activeProcessorCount`.
- **GGUF Alignment Fix (`SwiftLLM`)**: Added `loadUnaligned` in `GGUFParser` to prevent alignment fault crashes on unaligned byte buffers.

### 📊 Benchmark Performance Summary (v1.4.0 vs Python)
| Benchmark Test | Swift (ms) | Python (ms) | Speedup | Winner |
| :--- | :---: | :---: | :---: | :---: |
| **ARIMA(1,1,1) Fit** (50k pts) | 2.228 ms | 206.414 ms | 92.66x | 🟢 Swift |
| **ARIMA(1,1,1) Forecast** (horizon=24) | 2.297 ms | 209.709 ms | 91.28x | 🟢 Swift |
| **Holt-Winters Fit** (50k pts, period=12) | 6.823 ms | 138.947 ms | 20.37x | 🟢 Swift |
| **Random Forest Fit** (1k×4, 50 trees) | 4.580 ms | 24.217 ms | 5.29x | 🟢 Swift |
| **KernelSHAP Explain** (5 feats, 100 coalitions) | 0.148 ms | 0.452 ms | 3.05x | 🟢 Swift |
| **Kalman Filter 1D** (10k obs) | 56.508 ms | 84.692 ms | 1.50x | 🟢 Swift |
| **Mean** (vDSP, 1M elements) | 0.083 ms | 0.119 ms | 1.44x | 🟢 Swift |

* **CI Status**: **PASSED** ✅ (*0 regressions detected*).

---

## [1.3.0] - 2026-07-22

### Added
- **Estimator Pipelines (`SwiftML`)**: Introduced `ClassificationPipeline` and `RegressionPipeline` for chaining preprocessing transformers (`PreprocessingTransformer`) directly into final estimators without data leakage.
- **ColumnTransformer (`SwiftPreprocessing`)**: Introduced `ColumnTransformer` for routing independent column index subsets to separate preprocessing transformers and concatenating transformed outputs.
- **Outlier Detection (`SwiftCluster`)**: Implemented `IsolationForest` (random partition isolation trees) and `LocalOutlierFactor` (LOF kNN density estimation) anomaly detection models.
- **Imbalanced Learning (`SwiftPreprocessing`)**: Added `SMOTE` over-sampling technique using kNN interpolation and `RandomUndersampler` for majority class sub-sampling.
- **RandomizedSearchCV (`SwiftOptimize`)**: Added parallel randomized hyperparameter search across parameter distributions integrated with `KFold` cross-validation.
- **Probability Calibration (`SwiftML`)**: Added `CalibratedClassifier` applying Platt scaling logistic calibration over raw base classifier outputs.
- **Class Probabilities & Extended Metrics (`SwiftML` & `SwiftOptimize`)**: Added 2D matrix class probability requirement `predictProbability(features:)` to `ClassifierEstimator` protocol, and added `balancedAccuracy`, `matthewsCorrelationCoefficient` (MCC), `cohenKappa`, `logLoss`, `brierScore`, `rocCurve`, `rocAUC`, and `prCurve` to `Metrics.swift`.
- **Feature Selection & Engineering (`SwiftPreprocessing`)**: Added `VarianceThreshold`, `SelectKBest`, `InteractionFeatures`, and `DateFeatures`.
- **Time Series Transformers (`SwiftForecast`)**: Added `LagTransformer` and `RollingWindow` for constructing lagged feature matrices and rolling window statistics.
- **Text Vectorizer & Dataset Utilities (`SwiftNLP` & `SwiftML`)**: Added `CountVectorizer` document term frequency matrix builder, and `DatasetUtilities` (`makeClassification`, `makeRegression`, `makeMoons`).

### 📊 Benchmark Performance Summary (v1.3.0 vs Python)
| Benchmark Test | Swift (ms) | Python (ms) | Speedup | Winner |
| :--- | :---: | :---: | :---: | :---: |
| **ARIMA(1,1,1) Fit** (50k pts) | 2.280 ms | 215.527 ms | 94.53x | 🟢 Swift |
| **Holt-Winters Fit** (50k pts, period=12) | 6.811 ms | 148.627 ms | 21.82x | 🟢 Swift |
| **KernelSHAP Explain** (5 feats, 100 coalitions) | 0.075 ms | 0.426 ms | 5.68x | 🟢 Swift |
| **Random Forest Fit** (1k×4, 50 trees) | 4.516 ms | 25.475 ms | 5.64x | 🟢 Swift |
| **Mean** (vDSP, 1M elements) | 0.081 ms | 0.121 ms | 1.49x | 🟢 Swift |
| **Pearson Correlation** (500k elements) | 0.856 ms | 1.256 ms | 1.47x | 🟢 Swift |
| **Isolation Forest Fit** (1k×10, 100 trees) | 14.048 ms | 16.510 ms | 1.18x | 🟢 Swift |
| **StdDev** (vDSP, 1M elements) | 0.477 ms | 0.539 ms | 1.13x | 🟢 Swift |
| **Variance** (vDSP, 1M elements) | 0.501 ms | 0.520 ms | 1.04x | 🟢 Swift |

* **CI Gate Status**: **PASSED** ✅ (*0 gated regressions detected*).

---

## [1.2.0] - 2026-07-22

### Added
- **Package Rename to `SwiftSci`**: Renamed main Swift Package to `SwiftSci` (`name: "SwiftSci"`) for cleaner ecosystem branding while preserving target module names (`SwiftDataFrame`, `SwiftStats`, `SwiftML`, `SwiftForecast`, etc.).
- **`DataFrame.addColumn(_:as:using:)`**: Added row-closure builder for computing new columns per-row over `DataFrameRow`, delegating to `withColumn`.
- **`DataFrameError.partialCastFailure`**: Added explicit error case thrown when partial element casting fails in `castColumn` (`failed` out of `total`), preventing silent data loss.

### Refactored & Fixed
- **Joseph Form Covariance Update (`SwiftForecast`)**: Updated `KalmanFilter` `filter()` and `smooth()` covariance matrix updates to the numerically stable Joseph form $P = (I - KH) P_{\text{pred}} (I - KH)^T + K R K^T$, preserving symmetry and positive-definiteness under long filtering runs.
- **UTF-8 Byte BPE Tokenizer (`SwiftNLP`)**: Refactored `BPETokenizer` `bpe()` algorithm to operate directly on `word.utf8` bytes with GPT-2 byte-to-unicode character encoding (`makeByteEncoder`), fixing incorrect tokenization for non-ASCII input.
- **DataFrame Invariant Diagnostics**: Refactored `DataFrame.gathered(at:)` to trap with `preconditionFailure` on internal length invariant violations instead of returning an empty DataFrame. Removed duplicate private `rows(at:)`.
- **`DataFrame.sample` Randomization**: Updated `sample(n:seed:ordered:)` to return randomly shuffled rows by default (`ordered: false`) while allowing index order preservation via `ordered: true`.

### 📊 Benchmark Performance Summary (v1.2.0 vs Python)
| Benchmark Test | Swift (ms) | Python (ms) | Speedup | Winner |
| :--- | :---: | :---: | :---: | :---: |
| **Mean** (vDSP, 1M elements) | 0.082 ms | 0.121 ms | 1.47x | 🟢 Swift |
| **Pearson Correlation** (500k elements) | 0.868 ms | 1.256 ms | 1.45x | 🟢 Swift |
| **ARIMA(1,1,1) Fit** (50k pts) | 2.323 ms | 215.527 ms | 92.78x | 🟢 Swift |
| **ARIMA Forecast Horizon=24** | 2.456 ms | 211.880 ms | 86.26x | 🟢 Swift |
| **Holt-Winters Fit** (50k pts, period=12) | 6.841 ms | 148.627 ms | 21.73x | 🟢 Swift |
| **Random Forest Fit** (1k×4, 50 trees) | 5.025 ms | 25.475 ms | 5.07x | 🟢 Swift |
| **KernelSHAP Explain** (5 feats, 100 coalitions) | 0.192 ms | 0.426 ms | 2.22x | 🟢 Swift |
| **Kalman Filter 1D** (10k obs, Joseph Form) | 62.349 ms | 85.547 ms | 1.37x | 🟢 Swift |
| **LLM Forward Pass** (seqLen=64) | 0.636 ms | 0.528 ms | 0.83x | 🔴 PyTorch |
| **CSV Read** (100k rows, 5 cols) | 177.509 ms | 19.340 ms | 0.11x | 🔴 Pandas |
| **CSV Stream Read** (chunk=10k) | 238.699 ms | 22.525 ms | 0.09x | 🔴 Pandas |

* **CI Gate Status**: **PASSED** ✅ (*0 gated regressions detected*).

---

## [1.1.0] - 2026-07-17

### Added
- **Streaming CSV Parser** (`SwiftDataFrame`): Implemented parallel, chunk-buffered streaming CSV reader returning `AsyncThrowingStream<DataFrame, Error>` utilizing Swift structured concurrency (`TaskGroup`) for high-performance file parsing.
- **SafeTensors & GGUF Parser** (`SwiftLLM`): Added native zero-copy weight parsers for local AI model inference, mapping model parameters from binary weights into `MLXArray` memory.
- **SwiftPrivacy Update**: Legacy ToyCKKS/RingLWE/PNNS primitives removed in v1.1; refactoring and binding to `apple/swift-homomorphic-encryption` is planned for v1.2.
- **SARIMA & GARCH Models** (`SwiftForecast`): Added `SARIMAModel` (Seasonal ARIMA) with seasonal differencing and conditional least squares, and `GARCHModel` (Generalized Autoregressive Conditional Heteroskedasticity) with coordinate descent MLE parameter optimization.

### Refactored
- Cleaned up compiler checks by removing legacy `#if ACCELERATE_NEW_LAPACK` checks across `PCA`, `ARIMA`, `KalmanFilter`, and `LAPACK+Wrapper` to utilize modern unified Accelerate LAPACK APIs directly.
- Eliminated raw pointer force-unwraps in Decision Tree split search helpers to ensure type safety.

---

## [0.9.0] - 2026-07-16

### Added
- Created `SwiftNLP` module tokenizer protocols and BPE subword tokenizer (`BPETokenizer`).
- Added static word embeddings loader (`WordEmbeddings`) with GloVe/Word2Vec text format parsing, cosine similarity computation, and Top-K search.
- Created `CHANGELOG.md` and `.spi.yml` for Swift Package Index integration.

### Refactored
- API Design Guidelines audit: clean parameter labels and unified return patterns.
- Concurrency audit: strict `Sendable` declarations across public interfaces.

---

## [0.8.0] - 2026-07-16

### Added
- Introduced the **Hardware Routing layer** via `HardwareRouter` allowing seamless CPU vs GPU execution.
- Added pure Swift CPU gradient descent paths for `LinearRegression` and `LogisticRegression`.
- Added pure CPU `PCA` path (Accelerate LAPACK `dgesvd`) and GPU path (`MLX.svd`).
- Implemented CPU-only density-based clustering `DBSCAN` with BFS expansion and `fitDBSCAN` DataFrame extension.
- Added 10 preprocessing steps to `SwiftPreprocessing`: `Imputer`, `Normalizer`, `TrainTestSplit`, `Pipeline`, `PolynomialFeatures`, `OrdinalEncoder`, `RobustScaler`, `PowerTransformer`, `KBinsDiscretizer`, `MissingValueIndicator`.

### Fixed
- Fixed command-line test runner Metal metallib loading crashes via dynamic bundle detection and colocated resource search.

---

## [0.7.0] - 2026-07-15

### Added
- Created Swift benchmark suite `SwiftSciBenchmarks` with real-time test progress indicators.
- Created Python baseline benchmark suite (Pandas/Scikit-Learn/Statsmodels).
- Built unified benchmark comparer script `compare.py` for CI gate checks.

---

## [0.6.0] - 2026-07-12

### Added
- Created `SwiftForecast` target for time series analysis.
- Implemented `TimeSeriesDecomposition` (Additive/Multiplicative, ACF, PACF, ADF stationary test).
- Implemented `ExponentialSmoothing` (Simple, Holt DES, Holt-Winters).
- Implemented `ARIMAModel` and `ARIMAX` (Conditional OLS, Hannan-Rissanen, AIC).
- Implemented state-space `KalmanFilter` with RTS smoother.

---

## [0.5.0] - 2026-07-08

### Added
- Created `SwiftOptimize` for cross-validation and evaluation.
- Implemented Decision Trees (`DecisionTreeClassifier`, `DecisionTreeRegressor`).
- Implemented Random Forest (`RandomForestClassifier`, `RandomForestRegressor`).
- Implemented Gradient Boosting (`GradientBoostedTreesRegressor`).

---

## [0.4.0] - 2026-07-02

### Added
- Resolved thread-safety issues of non-Sendable `MLXArray` by wrapping in actor isolation patterns and introducing the `WiredMemoryTicket` manager.

---

## [0.3.0] - 2026-06-25

### Added
- Implemented unsupervised learning algorithms (`PCA`, `KMeans` via MLX).
- Added basic TF-IDF Vectorizer in `SwiftNLP`.

---

## [0.2.0] - 2026-06-18

### Added
- Added basic data transformations to `SwiftPreprocessing`.
- Built first MLX-based training algorithms (Linear & Logistic Regression via MLX autodiff).

---

## [0.1.0] - 2026-06-10

### Added
- Created `SwiftDataFrame` with Apache Arrow integration.
- Created `SwiftStats` with Accelerate vDSP vector arithmetic (t-test, ANOVA).

---

## [0.0.1] - 2026-06-01

### Added
- Initialized multi-module Swift Package.
