# Preparing for SwiftSci 4.0

SwiftSci 4.0 raises the minimum OS to macOS 26, iOS 26 and visionOS 26 and removes or changes the APIs listed
below. It is still in development. The plan is in the [roadmap](../ROADMAP/ROADMAP.md) (version 4.0.0, Phase 3), and
the migration guide, [Migrating to 4.0](Migrating-to-4.0.md), grows with each 4.0 pull request.

3.17.0 marks everything that 4.0 removes or renames as deprecated, so the compiler points at each call site. Code
that builds on 3.17.0 **without deprecation warnings** needs only the changes in [Breaking changes without a
deprecation](#breaking-changes-without-a-deprecation) to build on 4.0.

## Fix these deprecation warnings first

### Deprecated in 3.17.0

| Deprecated | Use instead |
| --- | --- |
| `YOLOv8Detector`, `YOLOv8Classifier`, `YOLOv8ClassificationModel`, `YOLOv8Scale`, `YOLOv8Size` | `YOLODetector`, `YOLOClassifier`, `YOLOClassificationModel`, `YOLOScale`, `YOLOSize`. The new names are the types themselves; the old names are typealiases. 4.0 keeps the aliases, still deprecated, through 4.x. |
| `MultinomialNaiveBayes` | `NaiveBayesClassifier` |
| `TreeSHAP(permutationSeed:weighting:)` | `TreeSHAP(weighting:)`. The seed has had no effect since 3.15.0. |
| `TreeSHAP.permutationSeed`, `TreeSHAP.maxExactFeatures`, `TreeSHAP.approximationSamples` | Nothing. TreeSHAP is exact and deterministic. |
| `Predictor`, `Estimator`, `DataTransformer` | `ClassifierEstimator` or `RegressorEstimator` today. 4.0 replaces both with one model lifecycle (see below). |

### Deprecated earlier, removed in 4.0

- `TextPipeline`: use `NaiveBayesClassifier`.
- `DataFrameError` and `MLError`: use `SwiftMLError`.
- `CoreMLExporter.exportLinearModel` and `CoreMLModelSpec` (JSON-only export): use `model.exportCoreML()` or
  `CoreMLExporter.exportBinaryLinearModel`.
- `ZeroShotImageClassifier`: use `VisionImageClassifier`.
- `AutoARIMA.maxIterations` and the initializer that takes it: use `maxCandidates`.
- `WiredMemoryTicket` and `WiredMemoryManager`: use `MemoryReservation` / `MemoryBudget` for byte admission, or
  MLX's own types for wired-memory limits.
- `LLMOptions.temperature`, `topP`, `topK` and `repetitionPenalty`: use the same fields on `sampling`.

## Breaking changes without a deprecation

Swift cannot deprecate these changes ahead of time, so 3.17.0 cannot warn about them. Each one lands in its own 4.0
pull request together with its migration-guide entry.

- **Platforms.** Minimum macOS 26, iOS 26 and visionOS 26. MLX-backed modules move behind the default-on `MLX`
  package trait. MLX runs on macOS and iOS / iPadOS. visionOS has not been tested on a device and uses only the CPU path.
- **Errors instead of crashes.** `precondition`s that public input can reach (`SparseMatrix`, `RoPEEmbedding`,
  `TransformerDecoder`, `HNSWIndex`) become thrown errors, so those initializers gain `try`. `LLMConfig.validate()`
  and `Llama3RoPEScaling.validate()` validate configuration parameters explicitly; `HNSWIndex.searchValidated` throws on
  non-positive `topK` or `efSearch` while `HNSWIndex.search` returns `[]`. CSV preconditions in `SystemsCSVParser` and
  `CSVEagerReader` stay internal invariants guarded by `maxRows` and `chunkSize` before public input reaches them.
  Overflow and backend-limit guards across PCA/SVD, DataFrame matrices/batches/pivots, GGUF parsing, regression
  solvers, and preprocessing report `SwiftMLError.resourceLimitExceeded(resource:detail:)` with `ResourceLimit`
  (`.inputSize`, `.modelSize`, `.backendWorkspace`). Exhaustive `switch` statements over `SwiftMLError` or `HNSWError`
  must handle the new cases.
- **Value types.** `LabelEncoder`, `OneHotEncoder`, `OrdinalEncoder`, `ColumnTransformer`, `HashingVectorizer`,
  `PlattScaling`, `IsotonicRegression`, `CoxProportionalHazards` and `KDTree` become structs with `mutating fit`, like
  `StandardScaler`. Store them in `var`. Code that shares one instance by reference must pass the fitted value instead.
- **Extensible options.** Option-like enums such as `AutoMLStrategy`, `GBDTLoss`, `AutoARIMACriterion`,
  `TreeNodeWeighting` and `YOLOSize` become structs with static members. `.member` syntax keeps working; an exhaustive
  `switch` over them needs a `default` case. Error enums stay enums.
- **No silent results.** `GroupedDataFrame.agg` and `transform` become `throws` (`columnNotFound` / `typeMismatch`).
  `ClusterLeaderboardMetrics.silhouette` becomes `Double?` (`nil` and `compositeScore == 0.0` when undefined).
  `ChartExporter.plotCorrelationHeatmap`, `DataFrame.detectLanguage`/`extractEntities`, and `SelectKBest.fit`
  propagate errors cleanly, and `ReActAgent.stream` emits `AgentStreamEvent.warning(String)` instead of swallowing
  memory failures.
- **One model lifecycle.** `fit` is `async throws` everywhere. `SwiftML`, `SwiftForecast` and `SwiftCluster` models
  get `save(to:)` / `load(from:)` through shared `Fittable` / `Persistable` protocols. Calls to a synchronous `fit`
  gain `try await`.
- **YOLOv8 and YOLO11 move to `SwiftYOLO`.** The Ultralytics port is AGPL-3.0, so it gets its own module and
  `SwiftVision` becomes MIT. Add the `SwiftYOLO` product and `import SwiftYOLO` to keep using `YOLODetector`,
  `YOLOClassifier` and the other YOLO types. `NeuralObjectDetector`'s `.yolo(detector)` engine becomes
  `.model(detector)`; `NeuralObjectDetector(yoloDetector:)` keeps working once `SwiftYOLO` is imported. For a
  detector without the AGPL, use `YOLOXDetector` in `SwiftVision`; the DocC article "Moving from YOLODetector to
  YOLOXDetector" maps each call.
- **One enum shape on every platform.** `TrainedVisionClassifier` no longer has a case that exists only on macOS.
- **File access.** Readers and writers use security-scoped access for sandboxed apps.

## Behavior changes already in 3.x

These shipped as fixes in 3.x and stay the same in 4.0:

- 3.17.0: scanning a YOLO dataset (`parseDataset`, `parseDatasetSamples`) throws on a malformed label line and names
  the file and line. Pass `skipMalformedLabels: true` to leave such images out instead.
- 3.16.3: `NPZReader` throws on an entry it cannot read instead of leaving it out.
