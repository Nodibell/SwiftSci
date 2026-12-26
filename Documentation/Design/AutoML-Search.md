# AutoML Search & Optimization Architecture (`AM1`–`AM4`)

Status: **Implemented (`AM1`–`AM4` complete)** (Target: SwiftSci 4.0.0).

## 1. Overview & Motivation

In SwiftSci 3.x / early 4.0, `SwiftOptimize` exposed:
- `AutoML` with a single `.modelSelection` strategy evaluating four fixed baseline configurations sequentially.
- `GridSearchCV` and `RandomizedSearchCV` hard-coded to `DecisionTreeClassifier` over `(maxDepth, criterion)`.

While `GridSearchCV` and `RandomizedSearchCV` remain 100% source-compatible for existing callers, general-purpose AutoML requires:
1. A typed, composable, serialization-safe search space (`ParameterSpace`).
2. Resource- and thermal-aware budget enforcement (`SearchBudget`).
3. A generic, bounded-concurrency search engine (`HyperparameterSearch`) decoupled from specific estimator types.
4. Progressive rollout from deterministic Grid/Random search (`AM1`) to Surrogate/Multi-fidelity search (`AM2`), leak-free Tabular AutoML (`AM3`), and Ensembles + Export (`AM4`).

---

## 2. Four-PR Roadmap (`AM1`–`AM4`)

### `AM1` (Implemented): Foundation, Budgets, & Grid/Random Search
- **`ParameterSpace` & `ParameterPoint`** (`Sources/SwiftOptimize/Search/ParameterSpace.swift`):
  - `ParameterValue` (`.int`, `.double`, `.string`, `.bool`) with typed accessors.
  - `ParameterDimension` (`.int`, `.double`, `.logDouble`, `.categorical`).
  - Ordered dimension storage so `gridPoints(limit:)` (lexicographic Cartesian product) and `samplePoints(count:seed:)` (SplitMix64 PRNG with log-uniform sampling for `.logDouble`) are 100% deterministic across processes regardless of Swift `Dictionary` hash randomization.
  - Explicit `validate()` checking bounds (`lower <= upper`), positive steps, positive `logDouble` lower bounds, `gridPoints >= 2`, and non-empty `.categorical` domains.
- **`SearchBudget` & `SearchTerminationReason`** (`Sources/SwiftOptimize/Search/SearchBudget.swift`):
  - Configurable `maxTrials`, `maxDuration` (`Duration`), `maxConcurrency` (default `max(1, min(4, activeProcessorCount))`), and `respectComputeConditions` (default `true`).
  - Queries `ProcessInfo.processInfo.thermalState` and `ProcessInfo.processInfo.isLowPowerModeEnabled` (matching `ComputeConditions` semantics in `SwiftPreprocessing`) to cap effective concurrency to `1` under `.serious`/`.critical` thermal pressure or Low Power Mode.
  - Extensible `SearchTerminationReason`: `.completed`, `.trialLimitReached`, `.timeLimitReached`, `.cancelled`.
- **`HyperparameterSearch`** (`Sources/SwiftOptimize/Search/HyperparameterSearch.swift`):
  - Generic `gridSearch(space:budget:evaluator:)` and `randomSearch(space:iterations:seed:budget:evaluator:)`.
  - Bounded `TaskGroup` concurrency preserving deterministic trial ordering (`trialIndex` tie-break on equal `meanScore`).
  - Cooperative `Task.isCancelled` handling: stops scheduling new trials within one trial, returning the best trial completed so far with `.cancelled`, or throwing `CancellationError` if cancelled before any trial completes.
- **`AutoMLStrategy` & `AutoML` Wiring** (`Sources/SwiftOptimize/AutoML.swift`):
  - Extensible static members `.gridSearch` and `.randomSearch` on `AutoMLStrategy`.
  - `AutoML` supports `budget: SearchBudget`, `searchIterations: Int`, and `seed` while preserving 100% compatibility with existing call sites.
  - Evaluates typed `ParameterSpace` candidates across `SwiftML` model families (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `HistGradientBoostingClassifier` for classification; `LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor`, `GradientBoostedTreesRegressor` for regression) on the exact same CV folds as `.modelSelection`, entering results into `leaderboard` and supporting `refitBestModel` + `Persistable` / `CoreMLExportable`.

### `AM2` (Implemented): Surrogate & Multi-Fidelity Search
- Add `.bayesian` and `.hyperband` additively to `AutoMLStrategy`.
- **Bayesian Optimization**: Gaussian Process (GP) and Tree-structured Parzen Estimator (TPE) surrogates over `ParameterSpace` with Expected Improvement (EI) and Upper Confidence Bound (UCB) acquisition functions, plus deterministic warm-up trials.
- **Successive Halving / Hyperband**: Bracketed resource allocation (epochs, trees, or subsample fraction) pruning underperforming configurations early while sharing `SearchBudget` and `ComputeConditions` throttling.

### `AM3` (Implemented): Leak-Free Tabular AutoML
- Automatic `DataFrame` profiling (numeric, categorical, datetime, text, missingness) and task detection.
- Inside-fold preprocessing search (scalers, encoders, imputers) so no validation statistics leak into training folds.
- `TargetLeakageDetector` pre-flight integration.
- Expanded `SwiftML` candidate pool (including `OneVsRestClassifier`, `LinearSVC`, `MLPClassifier`, `MLPRegressor`, `HistGradientBoostingRegressor`, `NaiveBayesClassifier`) and an extensible domain-adapter protocol for custom tabular/time-series/NLP candidate generators.

### `AM4` (Implemented): Ensembles, Export & Documentation
- Top-$k$ model ensembling (`AutoMLEnsemble`, `AutoMLEnsembleStrategy`, and `AutoML.buildEnsemble`) supporting normalized CV-weighted blending (`.weightedAverage`) and strictly out-of-fold `.stacking` (`LogisticRegression` / `OneVsRestClassifier` meta-learner for classification, `LinearRegression` for regression).
- Full `Persistable` support (`save(to:)` / `load(from:)`) for `AutoMLEnsemble` via a versioned JSON envelope embedding serialized `AutoMLFittedModel` archives (including `ClassificationPipeline` / `RegressionPipeline` wrappers) and optional `metaLearner`, alongside `CoreMLExportable` round-tripping for `AutoMLFittedModel` pipelines.
- Comprehensive DocC guide (`Sources/SwiftOptimize/SwiftOptimize.docc/AutoMLGuide.md`) linked from `SwiftOptimize.md`, with compile-checked Swift snippets verified by `scripts/verify_docc_snippets.py` and 100% public API DocC coverage.
