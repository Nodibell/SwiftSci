# Parallelism Audit: Every Estimator, Every Training Path, Every Compute Backend

**Audited revision:** `main` at v3.16.2 (`c37a1ded2a`), with mlx-swift 0.33.0 (`7ede4fd`).
**Scope:** every `fit` and `predict` path in `Sources/`, plus the shared concurrency helpers they use.
**Method:** read the code only. No benchmark was run for this audit. A statement about speed is marked *unmeasured* unless a measurement is cited.
**Feeds:** [ROADMAP → 4.0.0 → Phase 0 — Honest Code Audit](../../ROADMAP/ROADMAP.md#phase-0--honest-code-audit), items 2 (features narrower than their names), 3 (documentation versus code) and 6 (platform compromises).

Every `file:line` below is relative to the package root.

---

## 1. Verdict on the outside analysis

| Claim | Verdict | Evidence |
|---|---|---|
| "Some estimators parallelize only prediction, not training." | **Confirmed for one estimator; the opposite holds for another.** `GradientBoostedTreesRegressor` trains serially and predicts in parallel. `RandomForestClassifier` / `RandomForestRegressor` train in parallel and predict **serially**. | GBDT fit loop `Sources/SwiftML/Core/GradientBoosting.swift:241`, parallel predict `:355`. RF parallel fit `Sources/SwiftML/Core/RandomForest.swift:170`, serial predict `:215`, `:249`, `:633`. |
| "Some training paths are serial or rely only on Accelerate." | **Confirmed, and wider than stated.** Several CPU training paths use neither Accelerate nor any concurrency: plain scalar Swift loops. | `HistGradientBoosting` `Sources/SwiftML/Core/HistGradientBoosting.swift:277`, `:340`, `:833`. `LogisticRegression` CPU `Sources/SwiftML/Core/LogisticRegression.swift:185`. `LinearSVC` CPU `Sources/SwiftML/Core/LinearSVC.swift:199`. MLP: serial mini-batch loop around `cblas_dgemm`, `Sources/SwiftML/Core/MLP.swift:1209`, `:884`. |
| "GCD/TaskGroup fan-out over multithreaded BLAS can oversubscribe." | **Plausible, unmeasured, and only through composition.** No library code calls BLAS/LAPACK inside its own `concurrentPerform` or `TaskGroup`. The risk appears when the generic fan-out APIs (cross-validation, `searchGeneric`, `MultiOutputRegressor`, `MultiLabelClassifier`, `OneVsRestClassifier`) wrap an estimator that calls Accelerate or MLX. With default sizes the BLAS calls are small (MLP mini-batch 32), so the practical risk is low to moderate. GPU contention and memory are the larger risks (§5). | §5 |
| "A worker-count scaling benchmark is missing." | **Confirmed.** The benchmark controller records `active_threads_measured=False`. No profile varies worker count. The library exposes no worker-count control, except YOLO `workers` and the CSV `parallel` / `serial` switch. | `Benchmarks/Tools/execution_policy.py:32`, `:61`, `:69`; `Sources/SwiftVision/YOLO/YOLODetectionTraining.swift:48`; `Sources/SwiftDataFrame/IO/CSVReadOptions.swift:56` |

The audit also found issues the outside analysis did not raise. The most important ones are about **honesty**, not speed:

1. With `.auto`, the backend changes the **algorithm**, not only the hardware. `LinearRegression(device: .auto)` (the default) uses exact LAPACK OLS below 1,000 rows. From 1,000 rows it uses Float32 gradient descent on the GPU for a fixed 1,000 epochs (§3.8). The README and DocC describe it as "LAPACK OLS, falling back to gradient descent".
2. `MLPClassifier` / `MLPRegressor` report `resolvedDevice == .gpu` for ≥ 5,000 rows, yet they always train on the CPU. MLP has no MLX path (§3.4).
3. The PCA "GPU" path runs its SVD on the **CPU** stream in Float32 and ignores `svdSolver` (§3.6).
4. Cross-validation, `RandomizedSearchCV`, `AutoARIMA` and `KernelSHAP` gather results in **completion order**. This makes fold-score order and exact-tie winners depend on scheduling (§7).

---

## 2. Concurrency primitives in use

| Primitive | Where (library code) |
|---|---|
| `withThrowingTaskGroup` / `withTaskGroup` | RF fit `RandomForest.swift:170`, `:592`; OvR fit `OneVsRestClassifier.swift:123`; `MultiOutputRegressor.swift:44`; `MultiLabelClassifier.swift:42`; CV `Sources/SwiftOptimize/Validation/KFold.swift:157`, `:204`, `:248`, `:292`; `GridSearchCV.swift:119`; `RandomizedSearchCV.swift:178`, `:244`, `:311`; `AutoARIMA.swift:382`; YOLO data loading `YOLODetectionTraining.swift:169`, `YOLOClassificationTraining.swift:193`; `TreeSHAP.swift:701`, `:1006`; `KernelSHAP.swift:111`, `:145`; Core ML batch window `Sources/SwiftML/Serialization/CoreMLBatchPipelineWindow.swift:30`; agents `ReActAgent.swift:675`, `MultiAgentOrchestrator.swift:248` |
| `Task.detached` | YOLO next-batch prefetch `YOLODetectionTraining.swift:382`, `YOLOClassificationTraining.swift:360` |
| `DispatchQueue.concurrentPerform` | GBDT predict `GradientBoosting.swift:355`; KMeans CPU assign `Sources/SwiftCluster/Core/KMeans.swift:322`, `:381`; DataFrame gather `Sources/SwiftDataFrame/Core/DataFrame.swift:700`; `PreparedNumericBatch+Gather.swift:15`; CSV `SystemsCSVParser.swift:86`, `:109`; `CSVReadOptions.swift:66` |
| Accelerate BLAS/LAPACK/vDSP | MLP `cblas_dgemm` `MLP.swift:884`, `:984`, `:1016`, `MLPBatchedPrediction.swift:89`, `MLPPreparedMatrix.swift:41`; `LinearRegression` `dgels_` `LinearRegression.swift:247`, `:255`; PCA `dgesdd_` `Sources/SwiftCluster/Decomposition/PCAComputation.swift:125`, `:132`; ARIMA/SARIMA `dgels` `SARIMAModel.swift:514`, `:518`; KMeans vDSP `KMeans.swift:340`, `:350`; tree impurity `DecisionTree.swift:115` |
| MLX (GPU) | `KMeans.swift:129`, `LinearRegression.swift:184`, `LogisticRegression.swift:163`, `LinearSVC.swift:107`, `PCAComputation.swift:46`, YOLO training and inference |
| Device routing | `Sources/SwiftPreprocessing/Core/HardwareRouter.swift:25-59` |

**Not present anywhere in `Sources/`:** `OperationQueue`, `DispatchGroup`, explicit `DispatchQueue(...)` queues, QoS classes, `TaskPriority`, thread affinity, or any public `nJobs` / `maxConcurrency` control (searched for `maxConcurrency`, `QoS`, `priority:`, `.userInitiated`, `nJobs`).

---

## 3. Per-estimator findings

Key: **‖** parallel on the CPU · **GPU** MLX · **Acc** Accelerate (BLAS/LAPACK/vDSP) · **S** serial scalar Swift.

### Summary matrix

| Estimator | Fit (CPU) | Fit (GPU) | Predict | Training parallel? |
|---|---|---|---|---|
| `RandomForestClassifier` / `Regressor` | ‖ TaskGroup over trees, S per tree | — | **S** | **Yes** (across trees) |
| `DecisionTreeClassifier` / `Regressor` | S (+vDSP for MSE) | — | S | No |
| `GradientBoostedTreesRegressor` | S | — | ‖ `concurrentPerform` when ≥ 1,000 rows | **No** |
| `HistGradientBoostingClassifier` / `Regressor` | S (no Accelerate) | — | S | No |
| `MLPClassifier` / `MLPRegressor` | S loop + Acc `cblas_dgemm` | **none** (but reports `.gpu`) | Acc batched `dgemm` | No (only BLAS-internal threading, if any) |
| `KMeans` | ‖ assign step, S update and init | GPU, k host syncs per iteration | ‖ (CPU) / GPU | Partly |
| `PCA` | Acc `dgesdd_` / randomized SVD | "GPU" = MLX **CPU-stream** SVD | S | No |
| `LinearRegression` | Acc LAPACK `dgels_` (exact) | GPU gradient descent (approximate) | S / GPU | No |
| `LogisticRegression` | S scalar gradient descent | GPU gradient descent | S / GPU | No |
| `LinearSVC` | S scalar gradient descent | GPU gradient descent | S / GPU | No |
| `OneVsRestClassifier` | ‖ TaskGroup over classes | GPU per class (concurrent) | S | Yes (across classes) |
| `LinearSVCOneVsRest` | **S loop over classes** | per class | S | No |
| `MultiOutputRegressor` / `MultiLabelClassifier` | ‖ TaskGroup over targets | inherits | S | Yes (across targets) |
| CV (`CrossValidator`) | ‖ TaskGroup over folds | inherits | — | Yes (across folds) |
| `GridSearchCV` | ‖ grid × ‖ folds | — | — | Yes |
| `RandomizedSearchCV` | ‖ candidates × ‖ folds | inherits | — | Yes |
| `AutoML` | **S by design** | inherits | — | No |
| `AutoARIMA` | ‖ TaskGroup over orders, Acc inside | — | S | Yes (across orders) |
| `ARIMA` / `SARIMA` / ETS / GARCH | S + Acc | — | S | No |
| `CalibratedClassifier` | S | — | S | No |
| `NaiveBayes`, `ComplementNaiveBayes` | S + vDSP | — | S | No |
| `DBSCAN`, `IsolationForest`, `KNNImputer` | S | — | S | No |
| YOLO detector / classifier training | ‖ bounded decode/augment workers + 1-batch prefetch | GPU forward/backward | GPU + S post-processing | Data loading ‖; compute on the GPU |

### 3.1 Random forest

- **Fit:** one child task per tree, all added up front (`RandomForest.swift:171-173`). Each task bootstraps its own copy of the data, presorts it and grows the tree serially (`:174-190`). The cooperative pool caps concurrency at the core count. Results are sorted by tree index (`:203`).
- **Predict:** `features.map` over rows, then a loop over trees. Fully serial (`:215-224`, `:249-291`, `:633-638`). At 100 trees, prediction on large batches will cost a lot more than it needs to. *Unmeasured.*
- **Bottlenecks:**
  - `bestSplit` allocates an `X.count` `[Bool]` mask at **every node** (`DecisionTree.swift:169`). The total is O(n · nodes) allocation and zeroing.
  - `createPresortedIndices` uses a comparison sort per feature (`DecisionTree.swift:122-136`).
- **Narrower than the name:** when `maxSamples` is `nil`, each tree silently draws at most **10,000** rows (`RandomForest.swift:162`, `:587`). scikit-learn draws `n`. This is a documentation and semver issue for Phase 0 item 2. It is not a parallelism defect.

### 3.2 Gradient-boosted trees (`GradientBoostedTreesRegressor`)

- **Fit:** strictly sequential boosting (`GradientBoosting.swift:241`). Inside each stage, the split search over features (`bestSplit`) and the residual and prediction updates (`:242`, `:288-291`) are serial. Boosting stages are inherently sequential, but the per-feature split search and the per-row updates could run in parallel. They do not.
- **Predict:** `concurrentPerform` with **one row per iteration** when `count >= 1000` (`:347-364`), serial below that. One row per iteration gives fine-grained dispatch. Chunking would cut the overhead. *Unmeasured.*
- `concurrentPerform` runs on an actor and blocks a cooperative-pool thread for the whole call (§6).

### 3.3 Histogram gradient boosting

- **Fit:** fully serial with no Accelerate (`HistGradientBoosting.swift:277`, `:340`, `:833`). Histograms are rebuilt for every feature at every node by a pass over the node's rows (`:525-541`). There is no sibling-subtraction trick, and the access `binnedMatrix[idx][colIdx]` is row-major, so it is unfriendly to the cache.
- In the multiclass case the K per-class trees of one iteration are independent (`:365-387`). They could be built in parallel. They are not.
- **Predict:** serial (`:437-480`, `:870-889`).
- `randomState` is stored and persisted (`:77`, `:131`) but **never used**. The algorithm has no randomness, so the parameter has no effect.

### 3.4 MLP (`MLPClassifier`, `MLPRegressor`)

- **Fit:** a serial epoch and mini-batch loop (`MLP.swift:1209-1236`). Each layer's forward and backward pass is a `cblas_dgemm` (`:884`, `:984`, `:1016`) with M = `batchSize` (default 32, `:117`). Optimizer steps use vDSP (`:1162-1170`). At M = 32, Accelerate is unlikely to use more than one thread, so training is effectively single-core. *Unmeasured.*
- **Predict:** batched `cblas_dgemm` (`MLPBatchedPrediction.swift:89`, `MLPPreparedMatrix.swift:41`), with a per-row fallback (`MLP.swift:677-683`).
- **Device honesty defect:** `fit` calls `HardwareRouter.resolveDevice` and stores the result in the public `resolvedDevice` (`MLP.swift:211-216`, `:496`). The router returns `.gpu` for ≥ 5,000 rows (`HardwareRouter.swift:52-53`). The file imports no MLX (`MLP.swift:1-4`), and training always runs `mlpRunMiniBatchTraining` on the CPU (`:245`). `resolvedDevice` therefore reports a GPU that is never used.

### 3.5 KMeans

- **CPU fit:**
  - The assignment step runs in parallel with `concurrentPerform` over 512-row chunks (`KMeans.swift:313-331`). That is good granularity.
  - The centroid update is a serial loop with one `vDSP_vaddD` call per row (`:334-341`), O(n) calls into vDSP for m-length vectors.
  - k-means++ init is serial (`:468-512`).
  - There is a single initialization: no `nInit` restarts.
- **GPU fit:** each iteration computes an n × k × m distance tensor (`:265-267`). It then loops over the k clusters with `mask.sum().item(Int.self)` (`:272-274`), which is **k blocking GPU → host syncs per iteration**, plus one more for `distChange` (`:285`). Memory grows as n·k·m Float32.
- **Predict:** parallel on the CPU (`:381`) or GPU.
- **Precision:** CPU uses Double, GPU uses Float32 (`:122-125`). The two backends can produce different labels near decision boundaries.

### 3.6 PCA

- **CPU:** LAPACK `dgesdd_` (`PCAComputation.swift:125-133`) or randomized SVD, chosen by `svdSolver` (`:52-57`).
- **"GPU" (`.gpu`, or `.auto` with n ≥ 2,000 or p ≥ 500; `HardwareRouter.swift:46-47`):** the mean is computed on the GPU, but `svd(input - means, stream: .cpu)` runs on MLX's **CPU stream** in Float32 (`PCAComputation.swift:142`). `svdSolver` is ignored on this path (`:40-50`).
- The same primitive also computes `U`, which is then discarded. Its memory cost for tall inputs is unverified.

### 3.7 Logistic regression and `LinearSVC`

- **`LogisticRegression` CPU:** plain scalar full-batch gradient descent, 1,000 epochs by default (`LogisticRegression.swift:86-88`, `:185-206`). It uses no vDSP and no BLAS, though `X·w` is a GEMV.
- **`LogisticRegression` GPU:** builds all `epochs` update steps as one lazy MLX graph and calls `eval` **once at the end** (`:224-230`). Graph size and memory grow with `epochs`. *Unmeasured.*
- **`LinearSVC`:** the same pattern. The CPU path is scalar (`LinearSVC.swift:199-215`). The GPU loop evaluates only at the end (`:149-155`).
- **Backends run different algorithms.** The CPU path uses a decaying learning rate, `lr / (1 + 0.001·epoch)` (`:200`). The GPU path uses a constant `lr` (`:150-152`). Changing the device changes the optimizer, not just the precision.
- The `LinearSVC` GPU loop has no `Task.checkCancellation()` (`:149-153`). `LogisticRegression` has one (`:225`).

### 3.8 Linear regression

- **CPU:** exact OLS through LAPACK `dgels_` (`LinearRegression.swift:213-258`), with gradient descent only when LAPACK fails (`:201-209`).
- **`.auto` (the default, `:79`) with n ≥ 1,000** (`HardwareRouter.swift:50-51`): runs `fitGPU`, which is Float32 gradient descent with lr 0.01 for 1,000 epochs (`LinearRegression.swift:110-111`, `:425-477`). It calls `eval` and copies `w` and `b` to the host (`asArray`) **every epoch** to check for NaN (`:461-467`), which forces 1,000 GPU syncs. `solverUsed` honestly reports `.gradientDescent` (`:477`).
- **Docs versus code:** the README (`README.md:106`) and DocC (`Sources/SwiftML/SwiftML.docc/SwiftML.md:11`) say "LAPACK OLS, falling back to gradient descent". For any default-constructed model with ≥ 1,000 rows, the result is an approximate Float32 solution that may not have converged. This belongs to Phase 0 item 3.

### 3.9 One-vs-rest, multi-output, multi-label

- `OneVsRestClassifier` adds one task per class (`OneVsRestClassifier.swift:123-131`). Each task constructs `LogisticRegression(device: .auto)` (`:128`). With n ≥ 1,000, every class trains on the GPU **concurrently**. Each task builds a lazy graph of `epochs` steps (§3.7) on its own task-local MLX stream. mlx-swift scopes `withDefaultDevice` with `@TaskLocal` (`.build/checkouts/mlx-swift/Source/MLX/Stream.swift:283`, `:386-392`), so the concurrent fits do not corrupt each other's device state. They do compete for one GPU and for unified memory.
- `LinearSVCOneVsRest` trains its classes **serially** (`LinearSVCOneVsRest.swift:36-40`), unlike `OneVsRestClassifier`. This inconsistency is not documented.
- `MultiOutputRegressor` and `MultiLabelClassifier` fit one factory estimator per target in a TaskGroup (`MultiOutputRegressor.swift:44-57`, `MultiLabelClassifier.swift:42`). These are the main **composition points** for nested parallelism (§5).

### 3.10 Cross-validation and search

- `CrossValidator` runs one task per fold (`KFold.swift:157-172` and similar). Each fold holds **full copies** of the train and validation rows, materialized by `split` (`:50-90`).
- `GridSearchCV` is **decision-tree only** (`maxDepth` × `criterion`; `GridSearchCV.swift:4-5`, `:117`). It runs one task per grid point, and each one runs a fold TaskGroup inside (`:119-135`). This nests to grid × folds tasks.
- **Memory:** a grid task calls `split` before it awaits its fold group. Awaiting frees its thread, so the pool starts more grid tasks. All grid points can therefore hold their fold copies at once. Peak memory is about `gridSize × nSplits × n` rows. *Unmeasured.* The same applies to `RandomizedSearchCV` (`RandomizedSearchCV.swift:178`, `:244`, `:311`) with `nIter` candidates.
- `AutoML` evaluates candidates and folds **serially by design** (`Sources/SwiftOptimize/AutoML.swift:297-312`). This is documented in `Sources/SwiftOptimize/SwiftOptimize.docc/ParallelModelSelection.md:31`.
- **Docs versus code:** `ParallelModelSelection.md:3` promises to "Harness all available Apple Silicon CPU and GPU cores". No search or CV path uses the GPU unless the estimator a caller supplies does.

### 3.11 AutoARIMA and forecasting

- `AutoARIMA` runs one task per candidate order, up to `maxCandidates` tasks (`AutoARIMA.swift:376-456`). Inside each, ARIMA and SARIMA fits are serial Swift plus small LAPACK `dgels` calls (`SARIMAModel.swift:514-518`, `ARIMA.swift:476+`). Those matrices are small, so the risk of BLAS oversubscription is low.
- **Serial sections:**
  - The winner is **fitted a second time** after the search (`:466-500`).
  - Errors from every candidate are swallowed by `catch { return nil }` (`:442-444`), **including `CancellationError`**. A cancelled search keeps running its remaining candidates in the group. They fail fast only if the model code itself checks for cancellation.
- **Tie-break:** `evaluated` is built in completion order (`:450-455`) and sorted by score alone (`:463`). The docs say candidates are "sorted by parsimonious model complexity" (`:107`, `:364-375`), but that ordering is lost once tasks complete. When two orders tie exactly on AIC or BIC, the winner depends on scheduling.
- Aside, outside this audit's scope: the seasonal branch fits without `exog` (`:397`), while the non-seasonal branch passes `exog` (`:419`).

### 3.12 YOLO (detector and classifier)

- **Training data path:**
  - A sliding window keeps at most `workers` decode-and-augment tasks in flight (`YOLODetectionTraining.swift:169-197`, `:193`; classifier `YOLOClassificationTraining.swift:193-207`).
  - The default is `workers = activeProcessorCount - 2` (`YOLODetectionTraining.swift:48`, `YOLOClassificationTraining.swift:113`).
  - The next batch is prefetched with `Task.detached` while the current step runs (`YOLODetectionTraining.swift:380-395`). Only one batch is prefetched.
- **Compute:** the forward and backward pass runs on the MLX GPU. Each batch calls `MLX.eval` over the losses, the accumulated gradients and **all parameters** (`:414`), followed by three `.item()` syncs for logging (`:415`). The CPU and GPU therefore overlap only through the one-batch prefetch.
- **Inference:** `YOLOv8Detector.detect` takes one image per call on an actor (`Sources/SwiftVision/ImageDataset.swift:338`, `:575-595`). After the GPU forward, anchor decoding is a serial anchors × classes loop on the CPU (`:604-640`), followed by serial NMS (`:642`). There is no batched detection API, and the actor serializes concurrent callers. `YOLOv8Classifier.classify` behaves the same way (`YOLOClassification.swift:159`, `:349`).

### 3.13 Explainability and DataFrame (supporting paths)

- `TreeSHAP` runs one task per instance and stores results by index (`TreeSHAP.swift:701-716`), so the output is deterministic.
- `KernelSHAP` adds **one task per coalition**, unbounded (`KernelSHAP.swift:111-129`), and appends results in completion order (`:125-128`). Each task awaits the user's `model` closure. If that closure is a SwiftSci estimator actor, the calls serialize on the actor anyway.
- DataFrame and CSV:
  - CSV parsing caps workers at `min(8, cores)` (`SystemsCSVParser.swift:67`).
  - Gather caps workers at `min(rows, 8, cores)` (`PreparedNumericBatch+Gather.swift:12`).
  - CSV column conversion has an explicit `parallel` / `serial` option (`CSVReadOptions.swift:56-69`). This is the only user-facing parallelism control outside YOLO.
- `WiredMemoryManager.shared` admits `max(2, cores)` tasks (`WiredMemoryManager.swift:10`).

---

## 4. Bottlenecks and serial sections (ranked by likely impact, *unmeasured*)

1. **Random-forest prediction is serial** (§3.1). It is the most common estimator and is O(rows × trees × depth) on one core.
2. **`HistGradientBoosting` fit** is serial scalar code with no histogram subtraction (§3.3). It is the "fast" boosting estimator by name.
3. **`LinearRegression` and `LogisticRegression` GPU paths** sync to the host every epoch, or build an unbounded lazy graph (§3.7, §3.8).
4. **KMeans GPU** makes k host syncs per iteration (§3.5).
5. **`bestSplit` mask allocation per node** (§3.1) affects every tree estimator.
6. **MLP training** is single-threaded at the default batch size (§3.4).
7. **Search memory** grows as grid × folds × n (§3.10).
8. **YOLO training** has a one-batch prefetch and an `eval` of all parameters per batch (§3.12).

---

## 5. Oversubscription risk

The library never nests BLAS inside its *own* `concurrentPerform` or TaskGroup. The risk comes from **composition**: the generic fan-out APIs run user-chosen estimators concurrently.

| Outer fan-out | Inner work | Risk | Notes |
|---|---|---|---|
| CV / `searchGeneric` / `MultiOutput*` / OvR (TaskGroup) | MLP `cblas_dgemm` | Low at batch 32; **moderate** with large `batchSize` or wide layers | Accelerate may start its own threads per call while the cooperative pool already runs one task per core. |
| same | `LinearRegression` CPU `dgels_` on large n | Moderate | LAPACK QR on tall matrices is where Accelerate threads. |
| same | PCA `dgesdd_` | Moderate | Same reason. |
| same | GBDT `predict` ≥ 1,000 rows (`concurrentPerform`) | **Moderate** | Every CV fold calls `concurrentPerform` from a cooperative thread. GCD bounds width per call, but each caller occupies a blocked cooperative thread during the call. Folds × cores work items compete. |
| same | MLX GPU estimators (`.auto` with large n) | **High for memory and GPU contention**, not CPU threads | OvR starts K GPU fits at once (§3.9). Each `LogisticRegression` graph holds `epochs` steps. All share one GPU and unified memory. |
| `RandomizedSearchCV.searchGeneric` with an RF factory | RF TaskGroup | Low for threads, **high for task count and memory** | nIter × nSplits × nEstimators tasks. Threads stay capped by the cooperative pool. Fold copies multiply (§3.10). |
| YOLO decode workers (`cores - 2`) | MLX GPU step + Core Graphics decode | Low | Bounded by design. |

**Benchmark masking:** in `legacy-capped` mode the benchmark controller sets `VECLIB_MAXIMUM_THREADS=1` (`Benchmarks/Tools/execution_policy.py:9-13`, `:41`). Results from that mode cannot show BLAS oversubscription. `production-default` clears the variable.

---

## 6. Apple Silicon P-core / E-core considerations

- **No QoS is set anywhere** (§2). TaskGroup children inherit the caller's priority. `concurrentPerform` runs at the caller's QoS. A caller at `.utility` or below can be scheduled mostly on E-cores.
- **Worker counts include E-cores.**
  - `activeProcessorCount` counts all cores, so YOLO `workers = cores - 2` (`YOLODetectionTraining.swift:48`) mixes P- and E-cores.
  - CSV and gather cap at 8 (`SystemsCSVParser.swift:67`). Below the P-core count of an M-series Max or Ultra, that cap leaves P-cores idle.
  - Nothing reads `hw.perflevel0.physicalcpu` (search for `perflevel` found nothing).
- **Stragglers:** the RF and AutoARIMA tasks are coarse and uneven: trees vary with depth, and SARIMA fits cost more than ARIMA fits. A task that lands on an E-core late in the run stretches the tail. RF is affected most when `nEstimators` is close to the core count. The fine-grained `concurrentPerform` users balance load themselves (KMeans 512-row chunks are good; GBDT's one row per item works but costs more overhead).
- **Blocking the cooperative pool:** long synchronous work inside `async` actor methods holds cooperative threads for its whole duration. That includes tree building, `concurrentPerform` calls and LAPACK. This is legal, but it starves other Swift Concurrency work in the host app, such as Saura's UI-adjacent tasks, while a fit runs.
- **Thermal and power state:** no path adapts to `ProcessInfo.thermalState` or Low Power Mode. Only the benchmarks record thermal state (`Benchmarks/Worker/CoreMLPreparedWorkflow.swift:140`).

---

## 7. Determinism and seeding under parallelism

| Path | Deterministic under any schedule? | Why |
|---|---|---|
| RF fit | **Yes** | The per-tree seed is `baseSeed &+ i &* 10007` (`RandomForest.swift:172`). Results are sorted by index (`:203`). `randomState` defaults to 42 (`:166`), so runs are reproducible even without a seed. That differs from scikit-learn. |
| GBDT, HistGB | Yes | No randomness. HistGB's `randomState` is unused (§3.3). |
| MLP | Yes on the same machine | `SeededRandom` init and shuffle (`MLP.swift:226`, `:1210`). Serial updates. Accelerate results across chip generations are not guaranteed bit-identical. |
| KMeans CPU | Yes | Seeded k-means++ (`KMeans.swift:470`). Labels are written by index. Sums are accumulated serially. |
| KMeans GPU, Linear/Logistic/SVC GPU | **Unverified** | Float32. Bitwise reproducibility of MLX Metal reductions is not documented or tested here. |
| `CrossValidator` | **No (order); ULP-level (values)** | `scores` is appended in completion order (`KFold.swift:171`, `:259`). `mean` and `std` use `reduce` in that order (`:115-116`), so floating-point sums can differ in the last bits between runs. |
| `GridSearchCV` | Ranking is a total order | `<` breaks ties by std, depth and criterion (`GridSearchCV.swift:29-43`). The ULP noise from CV can still flip near-ties. |
| `RandomizedSearchCV.searchGeneric` | **No on exact ties** | `<` compares only mean, then std (`RandomizedSearchCV.swift:78-83`). Input order is completion order (`:326`). The sort is not guaranteed stable. |
| `AutoARIMA` | **No on exact ties** | See §3.11. |
| `KernelSHAP` | ULP-level | Regression rows arrive in completion order (`KernelSHAP.swift:125-128`). |
| `TreeSHAP`, OvR, MultiOutput, YOLO augmentation | Yes | Results are indexed. YOLO draws per-image randomness from `YOLORandom(seed, epoch, index)` (`YOLODetectionTraining.swift:182`), which makes augmentation independent of `workers`. |
| `bestSplit` without a seed | No | Falls back to the system RNG (`DecisionTree.swift:156-158`). Every caller audited here passes a seed or `maxFeatures: nil`. |

---

## 8. Prioritized recommendations

Impact: H/M/L. Effort: S (≤ 1 day), M (days), L (week+). Risk means the chance of a behavior change or a semver issue. *"Breaking"* marks items for 4.0.

| # | Recommendation | Impact | Effort | Risk | Release |
|---|---|---|---|---|---|
| 1 | **Make `LinearRegression(.auto)` keep exact OLS** at every size. Make GPU gradient descent opt-in (`.gpu`) only, or fix the docs at once and change the default in 4.0. | H | S | **Behavior change** for n ≥ 1,000 | Docs: 3.16.x patch. Default: 4.0 |
| 2 | **Stop reporting `.gpu` for MLP.** Resolve to `.cpu` until an MLX path exists, or implement one. | H (honesty) | S | Low | patch (bug fix) |
| 3 | **Gather CV, search, AutoARIMA and KernelSHAP results by index**, not completion order. Add a final parsimony and order tie-break in `RandomizedSearchCV` and `AutoARIMA`. | H (reproducibility) | S | Low; changes results only on exact ties | patch |
| 4 | **Parallelize RF `predict` / `predictProbability`** with row-chunked `concurrentPerform` (as KMeans does), and chunk GBDT predict. | H | S | Low | minor |
| 5 | **Rethrow `CancellationError`** from AutoARIMA candidates instead of swallowing it. | M | S | Low | patch |
| 6 | **Document the PCA GPU path** (CPU-stream Float32 SVD, `svdSolver` ignored), or route `.gpu` to the CPU LAPACK path until a real GPU SVD exists. | M | S | Low | patch (docs) / minor |
| 7 | **Fix GPU loops:** evaluate every N epochs, not every epoch (`LinearRegression`) or never (`LogisticRegression`, `LinearSVC`). Check NaN on the device. Add cancellation to `LinearSVC`. Use one learning-rate schedule for both `LinearSVC` backends. | M | M | Results change slightly | minor (or 4.0 for the SVC schedule) |
| 8 | **KMeans GPU:** compute centroids with one `scatter` / one-hot matmul and avoid k `.item()` syncs per iteration. Make the CPU centroid update parallel or one GEMM. | M | M | Low | minor |
| 9 | **HistGB:** column-major binned storage, histogram subtraction, and parallel feature histograms (`concurrentPerform` over features). Build multiclass trees in parallel per iteration. | H (speed) | M | Low (deterministic if reductions stay ordered) | minor |
| 10 | **Bound fan-out and memory in search and CV:** materialize folds lazily as index views, and add an optional `maxConcurrency` to `CrossValidator`, `GridSearchCV`, `RandomizedSearchCV`, OvR and `MultiOutput*`. | M | M | New public API | minor (4.0 if it changes initializers) |
| 11 | **Global compute-policy knob** (for example `SwiftSciCompute.maxWorkers`, QoS, and a BLAS-thread policy for nested fits) that every fan-out reads. Prefer an extensible struct over an enum (Phase 0 item 1). | M | M | New public API | minor or 4.0 |
| 12 | **`bestSplit`:** reuse a node-mask buffer per tree instead of allocating `X.count` bools per node. | M | S | Low | patch / minor |
| 13 | **Correct overstated docs:** `ParallelModelSelection.md:3` ("all … CPU and GPU cores"), the RF 10,000-row default cap, `LinearSVCOneVsRest` running serially, and HistGB's `randomState` having no effect. | M (honesty) | S | None | patch (docs) |
| 14 | **YOLO:** a prefetch depth above 1, P-core-aware default `workers`, and a batched `detect` API. | M | M | Low | minor |
| 15 | **Add the scaling benchmark profile** in §9, *before* items 4, 9 and 10, so that speedups are measured, not claimed. | H (evidence) | M | None (tooling) | n/a |

---

## 9. Proposed scaling benchmark profile (not implemented)

**Goal:** measure what parallelism actually buys on each estimator, so that §4 and §8 can be ranked by evidence.

### Axes

- **Worker count:** 1, 2, 4, 8, `all` (= `activeProcessorCount`), plus **GPU** (`device: .gpu`) and **auto** (`device: .auto`).
- **How the worker count is enforced:** the library has no global knob yet (§8 #11). The first version therefore enforces worker count **per process**:
  - Swift Concurrency: `LIBDISPATCH_COOPERATIVE_POOL_STRICT=1` limits the cooperative pool to one thread. It cannot set N. For N > 1, run under `taskpolicy`, or add a test-only cap once #11 lands.
  - BLAS: `VECLIB_MAXIMUM_THREADS=N`.
  - YOLO: the existing `workers` parameter.
  - Record the mechanism with each run. The current `active_threads_measured=False` (`execution_policy.py:32`) should become a measured value.
- **Core class:** run once at default QoS and once at `.utility`, to expose E-core placement (§6).
- **Workloads:**
  - RF fit and predict
  - GBDT fit and predict
  - HistGB fit (binary and multiclass)
  - MLP fit (batch 32 and 512)
  - KMeans CPU and GPU
  - `LinearRegression` `.cpu`, `.gpu` and `.auto`
  - OvR `LogisticRegression` (K = 10)
  - `CrossValidator` with an MLP factory (nested BLAS)
  - `RandomizedSearchCV.searchGeneric` with an RF factory (nested tasks)
  - `AutoARIMA` with seasonal orders
  - YOLO-n classification and detection: 1 epoch on a fixed local fixture, **no Ultralytics weights** (randomly initialized or user-trained only)
- **Sizes:** at least two per workload, one on each side of the `HardwareRouter` threshold (for example `LinearRegression` n = 900 and n = 50,000).

### Metrics per run

| Metric | Source |
|---|---|
| Training (and prediction) wall time, median of ≥ 5 rounds | worker timer, existing `minimum_process_rounds` (`execution_policy.py:31`) |
| CPU utilization (user+sys CPU time ÷ wall time ÷ workers) | `getrusage(RUSAGE_SELF)` `ru_utime` / `ru_stime` (already used for RSS, `Benchmarks/Worker/ScientificSuiteWorkloads.swift:97-99`) |
| GPU utilization | Metal `MTLCounterSampleBuffer`, or `powermetrics --samplers gpu_power` from the controller (needs sudo, so optional); otherwise record GPU busy time as *not measured* |
| Peak memory (RSS, plus MLX active/peak memory for GPU runs) | `ru_maxrss` (existing) and `MLX.Memory.peakMemory` |
| Speedup S(N) = T(1) / T(N); parallel efficiency E(N) = S(N) / N | computed by the report tool |
| Thermal state at start and end | `ProcessInfo.thermalState` (pattern in `Benchmarks/Worker/CoreMLPreparedWorkflow.swift:140`) |
| Result fingerprint (hash of predictions) | checks that results do not change with worker count (§7) |

### Where it fits in `Benchmarks/`

- **Spec:** a new `Benchmarks/Specs/profiles/scaling.json` listing cases, with a `workers` array per case. Add new `Benchmarks/Specs/workloads/*-scaling-v1.json` contracts only where an existing workload (for example `dataframe-model-sweep-v1.json`) cannot be reused.
- **Controller:** extend `Benchmarks/Tools/execution_policy.py` with a `scaling` mode. It sets `VECLIB_MAXIMUM_THREADS` and the pool environment per worker count, and records them in `runtime_record`, replacing `active_threads_measured=False`.
- **Swift worker:**
  - Add a `ScalingWorkloads.swift` next to `Benchmarks/Worker/SupervisedWorkloads.swift` and `SearchExplainWorkloads.swift`, dispatched from `Benchmarks/Worker/Worker.swift`.
  - Reuse the RSS helper from `ScientificSuiteWorkloads.swift:97` and the thermal sampling from `CoreMLPreparedWorkflow.swift:140`.
- **Report:** a speedup and efficiency table per workload under `Benchmarks/Reports/`. Acceptance should **not** gate on speedup, only on result-fingerprint equality across worker counts. Speed is recorded as evidence.
- **Python baselines:** optional. scikit-learn `n_jobs` ∈ {1, 2, 4, 8, -1} under the same policy, for a like-for-like curve.

---

## 10. Out of scope / not verified

- No runtime measurement was taken. Every speed statement is *unmeasured* unless it cites a measurement.
- Whether Accelerate actually starts threads for the matrix sizes listed in §5 was not traced. Measure it with the profile in §9.
- Bitwise determinism of MLX Metal kernels was not tested.
- `SwiftLLM`, `SwiftAgent` and `SwiftNLP` vectorizers were surveyed only for primitives (§2), not audited per path.
