---
title: SwiftSci 3.16.2 Engineering Handbook
subtitle: Scientific computing and machine learning on Apple Silicon
lang: en
---

The API baseline is [SwiftSci v3.16.2](https://github.com/Nodibell/SwiftSci/tree/v3.16.2) (tag `v3.16.2`). The downloadable editions record their exact documentation revision separately.

# Install and select modules

Use macOS 14 or later on Apple Silicon and Swift 6.3 or later. The GPU-backed paths require Metal. Pin the package when a workflow must reproduce this release:

```swift
.package(url: "https://github.com/Nodibell/SwiftSci.git", exact: "3.16.2")
```

Add only the products your target imports, for example `.product(name: "SwiftForecast", package: "SwiftSci")`. Keep the consumer's resolved dependency file and toolchain version with reproducible experiments. See the [package manifest](https://github.com/Nodibell/SwiftSci/blob/v3.16.2/Package.swift).

| Product | Use it for |
|---|---|
| SwiftDataFrame | Typed tables, joins, grouping, CSV and Parquet |
| SwiftStats | Descriptive statistics, distributions, correlations and tests |
| SwiftPreprocessing | Scaling, encoding, imputation and transforms |
| SwiftML | Linear models, trees, ensembles, neural networks, calibration and model export |
| SwiftCluster | PCA, clustering and approximate nearest-neighbor search |
| SwiftNLP | Tokenization, text features, embeddings and sentiment |
| SwiftOptimize | Model scoring, cross-validation and hyperparameter search |
| SwiftForecast | ARIMA, SARIMA, smoothing, error metrics and backtesting |
| SwiftLLM | Local model loading, inference and MLX execution |
| SwiftExplain | Attribution and local explanations |
| SwiftVisualization | Interactive, HTML and terminal charts |
| SwiftVision | Classification, detection and segmentation |
| SwiftDatabase | SQLite and supported PostgreSQL and MySQL workflows |
| SwiftAgent | Tool interfaces, reasoning loops and retrieval memory |
| SwiftWorkflow | Persisted preprocessing, PCA and classification |

The [online API reference](https://nodibell.github.io/SwiftSci/) links the module guides (`100.00%`, `2,863/2,863` matched public declarations documented across `15/15` DocC archives).

# Typed tables and sample statistics

Choose concrete column types when ingesting data. Distinguish missing values, empty strings and quoted literal null tokens. Keep feature and target identities until the matrix boundary.

```swift
import SwiftDataFrame
import SwiftStats

let x = TypedColumn<Double>(name: "feature", values: [1, 2, 3, 4])
let y = TypedColumn<Double>(name: "target", values: [2, 4, 6, 8])
let frame = try DataFrame(columns: [x, y])
let target = try frame.toTargetVector("target")
print(try Stats.mean(target))
print(try Stats.variance(target, ddof: 1))
```

The mean is 5 and squared deviations sum to 20. Sample variance is 20/3 and population variance is 5. The general denominator is n minus the degrees-of-freedom adjustment, and it must be positive. Match estimator conventions before comparing higher moments. The release tests translate the SciPy reference to the SwiftSci sample-denominator convention before checking skewness and excess kurtosis (`skewness diff 2.39e-17`, `excess kurtosis diff 2.13e-14` on `100,000` points).

## Prepare data without leakage

Split observations before fitting imputers, scalers, encoders or dimensionality reduction. Fit on training rows and transform holdout rows using that state. Repeat the fit inside each cross-validation fold. Preserve feature names, order and units with saved models.

```swift
import SwiftPreprocessing

let training: [[Double]] = [[1, 10], [2, 15], [3, 20]]
let holdout: [[Double]] = [[4, 25]]
var scaler = StandardScaler()
try scaler.fit(training)
print(try scaler.transform(holdout))
```

This uses training coordinates for the holdout. Refitting on the holdout would change the coordinates and introduce leakage.

# Modeling, neural networks, and predictive evaluation

A typed table carries schema information through preparation. An estimator takes an ordered feature matrix and a target for each training row. Reusable prepared batches can reduce conversion when successive compatible operations use a common representation.

`3.16.0` makes every estimator persist: SwiftML and SwiftNLP models expose `modelState()`, `init(modelState:)`, `save(to:)` and `load(from:)`, and restored models match the original within `1e-12` (**G-067**). A fitted `ClassificationPipeline` or `RegressionPipeline` saves its preprocessing and estimator together as a versioned `PipelineArtifact` (`formatVersion` 1) and exports to Core ML as one `PipelineClassifier` / `PipelineRegressor` whose `Imputer` and `Scaler` stages precede the estimator; compiled models match SwiftSci within `1e-6`. `LogisticRegression` now rejects targets outside `[0, 1]` and `LinearSVC` more than two classes, pointing to `OneVsRestClassifier`, and `NaiveBayesClassifier` / `ComplementNaiveBayesClassifier.predict` return class labels instead of column indices.

`SwiftOptimize` adds multiclass one-vs-rest metrics in `3.16.0`: `rocCurve` / `prCurve` per class, `rocAUCPerClass`, `averagePrecisionPerClass`, and `rocAUC` / `averagePrecision` averaged with `MulticlassAveraging` (`macro`, `weighted`, `micro`), equal to scikit-learn within `1e-12`. `3.15.1` fixed `Metrics.prAUC`, which left out the area below the first threshold (`0.292` instead of `0.792` for `yTrue [1, 0, 1, 0]`, `yScore [0.9, 0.8, 0.7, 0.1]`, **G-065**), added `Metrics.averagePrecision` (`0.833` there), and made every label other than `1` negative in `rocCurve` / `rocAUC` (**G-066**).

`3.15.0` added leakage-safe model selection to `SwiftWorkflow`: `PipelineCrossValidation.evaluate(classifiers:data:folds:seed:scoring:progress:)` cross-validates pipeline factories with stratified folds, fitting every preprocessing step on training rows only. It builds on `3.14.0` `OneVsRestClassifier` `ClassifierEstimator` conformance, `RandomForestClassifier.predictProbability(features:mode:)`, and `3.13.3` Accelerate mini-batch `MLPClassifier` / `MLPRegressor` training. An unfitted `IsolationForest` now throws `SwiftMLError.modelNotFitted` instead of returning NaN scores.

```swift
import SwiftML

let features: [[Double]] = [[1], [2], [3], [4]]
let targets: [Double] = [2, 4, 6, 8]
let model = LinearRegression()
try await model.fit(features: features, targets: targets)
print(try await model.predict(features: [[5]]))
```

The noiseless example predicts approximately 10. For a real regression, report the split, model settings and target units. RMSE is the square root of the mean squared prediction error. For classification, inspect class balance and report a class-sensitive metric when aggregate accuracy hides errors. For clustering, numeric labels can be permuted without changing assignments, so judge stability or structure rather than raw IDs.

The [persisted numerical workflow](https://github.com/Nodibell/SwiftSci/tree/v3.16.2/Examples/NumericalWorkflow) demonstrates training-only preprocessing, PCA, classification and prediction on unlabeled rows. Retain its feature schema with the fitted state.

# Forecasting and fitted values

A future forecast estimates unseen observations. An in-sample fitted value is a one-step conditional prediction at a historical observation. SwiftSci reconstructs ARIMA and SARIMA fitted values using observed levels. ARIMAX adds the exogenous contribution.

For zero-based index t, warmup is d for ARIMA and d + D times s for SARIMA. The fitted array and observed series have equal lengths. Warmup entries reproduce observations and have no innovations. At or after warmup, the identity holds within floating-point precision:

```text
residuals[t - warmUp] = series[t] - fittedValues[t]
```

```swift
import SwiftForecast

let series: [Double] = [8, 11, 10, 12, 14, 13, 15, 16, 19, 17, 20, 22]
let model = try ARIMAModel(p: 0, d: 1, q: 0)
try await model.fit(series: series)
let fitted = await model.fittedValues
let residuals = await model.residuals
let warmUp = await model.order.d
print(series[warmUp] - fitted[warmUp], residuals[0])
```

## Handle failure and evaluate forecasts

ARIMA/SARIMA reject non-finite fit intermediates and invalid moving-average polynomials and clear fitted state on failure. AutoARIMA applies the corrected coefficient sign convention during candidate validation. Align exogenous rows with training observations, and supply corresponding future values at forecast time. Construct each feature only from information available at the forecast origin.

Use increasing chronological cutoffs. Fit on each prefix, predict a fixed horizon and assess observations after the cutoff. Compare with a simple reference under the same protocol. In the recorded synthetic ARIMA backtest, seasonal naive achieved lower mean RMSE (4.276752) than either fitted implementation (5.223510 for SwiftSci and 5.071532 for Python). The one-step fitted-value checks establish an exact residual identity (`<= 5.68e-14`), while rolling-origin RMSE addresses predictive quality.

See the [forecasting guide](https://nodibell.github.io/SwiftSci/documentation/swiftforecast/arimaandsarima/) for the ARIMA and SARIMA interfaces.

# Explanations, vision, LLMs, and agents

Specify the model output, feature order and weighting convention before comparing explanations. `TreeSHAP` solves every finite tree exactly with Lundberg's path-dependent recursion in `O(T · L · D²)` (**G-058**, `3.15.0`). In `3.16.2`, `TreeSHAP()` defaults to `.empiricalCover` weighting (**G-070**): branches are weighted by the training samples that reached each leaf, so `baseValue` is the expected training prediction and attributions equal Python `shap.TreeExplainer`. Default attributions therefore change from `3.16.1` (on a 3-class iris random forest, `baseValue` was about `0.16` instead of `0.33`). `TreeSHAP(weighting: .uniformLeaf)` reproduces the earlier results, and trees saved by `3.13.3` or earlier, which carry no `cover`, still use uniform weights.

## Train, evaluate and export YOLO models

`SwiftVision` covers the whole YOLOv8 and YOLO11 workflow natively on MLX, for every Ultralytics size (`YOLOv8Scale.detection(.n…x)`, `.classification(.n…x)`, and `architecture: .yolo11` since `3.16.0`):

- **Inference** matches Ultralytics on real weights (`yolov8n`, `yolov8s`, `yolov8n-cls`), with OpenCV/Pillow-exact preprocessing.
- **Training** follows the Ultralytics recipe: task-aligned assignment with CIoU, distribution focal and BCE losses (equal to Ultralytics `v8DetectionLoss` within `1e-4`), mosaic/affine/HSV/flip augmentation, warmup, EMA and best-epoch selection. Fine-tuning `yolov8n` on 2,000 COCO car images reaches mAP@50 `0.679` / mAP@50:95 `0.452` under Ultralytics `val`, against `0.686` / `0.450` for Ultralytics itself; the classifier reaches top-1 `0.93` against `0.938`.
- **Export** writes ONNX and Core ML without Python; exporting Ultralytics' own `yolov8n` reproduces their ONNX export exactly under onnxruntime.
- **YOLO11** (`3.16.0`) uses the same types and aliases `YOLODetector` / `YOLOClassifier`, with exactly the Ultralytics parameter counts (`2,624,080` for `yolo11n`, `2,812,104` for `yolo11n-cls`). Real-weight `yolo11n` and `yolo11n-cls` match Ultralytics' pipeline, their ONNX re-exports are bit-identical under onnxruntime, and fine-tuning `yolo11n` on the same car images scores mAP@50 `0.645` / mAP@50:95 `0.426` against `0.644` / `0.422` for Ultralytics. Checkpoints record their architecture, so `load(contentsOf:)` rebuilds the right network, and `YOLOv8Scale.displayName` / `modelName` give names such as `YOLO11s-cls` (`3.16.1`).
- **Classification data** (`3.16.1`, **G-068**): `YOLOClassificationDataset(directory:)` rejects a detection split (`images/` + `labels/`) and empty class folders instead of training on them, and `YOLOClassificationDataset(croppingDetectionSamples:into:classNames:padding:minimumSize:)` crops labeled detection boxes into class folders.

```swift
import Foundation
import SwiftVision

let train = try YOLOAnnotationParser.parseDatasetSamples(
    imagesDirectory: URL(fileURLWithPath: "cars/images/train"),
    labelsDirectory: URL(fileURLWithPath: "cars/labels/train"), classLabels: ["car"])
let detector = YOLOv8Detector(scale: .detection(.n), classLabels: ["car"])
try await detector.loadPretrainedWeights(contentsOf: URL(fileURLWithPath: "yolov8n.safetensors"))
let report = try await detector.train(on: train, configuration: YOLODetectionTrainingConfiguration(epochs: 30))
try await detector.exportCoreML(to: URL(fileURLWithPath: "cars.mlmodel"))
print(report.selectedEpoch)
```

SwiftSci never bundles or downloads YOLO weights (Ultralytics YOLOv8 and YOLO11 weights are AGPL-3.0). Fine-tune from an unfused checkpoint converted with `Benchmarks/Python/yolo_checkpoint_to_safetensors.py`, or from an ONNX export, whose BatchNorm layers are re-estimated before training. See the [Training YOLO Models](https://nodibell.github.io/SwiftSci/documentation/swiftvision/trainingyolomodels) article.

## Language models and agents

`3.15.0` lowered generation memory: `KVCache` grows its key/value buffers in `256`-token blocks instead of concatenating the history every step (**G-056**), and RoPE models no longer materialize an unused learned position table (**G-057**). Measured for `3.16.0` against `3.14.0` with `Benchmarks/LLMMemory` (Apple M4 Pro, AC power, three runs per cell, synthetic checkpoints), loading a 131,072-token RoPE model drops its MLX peak from `2,272 MB` to `224 MB` (process footprint `2,432 MB` to `230 MB`), and 2,048 cached decode steps drop the process footprint peak from `17.5 GB` to `0.89 GB` while throughput rises from `200–239` to `499–502` tokens/s. `Sampler` no longer modifies the caller's logits when applying a repetition penalty. These build on `3.14.0` chat templates, `GenerationConfiguration` and `ReActAgent.stream(query:chatTemplate:...)`.

# Read and reproduce the release measurements

`3.15.1` through `3.16.2` did not re-run the six standardized campaigns: they change no `SwiftDataFrame`, `SwiftStats`, `SwiftPreprocessing`, `SwiftForecast` or classical `SwiftML` fit/predict hot path, so the `3.15.0` campaign and scientific-suite results below carry forward. The new `3.16.0` measurements (LLM memory and YOLO11 fine-tuning) are in the [3.16.0 performance](https://github.com/Nodibell/SwiftSci/blob/main/PERFORMANCE/3.16.0.md) and [accuracy](https://github.com/Nodibell/SwiftSci/blob/main/ACCURACY/3.16.0.md) reports.

The verified `3.15.0` release used Apple M4 Pro (arm64, 24 GiB), macOS 27.2.1 build 26B131, Xcode 27.2 and Swift 6.4.2, on AC power. The standardized runner timed operations through materialized output. Fixture preparation, process startup and reference validation were outside measured samples. The values below are medians of independently measured process medians (`production-default`, AC power, 5 rotating processes per engine).

| Operation (`extended`, 1,000,000 rows) | SwiftSci | Pandas | Polars | DuckDB |
|---|---:|---:|---:|---:|
| Eager CSV read | 24.795 ms | 95.291 ms | 5.871 ms | 53.668 ms |
| Row filter | 2.203 ms | 4.806 ms | 1.036 ms | 6.166 ms |
| Flat feature matrix | 1.116 ms | 2.678 ms | 2.267 ms | 6.219 ms |
| Standard scaling | 20.273 ms | 4.789 ms | 4.109 ms | 10.702 ms |

Compare workloads with equivalent outputs and thread policy. Scientific workloads report fit and inference separately. Very short operations can fall below timing resolution. Whole-process RSS includes libraries and warmup allocations. These figures do not imply a general speed or memory advantage.

## Check scope and provenance

1. Resolve the release branch or tag and keep its commit SHA and source-tree SHA-256.
2. Use the [runner guide](https://github.com/Nodibell/SwiftSci/blob/v3.16.2/Benchmarks/README.md) to prepare a declared dataset and build the worker.
3. Match the profile, engine versions and thread settings. Keep the fixture and worker hashes.
4. Audit the run and record numerical tolerances before comparing timings.

Six AC-powered `production-default` standardized campaigns passed audit (`10,300` validated samples, `0` failures). Scientific validation passed `39/39` workloads, `3/3` rolling-origin backtests and `2/2` expected-error checks. CPU acceptance passed `400/404` executions with `0` SwiftSci failures (the `4` pandas Wampler 4/5 comparator mismatches are unchanged since `3.14.0`). `15/15` DocC archives build with `--warnings-as-errors` (`2,863/2,863` declarations, `0` placeholders), every DocC code example type-checks, and `CookbookVerification` passed `74/74` recipes. For `3.16.2`, `CookbookVerification` passes `83/83` recipes, including the new persistence, metrics, Naive Bayes, TreeSHAP, YOLO11, crop and pipeline recipes.

[Performance 3.16.0](https://github.com/Nodibell/SwiftSci/blob/main/PERFORMANCE/3.16.0.md) · [Accuracy 3.16.0](https://github.com/Nodibell/SwiftSci/blob/main/ACCURACY/3.16.0.md) · [Performance 3.15.0](https://github.com/Nodibell/SwiftSci/blob/main/PERFORMANCE/3.15.0.md) · [Accuracy 3.15.0](https://github.com/Nodibell/SwiftSci/blob/main/ACCURACY/3.15.0.md) · [Reproducibility archive (3.15.0)](https://github.com/Nodibell/SwiftSci/tree/main/Benchmarks/Reports/v3.15.0)
