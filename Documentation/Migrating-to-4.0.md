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

## Still to come

Later 4.0 pull requests add their entries here: typed resource-limit errors, errors instead of crashes, value-type
encoders, extensible option types, `throws` on calls that hid failures, one model lifecycle and security-scoped file
access. [Preparing for 4.0](Preparing-for-4.0.md) lists them in advance.
