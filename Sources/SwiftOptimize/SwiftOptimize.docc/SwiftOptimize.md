# ``SwiftOptimize``

@Metadata {
    @Available(macOS, introduced: "26.0")
    @Available(iOS, introduced: "26.0")
    @Available(iPadOS, introduced: "26.0")
    @Available(visionOS, introduced: "26.0")
}

AutoML, Cross-Validation Folds & Hyperparameter Tuning.

## Overview

`SwiftOptimize` enables automated model selection, advanced cross-validation splitters, and systematic hyperparameter search strategies.

### Key Capabilities

- **Cross-Validation Splitters**: `KFold`, `StratifiedKFold`, `GroupKFold`, and `TimeSeriesSplit`.
- **Hyperparameter Search**: `GridSearchCV` and `RandomizedSearchCV` with parallel fold evaluation.
- **Automated Machine Learning**: `AutoML` model selector with automatic cross-validation tuning.
- **Evaluation Metrics**: `fBetaScore`, `prAUC`, `averagePrecision`, `adjustedR2Score`, `mape`, and `explainedVarianceScore`, plus multiclass one-vs-rest ROC and PR curves and AUCs with `MulticlassAveraging`.

### Example Usage

```swift
import SwiftOptimize

// Module-qualified when SwiftPreprocessing (which also declares `StratifiedKFold`) is imported
let skf = try SwiftOptimize.StratifiedKFold(nSplits: 5)
let grid = GridSearchCV(maxDepthValues: [3, 5], criterionValues: [.gini])
```

## Topics

### Guides & Tutorials
- <doc:AutoMLGuide>
- <doc:CrossValidationFolds>
- <doc:HyperparameterTuning>
- <doc:ParallelModelSelection>
- <doc:MulticlassROCAndPR>
