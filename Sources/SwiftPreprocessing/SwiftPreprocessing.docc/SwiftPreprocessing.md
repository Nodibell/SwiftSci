# ``SwiftPreprocessing``

@Metadata {
    @Available(macOS, introduced: "26.0")
    @Available(iOS, introduced: "26.0")
    @Available(iPadOS, introduced: "26.0")
    @Available(visionOS, introduced: "26.0")
}

Feature Scaling, Categorical Encoders & Preprocessing Pipelines.

## Overview

`SwiftPreprocessing` offers scikit-learn parity transformers for feature scaling, encoding, missing value imputation, and pipeline orchestration.

### Key Capabilities

- **Feature Scalers**: `StandardScaler`, `MinMaxScaler`, `RobustScaler`, and `Normalizer`.
- **Categorical Encoders**: `OneHotEncoder`, `TargetEncoder`, `OrdinalEncoder`, and `FrequencyEncoder`.
- **Missing Value Imputation**: `Imputer` (mean, median, most frequent or constant) and multi-variate `KNNImputer`.
- **Pipeline Orchestration**: `Pipeline` and `ColumnTransformer` for multi-type feature engineering workflows.
- **Fitted Model Preparation**: ``StandardPreprocessingPlan`` fits imputation and standard scaling once on training rows so `SwiftML` can prepare model-typed inputs directly.

### Example Usage

```swift
import SwiftPreprocessing

let X: [[Double]] = [[1.0, 200.0], [2.0, 300.0], [3.0, 400.0]]
var scaler = StandardScaler()
let X_scaled = try scaler.fitTransform(X)
```

## Topics

### Guides & Tutorials
- <doc:FeatureScaling>
- <doc:EncodersAndImputers>
- <doc:SparseDataStructures>

### Fitted model preparation

- ``StandardPreprocessingPlan``
