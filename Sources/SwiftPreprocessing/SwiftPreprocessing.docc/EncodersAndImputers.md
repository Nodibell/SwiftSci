# Categorical Encoding & Imputation

Encode categorical features and impute missing data with OneHotEncoder, TargetEncoder, KNNImputer, and ColumnTransformer.

## Overview

Transform non-numeric columns into numerical representations and handle missing data seamlessly.

### 1. OneHotEncoder

```swift
import SwiftPreprocessing

// One row per observation, one column per categorical feature
let categories: [[String]] = [["Red"], ["Green"], ["Blue"], ["Red"]]
var encoder = OneHotEncoder()
let encoded = try encoder.fitTransform(categories)   // 4 rows × 3 one-hot columns
```

### 2. ColumnTransformer Pipeline

```swift
// Columns: [age, fare, pclass]; scale age/fare, min-max pclass
var transformer = ColumnTransformer(routes: [
    .init(name: "num", transformer: StandardScaler(), columnIndices: [0, 1]),
    .init(name: "class", transformer: MinMaxScaler(), columnIndices: [2])
], remainder: .drop)
let transformed = try transformer.fitTransform([[22, 7.25, 3], [38, 71.28, 1], [26, 7.93, 3]])
```
