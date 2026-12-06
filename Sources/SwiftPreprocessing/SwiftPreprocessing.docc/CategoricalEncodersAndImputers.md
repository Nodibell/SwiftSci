# Categorical Encoders & Missing Value Imputation

Encode non-numeric categories into numerical representations and impute missing values.

## Overview

`SwiftPreprocessing` provides industry-standard transformers with full Scikit-Learn parity:

## 1. One-Hot Encoding

Transforms categorical variables into binary indicator vectors:

```swift
import SwiftPreprocessing
import SwiftDataFrame

// One row per observation, one column per categorical feature
let categories: [[String]] = [["Red"], ["Green"], ["Blue"], ["Red"]]
var encoder = OneHotEncoder()
try encoder.fit(categories)

// Categories are sorted per column: Blue, Green, Red
let encodedMatrix = try encoder.transform([["Blue"], ["Red"]])
// Returns [[1, 0, 0], [0, 0, 1]]
```

## 2. Standard Scaling & Robust Scaling

> **Standard Scaling:** `z = (x - μ) / σ`  
> **Robust Scaling:** `z_robust = (x - Median) / IQR`

```swift
let X_train: [[Double]] = [[1.0, 10.0], [2.0, 11.0], [3.0, 1000.0]]

var scaler = StandardScaler()
try scaler.fit(X_train)
let X_scaled = try scaler.transform(X_train)

var robust = RobustScaler()
let X_robust = try robust.fitTransform(X_train)   // median/IQR, resistant to the 1000.0 outlier
```

## Topics

### Preprocessing Transformers
- ``StandardScaler``
- ``MinMaxScaler``
- ``RobustScaler``
- ``OneHotEncoder``
