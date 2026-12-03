# Feature Scaling, Normalization & Flat 1D Memory

Scale, standardize, and normalize feature matrices at memory bandwidth speeds using `StandardScaler`, `MinMaxScaler`, `RobustScaler`, and `Normalizer` powered by Apple Accelerate `vDSP`.

## Overview

Feature scaling is crucial for gradient-based estimators (Neural Networks, Logistic Regression) and distance-based estimators (KNN, DBSCAN, SVM). Without scaling, features with large numeric scales disproportionately dominate distance calculations and gradient updates.

---

## ⚡ Flat 1D Memory Layout & Hardware Vectorization

The public API accepts row arrays (`[[Double]]`), `PreparedNumericBatch` columns, or `DataFrame` columns. Internally, fitted statistics and row-array transforms work on contiguous 1D row-major flat buffers with stride indexing `index = row * cols + col`:

```
Matrix (3 rows x 2 columns)
Row 0: [ 1.0, 200.0 ]
Row 1: [ 2.0, 300.0 ]
Row 2: [ 3.0, 400.0 ]

Contiguous Flat Memory Buffer:
┌───────┬─────────┬───────┬─────────┬───────┬─────────┐
│  1.0  │  200.0  │  2.0  │  300.0  │  3.0  │  400.0  │
└───────┴─────────┴───────┴─────────┴───────┴─────────┘
 offset:0  offset:1  offset:2  offset:3  offset:4  offset:5
```

`StandardScaler`, `MinMaxScaler` and `RobustScaler` use Accelerate vDSP routines such as `vDSP_meanvD`, `vDSP_svesqD`, `vDSP_minvD` / `vDSP_maxvD`, `vDSP_vsaddD` and `vDSP_vdivD` on these contiguous buffers. `Normalizer` uses plain Swift loops.

---

## 1. `StandardScaler` (Z-Score Standardization)

Transforms features to have zero mean (`μ = 0`) and unit variance (`σ² = 1`):

> **Formula:** `z = (x - μ) / σ`

```swift
import Foundation
import SwiftPreprocessing

// 1. Prepare a dataset: 3 rows x 2 columns
let data: [[Double]] = [
    [1.0, 200.0],
    [2.0, 300.0],
    [3.0, 400.0]
]

// 2. Fit on training rows, then transform
var scaler = StandardScaler()
try scaler.fit(data)
let scaled = try scaler.transform(data)

print("=== Standard Scaled Values ===")
for (r, row) in scaled.enumerated() {
    print("Row \(r): [\(row.map { String(format: "%+.4f", $0) }.joined(separator: ", "))]")
}
```

---

## 2. `MinMaxScaler` (Bounded Range Scaling)

Linearly transforms features into a bounded range `[a, b]` (defaults to `[0, 1]`):

> **Formula:** `x' = a + ((x - x_min) / (x_max - x_min)) · (b - a)`

```swift
import SwiftPreprocessing

let data: [[Double]] = [[1.0, 200.0], [2.0, 300.0], [3.0, 400.0]]
var minMax = MinMaxScaler(range: (0.0, 1.0))
let normalized = try minMax.fitTransform(data)

print("Min-Max scaled to [0, 1]: \(normalized)")
```

---

## 3. `RobustScaler` (Median & IQR Scaling)

When datasets contain extreme outliers, mean and standard deviation are distorted. `RobustScaler` scales features using the **Median** and **Interquartile Range (IQR = Q3 - Q1)**:

> **Formula:** `x' = (x - Median) / IQR`

```swift
import SwiftPreprocessing

// Dataset with an extreme outlier in column 1
let outlierData: [[Double]] = [
    [1.0, 10.0],
    [2.0, 11.0],
    [2.1, 12.0],
    [2.2, 11.5],
    [3.0, 1000.0] // extreme outlier
]

var robust = RobustScaler()
let robustScaled = try robust.fitTransform(outlierData)

print("Robust scaled IQR data: \(robustScaled)")
```

---

## 4. `Normalizer` (Row-wise Unit Norm Vector Scaling)

Scales each sample independently to have unit L1, L2, or Max norm:

```swift
import SwiftPreprocessing

let data: [[Double]] = [[3.0, 4.0], [1.0, 0.0]]
var normalizer = Normalizer(norm: .l2)
let l2Normalized = try normalizer.fitTransform(data)   // [[0.6, 0.8], [1.0, 0.0]]
```

> **Memory & Performance Tip:**
> The scalers fit and transform `Double` values on the CPU. Convert to `Float` after scaling if a downstream model or MLX tensor needs single precision.
