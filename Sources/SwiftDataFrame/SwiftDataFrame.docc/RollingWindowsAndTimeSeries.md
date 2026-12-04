# Rolling Windows & Time-Series Transformations

Compute sliding window aggregations, exponentially weighted moving averages, and lagged time-series features.

## Overview

Financial and sensor time-series require localized window computations to capture trends, momentum, and volatility over time.

## 1. Rolling Moving Averages & Volatility

```swift
import SwiftDataFrame

let priceDF = try DataFrame(columns: [
    TypedColumn<Double>(name: "price", values: [100.0, 102.0, 101.5, 105.0, 107.0, 106.5, 110.0])
])

// Add a 1-period lagged column for autoregression
let laggedDF = try priceDF.withLaggedColumn(column: "price", by: 1, newName: "price_lag1")
```

## 2. Exponentially Weighted Moving Average (EMA)

`DataFrame.withEWMA(column:alpha:)` (from `SwiftPreprocessing`) applies

> **Formula:** `EMA_t = α · x_t + (1 - α) · EMA_{t-1}`

with the smoothing factor `α` you pass. For a span of `N` periods, use `α = 2 / (N + 1)`. Exponential smoothing reduces high-frequency noise but lags the input; it does not preserve phase.

Rolling means and standard deviations come from `withRollingMean(column:window:)` and `withRollingStd(column:window:)`, also in `SwiftPreprocessing`. `withLaggedColumn(column:by:newName:)` is part of `SwiftDataFrame`.

## Topics

### Time Series APIs
- ``DataFrame/withLaggedColumn(column:by:newName:)``
