# Time Series Decomposition & Forecasting with SwiftForecast

Perform classical time series decomposition, SARIMA forecasting, and Kalman filtering.

## Overview

`SwiftForecast` provides high-performance vectorized time series tools designed for financial modeling, signal processing, and predictive analytics.

### 1. Classical Decomposition

```swift
import SwiftForecast

// Four years of synthetic monthly sales: trend + yearly seasonality
let values: [Double] = (0..<48).map { (t: Int) -> Double in
    let month: Double = Double(t)
    return 100 + month + 10 * sin(2 * Double.pi * month / 12)
}
let decomp = try TimeSeriesDecomposition.decompose(
    series: values,
    period: 12,
    model: .additive
)

print("Trend:", decomp.trend)
print("Seasonal:", decomp.seasonal)
print("Residuals:", decomp.residual)
```

### 2. Auto-Regressive Integrated Moving Average (ARIMA)

```swift
let values: [Double] = (0..<48).map { (t: Int) -> Double in
    let month: Double = Double(t)
    return 100 + month + 10 * sin(2 * Double.pi * month / 12)
}
let arima = try ARIMAModel(p: 1, d: 1, q: 1)
try await arima.fit(series: values)

let forecasts = try await arima.forecast(horizon: 6).forecast.predictions
print("6-Month Forecast:", forecasts)
```

### 3. GARCH Volatility Modeling

```swift
// Daily log returns
let stockReturns: [Double] = (0..<250).map { (t: Int) -> Double in
    let day: Double = Double(t)
    return 0.01 * sin(day * 0.7) + 0.004 * cos(day * 2.3)
}
let garch = try GARCHModel(p: 1, q: 1)
try await garch.fit(series: stockReturns)
let volatility = try await garch.forecastVolatility(steps: 5)
```
