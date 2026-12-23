# ``SwiftForecast``

@Metadata {
    @Available(macOS, introduced: "26.0")
    @Available(iOS, introduced: "26.0")
    @Available(iPadOS, introduced: "26.0")
    @Available(visionOS, introduced: "26.0")
}

Time Series & Volatility Forecasting Models.

## Overview

`SwiftForecast` delivers univariate time series forecasting, ARMA/ARIMA modeling, GARCH volatility, and state-space Kalman filtering.

### Key Capabilities

- **Statistical Models**: `ARIMA(p, d, q)` and Seasonal `SARIMA` for trend and seasonality forecasting.
- **Exponential Smoothing**: Holt-Winters single, double, and triple exponential smoothing with analytical 95% confidence intervals (`lowerBound`, `upperBound`).
- **Anomaly Detection**: `TimeSeriesAnomalyDetector` flags points whose seasonal-decomposition residual has a robust (Median Absolute Deviation) z-score above a threshold, capped at a maximum anomaly fraction. It is not the Seasonal Hybrid ESD test.
- **Volatility Modeling**: `GARCHModel` for financial volatility forecasting.
- **Nonlinear & Dynamic Systems**: `KoopmanOperator` for Extended Dynamic Mode Decomposition (EDMD) and spectral analysis.
- **Decomposition & Filtering**: Additive/multiplicative `TimeSeriesDecomposition` and 1D `KalmanFilter`.

### Example Usage

```swift
import SwiftForecast

let timeSeries: [Double] = [112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118]
let arima = try ARIMAModel(p: 1, d: 1, q: 1)
try await arima.fit(series: timeSeries)
let forecast = try await arima.forecast(horizon: 6).forecast.predictions
```

## Topics

### Guides & Tutorials
- <doc:ArimaAndSarima>
- <doc:AutoARIMAParallel>
- <doc:SmoothingAndDecomposition>
- <doc:KoopmanOperator>

