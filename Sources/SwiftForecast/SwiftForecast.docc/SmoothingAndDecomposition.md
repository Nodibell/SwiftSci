# Time Series Forecasting, Smoothing & Kalman Filtering

Model trends, seasonality, volatility, and dynamic state transitions using `ExponentialSmoothing`, `NelderMead`, `KalmanFilter`, `GARCHModel`, and `TimeSeriesDecomposition`.

## Overview

Temporal data analysis requires separating underlying long-term trends, periodic seasonal patterns, and random innovations. `SwiftForecast` provides hardware-accelerated time-series models leveraging Apple Accelerate FFT convolution and LAPACK linear solvers.

---

## 1. Holt-Winters Exponential Smoothing & Nelder-Mead Optimization

`ExponentialSmoothing` models level (`α`), trend (`β`), and seasonal (`γ`) components with additive or multiplicative adjustments:

> **Additive Formulation:** `ŷ_{t+h|t} = ℓ_t + h · b_t + s_{t+h-m(k+1)}`

Parameters `α, β, γ` are automatically optimized using the **Nelder-Mead simplex optimizer** minimizing Mean Squared Error (MSE):

```swift
import Foundation
import SwiftForecast

// 1. Synthetic monthly seasonal dataset (36 observations, 3 years)
let series = (0..<36).map { t in
    let trend = 10.0 + Double(t) * 0.5
    let seasonal = sin(Double(t % 12) * 2.0 * Double.pi / 12.0) * 3.0
    return trend + seasonal + Double.random(in: -0.2...0.2)
}

// 2. Configure additive Holt-Winters (ETS(A,A,A)) with a 12-month season
let model = ETSModel(error: .additive, trend: .additive, seasonal: .additive, period: 12)

// 3. Fit smoothing parameters via Nelder-Mead simplex search
try await model.fit(series: series)

let (alpha, beta, gamma) = (await model.alpha, await model.beta, await model.gamma)
print("Optimized Parameters: alpha=\(String(format: "%.3f", alpha)), beta=\(String(format: "%.3f", beta)), gamma=\(String(format: "%.3f", gamma))")

// 4. Forecast future periods
let forecast = try await model.forecast(steps: 12)
print("12-Month Out-of-Sample Forecast: \(forecast)")
```

---

## 2. High-Performance 1D Kalman Filter (LAPACK `dgesv`)

`KalmanFilter` estimates the hidden state vector of a linear dynamic system over time from noisy observations. The implementation uses contiguous 1D flat buffers and solves the innovation system with LAPACK `dgesv`, falling back to an SVD Moore-Penrose pseudo-inverse when the innovation covariance is singular or ill-conditioned:

> **State Prediction:** `x_{k|k-1} = F_k · x_{k-1|k-1} + B_k · u_k`  
> **Covariance Prediction:** `P_{k|k-1} = F_k · P_{k-1|k-1} · F_k^T + Q_k`  
> **Kalman Gain:** `K_k = P_{k|k-1} · H_k^T · (H_k · P_{k|k-1} · H_k^T + R_k)^{-1}`

```swift
import SwiftForecast

// 1. Configure 2D state system: [position, velocity] with 1D observation [position]
let stateDim = 2
let obsDim = 1

let kf = try KalmanFilter(stateSize: stateDim, observationSize: obsDim)

// State transition F: position += dt * velocity
try await kf.setTransitionMatrix([[1.0, 1.0],
                                  [0.0, 1.0]])
// Observation H: we measure position only
try await kf.setObservationMatrix([[1.0, 0.0]])
// Process noise Q and measurement noise R
try await kf.setProcessNoise([[0.01, 0.0],
                              [0.0, 0.01]])
try await kf.setMeasurementNoise([[0.1]])
// Initial state and covariance
try await kf.setInitialState(mean: [0.0, 1.0], covariance: [[1.0, 0.0],
                                                             [0.0, 1.0]])

// 2. Filter a noisy trajectory (predict + update per observation)
let noisyMeasurements: [[Double]] = [[0.95], [2.05], [2.98], [4.12], [5.01]]
let states = try await kf.filter(observations: noisyMeasurements)

print("=== Kalman Filtering Updates ===")
for (step, state) in states.enumerated() {
    print("Step \(step + 1): Position=\(String(format: "%.3f", state.mean[0])), Velocity=\(String(format: "%.3f", state.mean[1]))")
}
```

---

## 3. Classical Moving-Average Seasonal Decomposition

Separate series into Trend, Seasonal, and Residual components using a centered finite-impulse-response moving-average trend filter and equal-phase seasonal averaging (classical decomposition, **not** LOESS-based STL):

<!-- docc-snippet-setup
let series: [Double] = (0..<36).map { (t: Int) -> Double in
    let trend = 10.0 + Double(t) * 0.5
    return trend + 3.0 * sin(2.0 * Double.pi * Double(t % 12) / 12.0)
}
-->
```swift
let decomp = try TimeSeriesDecomposition.decompose(series: series, period: 12, model: .additive)

print("Extracted Trend Component count: \(decomp.trend.filter { !$0.isNaN }.count)")
print("Seasonal Component Cycle: \(decomp.seasonal.prefix(12))")
```
