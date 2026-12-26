import Foundation

/// Decomposed time series components.
public struct DecompositionResult: Sendable {
    /// The trend.
    public let trend: [Double]
    /// The seasonal.
    public let seasonal: [Double]
    /// The residual.
    public let residual: [Double]
    /// The original.
    public let original: [Double]
    
    /// Creates a new instance.
    /// - Parameters:
    ///   - trend: The trend.
    ///   - seasonal: The seasonal.
    ///   - residual: The residual.
    ///   - original: The original.
    public init(trend: [Double], seasonal: [Double], residual: [Double], original: [Double]) {
        self.trend = trend
        self.seasonal = seasonal
        self.residual = residual
        self.original = original
    }
}

/// Forecast output with optional confidence intervals.
public struct ForecastResult: Sendable {
    /// The predictions.
    public let predictions: [Double]
    /// The lower bound.
    public let lowerBound: [Double]?
    /// The upper bound.
    public let upperBound: [Double]?
    /// The fitted values.
    public let fittedValues: [Double]
    /// The residuals.
    public let residuals: [Double]
    /// The aic.
    public let aic: Double?
    /// The mse.
    public let mse: Double
    /// The mae.
    public let mae: Double
    
    /// Creates a new instance.
    /// - Parameters:
    ///   - predictions: The predictions.
    ///   - lowerBound: The lower bound.
    ///   - upperBound: The upper bound.
    ///   - fittedValues: The fitted values.
    ///   - residuals: The residuals.
    ///   - aic: The aic.
    ///   - mse: The mse.
    ///   - mae: The mae.
    public init(
        predictions: [Double],
        lowerBound: [Double]? = nil,
        upperBound: [Double]? = nil,
        fittedValues: [Double],
        residuals: [Double],
        aic: Double? = nil,
        mse: Double,
        mae: Double
    ) {
        self.predictions = predictions
        self.lowerBound = lowerBound
        self.upperBound = upperBound
        self.fittedValues = fittedValues
        self.residuals = residuals
        self.aic = aic
        self.mse = mse
        self.mae = mae
    }
}

/// ARIMA/SARIMA-specific result.
public struct ARIMAResult: Sendable {
    /// The non-seasonal order (p, d, q).
    public let order: (p: Int, d: Int, q: Int)
    /// The seasonal order (P, D, Q, s), or nil if non-seasonal.
    public let seasonalOrder: (P: Int, D: Int, Q: Int, s: Int)?
    /// The ar coefficients.
    public let arCoefficients: [Double]
    /// The ma coefficients.
    public let maCoefficients: [Double]
    /// The intercept.
    public let intercept: Double
    /// The exog coefficients.
    public let exogCoefficients: [Double]
    /// The forecast.
    public let forecast: ForecastResult
    
    /// Creates a new instance of ARIMAResult.
    /// - Parameters:
    ///   - order: ARIMA (p, d, q) order tuple.
    ///   - seasonalOrder: Optional SARIMA (P, D, Q, s) seasonal order tuple.
    ///   - arCoefficients: Fitted Autoregressive (AR) coefficients.
    ///   - maCoefficients: Fitted Moving Average (MA) coefficients.
    ///   - intercept: Model intercept parameter.
    ///   - exogCoefficients: Exogenous variable regression coefficients.
    ///   - forecast: Forecast result containing predictions and confidence intervals.
    public init(
        order: (p: Int, d: Int, q: Int),
        seasonalOrder: (P: Int, D: Int, Q: Int, s: Int)? = nil,
        arCoefficients: [Double],
        maCoefficients: [Double],
        intercept: Double,
        exogCoefficients: [Double] = [],
        forecast: ForecastResult
    ) {
        self.order = order
        self.seasonalOrder = seasonalOrder
        self.arCoefficients = arCoefficients
        self.maCoefficients = maCoefficients
        self.intercept = intercept
        self.exogCoefficients = exogCoefficients
        self.forecast = forecast
    }
}
/// Kalman Filter state estimate.
public struct KalmanState: Sendable, Codable, Equatable {
    /// The mean.
    public let mean: [Double]      // state vector x̂
    /// The covariance.
    public let covariance: [[Double]] // P matrix (row-major 2D)
    
    /// Creates a new instance.
    /// - Parameters:
    ///   - mean: The mean.
    ///   - covariance: The covariance.
    public init(mean: [Double], covariance: [[Double]]) {
        self.mean = mean
        self.covariance = covariance
    }
}
