import Foundation
import Accelerate
import SwiftDataFrame
import SwiftStats

/// Parameter estimation method for ARIMA models.
public enum ARIMAEstimationMethod: String, Sendable, CaseIterable, Codable {
    /// High-speed conditional two-stage least-squares regression (Hannan-Rissanen heuristic).
    case hannanRissanen = "hannan_rissanen"
}

/// AutoRegressive Integrated Moving Average (ARIMA) time-series forecasting model actor.
///
/// Implements ARIMA(p, d, q) forecasting utilizing vectorized two-stage Hannan-Rissanen conditional
/// least-squares parameter estimation. High-order AR approximation is used to initialize moving-average residuals,
/// followed by multi-variable linear regression.
public actor ARIMAModel {
    /// The order (p, d, q).
    public let order: (p: Int, d: Int, q: Int)
    
    /// The parameter estimation method used for this model.
    public let estimationMethod: ARIMAEstimationMethod
    
    public private(set) var arCoefficients: [Double] = []
    public private(set) var maCoefficients: [Double] = []
    public private(set) var intercept: Double = 0.0
    
    public private(set) var exogCoefficients: [Double] = []
    private var regIntercept: Double = 0.0
    private var fittedExog: [[Double]]? = nil
    public private(set) var hasExog = false
    
    private var series: [Double] = []
    private var diffSeries: [Double] = []
    /// One-step-ahead in-sample fitted values on the original data scale (`count == series.count`).
    /// Initial boundary indices `0..<order.d` retain seed observations; for `t >= order.d`,
    /// `fittedValues[t] == series[t] - residuals[t - order.d]`.
    public private(set) var fittedValues: [Double] = []
    /// One-step-ahead conditional innovations (`count == series.count - order.d`), aligned so that
    /// `residuals[t - order.d] == series[t] - fittedValues[t]` for `t >= order.d`.
    public private(set) var residuals: [Double] = []
    public private(set) var isFitted: Bool = false
    
    internal struct PersistedState: Codable, Sendable {
        let formatVersion: Int
        let p: Int
        let d: Int
        let q: Int
        let estimationMethod: ARIMAEstimationMethod
        let arCoefficients: [Double]
        let maCoefficients: [Double]
        let intercept: Double
        let exogCoefficients: [Double]
        let regIntercept: Double
        let fittedExog: [[Double]]?
        let hasExog: Bool
        let series: [Double]
        let diffSeries: [Double]
        let fittedValues: [Double]
        let residuals: [Double]
    }

    internal init(persistedState state: PersistedState) throws {
        try ForecastPersistence.validateFormatVersion(state.formatVersion, modelName: "ARIMAModel")
        guard state.p >= 0 else { throw ForecastError.invalidAROrder(state.p) }
        guard state.d >= 0 else { throw ForecastError.invalidDifferencing(state.d) }
        guard state.q >= 0 else { throw ForecastError.invalidMAOrder(state.q) }
        let (expectedSeriesCount, seriesCountOverflow) = state.diffSeries.count.addingReportingOverflow(state.d)
        guard !seriesCountOverflow,
              state.arCoefficients.count == state.p,
              state.maCoefficients.count == state.q,
              !state.series.isEmpty,
              !state.diffSeries.isEmpty,
              state.series.count == expectedSeriesCount,
              state.diffSeries.count >= max(state.p, state.q),
              state.fittedValues.count == state.series.count,
              state.residuals.count == state.diffSeries.count else {
            throw ForecastError.invalidParameter("ARIMAModel persisted state has inconsistent dimensions.")
        }
        try ForecastValidation.ensureFinite(state.arCoefficients)
        try ForecastValidation.ensureFinite(state.maCoefficients)
        try ForecastValidation.ensureFinite(state.intercept)
        try ForecastValidation.ensureFinite(state.exogCoefficients)
        try ForecastValidation.ensureFinite(state.regIntercept)
        try ForecastValidation.ensureFinite(state.series)
        try ForecastValidation.ensureFinite(state.diffSeries)
        try ForecastValidation.ensureFinite(state.fittedValues)
        try ForecastValidation.ensureFinite(state.residuals)
        if state.hasExog {
            guard !state.exogCoefficients.isEmpty else {
                throw ForecastError.invalidParameter("ARIMAModel persisted exogenous state is missing coefficients.")
            }
            if let exog = state.fittedExog {
                guard exog.count == state.series.count,
                      exog.allSatisfy({ $0.count == state.exogCoefficients.count }) else {
                    throw ForecastError.invalidParameter("ARIMAModel persisted exogenous matrix dimensions are invalid.")
                }
                for row in exog {
                    try ForecastValidation.ensureFinite(row)
                }
            }
        }

        self.order = (state.p, state.d, state.q)
        self.estimationMethod = state.estimationMethod
        self.arCoefficients = state.arCoefficients
        self.maCoefficients = state.maCoefficients
        self.intercept = state.intercept
        self.exogCoefficients = state.exogCoefficients
        self.regIntercept = state.regIntercept
        self.fittedExog = state.fittedExog
        self.hasExog = state.hasExog
        self.series = state.series
        self.diffSeries = state.diffSeries
        self.fittedValues = state.fittedValues
        self.residuals = state.residuals
        self.isFitted = true
    }

    /// Creates a new ARIMA model instance.
    /// - Parameters:
    ///   - p: Autoregressive order \(p \ge 0\).
    ///   - d: Differencing order \(d \ge 0\).
    ///   - q: Moving average order \(q \ge 0\).
    ///   - method: Estimation method (defaults to `.hannanRissanen`).
    /// - Throws: `ForecastError` if orders are negative.
    public init(p: Int, d: Int, q: Int, method: ARIMAEstimationMethod = .hannanRissanen) throws {
        guard p >= 0 else { throw ForecastError.invalidAROrder(p) }
        guard d >= 0 else { throw ForecastError.invalidDifferencing(d) }
        guard q >= 0 else { throw ForecastError.invalidMAOrder(q) }
        self.order = (p, d, q)
        self.estimationMethod = method
    }
    
    private struct FittedSnapshot {
        let isFitted: Bool
        let arCoefficients: [Double]
        let maCoefficients: [Double]
        let intercept: Double
        let exogCoefficients: [Double]
        let regIntercept: Double
        let fittedExog: [[Double]]?
        let hasExog: Bool
        let series: [Double]
        let diffSeries: [Double]
        let fittedValues: [Double]
        let residuals: [Double]
    }

    private func captureFittedSnapshot() -> FittedSnapshot {
        FittedSnapshot(
            isFitted: isFitted,
            arCoefficients: arCoefficients,
            maCoefficients: maCoefficients,
            intercept: intercept,
            exogCoefficients: exogCoefficients,
            regIntercept: regIntercept,
            fittedExog: fittedExog,
            hasExog: hasExog,
            series: series,
            diffSeries: diffSeries,
            fittedValues: fittedValues,
            residuals: residuals
        )
    }

    private func restoreFittedSnapshot(_ snapshot: FittedSnapshot) {
        self.isFitted = snapshot.isFitted
        self.arCoefficients = snapshot.arCoefficients
        self.maCoefficients = snapshot.maCoefficients
        self.intercept = snapshot.intercept
        self.exogCoefficients = snapshot.exogCoefficients
        self.regIntercept = snapshot.regIntercept
        self.fittedExog = snapshot.fittedExog
        self.hasExog = snapshot.hasExog
        self.series = snapshot.series
        self.diffSeries = snapshot.diffSeries
        self.fittedValues = snapshot.fittedValues
        self.residuals = snapshot.residuals
    }

    private func resetFittedState() {
        self.isFitted = false
        self.arCoefficients = []
        self.maCoefficients = []
        self.intercept = 0.0
        self.exogCoefficients = []
        self.regIntercept = 0.0
        self.fittedExog = nil
        self.hasExog = false
        self.series = []
        self.diffSeries = []
        self.fittedValues = []
        self.residuals = []
    }

    /// Fits the ARIMA model on the series using Hannan-Rissanen conditional OLS.
    ///
    /// Fitting is transactional: if refitting fails, the previously fitted state and forecasts are preserved unchanged.
    /// - Parameters:
    ///   - series: 1D temporal time-series observations array.
    ///   - exog: Exogenous explanatory regressors array.
    /// - Throws: `ForecastError` if series length is insufficient, values contain NaNs/Infs,
    ///   estimated moving-average coefficients are non-invertible, or residuals/fitted values become non-finite.
    public func fit(series: [Double], exog: [[Double]]? = nil) async throws {
        let previousState = captureFittedSnapshot()
        resetFittedState()
        do {
            try performFit(series: series, exog: exog)
        } catch {
            restoreFittedSnapshot(previousState)
            throw error
        }
    }

    private func performFit(series: [Double], exog: [[Double]]? = nil) throws {
        let n = series.count
        guard n > 0 else { throw ForecastError.emptyTimeSeries }
        
        let minLen = order.p + order.d + order.q + 2
        guard n >= minLen else {
            throw ForecastError.insufficientLength(minimum: minLen, got: n)
        }
        try ForecastValidation.ensureFinite(series)
        
        var arimaTargetSeries = series
        
        if let exog = exog {
            guard exog.count == n else {
                throw ForecastError.matrixDimensionMismatch(expectedRows: n, expectedCols: 1, gotRows: exog.count, gotCols: 1)
            }
            let numExog = exog[0].count
            guard numExog > 0 else {
                throw ForecastError.matrixDimensionMismatch(expectedRows: n, expectedCols: 1, gotRows: n, gotCols: 0)
            }
            for row in exog {
                guard row.count == numExog else {
                    throw ForecastError.matrixDimensionMismatch(expectedRows: n, expectedCols: numExog, gotRows: n, gotCols: row.count)
                }
                try ForecastValidation.ensureFinite(row)
            }
            
            // Fit OLS regression: series = exog * beta + intercept
            let numCoeffsReg = numExog + 1
            let (regMatrixSize, regOverflow) = n.multipliedReportingOverflow(by: numCoeffsReg)
            guard !regOverflow else {
                throw ForecastError.resourceLimitExceeded(
                    resource: .backendWorkspace,
                    detail: "ARIMA exogenous design matrix dimensions \(n)x\(numCoeffsReg) overflow allocation size."
                )
            }
            var XMatReg = [Double](repeating: 0.0, count: regMatrixSize)
            for i in 0..<n {
                XMatReg[i * numCoeffsReg + 0] = 1.0 // intercept
                for j in 0..<numExog {
                    XMatReg[i * numCoeffsReg + 1 + j] = exog[i][j]
                }
            }
            
            let coeffsReg = try solveLeastSquares(X: XMatReg, y: series, rows: n, cols: numCoeffsReg)
            self.regIntercept = coeffsReg[0]
            self.exogCoefficients = Array(coeffsReg[1...numExog])
            self.fittedExog = exog
            self.hasExog = true
            
            // Compute residuals (which will be fitted by ARIMA)
            var residualsReg = [Double](repeating: 0.0, count: n)
            for i in 0..<n {
                var regVal = regIntercept
                for j in 0..<numExog {
                    regVal += exogCoefficients[j] * exog[i][j]
                }
                residualsReg[i] = series[i] - regVal
            }
            try ForecastValidation.ensureFinite(residualsReg)
            arimaTargetSeries = residualsReg
        } else {
            self.hasExog = false
            self.regIntercept = 0.0
            self.exogCoefficients = []
            self.fittedExog = nil
        }
        
        self.series = arimaTargetSeries
        // 1. Difference the series d times
        var current = arimaTargetSeries
        for _ in 0..<order.d {
            var diff = [Double](repeating: 0.0, count: current.count - 1)
            for i in 0..<(current.count - 1) {
                diff[i] = current[i + 1] - current[i]
            }
            current = diff
        }
        try ForecastValidation.ensureFinite(current)
        self.diffSeries = current
        
        let nDiff = diffSeries.count
        
        // Handle trivial ARIMA(0, 0, 0)
        if order.p == 0 && order.q == 0 {
            let localIntercept = vDSP.mean(diffSeries)
            try ForecastValidation.ensureFinite(localIntercept)
            let localFittedDiff = [Double](repeating: localIntercept, count: nDiff)
            var localResiduals = [Double](repeating: 0.0, count: nDiff)
            for i in 0..<nDiff {
                localResiduals[i] = diffSeries[i] - localIntercept
            }
            try ForecastValidation.ensureFinite(localResiduals)
            let integratedARIMA = try integrate(fittedDiff: localFittedDiff, original: self.series, d: order.d)
            let integratedFitted = withExogenousComponent(integratedARIMA, exog: exog)
            try ForecastValidation.ensureFinite(integratedFitted)
            
            self.intercept = localIntercept
            self.arCoefficients = []
            self.maCoefficients = []
            self.residuals = localResiduals
            self.fittedValues = integratedFitted
            self.isFitted = true
            return
        }
        
        // 2. High-order AR model to estimate initial residuals (Hannan-Rissanen Step 1)
        // Cap k so Step-1 AR fit remains overdetermined (nDiff - k >= 1 + k + 1 => k <= (nDiff - 2) / 2).
        let minRequiredDiff = Swift.max(order.p + order.q + 2, 4)
        guard nDiff >= minRequiredDiff else {
            throw ForecastError.insufficientLength(minimum: minRequiredDiff + order.d, got: n)
        }
        let k = Swift.min(Swift.max(order.p + order.q, 4), Swift.max((nDiff - 2) / 2, 1))
        
        let highArCoeffs = try fitAR(series: diffSeries, order: k)
        
        // Compute residuals from this high-order AR model
        var estResiduals = [Double](repeating: 0.0, count: nDiff)
        for t in k..<nDiff {
            var val = highArCoeffs[0] // intercept
            for i in 0..<k {
                val += highArCoeffs[1 + i] * diffSeries[t - 1 - i]
            }
            estResiduals[t] = diffSeries[t] - val
        }
        try ForecastValidation.ensureFinite(estResiduals)
        
        // 3. Conditional OLS for ARIMA(p, 0, q) on diffSeries (Hannan-Rissanen Step 2)
        let startIdx = Swift.max(order.p, order.q)
        let numSamples = nDiff - startIdx
        let numCoeffs = 1 + order.p + order.q
        
        var yVec = [Double](repeating: 0.0, count: numSamples)
        let (designSize, designOverflow) = numSamples.multipliedReportingOverflow(by: numCoeffs)
        guard !designOverflow else {
            throw ForecastError.resourceLimitExceeded(
                resource: .backendWorkspace,
                detail: "ARIMA design matrix dimensions \(numSamples)x\(numCoeffs) overflow allocation size."
            )
        }
        var XMat = [Double](repeating: 0.0, count: designSize)
        
        for i in 0..<numSamples {
            let t = i + startIdx
            yVec[i] = diffSeries[t]
            
            // Intercept
            XMat[i * numCoeffs + 0] = 1.0
            
            // AR terms
            for j in 0..<order.p {
                XMat[i * numCoeffs + 1 + j] = diffSeries[t - 1 - j]
            }
            
            // MA terms
            for j in 0..<order.q {
                XMat[i * numCoeffs + 1 + order.p + j] = estResiduals[t - 1 - j]
            }
        }
        
        let coeffs = try solveLeastSquares(X: XMat, y: yVec, rows: numSamples, cols: numCoeffs)
        
        let localIntercept = coeffs[0]
        let localAR = order.p > 0 ? Array(coeffs[1...order.p]) : []
        let localMA = order.q > 0 ? Array(coeffs[(1 + order.p)...(order.p + order.q)]) : []
        try ForecastValidation.ensureFinite(localIntercept)
        try ForecastValidation.ensureFinite(localAR)
        try ForecastValidation.ensureFinite(localMA)
        try ForecastValidation.ensureMAInvertible(ma: localMA)
        
        // 4. Compute in-sample fitted values and residuals on differenced series
        var diffFitted = [Double](repeating: 0.0, count: nDiff)
        var diffResiduals = [Double](repeating: 0.0, count: nDiff)
        
        for t in 0..<nDiff {
            if t < startIdx {
                diffFitted[t] = diffSeries[t]
                diffResiduals[t] = 0.0
            } else {
                var val = localIntercept
                for j in 0..<order.p {
                    val += localAR[j] * diffSeries[t - 1 - j]
                }
                for j in 0..<order.q {
                    val += localMA[j] * diffResiduals[t - 1 - j]
                }
                diffFitted[t] = val
                diffResiduals[t] = diffSeries[t] - val
            }
        }
        
        try ForecastValidation.ensureFinite(diffFitted)
        try ForecastValidation.ensureFinite(diffResiduals)
        let integratedARIMA = try integrate(fittedDiff: diffFitted, original: self.series, d: order.d)
        let integratedFitted = withExogenousComponent(integratedARIMA, exog: exog)
        try ForecastValidation.ensureFinite(integratedFitted)

        self.intercept = localIntercept
        self.arCoefficients = localAR
        self.maCoefficients = localMA
        self.residuals = diffResiduals
        self.fittedValues = integratedFitted
        self.isFitted = true
    }
    
    /// Forecasts horizon steps ahead.
    /// - Parameters:
    ///   - horizon: Number of future time steps to forecast ahead.
    ///   - exog: Exogenous explanatory regressors array.
    /// - Throws: `ForecastError` if series length is insufficient, values contain NaNs, or model is unfitted.
    /// - Returns: Fitted ARIMA time-series model.
    public func forecast(horizon: Int, exog: [[Double]]? = nil) throws -> ARIMAResult {
        guard isFitted else {
            throw ForecastError.notFitted
        }
        guard horizon >= 1 else {
            throw ForecastError.invalidHorizon(horizon)
        }
        
        if hasExog {
            guard let exog = exog else {
                throw ForecastError.matrixDimensionMismatch(expectedRows: horizon, expectedCols: exogCoefficients.count, gotRows: 0, gotCols: 0)
            }
            let gotCols = exog.first?.count ?? 0
            guard exog.count == horizon else {
                throw ForecastError.matrixDimensionMismatch(expectedRows: horizon, expectedCols: exogCoefficients.count, gotRows: exog.count, gotCols: gotCols)
            }
            for row in exog {
                guard row.count == exogCoefficients.count else {
                    throw ForecastError.matrixDimensionMismatch(expectedRows: horizon, expectedCols: exogCoefficients.count, gotRows: horizon, gotCols: row.count)
                }
                try ForecastValidation.ensureFinite(row)
            }
        }
        try ForecastValidation.ensureFinite(residuals)
        
        let nDiff = diffSeries.count
        var diffPreds = [Double](repeating: 0.0, count: horizon)
        var allDiffSeries = diffSeries
        var allResiduals = residuals
        
        for h in 0..<horizon {
            let t = nDiff + h
            var val = intercept
            
            // AR part
            for j in 0..<order.p {
                let lagIdx = t - 1 - j
                let lagVal = lagIdx < nDiff ? allDiffSeries[lagIdx] : diffPreds[lagIdx - nDiff]
                val += arCoefficients[j] * lagVal
            }
            
            // MA part (residuals are 0 for out-of-sample)
            for j in 0..<order.q {
                let lagIdx = t - 1 - j
                let lagRes = lagIdx < nDiff ? allResiduals[lagIdx] : 0.0
                val += maCoefficients[j] * lagRes
            }
            
            diffPreds[h] = val
            allDiffSeries.append(val)
            allResiduals.append(0.0) // forecast residual is 0
        }
        
        try ForecastValidation.ensureFinite(diffPreds)

        // Integrate forecasts back to original scale
        let integratedForecastsResiduals = try integrate(fittedDiff: diffPreds, original: series, d: order.d, isForecast: true)
        
        // Calculate final predictions (adding exog part back if needed)
        var finalPredictions = integratedForecastsResiduals
        if hasExog, let exog = exog {
            for h in 0..<horizon {
                var regVal = regIntercept
                for j in 0..<exogCoefficients.count {
                    regVal += exogCoefficients[j] * exog[h][j]
                }
                finalPredictions[h] = integratedForecastsResiduals[h] + regVal
            }
        }
        try ForecastValidation.ensureFinite(finalPredictions)
        
        // Calculate metrics
        let nOriginal = series.count
        var origFitted = Array(fittedValues.prefix(nOriginal))
        while origFitted.count < nOriginal {
            origFitted.append(series.last ?? 0.0)
        }
        
        var originalResiduals = [Double](repeating: 0.0, count: nOriginal)
        vDSP.subtract(series, origFitted, result: &originalResiduals)
        
        let startIdx = Swift.max(order.p, order.q)
        let validResiduals = startIdx < residuals.count ? Array(residuals[startIdx...]) : residuals
        let validCount = Double(validResiduals.count)
        
        let mse = validCount > 0 ? (vDSP.sumOfSquares(validResiduals) / validCount) : 0.0
        let mae = validCount > 0 ? (validResiduals.reduce(0.0) { $0 + abs($1) } / validCount) : 0.0
        
        let aic = validCount > 0 ? (try self.aic()) : 0.0
        try ForecastValidation.ensureFinite(mse)
        try ForecastValidation.ensureFinite(mae)
        try ForecastValidation.ensureFinite(aic)
        
        let forecastResult = ForecastResult(
            predictions: finalPredictions,
            lowerBound: nil,
            upperBound: nil,
            fittedValues: fittedValues,
            residuals: residuals,
            aic: aic,
            mse: mse,
            mae: mae
        )
        
        return ARIMAResult(
            order: order,
            arCoefficients: arCoefficients,
            maCoefficients: maCoefficients,
            intercept: intercept,
            exogCoefficients: exogCoefficients,
            forecast: forecastResult
        )
    }
    
    /// Computes the approximate Akaike Information Criterion (AIC) from conditional least-squares residuals.
    ///
    /// Uses the conditional Gaussian residual-MSE formula `-n/2 * (1 + ln(2*pi*MSE))` derived from the
    /// Hannan-Rissanen two-stage OLS fit (not exact state-space / Kalman Gaussian MLE).
    ///
    /// - Throws: `ForecastError.notFitted` if model has not been fitted, or
    ///   `ForecastError.containsNaN` / `ForecastError.containsInfinity` if residuals or criterion are non-finite.
    /// - Returns: Conditional AIC score as a `Double`.
    ///
    /// ## Complexity
    /// O(1) over precomputed residuals.
    public func aic() throws -> Double {
        let (mse, k, n) = try informationCriterionInputs()
        let score = 2.0 * k + n * log(mse > 0 ? mse : 1e-15) + n * (1.0 + log(2.0 * Double.pi))
        try ForecastValidation.ensureFinite(score)
        return score
    }

    /// Computes the approximate Bayesian Information Criterion (BIC) from conditional least-squares residuals.
    ///
    /// Uses the conditional Gaussian residual-MSE formula derived from the Hannan-Rissanen two-stage
    /// OLS fit (not exact state-space / Kalman Gaussian MLE).
    ///
    /// - Throws: `ForecastError.notFitted` if model has not been fitted, or
    ///   `ForecastError.containsNaN` / `ForecastError.containsInfinity` if residuals or criterion are non-finite.
    /// - Returns: Conditional BIC score as a `Double`.
    ///
    /// ## Complexity
    /// O(1) over precomputed residuals.
    public func bic() throws -> Double {
        let (mse, k, n) = try informationCriterionInputs()
        let score = k * log(n) + n * log(mse > 0 ? mse : 1e-15) + n * (1.0 + log(2.0 * Double.pi))
        try ForecastValidation.ensureFinite(score)
        return score
    }

    private func informationCriterionInputs() throws -> (mse: Double, k: Double, n: Double) {
        guard isFitted else { throw ForecastError.notFitted }
        try ForecastValidation.ensureFinite(residuals)
        guard !residuals.isEmpty else { throw ForecastError.insufficientLength(minimum: 1, got: 0) }
        let startIdx = Swift.max(order.p, order.q)
        let validResiduals = startIdx < residuals.count ? Array(residuals[startIdx...]) : residuals
        let n = Double(validResiduals.count)
        let mse = vDSP.sumOfSquares(validResiduals) / n
        try ForecastValidation.ensureFinite(mse)
        // H-07: Include exogenous coefficients in degrees of freedom penalty
        let k = Double(1 + order.p + order.q + (hasExog ? exogCoefficients.count : 0))
        return (mse, k, n)
    }
    
    // MARK: - Private helper methods
    
    private func fitAR(series: [Double], order k: Int) throws -> [Double] {
        let n = series.count
        let numSamples = n - k
        let numCoeffs = 1 + k
        
        var yVec = [Double](repeating: 0.0, count: numSamples)
        let (designSize, designOverflow) = numSamples.multipliedReportingOverflow(by: numCoeffs)
        guard !designOverflow else {
            throw ForecastError.resourceLimitExceeded(
                resource: .backendWorkspace,
                detail: "ARIMA design matrix dimensions \(numSamples)x\(numCoeffs) overflow allocation size."
            )
        }
        var XMat = [Double](repeating: 0.0, count: designSize)
        
        for i in 0..<numSamples {
            let t = i + k
            yVec[i] = series[t]
            XMat[i * numCoeffs + 0] = 1.0
            for j in 0..<k {
                XMat[i * numCoeffs + 1 + j] = series[t - 1 - j]
            }
        }
        
        return try solveLeastSquares(X: XMat, y: yVec, rows: numSamples, cols: numCoeffs)
    }
    
    private func solveLeastSquares(X: [Double], y: [Double], rows: Int, cols: Int) throws -> [Double] {
        var trans = Int8(78) // 'N'
        var r = LAPACKInteger(rows)
        var c = LAPACKInteger(cols)
        var nrhs = LAPACKInteger(1)
        var ldb = LAPACKInteger(Swift.max(rows, cols))
        var info = LAPACKInteger(0)
        
        // Transpose to column-major
        let (colMajorSize, colMajorOverflow) = rows.multipliedReportingOverflow(by: cols)
        guard !colMajorOverflow else {
            throw ForecastError.resourceLimitExceeded(
                resource: .backendWorkspace,
                detail: "ARIMA least-squares matrix dimensions \(rows)x\(cols) overflow allocation size."
            )
        }
        var AColMajor = [Double](repeating: 0.0, count: colMajorSize)
        for row in 0..<rows {
            for col in 0..<cols {
                AColMajor[col * rows + row] = X[row * cols + col]
            }
        }
        
        var b = [Double](repeating: 0.0, count: Int(ldb))
        for i in 0..<rows {
            b[i] = y[i]
        }
        
        var lwork = LAPACKInteger(-1)
        var workQuery = [Double](repeating: 0.0, count: 1)
        var lda = r
        dgels_wrapper(&trans, &r, &c, &nrhs, &AColMajor, &lda, &b, &ldb, &workQuery, &lwork, &info)
        
        lwork = LAPACKInteger(workQuery[0])
        var work = [Double](repeating: 0.0, count: Int(lwork))
        dgels_wrapper(&trans, &r, &c, &nrhs, &AColMajor, &lda, &b, &ldb, &work, &lwork, &info)
        
        guard info == 0 else {
            throw ForecastError.singularMatrix
        }

        let solution = Array(b[0..<cols])
        try ForecastValidation.ensureFinite(solution)
        return solution
    }
    
    private func integrate(fittedDiff: [Double], original: [Double], d: Int, isForecast: Bool = false) throws -> [Double] {
        if d == 0 {
            return fittedDiff
        }
        
        var current = fittedDiff
        
        // Reconstruct step-by-step
        // If we differenced d times:
        // Let's say d = 1. original is y_0, ..., y_{n-1}. diffSeries is dy_1, ..., dy_{n-1} (dy_i = y_i - y_{i-1}).
        // If isForecast is true:
        //   fittedDiff are predictions for dy_n, dy_{n+1}, ...
        //   We use y_{n-1} as the starting point: y_n = y_{n-1} + dy_n, y_{n+1} = y_n + dy_{n+1}.
        // If isForecast is false:
        //   fittedDiff are fitted values for dy_0, ..., dy_{n-1}.
        //   We reconstruct starting from y_0.
        
        for step in (0..<d).reversed() {
            var reconstructed: [Double] = []
            if isForecast {
                // Determine the correct starting value from the original series
                // For order.d - 1 - step differencing level
                var levelSeries = original
                for _ in 0..<step {
                    var diff = [Double](repeating: 0.0, count: levelSeries.count - 1)
                    for i in 0..<(levelSeries.count - 1) {
                        diff[i] = levelSeries[i + 1] - levelSeries[i]
                    }
                    levelSeries = diff
                }
                
                var lastVal = levelSeries.last ?? 0.0
                for diffVal in current {
                    let val = lastVal + diffVal
                    reconstructed.append(val)
                    lastVal = val
                }
            } else {
                // Fit mode: reconstruct full series of length `n - step`
                var levelSeries = original
                for _ in 0..<step {
                    var diff = [Double](repeating: 0.0, count: levelSeries.count - 1)
                    for i in 0..<(levelSeries.count - 1) {
                        diff[i] = levelSeries[i + 1] - levelSeries[i]
                    }
                    levelSeries = diff
                }
                
                // Reconstruct one-step-ahead levels on original scale from observed levelSeries[i]
                // rather than open-loop cumulative prediction feedback, avoiding random-walk drift.
                reconstructed.reserveCapacity(levelSeries.count)
                reconstructed.append(levelSeries[0])
                for (i, diffVal) in current.enumerated() {
                    reconstructed.append(levelSeries[i] + diffVal)
                }
            }
            current = reconstructed
        }
        
        return current
    }

    private func withExogenousComponent(_ arimaFitted: [Double], exog: [[Double]]?) -> [Double] {
        guard hasExog, let exog = exog else {
            return arimaFitted
        }
        var combined = [Double](repeating: 0.0, count: arimaFitted.count)
        for i in 0..<arimaFitted.count {
            var regVal = regIntercept
            for j in 0..<exogCoefficients.count {
                regVal += exogCoefficients[j] * exog[i][j]
            }
            combined[i] = regVal + arimaFitted[i]
        }
        return combined
    }
}

extension ARIMAModel: Fittable, Persistable {
    internal func persistedState() throws -> PersistedState {
        guard isFitted else { throw ForecastError.notFitted }
        return PersistedState(
            formatVersion: ForecastPersistence.currentFormatVersion,
            p: order.p,
            d: order.d,
            q: order.q,
            estimationMethod: estimationMethod,
            arCoefficients: arCoefficients,
            maCoefficients: maCoefficients,
            intercept: intercept,
            exogCoefficients: exogCoefficients,
            regIntercept: regIntercept,
            fittedExog: fittedExog,
            hasExog: hasExog,
            series: series,
            diffSeries: diffSeries,
            fittedValues: fittedValues,
            residuals: residuals
        )
    }

    /// Fits the ARIMA model on a 1D time series (`Fittable` conformance).
    /// - Parameter input: 1D temporal time-series observations array.
    /// - Throws: `ForecastError` if validation or fitting fails.
    public func fit(_ input: [Double]) async throws {
        try await fit(series: input)
    }

    /// Saves the full fitted `ARIMAModel` state to `url`.
    /// - Parameter url: Destination file URL.
    /// - Throws: `ForecastError.notFitted` if the model is not fitted, or an I/O / encoding error.
    public func save(to url: URL) async throws {
        let state = try persistedState()
        try ForecastPersistence.save(state, to: url)
    }

    /// Loads a previously saved `ARIMAModel` from `url` without retraining.
    /// - Parameter url: Source file URL written by ``save(to:)``.
    /// - Returns: A restored `ARIMAModel` ready for forecasting.
    /// - Throws: An error if reading, decoding, or state validation fails.
    public static func load(from url: URL) async throws -> ARIMAModel {
        let state = try ForecastPersistence.load(PersistedState.self, from: url)
        return try ARIMAModel(persistedState: state)
    }
}
