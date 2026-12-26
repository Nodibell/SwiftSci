import Foundation
import Accelerate
import SwiftDataFrame

/// Represents smoothing method.
public enum SmoothingMethod: Sendable, Codable {
    case simple
    case double(beta: Double)
    case holtWinters(beta: Double, gamma: Double, period: Int, seasonal: DecompositionModel)
}

/// Exponential Smoothing time-series forecasting model actor.
public actor ExponentialSmoothing {
    /// The method.
    public let method: SmoothingMethod
    private var alphaInput: Double?
    
    private var alpha: Double = 0.5
    private var beta: Double = 0.1
    private var gamma: Double = 0.1
    
    private var series: [Double] = []
    private var level: [Double] = []
    private var trend: [Double] = []
    private var seasonal: [Double] = []
    private var fitted: [Double] = []
    private var isFitted = false
    
    private struct PersistedState: Codable, Sendable {
        let formatVersion: Int
        let method: SmoothingMethod
        let alphaInput: Double?
        let alpha: Double
        let beta: Double
        let gamma: Double
        let series: [Double]
        let level: [Double]
        let trend: [Double]
        let seasonal: [Double]
        let fitted: [Double]
    }

    private init(persistedState state: PersistedState) throws {
        try ForecastPersistence.validateFormatVersion(state.formatVersion, modelName: "ExponentialSmoothing")
        guard !state.series.isEmpty,
              state.level.count == state.series.count,
              state.trend.count == state.series.count,
              state.fitted.count == state.series.count else {
            throw ForecastError.invalidParameter("ExponentialSmoothing persisted state has inconsistent dimensions.")
        }
        let requiredLen: Int
        switch state.method {
        case .simple:
            requiredLen = 2
        case .double(let fixedBeta):
            guard fixedBeta.isFinite, fixedBeta > 0, fixedBeta < 1 else {
                throw ForecastError.invalidBeta(fixedBeta)
            }
            requiredLen = 3
        case let .holtWinters(fixedBeta, fixedGamma, period, _):
            guard fixedBeta.isFinite, fixedBeta > 0, fixedBeta < 1 else {
                throw ForecastError.invalidBeta(fixedBeta)
            }
            guard fixedGamma.isFinite, fixedGamma > 0, fixedGamma < 1 else {
                throw ForecastError.invalidGamma(fixedGamma)
            }
            guard period >= 2 else { throw ForecastError.invalidSeasonalPeriod(period) }
            let (twoPeriods, overflow) = period.multipliedReportingOverflow(by: 2)
            guard !overflow else { throw ForecastError.invalidSeasonalPeriod(period) }
            requiredLen = twoPeriods
            guard state.seasonal.count == state.series.count else {
                throw ForecastError.invalidParameter("ExponentialSmoothing persisted seasonal components do not match series length.")
            }
        }
        guard state.series.count >= requiredLen else {
            throw ForecastError.insufficientLength(minimum: requiredLen, got: state.series.count)
        }
        if let alphaInput = state.alphaInput {
            try ForecastValidation.ensureFinite(alphaInput)
            guard alphaInput > 0 && alphaInput < 1 else {
                throw ForecastError.invalidAlpha(alphaInput)
            }
        }
        try ForecastValidation.ensureFinite(state.alpha)
        guard state.alpha > 0 && state.alpha < 1 else {
            throw ForecastError.invalidAlpha(state.alpha)
        }
        try ForecastValidation.ensureFinite(state.beta)
        try ForecastValidation.ensureFinite(state.gamma)
        if case .double = state.method {
            guard state.beta > 0 && state.beta < 1 else { throw ForecastError.invalidBeta(state.beta) }
        }
        if case .holtWinters = state.method {
            guard state.beta > 0 && state.beta < 1 else { throw ForecastError.invalidBeta(state.beta) }
            guard state.gamma > 0 && state.gamma < 1 else { throw ForecastError.invalidGamma(state.gamma) }
        }
        try ForecastValidation.ensureFinite(state.series)
        try ForecastValidation.ensureFinite(state.level)
        try ForecastValidation.ensureFinite(state.trend)
        try ForecastValidation.ensureFinite(state.seasonal)
        try ForecastValidation.ensureFinite(state.fitted)

        self.method = state.method
        self.alphaInput = state.alphaInput
        self.alpha = state.alpha
        self.beta = state.beta
        self.gamma = state.gamma
        self.series = state.series
        self.level = state.level
        self.trend = state.trend
        self.seasonal = state.seasonal
        self.fitted = state.fitted
        self.isFitted = true
    }

    /// Creates a new instance.
    /// - Parameters:
    ///   - method: The method.
    ///   - alpha: The alpha.
    public init(method: SmoothingMethod, alpha: Double? = nil) {
        self.method = method
        self.alphaInput = alpha
    }
    
    /// Fits the exponential smoothing model to the series.
    /// - Parameters:
    ///   - series: 1D temporal time-series observations array.
    /// - Throws: `ForecastError` if series length is insufficient, values contain NaNs, or model is unfitted.
    public func fit(series: [Double]) async throws {
        guard !series.isEmpty else {
            throw ForecastError.emptyTimeSeries
        }
        if series.contains(where: { $0.isNaN }) {
            throw ForecastError.containsNaN
        }
        if series.contains(where: { $0.isInfinite }) {
            throw ForecastError.containsInfinity
        }
        
        let minLen: Int
        switch method {
        case .simple: minLen = 2
        case .double: minLen = 3
        case let .holtWinters(_, _, period, _):
            // Validate seasonal period >= 2 before minimum length check
            guard period >= 2 else {
                throw ForecastError.invalidSeasonalPeriod(period)
            }
            minLen = period * 2
        }
        
        guard series.count >= minLen else {
            throw ForecastError.insufficientLength(minimum: minLen, got: series.count)
        }
        
        let snapshot = (
            alpha: self.alpha,
            beta: self.beta,
            gamma: self.gamma,
            series: self.series,
            level: self.level,
            trend: self.trend,
            seasonal: self.seasonal,
            fitted: self.fitted,
            isFitted: self.isFitted
        )
        do {
            self.series = series
            // Optimize hyperparameters if needed
            try await optimizeParameters()
            // Final run with optimized parameters
            try runSmoothing(alpha: self.alpha, beta: self.beta, gamma: self.gamma)
            self.isFitted = true
        } catch {
            self.alpha = snapshot.alpha
            self.beta = snapshot.beta
            self.gamma = snapshot.gamma
            self.series = snapshot.series
            self.level = snapshot.level
            self.trend = snapshot.trend
            self.seasonal = snapshot.seasonal
            self.fitted = snapshot.fitted
            self.isFitted = snapshot.isFitted
            throw error
        }
    }
    
    /// Forecast horizon steps ahead.
    /// - Parameters:
    ///   - horizon: Number of future time steps to forecast ahead.
    /// - Throws: `ForecastError` if series length is insufficient, values contain NaNs, or model is unfitted.
    /// - Returns: `ForecastResult` containing point predictions and confidence interval bounds.
    public func forecast(horizon: Int) throws -> ForecastResult {
        guard isFitted else {
            throw ForecastError.notFitted
        }
        guard horizon >= 1 else {
            throw ForecastError.invalidHorizon(horizon)
        }
        
        let n = series.count
        var preds = [Double](repeating: 0.0, count: horizon)
        
        let lastLevel = level.last ?? series[0]
        let lastTrend: Double
        if case .simple = method {
            lastTrend = 0.0
        } else {
            lastTrend = trend.last ?? 0.0
        }
        
        switch method {
        case .simple:
            for h in 0..<horizon {
                preds[h] = lastLevel
            }
        case .double:
            for h in 0..<horizon {
                preds[h] = lastLevel + Double(h + 1) * lastTrend
            }
        case let .holtWinters(_, _, period, model):
            for h in 0..<horizon {
                let step = h + 1
                let base = lastLevel + Double(step) * lastTrend
                let seasonalFactor = seasonal[n - period + (h % period)]
                if model == .additive {
                    preds[h] = base + seasonalFactor
                } else {
                    preds[h] = base * seasonalFactor
                }
            }
        }
        
        // Compute metrics on training set
        var residuals = [Double](repeating: 0.0, count: n)
        vDSP.subtract(series, fitted, result: &residuals)
        
        let mse = vDSP.sumOfSquares(residuals) / Double(n)
        let mae = residuals.reduce(0.0) { $0 + abs($1) } / Double(n)
        
        let seBase = sqrt(max(mse, 0.0))
        let z = 1.96 // 95% confidence interval
        var lower = [Double](repeating: 0.0, count: horizon)
        var upper = [Double](repeating: 0.0, count: horizon)
        for h in 0..<horizon {
            // H-06: Canonical analytical forecast variance formulas (Hyndman et al., 2008)
            let H = Double(h + 1)
            let factor: Double
            switch method {
            case .simple:
                factor = 1.0 + (H - 1.0) * alpha * alpha
            case .double, .holtWinters:
                let term = alpha * alpha + alpha * beta * H + (1.0 / 6.0) * beta * beta * H * (2.0 * H - 1.0)
                factor = 1.0 + (H - 1.0) * term
            }
            let se = seBase * sqrt(max(1.0, factor))
            lower[h] = preds[h] - z * se
            upper[h] = preds[h] + z * se
        }

        return ForecastResult(
            predictions: preds,
            lowerBound: lower,
            upperBound: upper,
            fittedValues: fitted,
            residuals: residuals,
            aic: nil,
            mse: mse,
            mae: mae
        )
    }
    
    /// Fitted values.
    /// - Throws: An error if the operation fails.
    /// - Returns: A `[Double]` result.
    public func fittedValues() throws -> [Double] {
        guard isFitted else {
            throw ForecastError.notFitted
        }
        return fitted
    }
    
    // MARK: - Private helper methods
    
    private func optimizeParameters() async throws {
        let optimizer = NelderMead(maxIterations: 100, tolerance: 1e-5)
        let localSeries = self.series
        
        // Simple ES optimization
        if case .simple = method {
            if let fixedAlpha = alphaInput {
                guard fixedAlpha > 0 && fixedAlpha < 1 else {
                    throw ForecastError.invalidAlpha(fixedAlpha)
                }
                self.alpha = fixedAlpha
                return
            }
            
            let optimal = optimizer.minimize(
                objective: { params in
                    let a = params[0]
                    var lvl = [Double](repeating: 0.0, count: localSeries.count)
                    lvl[0] = localSeries[0]
                    var sumSq = 0.0
                    for t in 1..<localSeries.count {
                        lvl[t] = a * localSeries[t] + (1.0 - a) * lvl[t-1]
                        let err = localSeries[t] - lvl[t-1]
                        sumSq += err * err
                    }
                    return sumSq / Double(localSeries.count)
                },
                initialGuess: [0.5],
                lowerBounds: [0.01],
                upperBounds: [0.99]
            )
            self.alpha = optimal[0]
        }
        
        // Double ES optimization
        if case let .double(fixedBeta) = method {
            guard fixedBeta > 0 && fixedBeta < 1 else {
                throw ForecastError.invalidBeta(fixedBeta)
            }
            self.beta = fixedBeta
            
            if let fixedAlpha = alphaInput {
                guard fixedAlpha > 0 && fixedAlpha < 1 else {
                    throw ForecastError.invalidAlpha(fixedAlpha)
                }
                self.alpha = fixedAlpha
                return
            }
            
            let optimal = optimizer.minimize(
                objective: { params in
                    let a = params[0]
                    let n = localSeries.count
                    var lvl = [Double](repeating: 0.0, count: n)
                    var trd = [Double](repeating: 0.0, count: n)
                    lvl[0] = localSeries[0]
                    trd[0] = localSeries[1] - localSeries[0]
                    var sumSq = 0.0
                    for t in 1..<n {
                        lvl[t] = a * localSeries[t] + (1.0 - a) * (lvl[t-1] + trd[t-1])
                        trd[t] = fixedBeta * (lvl[t] - lvl[t-1]) + (1.0 - fixedBeta) * trd[t-1]
                        let pred = lvl[t-1] + trd[t-1]
                        let err = localSeries[t] - pred
                        sumSq += err * err
                    }
                    return sumSq / Double(n)
                },
                initialGuess: [0.5],
                lowerBounds: [0.01],
                upperBounds: [0.99]
            )
            self.alpha = optimal[0]
        }
        
        // Holt-Winters optimization
        if case let .holtWinters(fixedBeta, fixedGamma, period, model) = method {
            guard fixedBeta > 0 && fixedBeta < 1 else {
                throw ForecastError.invalidBeta(fixedBeta)
            }
            guard fixedGamma > 0 && fixedGamma < 1 else {
                throw ForecastError.invalidGamma(fixedGamma)
            }
            self.beta = fixedBeta
            self.gamma = fixedGamma
            
            if let fixedAlpha = alphaInput {
                guard fixedAlpha > 0 && fixedAlpha < 1 else {
                    throw ForecastError.invalidAlpha(fixedAlpha)
                }
                self.alpha = fixedAlpha
                return
            }
            
            let optimal = optimizer.minimize(
                objective: { params in
                    let a = params[0]
                    let b = params[1]
                    let g = params[2]
                    let n = localSeries.count
                    guard n >= period * 2 else { return Double.greatestFiniteMagnitude }
                    var lvl = [Double](repeating: 0.0, count: n)
                    var trd = [Double](repeating: 0.0, count: n)
                    var sea = [Double](repeating: 0.0, count: n)
                    
                    let level0 = vDSP.mean(localSeries[0..<period])
                    let level1 = vDSP.mean(localSeries[period..<(period * 2)])
                    let trend0 = (level1 - level0) / Double(period)
                    lvl[period - 1] = level0
                    trd[period - 1] = trend0
                    
                    for i in 0..<period {
                        sea[i] = model == .additive ? (localSeries[i] - level0) : (level0 > 0 ? localSeries[i] / level0 : 1.0)
                    }
                    
                    var sumSq = 0.0
                    for t in period..<n {
                        let obs = localSeries[t]
                        let prevLvl = lvl[t-1]
                        let prevTrd = trd[t-1]
                        let prevSea = sea[t - period]
                        let curLvl: Double
                        if model == .additive {
                            curLvl = a * (obs - prevSea) + (1.0 - a) * (prevLvl + prevTrd)
                        } else {
                            let adj = abs(prevSea) > 1e-15 ? obs / prevSea : obs
                            curLvl = a * adj + (1.0 - a) * (prevLvl + prevTrd)
                        }
                        lvl[t] = curLvl
                        let curTrd = b * (curLvl - prevLvl) + (1.0 - b) * prevTrd
                        trd[t] = curTrd
                        let curSea: Double
                        if model == .additive {
                            curSea = g * (obs - curLvl) + (1.0 - g) * prevSea
                        } else {
                            let ratio = abs(curLvl) > 1e-15 ? obs / curLvl : 1.0
                            curSea = g * ratio + (1.0 - g) * prevSea
                        }
                        sea[t] = curSea
                        let base = prevLvl + prevTrd
                        let pred = model == .additive ? (base + prevSea) : (base * prevSea)
                        let err = obs - pred
                        sumSq += err * err
                    }
                    return sumSq / Double(n - period)
                },
                initialGuess: [0.3, fixedBeta, fixedGamma],
                lowerBounds: [0.0001, 0.0001, 0.0001],
                upperBounds: [0.9999, 0.9999, 0.9999]
            )
            self.alpha = optimal[0]
            self.beta = optimal[1]
            self.gamma = optimal[2]
        }
    }
    
    private func computeTrainingMse() throws -> Double {
        let n = series.count
        var res = [Double](repeating: 0.0, count: n)
        vDSP.subtract(series, fitted, result: &res)
        return vDSP.sumOfSquares(res) / Double(n)
    }
    
    private func runSmoothing(alpha: Double, beta: Double, gamma: Double) throws {
        let n = series.count
        level = [Double](repeating: 0.0, count: n)
        trend = [Double](repeating: 0.0, count: n)
        fitted = [Double](repeating: 0.0, count: n)
        
        switch method {
        case .simple:
            // SES initialization
            level[0] = series[0]
            fitted[0] = series[0]
            for t in 1..<n {
                level[t] = alpha * series[t] + (1.0 - alpha) * level[t-1]
                fitted[t] = level[t-1]
            }
            
        case .double:
            // Holt's initialization
            level[0] = series[0]
            trend[0] = series[1] - series[0]
            fitted[0] = series[0]
            fitted[1] = series[0] + trend[0]
            
            for t in 1..<n {
                level[t] = alpha * series[t] + (1.0 - alpha) * (level[t-1] + trend[t-1])
                trend[t] = beta * (level[t] - level[t-1]) + (1.0 - beta) * trend[t-1]
                if t < n - 1 {
                    fitted[t+1] = level[t] + trend[t]
                }
            }
            
        case let .holtWinters(_, _, period, model):
            // Holt-Winters initialization
            seasonal = [Double](repeating: 0.0, count: n)
            
            // Initial level
            let level0 = vDSP.mean(series[0..<period])
            
            // Initial trend
            let level1 = vDSP.mean(series[period..<(period * 2)])
            let trend0 = (level1 - level0) / Double(period)
            
            level[period - 1] = level0
            trend[period - 1] = trend0
            
            // Initial seasonal components for first period
            for i in 0..<period {
                if model == .additive {
                    seasonal[i] = series[i] - level0
                } else {
                    seasonal[i] = level0 > 0 ? series[i] / level0 : 1.0
                }
            }
            
            // Fitted values for initial period
            for i in 0..<period {
                fitted[i] = series[i]
            }
            
            for t in period..<n {
                let obs = series[t]
                let prevLevel = level[t-1]
                let prevTrend = trend[t-1]
                let prevSeasonal = seasonal[t - period]
                
                let curLevel: Double
                if model == .additive {
                    curLevel = alpha * (obs - prevSeasonal) + (1.0 - alpha) * (prevLevel + prevTrend)
                } else {
                    let adjustedObs = abs(prevSeasonal) > 1e-15 ? obs / prevSeasonal : obs
                    curLevel = alpha * adjustedObs + (1.0 - alpha) * (prevLevel + prevTrend)
                }
                level[t] = curLevel
                
                let curTrend = beta * (curLevel - prevLevel) + (1.0 - beta) * prevTrend
                trend[t] = curTrend
                
                let curSeasonal: Double
                if model == .additive {
                    curSeasonal = gamma * (obs - curLevel) + (1.0 - gamma) * prevSeasonal
                } else {
                    let ratio = abs(curLevel) > 1e-15 ? obs / curLevel : 1.0
                    curSeasonal = gamma * ratio + (1.0 - gamma) * prevSeasonal
                }
                seasonal[t] = curSeasonal
                
                // Fitted value prediction for t
                let base = prevLevel + prevTrend
                if model == .additive {
                    fitted[t] = base + prevSeasonal
                } else {
                    fitted[t] = base * prevSeasonal
                }
            }
        }
    }
}

extension ExponentialSmoothing: Fittable, Persistable {
    /// Fits the exponential smoothing model to a 1D time series (`Fittable` conformance).
    /// - Parameter input: 1D temporal time-series observations array.
    /// - Throws: `ForecastError` if validation or parameter optimization fails.
    public func fit(_ input: [Double]) async throws {
        try await fit(series: input)
    }

    /// Saves the full fitted `ExponentialSmoothing` state to `url`.
    /// - Parameter url: Destination file URL.
    /// - Throws: `ForecastError.notFitted` if the model has not been fitted, or an I/O / encoding error.
    public func save(to url: URL) async throws {
        guard isFitted else { throw ForecastError.notFitted }
        let state = PersistedState(
            formatVersion: ForecastPersistence.currentFormatVersion,
            method: method,
            alphaInput: alphaInput,
            alpha: alpha,
            beta: beta,
            gamma: gamma,
            series: series,
            level: level,
            trend: trend,
            seasonal: seasonal,
            fitted: fitted
        )
        try ForecastPersistence.save(state, to: url)
    }

    /// Loads a previously saved `ExponentialSmoothing` model from `url` without retraining.
    /// - Parameter url: Source file URL written by ``save(to:)``.
    /// - Returns: A restored `ExponentialSmoothing` instance ready for forecasting.
    /// - Throws: An error if reading, decoding, or state validation fails.
    public static func load(from url: URL) async throws -> ExponentialSmoothing {
        let state = try ForecastPersistence.load(PersistedState.self, from: url)
        return try ExponentialSmoothing(persistedState: state)
    }
}
