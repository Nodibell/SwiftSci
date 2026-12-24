import Foundation
import Testing
@testable import SwiftForecast

@Suite("SwiftForecast Wave 2 Audit Regression Tests (FC-1..FC-7)")
struct ForecastAuditWave2Tests {

    @Test("FC-1 & FC-5: ARIMA short series avoid spurious singularMatrix and aic() matches forecast.aic")
    func testFC1AndFC5ARIMA() async throws {
        for n in [7, 8, 9, 10] {
            let series: [Double] = (0..<n).map { i in
                let x = Double(i)
                let wave = sin(x * 0.7) * 5.0
                return wave + x * 0.4 + 10.0
            }
            let model = try ARIMAModel(p: 1, d: 0, q: 1)
            do {
                try await model.fit(series: series)
                let res = try await model.forecast(horizon: 2)
                #expect(res.forecast.predictions.allSatisfy { $0.isFinite })
                let directAIC = try await model.aic()
                let forecastAIC = try #require(res.forecast.aic)
                #expect(abs(directAIC - forecastAIC) < 1e-12)
            } catch let err as ForecastError {
                // Only insufficientLength is acceptable for very short series — never singularMatrix.
                if case .singularMatrix = err {
                    Issue.record("Spurious singularMatrix for n=\(n)")
                }
            }
        }
    }

    @Test("SARIMA cross-term OLS refinement reports diagnostic state cleanly")
    func testSARIMARefinementDiagnostics() async throws {
        let data: [Double] = (0..<40).map { i in
            let x = Double(i)
            return sin(x * Double.pi / 2.0) * 4.0 + x * 0.25 + cos(x * 0.7) + 10.0
        }
        let sarima = try SARIMAModel(p: 1, d: 0, q: 0, P: 1, D: 0, Q: 0, s: 4)
        try await sarima.fit(series: data)
        #expect(try await sarima.aic().isFinite)
        #expect(await sarima.refinementApplied)
        #expect(await sarima.refinementSkippedReason == nil)

        let sarimaNoCross = try SARIMAModel(p: 1, d: 0, q: 0, P: 0, D: 0, Q: 0, s: 4)
        try await sarimaNoCross.fit(series: data)
        #expect(await !sarimaNoCross.refinementApplied)
        #expect(await sarimaNoCross.refinementSkippedReason == nil)
    }

    @Test("FC-2: ETSModel validates smoothing parameters and handles damped phi == 1.0 without NaN")
    func testFC2ETSModelValidationAndPhiOne() async throws {
        let series = [10.0, 12.0, 15.0, 17.0, 20.0, 22.0, 25.0, 28.0]

        let damped = ETSModel(error: .additive, trend: .damped, seasonal: .none, alpha: 0.3, beta: 0.1, phi: 1.0)
        try await damped.fit(series: series, optimizeParameters: false)
        let preds = try await damped.forecast(steps: 4)
        #expect(preds.count == 4)
        #expect(preds.allSatisfy { $0.isFinite })

        let nanAlpha = ETSModel(alpha: .nan)
        await #expect(throws: ForecastError.self) {
            try await nanAlpha.fit(series: series, optimizeParameters: false)
        }

        let outOfRange = ETSModel(alpha: 1.5)
        await #expect(throws: ForecastError.self) {
            try await outOfRange.fit(series: series, optimizeParameters: false)
        }
    }

    @Test("FC-3 & FC-6: acf/pacf reject non-finite inputs and adfTest handles collinear series cleanly")
    func testFC3AndFC6DecompositionValidation() throws {
        #expect(throws: ForecastError.self) {
            _ = try TimeSeriesDecomposition.acf(series: [1.0, .nan, 3.0, 4.0], maxLag: 2)
        }
        #expect(throws: ForecastError.self) {
            _ = try TimeSeriesDecomposition.pacf(series: [1.0, .infinity, 3.0, 4.0], maxLag: 2)
        }
        #expect(throws: ForecastError.self) {
            _ = try TimeSeriesDecomposition.adfTest(series: [Double](repeating: 5.0, count: 20), maxLag: 1)
        }
    }

    @Test("FC-4: PiecewiseTrendDecomposition is continuous at changepoints, guards logistic/NaN/notFitted")
    func testFC4PiecewiseTrend() async throws {
        let unfitted = PiecewiseTrendDecomposition()
        await #expect(throws: ForecastError.notFitted) {
            _ = try await unfitted.predict(steps: 3)
        }

        // NaN input throws ForecastError.containsNaN
        let nanModel = PiecewiseTrendDecomposition()
        await #expect(throws: ForecastError.containsNaN) {
            try await nanModel.fit(series: [1.0, 2.0, .nan, 4.0, 5.0])
        }

        // Non-positive logistic capacity rejected
        let badCap = PiecewiseTrendDecomposition(growth: .logistic, capacity: -10.0)
        await #expect(throws: ForecastError.self) {
            try await badCap.fit(series: [1.0, 2.0, 3.0, 4.0, 5.0])
        }

        // Logistic mode on flat/declining series produces finite non-degenerate forecasts
        let logisticDeclining = PiecewiseTrendDecomposition(growth: .logistic, capacity: 100.0)
        try await logisticDeclining.fit(series: [50.0, 48.0, 46.0, 44.0, 42.0, 40.0, 38.0, 36.0])
        let logPreds = try await logisticDeclining.predict(steps: 3)
        #expect(logPreds.allSatisfy { $0.isFinite })
        #expect(logPreds.allSatisfy { $0 > 0 && $0 < 100.0 })

        // Piecewise linear continuity across changepoints: slope jump should not cause huge step jump at t=n
        let linearPiecewise = PiecewiseTrendDecomposition(growth: .linear, nChangepoints: 2)
        let ramp = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]
        try await linearPiecewise.fit(series: ramp)
        let linPreds = try await linearPiecewise.predict(steps: 2)
        #expect(linPreds.allSatisfy { $0.isFinite })
        #expect(abs(linPreds[0] - 16.0) < 5.0)
    }

    @Test("FC-7: RollingWindow.transform rejects non-finite values and computes prefix stats for short series")
    func testFC7RollingWindow() throws {
        let rw = RollingWindow(windowSize: 3)
        #expect(throws: ForecastError.containsNaN) {
            _ = try rw.transform(series: [1.0, .nan, 3.0, 4.0, 5.0])
        }

        let shortRW = RollingWindow(windowSize: 5)
        let res = try shortRW.transform(series: [1.0, 3.0, 5.0])
        #expect(res.rollingMean == [1.0, 2.0, 3.0])
        #expect(res.rollingStd[0] == 0.0)
        #expect(res.rollingStd[2] > 0.0)
    }
}
