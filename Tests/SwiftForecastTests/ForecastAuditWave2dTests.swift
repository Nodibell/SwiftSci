import Foundation
import Testing
@testable import SwiftForecast

@Suite("SwiftForecast Wave 2d-1 Audit (R5-FC-1..R5-FC-10)")
struct ForecastAuditWave2dTests {

    private static func writeTempJSON(_ json: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("forecast-r5-\(UUID().uuidString).json")
        try Data(json.utf8).write(to: url)
        return url
    }

    @Test("R5-FC-1: acf and pacf return [1.0] for maxLag == 0 without trapping")
    func acfPacfZeroMaxLag() throws {
        let acf = try TimeSeriesDecomposition.acf(series: [1.0, 2.0, 3.0], maxLag: 0)
        #expect(acf == [1.0])
        let pacf = try TimeSeriesDecomposition.pacf(series: [1.0, 2.0, 3.0], maxLag: 0)
        #expect(pacf == [1.0])
    }

    @Test("R5-FC-2: ARIMAModel.load rejects inconsistent diffSeries/order lengths")
    func arimaPersistedStateInvariants() async throws {
        let badOrderURL = try Self.writeTempJSON("""
        {"formatVersion":1,"p":2,"d":0,"q":0,"estimationMethod":"hannan_rissanen","arCoefficients":[0.1,0.1],"maCoefficients":[],"intercept":0,"exogCoefficients":[],"regIntercept":0,"fittedExog":null,"hasExog":false,"series":[1],"diffSeries":[1],"fittedValues":[1],"residuals":[0]}
        """)
        defer { try? FileManager.default.removeItem(at: badOrderURL) }
        await #expect(throws: ForecastError.self) {
            _ = try await ARIMAModel.load(from: badOrderURL)
        }

        let badDiffURL = try Self.writeTempJSON("""
        {"formatVersion":1,"p":0,"d":3,"q":0,"estimationMethod":"hannan_rissanen","arCoefficients":[],"maCoefficients":[],"intercept":0,"exogCoefficients":[],"regIntercept":0,"fittedExog":null,"hasExog":false,"series":[1],"diffSeries":[1],"fittedValues":[1],"residuals":[0]}
        """)
        defer { try? FileManager.default.removeItem(at: badDiffURL) }
        await #expect(throws: ForecastError.self) {
            _ = try await ARIMAModel.load(from: badDiffURL)
        }
    }

    @Test("R5-FC-3 & R5-FC-8: ExponentialSmoothing.load rejects short Holt-Winters and out-of-bounds params")
    func expSmoothingPersistedValidation() async throws {
        let shortHW = try Self.writeTempJSON("""
        {"formatVersion":1,"method":{"holtWinters":{"beta":0.2,"gamma":0.2,"period":12,"seasonal":{"additive":{}}}},"alphaInput":0.5,"alpha":0.5,"beta":0.2,"gamma":0.2,"series":[1],"level":[1],"trend":[0],"seasonal":[0],"fitted":[1]}
        """)
        defer { try? FileManager.default.removeItem(at: shortHW) }
        await #expect(throws: ForecastError.self) {
            _ = try await ExponentialSmoothing.load(from: shortHW)
        }

        let badAlpha = try Self.writeTempJSON("""
        {"formatVersion":1,"method":{"simple":{}},"alphaInput":1.5,"alpha":0.5,"beta":0.1,"gamma":0.1,"series":[1,2,3,4],"level":[1,2,3,4],"trend":[0,0,0,0],"seasonal":[],"fitted":[1,2,3,4]}
        """)
        defer { try? FileManager.default.removeItem(at: badAlpha) }
        await #expect(throws: ForecastError.self) {
            _ = try await ExponentialSmoothing.load(from: badAlpha)
        }
    }

    @Test("R5-FC-4: GARCHModel.load rejects short series and negative alpha/beta")
    func garchPersistedValidation() async throws {
        let shortSeries = try Self.writeTempJSON("""
        {"formatVersion":1,"p":2,"q":2,"omega":0.1,"alpha":[0.1,0.1],"beta":[0.1,0.1],"mu":0,"series":[1],"residuals":[0],"initialVar":1}
        """)
        defer { try? FileManager.default.removeItem(at: shortSeries) }
        await #expect(throws: ForecastError.self) {
            _ = try await GARCHModel.load(from: shortSeries)
        }

        let negAlpha = try Self.writeTempJSON("""
        {"formatVersion":1,"p":1,"q":1,"omega":0.1,"alpha":[-0.1],"beta":[0.2],"mu":0,"series":[1,2,3],"residuals":[0,0,0],"initialVar":1}
        """)
        defer { try? FileManager.default.removeItem(at: negAlpha) }
        await #expect(throws: ForecastError.self) {
            _ = try await GARCHModel.load(from: negAlpha)
        }
    }

    @Test("R5-FC-5: KoopmanOperator.load rejects mismatched observableDimension and RBF center dims")
    func koopmanPersistedValidation() async throws {
        let badObs = try Self.writeTempJSON("""
        {"formatVersion":1,"dictionary":{"identity":{}},"regularization":1e-5,"embeddingLags":1,"fittedKoopmanMatrix":[[1,0,0],[0,1,0],[0,0,1]],"fittedReconstructionMatrix":[[1,0,0]],"lastFittedState":[1],"stateDimension":1,"observableDimension":3}
        """)
        defer { try? FileManager.default.removeItem(at: badObs) }
        await #expect(throws: ForecastError.self) {
            _ = try await KoopmanOperator.load(from: badObs)
        }

        let badRBF = try Self.writeTempJSON("""
        {"formatVersion":1,"dictionary":{"rbf":{"centers":[[0,0]],"gamma":1.0}},"regularization":1e-5,"embeddingLags":1,"fittedKoopmanMatrix":[[1,0],[0,1]],"fittedReconstructionMatrix":[[1,0]],"lastFittedState":[1],"stateDimension":1,"observableDimension":2}
        """)
        defer { try? FileManager.default.removeItem(at: badRBF) }
        await #expect(throws: ForecastError.self) {
            _ = try await KoopmanOperator.load(from: badRBF)
        }
    }

    @Test("R5-FC-6: KalmanFilter.load guards stateSize*stateSize overflow and negative covariance diagonals")
    func kalmanPersistedValidation() async throws {
        let overflowURL = try Self.writeTempJSON("""
        {"formatVersion":1,"stateSize":3037000500,"observationSize":1,"F":[],"H":[],"Q":[],"R":[],"x":[],"P":[],"x0":[],"P0":[],"isInitialized":true}
        """)
        defer { try? FileManager.default.removeItem(at: overflowURL) }
        await #expect(throws: ForecastError.self) {
            _ = try await KalmanFilter.load(from: overflowURL)
        }

        let negCovURL = try Self.writeTempJSON("""
        {"formatVersion":1,"stateSize":1,"observationSize":1,"F":[1],"H":[1],"Q":[-1],"R":[1],"x":[0],"P":[1],"x0":[0],"P0":[1],"isInitialized":true}
        """)
        defer { try? FileManager.default.removeItem(at: negCovURL) }
        await #expect(throws: ForecastError.self) {
            _ = try await KalmanFilter.load(from: negCovURL)
        }
    }

    @Test("R5-FC-7: AutoARIMA.fit preserves prior fitted state when refit fails")
    func autoARIMATransactionalFit() async throws {
        let model = try AutoARIMA(maxP: 1, maxD: 1, maxQ: 1)
        let series = (0..<24).map { Double($0) * 0.5 + sin(Double($0)) }
        _ = try await model.fit(series: series)
        let before = try await model.forecast(horizon: 2)

        await #expect(throws: ForecastError.self) {
            _ = try await model.fit(series: [])
        }
        let after = try await model.forecast(horizon: 2)
        #expect(after.forecast.predictions == before.forecast.predictions)
    }

    @Test("R5-FC-8: ExponentialSmoothing.fit preserves prior fitted state on failure")
    func expSmoothingTransactionalFit() async throws {
        let model = ExponentialSmoothing(method: .simple, alpha: 0.3)
        try await model.fit(series: [1, 2, 3, 4, 5, 6])
        let before = try await model.forecast(horizon: 2)

        await #expect(throws: ForecastError.self) {
            try await model.fit(series: [10])
        }
        let after = try await model.forecast(horizon: 2)
        #expect(after.predictions == before.predictions)
    }

    @Test("R5-FC-9: ETSModel.load rejects out-of-range phi/alpha")
    func etsPersistedValidation() async throws {
        let badPhi = try Self.writeTempJSON("""
        {"formatVersion":1,"errorType":"A","trendType":"Ad","seasonalType":"N","period":1,"alpha":0.3,"beta":0.1,"gamma":0.0,"phi":10.0,"fittedSeries":[1,2,3,4],"lastLevel":4,"lastTrend":0,"seasonalComponents":[0],"fittedValues":[1,2,3,4],"residuals":[0,0,0,0],"innovations":[0,0,0,0],"sse":0,"logLikelihood":0,"aic":0,"aicc":0,"bic":0}
        """)
        defer { try? FileManager.default.removeItem(at: badPhi) }
        await #expect(throws: ForecastError.self) {
            _ = try await ETSModel.load(from: badPhi)
        }
    }

    @Test("R5-FC-10: TimeSeriesBacktester returns NaN pooled MASE when all fold MASEs are undefined")
    func backtesterPooledMaseNaN() async throws {
        let result = try await TimeSeriesBacktester.backtest(
            series: [5, 5, 5, 5, 10],
            initialWindow: 4,
            horizon: 1,
            stepSize: 1
        ) { _, h in
            [Double](repeating: 5.0, count: h)
        }
        #expect(result.folds.count == 1)
        #expect(result.folds[0].mase.isNaN)
        #expect(result.mase.isNaN)
    }

    @Test("Minor: SARIMAModel.load rejects inconsistent diffSeries/D*s and PiecewiseTrendDecomposition rejects logistic capacity <= 0")
    func minorPersistedChecks() async throws {
        let badSARIMA = try Self.writeTempJSON("""
        {"formatVersion":1,"p":0,"d":0,"q":0,"P":0,"D":1,"Q":0,"s":4,"arCoefficients":[],"maCoefficients":[],"seasonalArCoefficients":[],"seasonalMaCoefficients":[],"intercept":0,"series":[1,2],"diffSeries":[1,2],"fittedValues":[1,2],"residuals":[0,0]}
        """)
        defer { try? FileManager.default.removeItem(at: badSARIMA) }
        await #expect(throws: ForecastError.self) {
            _ = try await SARIMAModel.load(from: badSARIMA)
        }

        let badPiecewise = try Self.writeTempJSON("""
        {"formatVersion":1,"growth":"logistic","nChangepoints":1,"capacity":0.0,"changepointIndices":[2],"baseGrowth":0.1,"baseOffset":0.0,"deltaSlopes":[0.0],"seriesLength":10}
        """)
        defer { try? FileManager.default.removeItem(at: badPiecewise) }
        await #expect(throws: ForecastError.self) {
            _ = try await PiecewiseTrendDecomposition.load(from: badPiecewise)
        }
    }
}
