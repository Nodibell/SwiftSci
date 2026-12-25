import Foundation
import Testing
@testable import SwiftForecast

@Suite("SwiftForecast Lifecycle (Fittable, Persistable & 4.1 Restart-Continuity)")
struct ForecastLifecycleTests {

    private func temporaryFile(_ prefix: String) -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("\(prefix)-\(UUID().uuidString).json")
    }

    private func fitAndRoundTrip<M: Fittable & Persistable>(
        _ model: M,
        input: M.FitInput
    ) async throws -> (original: M, restored: M) {
        var mutableModel = model
        try await mutableModel.fit(input)
        let url = temporaryFile("forecast-lifecycle")
        defer { try? FileManager.default.removeItem(at: url) }
        try await mutableModel.save(to: url)
        let restored = try await M.load(from: url)
        return (mutableModel, restored)
    }

    private func expectClose(_ a: [Double], _ b: [Double], tol: Double = 1e-12) {
        #expect(a.count == b.count)
        for (lhs, rhs) in zip(a, b) {
            #expect(abs(lhs - rhs) <= tol, "Expected \(lhs) ≈ \(rhs) within \(tol)")
        }
    }

    private func expectMatrixClose(_ a: [[Double]], _ b: [[Double]], tol: Double = 1e-12) {
        #expect(a.count == b.count)
        for (rowA, rowB) in zip(a, b) {
            expectClose(rowA, rowB, tol: tol)
        }
    }

    // MARK: - 4.1 Acceptance Test: KalmanFilter Restart-Continuity

    @Test("4.1 Acceptance: KalmanFilter save/load preserves running state for exact restart-continuity")
    func testKalmanFilterRestartContinuity() async throws {
        let allObservations: [[Double]] = (0..<24).map { (t: Int) -> [Double] in
            let td = Double(t)
            let signal = 10.0 + 0.4 * td + sin(td * 0.35) * 1.5
            let noise = cos(td * 1.9) * 0.3
            return [signal + noise]
        }
        let splitIdx = 12
        let part1 = Array(allObservations[..<splitIdx])
        let part2 = Array(allObservations[splitIdx...])

        // Continuous baseline without restart
        let continuousKF = try await KalmanFilter.oneDimensional(processNoise: 0.05, measurementNoise: 0.25)
        try await continuousKF.setInitialState(mean: [10.0, 0.4], covariance: [[2.0, 0.0], [0.0, 1.0]])
        let continuousStates = try await continuousKF.filter(observations: allObservations)
        let continuousPredict = try await continuousKF.predict()

        // Split run with save/load restart into a fresh KalmanFilter
        let partedKF = try await KalmanFilter.oneDimensional(processNoise: 0.05, measurementNoise: 0.25)
        try await partedKF.setInitialState(mean: [10.0, 0.4], covariance: [[2.0, 0.0], [0.0, 1.0]])
        let part1States = try await partedKF.filter(observations: part1)

        let checkpointURL = temporaryFile("kalman-restart")
        defer { try? FileManager.default.removeItem(at: checkpointURL) }
        try await partedKF.save(to: checkpointURL)

        let resumedKF = try await KalmanFilter.load(from: checkpointURL)
        let part2States = try await resumedKF.filter(observations: part2)
        let resumedPredict = try await resumedKF.predict()

        let combinedStates = part1States + part2States
        #expect(combinedStates.count == continuousStates.count)
        for (expected, actual) in zip(continuousStates, combinedStates) {
            expectClose(expected.mean, actual.mean, tol: 1e-12)
            expectMatrixClose(expected.covariance, actual.covariance, tol: 1e-12)
        }

        expectClose(continuousPredict.mean, resumedPredict.mean, tol: 1e-12)
        expectMatrixClose(continuousPredict.covariance, resumedPredict.covariance, tol: 1e-12)

        // Initial conditions (x0, P0) must also remain intact for RTS smoothing
        let continuousSmooth = try await continuousKF.smooth(observations: allObservations)
        let resumedSmooth = try await resumedKF.smooth(observations: allObservations)
        #expect(continuousSmooth.count == resumedSmooth.count)
        for (expected, actual) in zip(continuousSmooth, resumedSmooth) {
            expectClose(expected.mean, actual.mean, tol: 1e-12)
            expectMatrixClose(expected.covariance, actual.covariance, tol: 1e-12)
        }
    }

    @Test("KalmanFilter multidimensional restart-continuity and KalmanState Codable round-trip")
    func testKalmanStateCodableAndMultivariateRestart() async throws {
        let state = KalmanState(mean: [1.25, -0.5, 3.75], covariance: [[1.0, 0.1, 0.0], [0.1, 2.0, -0.2], [0.0, -0.2, 1.5]])
        let encoded = try JSONEncoder().encode(state)
        let decoded = try JSONDecoder().decode(KalmanState.self, from: encoded)
        #expect(decoded == state)

        let part1: [[Double]] = [[1.0, 2.0], [2.1, 2.9], [3.0, 4.1], [4.2, 4.9]]
        let part2: [[Double]] = [[5.1, 6.0], [6.0, 7.1], [7.2, 8.0]]
        let full = part1 + part2

        func buildMVFilter() async throws -> KalmanFilter {
            let kf = try KalmanFilter(stateSize: 3, observationSize: 2)
            try await kf.setTransitionMatrix([
                [1.0, 0.0, 0.5],
                [0.0, 1.0, 0.5],
                [0.0, 0.0, 1.0]
            ])
            try await kf.setObservationMatrix([
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0]
            ])
            try await kf.setProcessNoise([
                [0.02, 0.0, 0.0],
                [0.0, 0.02, 0.0],
                [0.0, 0.0, 0.01]
            ])
            try await kf.setMeasurementNoise([
                [0.15, 0.02],
                [0.02, 0.20]
            ])
            try await kf.setInitialState(
                mean: [0.0, 1.0, 1.0],
                covariance: [
                    [2.0, 0.0, 0.0],
                    [0.0, 2.0, 0.0],
                    [0.0, 0.0, 1.0]
                ]
            )
            return kf
        }

        let baseline = try await buildMVFilter()
        let baselineStates = try await baseline.filter(observations: full)
        let baselinePred = try await baseline.predict()

        let split = try await buildMVFilter()
        let s1 = try await split.filter(observations: part1)
        let url = temporaryFile("kalman-mv")
        defer { try? FileManager.default.removeItem(at: url) }
        try await split.save(to: url)

        let reloaded = try await KalmanFilter.load(from: url)
        let s2 = try await reloaded.filter(observations: part2)
        let reloadedPred = try await reloaded.predict()

        for (expected, actual) in zip(baselineStates, s1 + s2) {
            expectClose(expected.mean, actual.mean, tol: 1e-12)
            expectMatrixClose(expected.covariance, actual.covariance, tol: 1e-12)
        }
        expectClose(baselinePred.mean, reloadedPred.mean, tol: 1e-12)
        expectMatrixClose(baselinePred.covariance, reloadedPred.covariance, tol: 1e-12)
    }

    // MARK: - Fittable & Persistable Round-Trips for All Other 8 SwiftForecast Models

    @Test("ARIMAModel Fittable & Persistable round-trip (including exogenous regressors)")
    func testARIMALifecycle() async throws {
        var rng = SimpleRNG(seed: 42)
        let eps = (0..<80).map { _ in rng.nextGaussian() }
        var diff = [Double](repeating: 0.0, count: 80)
        for t in 0..<80 {
            let arTerm = t > 0 ? 0.5 * diff[t - 1] : 0.0
            let maTerm = t > 0 ? 0.35 * eps[t - 1] : 0.0
            diff[t] = 0.4 + arTerm + eps[t] + maTerm
        }
        var series = [Double]()
        series.reserveCapacity(80)
        var level = 10.0
        for d in diff {
            level += d
            series.append(level)
        }

        let (orig, restored) = try await fitAndRoundTrip(try ARIMAModel(p: 1, d: 1, q: 1), input: series)

        let fcOrig = try await orig.forecast(horizon: 6)
        let fcRest = try await restored.forecast(horizon: 6)
        expectClose(fcOrig.forecast.predictions, fcRest.forecast.predictions)
        expectClose(fcOrig.forecast.fittedValues, fcRest.forecast.fittedValues)
        expectClose(fcOrig.forecast.residuals, fcRest.forecast.residuals)
        expectClose(fcOrig.arCoefficients, fcRest.arCoefficients)
        expectClose(fcOrig.maCoefficients, fcRest.maCoefficients)
        #expect(abs(fcOrig.intercept - fcRest.intercept) <= 1e-12)
        #expect(abs((try await orig.aic()) - (try await restored.aic())) <= 1e-12)
        #expect(abs((try await orig.bic()) - (try await restored.bic())) <= 1e-12)

        // Exogenous regressors round-trip
        var rngExog = SimpleRNG(seed: 99)
        let exogNoise = (0..<60).map { _ in rngExog.nextGaussian() * 0.25 }
        let exogTrain: [[Double]] = (0..<60).map { (t: Int) -> [Double] in
            let td = Double(t)
            return [td * 0.1, sin(td * 0.2)]
        }
        let exogFuture: [[Double]] = (60..<64).map { (t: Int) -> [Double] in
            let td = Double(t)
            return [td * 0.1, sin(td * 0.2)]
        }
        var arimaRes = [Double](repeating: 0.0, count: 60)
        for t in 0..<60 {
            let ar = t > 0 ? 0.4 * arimaRes[t - 1] : 0.0
            let ma = t > 0 ? 0.25 * exogNoise[t - 1] : 0.0
            arimaRes[t] = ar + exogNoise[t] + ma
        }
        let yExog: [Double] = (0..<60).map { (t: Int) -> Double in
            return 2.0 + 3.0 * exogTrain[t][0] - 1.5 * exogTrain[t][1] + arimaRes[t]
        }
        let arimax = try ARIMAModel(p: 1, d: 0, q: 1)
        try await arimax.fit(series: yExog, exog: exogTrain)
        let url = temporaryFile("arimax")
        defer { try? FileManager.default.removeItem(at: url) }
        try await arimax.save(to: url)
        let restoredExog = try await ARIMAModel.load(from: url)
        let fcExogOrig = try await arimax.forecast(horizon: 4, exog: exogFuture)
        let fcExogRest = try await restoredExog.forecast(horizon: 4, exog: exogFuture)
        expectClose(fcExogOrig.forecast.predictions, fcExogRest.forecast.predictions)
        expectClose(fcExogOrig.exogCoefficients, fcExogRest.exogCoefficients)
    }

    @Test("SARIMAModel Fittable & Persistable round-trip")
    func testSARIMALifecycle() async throws {
        let series: [Double] = (0..<48).map { (t: Int) -> Double in
            let td = Double(t)
            let phase = Double(t % 6)
            return 20.0 + 0.3 * td + 4.0 * sin(2.0 * Double.pi * phase / 6.0) + cos(td * 0.9) * 0.25
        }
        let (orig, restored) = try await fitAndRoundTrip(
            try SARIMAModel(p: 1, d: 1, q: 0, P: 1, D: 1, Q: 0, s: 6),
            input: series
        )

        expectClose(try await orig.forecast(steps: 8), try await restored.forecast(steps: 8))
        expectClose(await orig.fittedValues, await restored.fittedValues)
        expectClose(await orig.residuals, await restored.residuals)
        expectClose(await orig.arCoefficients, await restored.arCoefficients)
        expectClose(await orig.seasonalArCoefficients, await restored.seasonalArCoefficients)
        #expect(abs((try await orig.aic()) - (try await restored.aic())) <= 1e-12)
        #expect(abs((try await orig.bic()) - (try await restored.bic())) <= 1e-12)
    }

    @Test("AutoARIMA Fittable & Persistable round-trip (non-seasonal & seasonal)")
    func testAutoARIMALifecycle() async throws {
        let nonSeasonal: [Double] = (0..<36).map { (t: Int) -> Double in
            let td = Double(t)
            return 4.0 + 0.5 * td + sin(td * 0.7) * 0.8 + cos(td * 1.3) * 0.2
        }
        let (orig, restored) = try await fitAndRoundTrip(
            try AutoARIMA(maxP: 2, maxD: 1, maxQ: 2, maxCandidates: 12, criterion: .aic),
            input: nonSeasonal
        )
        let origOrder = await orig.bestOrder
        let restOrder = await restored.bestOrder
        let origScore = await orig.bestScore
        let restScore = await restored.bestScore
        #expect(origOrder == restOrder)
        #expect(origScore == restScore)
        let fcOrig = try await orig.forecast(horizon: 5)
        let fcRest = try await restored.forecast(horizon: 5)
        expectClose(fcOrig.forecast.predictions, fcRest.forecast.predictions)

        // Seasonal AutoARIMA
        let seasonal: [Double] = (0..<48).map { (t: Int) -> Double in
            let td = Double(t)
            let phase = Double(t % 4)
            return 50.0 + 0.4 * td + 5.0 * sin(2.0 * Double.pi * phase / 4.0) + cos(td * 0.8) * 0.3
        }
        let autoSeasonal = try AutoARIMA(
            maxP: 1, maxD: 1, maxQ: 1,
            seasonal: true, seasonalPeriod: 4,
            maxSeasonalP: 1, maxSeasonalD: 1, maxSeasonalQ: 0,
            maxCandidates: 16, criterion: .bic
        )
        _ = try await autoSeasonal.fit(series: seasonal)
        let url = temporaryFile("autoarima-seasonal")
        defer { try? FileManager.default.removeItem(at: url) }
        try await autoSeasonal.save(to: url)
        let restoredSeasonal = try await AutoARIMA.load(from: url)
        let origSOrder = await autoSeasonal.bestOrder
        let restSOrder = await restoredSeasonal.bestOrder
        #expect(origSOrder == restSOrder)
        let fcSOrig = try await autoSeasonal.forecast(horizon: 6)
        let fcSRest = try await restoredSeasonal.forecast(horizon: 6)
        expectClose(fcSOrig.forecast.predictions, fcSRest.forecast.predictions)
    }

    @Test("ETSModel Fittable & Persistable round-trip")
    func testETSLifecycle() async throws {
        let series: [Double] = (0..<36).map { (t: Int) -> Double in
            let td = Double(t)
            let phase = Double(t % 6)
            return 20.0 + 0.5 * td + 3.0 * sin(2.0 * Double.pi * phase / 6.0)
        }
        let (orig, restored) = try await fitAndRoundTrip(
            ETSModel(error: .additive, trend: .damped, seasonal: .additive, period: 6),
            input: series
        )
        expectClose(try await orig.forecast(steps: 6), try await restored.forecast(steps: 6))
        expectClose(await orig.fittedValues, await restored.fittedValues)
        expectClose(await orig.residuals, await restored.residuals)
        expectClose(await orig.seasonalComponents, await restored.seasonalComponents)
        let origAlpha = await orig.alpha
        let restAlpha = await restored.alpha
        let origBeta = await orig.beta
        let restBeta = await restored.beta
        let origGamma = await orig.gamma
        let restGamma = await restored.gamma
        let origPhi = await orig.phi
        let restPhi = await restored.phi
        let origAIC = await orig.aic
        let restAIC = await restored.aic
        let origAICc = await orig.aicc
        let restAICc = await restored.aicc
        let origBIC = await orig.bic
        let restBIC = await restored.bic
        #expect(origAlpha == restAlpha)
        #expect(origBeta == restBeta)
        #expect(origGamma == restGamma)
        #expect(origPhi == restPhi)
        #expect(origAIC == restAIC)
        #expect(origAICc == restAICc)
        #expect(origBIC == restBIC)
    }

    @Test("ExponentialSmoothing Fittable & Persistable round-trip")
    func testExponentialSmoothingLifecycle() async throws {
        let series: [Double] = (0..<32).map { (t: Int) -> Double in
            let td = Double(t)
            let phase = Double(t % 4)
            return 100.0 + 1.2 * td + 6.0 * sin(2.0 * Double.pi * phase / 4.0)
        }
        for method in [
            SmoothingMethod.simple,
            SmoothingMethod.double(beta: 0.2),
            SmoothingMethod.holtWinters(beta: 0.2, gamma: 0.3, period: 4, seasonal: .additive)
        ] {
            let (orig, restored) = try await fitAndRoundTrip(
                ExponentialSmoothing(method: method),
                input: series
            )
            let fcOrig = try await orig.forecast(horizon: 5)
            let fcRest = try await restored.forecast(horizon: 5)
            expectClose(fcOrig.predictions, fcRest.predictions)
            expectClose(fcOrig.lowerBound ?? [], fcRest.lowerBound ?? [])
            expectClose(fcOrig.upperBound ?? [], fcRest.upperBound ?? [])
            expectClose(try await orig.fittedValues(), try await restored.fittedValues())
        }
    }

    @Test("GARCHModel Fittable & Persistable round-trip")
    func testGARCHLifecycle() async throws {
        let returns: [Double] = (0..<40).map { (t: Int) -> Double in
            let sign: Double = (t % 2 == 0) ? 1.0 : -1.0
            return sign * (0.02 + 0.015 * sin(Double(t) * 0.5))
        }
        let (orig, restored) = try await fitAndRoundTrip(try GARCHModel(p: 1, q: 1), input: returns)
        expectClose(try await orig.forecastVolatility(steps: 6), try await restored.forecastVolatility(steps: 6))
        let origOmega = await orig.omega
        let restOmega = await restored.omega
        let origMu = await orig.mu
        let restMu = await restored.mu
        #expect(origOmega == restOmega)
        #expect(origMu == restMu)
        expectClose(await orig.alpha, await restored.alpha)
        expectClose(await orig.beta, await restored.beta)
    }

    @Test("KoopmanOperator Fittable & Persistable round-trip (1D & trajectory)")
    func testKoopmanLifecycle() async throws {
        let series = (0..<40).map { t in sin(Double(t) * 0.25) + 0.3 * cos(Double(t) * 0.5) }
        let (orig, restored) = try await fitAndRoundTrip(
            KoopmanOperator(dictionary: .polynomial(degree: 2), regularization: 1e-4, embeddingLags: 2),
            input: series
        )
        expectClose(try await orig.predict1D(horizon: 6), try await restored.predict1D(horizon: 6))
        let eigOrig = try await orig.eigenvalues()
        let eigRest = try await restored.eigenvalues()
        #expect(eigOrig.count == eigRest.count)
        for (a, b) in zip(eigOrig, eigRest) {
            #expect(abs(a.real - b.real) <= 1e-12)
            #expect(abs(a.imag - b.imag) <= 1e-12)
        }

        // Trajectory + Fourier dictionary
        let trajectory: [[Double]] = (0..<25).map { t in
            let angle = Double(t) * 0.2
            return [cos(angle), sin(angle)]
        }
        let koop2 = KoopmanOperator(dictionary: .fourier(frequencies: [1.0]), regularization: 1e-5, embeddingLags: 1)
        try await koop2.fit(trajectory: trajectory)
        let url = temporaryFile("koopman-traj")
        defer { try? FileManager.default.removeItem(at: url) }
        try await koop2.save(to: url)
        let restored2 = try await KoopmanOperator.load(from: url)
        expectMatrixClose(try await koop2.predict(horizon: 4), try await restored2.predict(horizon: 4))
    }

    @Test("PiecewiseTrendDecomposition Fittable & Persistable round-trip")
    func testPiecewiseTrendLifecycle() async throws {
        let series: [Double] = (0..<30).map { (t: Int) -> Double in
            if t < 15 {
                return 10.0 + 0.5 * Double(t)
            } else {
                return 17.5 + 1.5 * Double(t - 15)
            }
        }
        let (orig, restored) = try await fitAndRoundTrip(
            PiecewiseTrendDecomposition(growth: .linear, nChangepoints: 4),
            input: series
        )
        expectClose(try await orig.predict(steps: 6), try await restored.predict(steps: 6))

        let logistic = PiecewiseTrendDecomposition(growth: .logistic, nChangepoints: 3, capacity: 100.0)
        let (origLog, restLog) = try await fitAndRoundTrip(logistic, input: series)
        expectClose(try await origLog.predict(steps: 5), try await restLog.predict(steps: 5))
    }

    @Test("Unfitted Forecast models reject save(to:) and invalid checkpoint versions throw")
    func testUnfittedSaveAndInvalidFormatThrow() async throws {
        let url = temporaryFile("forecast-unfitted")
        defer { try? FileManager.default.removeItem(at: url) }

        await #expect(throws: ForecastError.notFitted) {
            try await ARIMAModel(p: 1, d: 0, q: 0).save(to: url)
        }
        await #expect(throws: ForecastError.notFitted) {
            try await SARIMAModel(p: 1, d: 0, q: 0, P: 0, D: 0, Q: 0, s: 4).save(to: url)
        }
        await #expect(throws: ForecastError.notFitted) {
            try await AutoARIMA().save(to: url)
        }
        await #expect(throws: ForecastError.notFitted) {
            try await ETSModel().save(to: url)
        }
        await #expect(throws: ForecastError.notFitted) {
            try await ExponentialSmoothing(method: .simple).save(to: url)
        }
        await #expect(throws: ForecastError.notFitted) {
            try await GARCHModel(p: 1, q: 1).save(to: url)
        }
        await #expect(throws: ForecastError.notFitted) {
            try await KalmanFilter(stateSize: 2, observationSize: 1).save(to: url)
        }
        await #expect(throws: ForecastError.notFitted) {
            try await KoopmanOperator().save(to: url)
        }
        await #expect(throws: ForecastError.notFitted) {
            try await PiecewiseTrendDecomposition().save(to: url)
        }

        // Unsupported formatVersion check
        let badJSON = Data(#"{"formatVersion":99,"growth":"linear","nChangepoints":1,"capacity":1.0,"changepointIndices":[1],"baseGrowth":0.1,"baseOffset":0.0,"deltaSlopes":[0.0],"seriesLength":10}"#.utf8)
        try badJSON.write(to: url)
        await #expect(throws: ForecastError.self) {
            _ = try await PiecewiseTrendDecomposition.load(from: url)
        }
    }
}
