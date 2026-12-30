import Foundation
import SwiftDataFrame
import SwiftForecast
import SwiftML
import SwiftOptimize
import SwiftPreprocessing
import SwiftWorkflow

struct SplitMix64 {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
    mutating func nextUnit() -> Double {
        Double(next() >> 11) * (1.0 / 9007199254740992.0)
    }
    mutating func nextSigned() -> Double {
        nextUnit() * 2.0 - 1.0
    }
}

struct BenchRow {
    let name: String
    let iterations: Int
    let medianUsPerOp: Double
    let p95UsPerOp: Double
    let opsPerSec: Double
}

func summarize(name: String, iterations: Int, runSeconds: [Double]) -> BenchRow {
    let sorted = runSeconds.sorted()
    let medianSec = sorted[sorted.count / 2]
    let p95Idx = min(sorted.count - 1, Int(Double(sorted.count - 1) * 0.95 + 0.5))
    let p95Sec = sorted[p95Idx]
    let medUs = (medianSec * 1_000_000.0) / Double(iterations)
    let p95Us = (p95Sec * 1_000_000.0) / Double(iterations)
    let ops = Double(iterations) / max(1e-12, medianSec)
    return BenchRow(name: name, iterations: iterations, medianUsPerOp: medUs, p95UsPerOp: p95Us, opsPerSec: ops)
}

func measureSync(name: String, iterations: Int, warmup: Int = 1, runs: Int = 5, _ body: () throws -> Double) throws -> BenchRow {
    var sink = 0.0
    for _ in 0..<warmup { sink += try body() }
    var times: [Double] = []
    times.reserveCapacity(runs)
    let clock = ContinuousClock()
    for _ in 0..<runs {
        let start = clock.now
        sink += try body()
        let elapsed = start.duration(to: clock.now)
        let sec = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18
        times.append(sec)
    }
    if sink.isNaN { print("WARN: NaN sink in \(name)") }
    return summarize(name: name, iterations: iterations, runSeconds: times)
}

func measureAsync(name: String, iterations: Int, warmup: Int = 1, runs: Int = 5, _ body: () async throws -> Double) async throws -> BenchRow {
    var sink = 0.0
    for _ in 0..<warmup { sink += try await body() }
    var times: [Double] = []
    times.reserveCapacity(runs)
    let clock = ContinuousClock()
    for _ in 0..<runs {
        let start = clock.now
        sink += try await body()
        let elapsed = start.duration(to: clock.now)
        let sec = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18
        times.append(sec)
    }
    if sink.isNaN { print("WARN: NaN sink in \(name)") }
    return summarize(name: name, iterations: iterations, runSeconds: times)
}

@main
struct AdaptiveBench {
    static func main() async throws {
        let d = 8
        let nLarge = 50_000
        let nMed = 10_000
        let nSmall = 5_000

        var rng = SplitMix64(state: 42)
        var features: [[Double]] = []
        features.reserveCapacity(nMed)
        var targetsReg: [Double] = []
        targetsReg.reserveCapacity(nMed)
        var targetsBin: [Int] = []
        targetsBin.reserveCapacity(nMed)
        var targetsMulti: [Int] = []
        targetsMulti.reserveCapacity(nMed)

        for _ in 0..<nMed {
            var row = [Double](repeating: 0.0, count: d)
            for j in 0..<d { row[j] = rng.nextSigned() }
            let y = 1.5 * row[0] - 0.8 * row[1] + 0.4 * row[2] + 0.1 * rng.nextSigned()
            features.append(row)
            targetsReg.append(y)
            targetsBin.append(y >= 0 ? 1 : 0)
            targetsMulti.append(y < -0.5 ? 0 : (y > 0.5 ? 2 : 1))
        }

        var driftStream: [Double] = []
        driftStream.reserveCapacity(nLarge)
        for i in 0..<nLarge {
            let base = ((i / 2_500) % 2 == 0) ? 0.2 : 0.8
            driftStream.append(base + 0.05 * rng.nextSigned())
        }

        var kfObs: [[Double]] = []
        kfObs.reserveCapacity(nSmall)
        for i in 0..<nSmall {
            let t = Double(i) * 0.05
            kfObs.append([sin(t) + 0.02 * rng.nextSigned(), cos(t) + 0.02 * rng.nextSigned()])
        }

        var rows: [BenchRow] = []

        rows.append(try measureSync(name: "OnlineStandardScaler (d=8, update+transform)", iterations: nMed) {
            var scaler = try OnlineStandardScaler(featureCount: d)
            var acc = 0.0
            for i in 0..<nMed {
                try scaler.update(features[i])
                let t = try scaler.transform(features[i])
                acc += t[0]
            }
            return acc
        })

        rows.append(try measureSync(name: "RecursiveLeastSquares (d=8, lambda=0.88, ridge)", iterations: nMed) {
            var rls = try RecursiveLeastSquares(forgettingFactor: 0.88, regularization: 0.5, fitIntercept: true)
            var acc = 0.0
            for i in 0..<nMed {
                if i > 0 { acc += try rls.predict(features[i]) }
                try rls.update(OnlineRegressionObservation(features: features[i], target: targetsReg[i]))
            }
            return acc
        })

        rows.append(try measureSync(name: "RecursiveLeastSquares (d=8, lambda=1.0, fast)", iterations: nMed) {
            var rls = try RecursiveLeastSquares(forgettingFactor: 1.0, regularization: 0.5, fitIntercept: true)
            var acc = 0.0
            for i in 0..<nMed {
                if i > 0 { acc += try rls.predict(features[i]) }
                try rls.update(OnlineRegressionObservation(features: features[i], target: targetsReg[i]))
            }
            return acc
        })

        rows.append(try measureSync(name: "OnlineLinearModel (d=8, logistic SGD)", iterations: nMed) {
            var model = try OnlineLinearModel(
                featureCount: d,
                loss: .logistic,
                updateRule: .sgd,
                learningRate: .constant(0.1),
                l2Regularization: 0.001,
                fitIntercept: true,
                maxGradientNorm: 5.0
            )
            var acc = 0.0
            for i in 0..<nMed {
                if i > 0 { acc += try model.predictProbability(features[i]) }
                try model.update(OnlineClassificationObservation(features: features[i], label: targetsBin[i]))
            }
            return acc
        })

        rows.append(try measureSync(name: "OnlineLinearModel (d=8, hinge PA-II)", iterations: nMed) {
            var model = try OnlineLinearModel(
                featureCount: d,
                loss: .hinge,
                updateRule: .passiveAggressiveII(aggressiveness: 1.0),
                fitIntercept: true
            )
            var acc = 0.0
            for i in 0..<nMed {
                if i > 0 { acc += Double(try model.predictClass(features[i])) }
                try model.update(OnlineClassificationObservation(features: features[i], label: targetsBin[i]))
            }
            return acc
        })

        rows.append(try measureSync(name: "HoeffdingTreeClassifier (d=8, 3 classes)", iterations: nSmall) {
            var tree = try HoeffdingTreeClassifier(featureCount: d, gracePeriod: 200)
            var acc = 0.0
            for i in 0..<nSmall {
                if i > 0 { acc += Double(try tree.predict(features[i])) }
                try tree.update(OnlineClassificationObservation(features: features[i], label: targetsMulti[i]))
            }
            return acc
        })

        rows.append(try measureSync(name: "OnlineKalmanFilter (state=4, obs=2)", iterations: nSmall) {
            let dt = 0.05
            let F = [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]]
            let H = [[1.0, 0, 0, 0], [0, 1.0, 0, 0]]
            let Q = [[0.01, 0, 0, 0], [0, 0.01, 0, 0], [0, 0, 0.05, 0], [0, 0, 0, 0.05]]
            let R = [[0.04, 0], [0, 0.04]]
            let x0 = [0.0, 1.0, 0.0, 0.0]
            let P0 = [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]]
            var kf = try OnlineKalmanFilter(
                transitionMatrix: F, observationMatrix: H,
                processNoise: Q, measurementNoise: R,
                initialMean: x0, initialCovariance: P0
            )
            var acc = 0.0
            for i in 0..<nSmall {
                let s = try kf.predictNextState()
                acc += s.mean[0]
                try kf.update(kfObs[i])
            }
            return acc
        })

        rows.append(try measureSync(name: "ADWINDetector (update, delta=0.002)", iterations: nLarge) {
            var adwin = try ADWINDetector(delta: 0.002, maxBuckets: 5, clock: 16, minWindowLength: 10)
            var drifts = 0.0
            for i in 0..<nLarge {
                if try adwin.update(driftStream[i]) == .drift {
                    drifts += 1.0
                    adwin.reset()
                }
            }
            return drifts
        })

        rows.append(try measureSync(name: "PageHinkleyDetector (update)", iterations: nLarge) {
            var ph = try PageHinkleyDetector(delta: 0.005, lambda: 50.0, alpha: 0.9999)
            var drifts = 0.0
            for i in 0..<nLarge {
                if try ph.update(driftStream[i]) == .drift {
                    drifts += 1.0
                    ph.reset()
                }
            }
            return drifts
        })

        rows.append(try measureSync(name: "PrequentialEvaluator (classification, win=200)", iterations: nLarge) {
            var eval = try PrequentialEvaluator(windowSize: 200)
            for i in 0..<nLarge {
                let actual = i % 3
                let pred = (i % 5 == 0) ? ((actual + 1) % 3) : actual
                _ = try eval.recordClassification(predicted: pred, actual: actual)
            }
            return eval.snapshot().accuracy ?? 0.0
        })

        rows.append(try measureSync(name: "AdaptiveClassificationWorkflow (Hoeffding+ADWIN)", iterations: nSmall) {
            var wf = try AdaptiveClassificationWorkflow(backend: .hoeffdingTree)
            var acc = 0.0
            for i in 0..<nSmall {
                let step = try wf.step(OnlineClassificationObservation(features: features[i], label: targetsMulti[i]))
                acc += Double(step.predictedLabel ?? 0)
            }
            return acc
        })

        rows.append(try measureSync(name: "AdaptiveRegressionWorkflow (Scaler+RLS+ADWIN)", iterations: nSmall) {
            var wf = try AdaptiveRegressionWorkflow(forgettingFactor: 0.95, regularization: 0.5)
            var acc = 0.0
            for i in 0..<nSmall {
                let step = try wf.step(OnlineRegressionObservation(features: features[i], target: targetsReg[i]))
                acc += step.prediction ?? 0.0
            }
            return acc
        })

        rows.append(try measureSync(name: "StreamingAnomalyWorkflow (Scaler+PageHinkley)", iterations: nSmall) {
            var wf = try StreamingAnomalyWorkflow(zScoreThreshold: 3.5, minWarmupSamples: 20)
            var acc = 0.0
            for i in 0..<nSmall {
                let step = try wf.step(features[i])
                acc += step.anomalyScore
            }
            return acc
        })

        // AdaptationSession persistence benchmark
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftsci-41-bench-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let ckptURL = tmpDir.appendingPathComponent("session.json")
        let cfg = try AdaptationSessionConfiguration(autosaveEveryUpdates: 100_000, autosaveDebounceSeconds: 3600.0)
        let session = try await AdaptationSession<AdaptiveRegressionWorkflow>(
            checkpointURL: ckptURL,
            configuration: cfg,
            defaultModel: { try! AdaptiveRegressionWorkflow(forgettingFactor: 0.95, regularization: 0.5) }
        )
        let immutableFeatures = features
        let immutableTargetsReg = targetsReg
        let sessionClock = ContinuousClock()
        var sessionTimes: [Double] = []
        var sessionSink = 0.0
        for runIdx in 0..<6 {
            let t0 = sessionClock.now
            for i in 0..<2_000 {
                let obs = OnlineRegressionObservation(features: immutableFeatures[i], target: immutableTargetsReg[i])
                try await session.update(obs)
                if i % 10 == 0 {
                    sessionSink += try await session.predict { try $0.predict(immutableFeatures[i]) }
                }
            }
            let elapsed = t0.duration(to: sessionClock.now)
            if runIdx > 0 {
                sessionTimes.append(Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18)
            }
        }
        if sessionSink.isNaN { print("WARN: NaN sink in AdaptationSession") }
        rows.append(summarize(name: "AdaptationSession<AdaptiveRegression> (actor update)", iterations: 2_000, runSeconds: sessionTimes))

        let clock = ContinuousClock()
        var flushTimesMs: [Double] = []
        var loadTimesMs: [Double] = []
        var stateBytes = 0
        for _ in 0..<5 {
            let t0 = clock.now
            try await session.flush()
            let dtFlush = t0.duration(to: clock.now)
            flushTimesMs.append(Double(dtFlush.components.seconds) * 1000.0 + Double(dtFlush.components.attoseconds) * 1e-15)
            stateBytes = (try? FileManager.default.attributesOfItem(atPath: ckptURL.path)[.size] as? Int) ?? 0

            let t1 = clock.now
            let reloaded = try await AdaptationSession<AdaptiveRegressionWorkflow>(
                checkpointURL: ckptURL,
                configuration: cfg,
                defaultModel: { try! AdaptiveRegressionWorkflow(forgettingFactor: 0.95, regularization: 0.5) }
            )
            let dtLoad = t1.duration(to: clock.now)
            loadTimesMs.append(Double(dtLoad.components.seconds) * 1000.0 + Double(dtLoad.components.attoseconds) * 1e-15)
            _ = await reloaded.loadedFromCheckpoint
        }

        print("| Benchmark | Iterations | Median (µs/op) | p95 (µs/op) | Throughput (ops/s) |")
        print("|---|---:|---:|---:|---:|")
        for r in rows {
            print(String(format: "| `%@` | %d | %.2f | %.2f | %.0f |", r.name, r.iterations, r.medianUsPerOp, r.p95UsPerOp, r.opsPerSec))
        }
        flushTimesMs.sort()
        loadTimesMs.sort()
        print("")
        print(String(format: "SESSION_FLUSH_MEDIAN_MS=%.3f", flushTimesMs[flushTimesMs.count / 2]))
        print(String(format: "SESSION_LOAD_MEDIAN_MS=%.3f", loadTimesMs[loadTimesMs.count / 2]))
        print("SESSION_JSON_BYTES=\(stateBytes)")
    }
}
