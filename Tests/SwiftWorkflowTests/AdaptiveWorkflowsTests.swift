import Foundation
import Testing
@testable import SwiftWorkflow
import SwiftDataFrame
import SwiftML

@Suite("AdaptiveWorkflowsTests")
struct AdaptiveWorkflowsTests {
    @Test("AdaptiveRegressionWorkflow detects drift, recovers, rolls back NaN, and preserves restart equivalence")
    func adaptiveRegressionEndToEnd() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftsci-wf-reg-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let stream: [OnlineRegressionObservation] = (0..<180).map { i in
            let x = Double(i % 7) + 1.0
            let y = i < 90 ? 2.0 * x + 1.0 : -2.5 * x + 12.0
            return OnlineRegressionObservation(features: [x], target: y)
        }

        var continuous = try AdaptiveRegressionWorkflow(
            forgettingFactor: 0.95,
            driftDelta: 0.01,
            driftClock: 10,
            driftPolicy: .resetOnDrift,
            evaluationWindow: 40
        )
        for obs in stream {
            _ = try continuous.step(obs)
        }
        #expect(continuous.observationCount == 180)
        #expect(continuous.driftCount >= 1)
        #expect(continuous.metrics.observationCount == 179)

        // Transactional rollback on NaN
        let before = continuous
        #expect(throws: SwiftMLError.self) {
            _ = try continuous.step(OnlineRegressionObservation(features: [.nan], target: 1.0))
        }
        #expect(continuous == before)

        // Exact restart equivalence
        var split = try AdaptiveRegressionWorkflow(
            forgettingFactor: 0.95,
            driftDelta: 0.01,
            driftClock: 10,
            driftPolicy: .resetOnDrift,
            evaluationWindow: 40
        )
        for obs in stream[0..<65] { _ = try split.step(obs) }
        let url = tempDir.appendingPathComponent("reg_wf.json")
        try await split.save(to: url)
        var restored = try await AdaptiveRegressionWorkflow.load(from: url)
        for obs in stream[65..<180] { _ = try restored.step(obs) }

        #expect(restored.observationCount == continuous.observationCount)
        #expect(restored.driftCount == continuous.driftCount)
        let pCont = try continuous.predict([4.0])
        let pRest = try restored.predict([4.0])
        #expect(abs(pCont - pRest) <= 1e-12)
    }

    @Test("AdaptiveClassificationWorkflow supports hoeffdingTree, onlineLogistic, and passiveAggressive")
    func adaptiveClassificationBackendsAndRestart() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftsci-wf-cls-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let stream: [OnlineClassificationObservation] = (0..<240).map { i in
            let cls = i % 2
            let x0 = cls == 0 ? -3.0 + Double(i % 5) * 0.2 : 3.0 + Double(i % 5) * 0.2
            let x1 = sin(Double(i) * 0.4)
            return OnlineClassificationObservation(features: [x0, x1], label: cls)
        }

        for backend in [AdaptiveClassifierBackend.hoeffdingTree, .onlineLogistic, .passiveAggressive] {
            var wf = try AdaptiveClassificationWorkflow(
                backend: backend,
                learningRate: 0.3,
                driftDelta: 0.002,
                driftClock: 16,
                driftPolicy: .shadowReplace,
                evaluationWindow: 80
            )
            for obs in stream { _ = try wf.step(obs) }
            #expect(wf.observationCount == stream.count)
            #expect((wf.metrics.accuracy ?? 0.0) >= 0.85)
            #expect(wf.metrics.windowKappa != nil)
            #expect(try wf.predict([3.2, 0.0]) == 1)
            #expect(try wf.predict([-3.2, 0.0]) == 0)

            let url = tempDir.appendingPathComponent("cls_\(backend.rawValue).json")
            try await wf.save(to: url)
            let reloaded = try await AdaptiveClassificationWorkflow.load(from: url)
            #expect(reloaded.observationCount == wf.observationCount)
            #expect(try reloaded.predict([3.2, 0.0]) == wf.predict([3.2, 0.0]))
            #expect(try reloaded.predict([-3.2, 0.0]) == wf.predict([-3.2, 0.0]))
        }
    }

    @Test("StreamingAnomalyWorkflow isolates spikes, detects regime shifts, and persists inside AdaptationSession")
    func streamingAnomalyEndToEnd() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftsci-wf-anom-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        var wf = try StreamingAnomalyWorkflow(
            zScoreThreshold: 3.5,
            minWarmupSamples: 20,
            excludeAnomaliesFromBaseline: true,
            driftDelta: 0.1,
            driftLambda: 15.0
        )

        // Normal stationary baseline
        for i in 0..<40 {
            let x = 10.0 + Double(i % 3) * 0.2 - 0.2
            let res = try wf.step([x, -x])
            #expect(!res.isAnomaly)
        }

        // Single huge spike must be flagged without corrupting baseline score
        let spike = try wf.step([50.0, -50.0])
        #expect(spike.isAnomaly)
        #expect(spike.anomalyScore > 10.0)
        #expect(try wf.score([10.0, -10.0]) < 1.0)

        // Sustained regime shift triggers Page-Hinkley drift
        var sawDrift = false
        for i in 0..<80 {
            let x = 25.0 + Double(i % 3) * 0.1
            let res = try wf.step([x, -x])
            if res.driftStatus == .drift { sawDrift = true }
        }
        #expect(sawDrift)
        #expect(wf.driftCount >= 1)

        // Persistence roundtrip inside AdaptationSession
        let url = tempDir.appendingPathComponent("anomaly_session.json")
        let session = try await AdaptationSession<StreamingAnomalyWorkflow>(
            checkpointURL: url,
            configuration: try AdaptationSessionConfiguration(autosaveEveryUpdates: 2, autosaveDebounceSeconds: 0.0),
            defaultModel: { try! StreamingAnomalyWorkflow(minWarmupSamples: 10) }
        )
        for i in 0..<15 {
            try await session.update([Double(i % 2) * 0.1, 1.0])
        }
        #expect(FileManager.default.fileExists(atPath: url.path))
        // autosaveEveryUpdates is 2, so the 15th update stays unsaved until flush().
        #expect(await session.unsavedUpdates == 1)
        try await session.flush()
        let reopened = try await AdaptationSession<StreamingAnomalyWorkflow>(
            checkpointURL: url,
            defaultModel: { try! StreamingAnomalyWorkflow(minWarmupSamples: 10) }
        )
        #expect(await reopened.loadedFromCheckpoint)
        #expect(await reopened.model.observationCount == 15)
    }
}
