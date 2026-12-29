import Foundation
import Testing
@testable import SwiftForecast
import SwiftDataFrame

@Suite("OnlineKalmanFilterTests")
struct OnlineKalmanFilterTests {
    private static func approx(_ a: Double, _ b: Double, tol: Double = 1e-10) -> Bool {
        abs(a - b) <= tol
    }

    @Test("OnlineKalmanFilter matches actor KalmanFilter and step(observation:) within 1e-10")
    func parityWithActorKalmanFilter() async throws {
        let measurements: [[Double]] = [[1.0], [2.1], [2.9], [4.2], [5.0], [6.1], [7.0], [7.9]]
        let actorKF = try await KalmanFilter.oneDimensional(processNoise: 0.05, measurementNoise: 0.25)
        var onlineKF = try OnlineKalmanFilter.oneDimensional(processNoise: 0.05, measurementNoise: 0.25)

        let batchStates = try await actorKF.filter(observations: measurements)
        for z in measurements {
            try onlineKF.update(z)
        }
        #expect(onlineKF.observationCount == measurements.count)
        let lastBatch = batchStates.last!
        let current = onlineKF.currentState
        for i in 0..<2 {
            #expect(Self.approx(current.mean[i], lastBatch.mean[i], tol: 1e-10))
            for j in 0..<2 {
                #expect(Self.approx(current.covariance[i][j], lastBatch.covariance[i][j], tol: 1e-10))
            }
        }

        // Additive step(observation:) convenience on actor KalmanFilter
        let stepKF = try await KalmanFilter.oneDimensional(processNoise: 0.05, measurementNoise: 0.25)
        let firstStep = try await stepKF.step(observation: measurements[0])
        for i in 0..<2 {
            #expect(Self.approx(firstStep.mean[i], batchStates[0].mean[i], tol: 1e-12))
        }

        // predictNextState is non-mutating
        let before = onlineKF
        let next = try onlineKF.predictNextState()
        #expect(next.mean.count == 2)
        #expect(onlineKF == before)
    }

    @Test("Transactional rollback on invalid inputs, exact restart equivalence, and PSD validation")
    func rollbackRestartAndAdversarialPersistence() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftsci-okf-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let stream: [[Double]] = (0..<20).map { [Double($0) * 0.5 + sin(Double($0)) * 0.1] }

        var continuous = try OnlineKalmanFilter.oneDimensional(processNoise: 0.01, measurementNoise: 0.1)
        try continuous.update(contentsOf: stream)

        var split = try OnlineKalmanFilter.oneDimensional(processNoise: 0.01, measurementNoise: 0.1)
        try split.update(contentsOf: stream[0..<9])

        // Transactional rollback on NaN and dimension mismatch
        let snap = split
        #expect(throws: SwiftMLError.self) { try split.update([.nan]) }
        #expect(throws: SwiftMLError.dimensionMismatch(expected: 1, got: 2)) { try split.update([1.0, 2.0]) }
        #expect(split == snap)

        let url = tempDir.appendingPathComponent("okf.json")
        try await split.save(to: url)
        var restored = try await OnlineKalmanFilter.load(from: url)
        try restored.update(contentsOf: stream[9..<20])
        #expect(restored.observationCount == continuous.observationCount)
        for i in 0..<2 {
            #expect(Self.approx(restored.currentState.mean[i], continuous.currentState.mean[i], tol: 1e-12))
            for j in 0..<2 {
                #expect(Self.approx(restored.currentState.covariance[i][j], continuous.currentState.covariance[i][j], tol: 1e-12))
            }
        }

        // Non-PSD covariance with positive diagonals rejected: [[1, 2], [2, 1]] (det = -3 < 0)
        let badPSDURL = tempDir.appendingPathComponent("okf_bad_psd.json")
        let badPSDJSON = """
        {"featureCount":1,"modelKind":"online_kalman_filter_v1","observationCount":1,"payload":{"F":[1,1,0,1],"H":[1,0],"P":[1,2,2,1],"P0":[10,0,0,10],"Q":[0.01,0,0,0.01],"R":[0.1],"observationSize":1,"stateSize":2,"x":[0,0],"x0":[0,0]},"schemaVersion":1}
        """
        try Data(badPSDJSON.utf8).write(to: badPSDURL)
        await #expect(throws: SwiftMLError.self) {
            _ = try await OnlineKalmanFilter.load(from: badPSDURL)
        }

        // Asymmetric covariance rejected
        let badSymURL = tempDir.appendingPathComponent("okf_bad_sym.json")
        let badSymJSON = """
        {"featureCount":1,"modelKind":"online_kalman_filter_v1","observationCount":1,"payload":{"F":[1,1,0,1],"H":[1,0],"P":[2,1,0,2],"P0":[10,0,0,10],"Q":[0.01,0,0,0.01],"R":[0.1],"observationSize":1,"stateSize":2,"x":[0,0],"x0":[0,0]},"schemaVersion":1}
        """
        try Data(badSymJSON.utf8).write(to: badSymURL)
        await #expect(throws: SwiftMLError.self) {
            _ = try await OnlineKalmanFilter.load(from: badSymURL)
        }
    }
}
