import Foundation
import Testing
@testable import SwiftCluster

@Suite("SwiftCluster Wave 2 Audit Regression Tests (CL-1..CL-4)")
struct ClusterAuditWave2Tests {

    @Test("CL-1 & CL-3: IsolationForest scores are batch-size invariant across save/load and validate inputs/seeds")
    func testCL1AndCL3IsolationForest() async throws {
        let trainData: [[Double]] = (0..<300).map { i in
            let v = Double(i) * 0.01
            return [sin(v), cos(v)]
        }
        let forest = try IsolationForest.fit(data: trainData, nEstimators: 20, maxSamples: 64, seed: UInt64.max)

        let query = [0.5, 0.5]
        let singleScore = try forest.predict(data: [query]).scores[0]
        let batchScores = try forest.predict(data: [query] + Array(trainData.prefix(100))).scores
        #expect(abs(singleScore - batchScores[0]) < 1e-12)

        // Persistence round-trip preserves fittedSubsampleSize and exact scores
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("cl1_\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: url) }
        try await forest.save(to: url)
        let loaded = try await IsolationForest.load(from: url)
        let loadedSingleScore = try loaded.predict(data: [query]).scores[0]
        #expect(abs(loadedSingleScore - singleScore) < 1e-12)

        // Validation guards
        #expect(throws: (any Error).self) {
            _ = try IsolationForest.fit(data: trainData, nEstimators: 0)
        }
        #expect(throws: (any Error).self) {
            _ = try IsolationForest.fit(data: trainData, maxSamples: 0)
        }
        #expect(throws: (any Error).self) {
            _ = try forest.predict(data: [[0.5]]) // narrower than 2 features
        }
    }

    @Test("CL-2: KDTree and DBSCAN handle empty features, ragged rows, and NaN without trapping")
    func testCL2KDTreeAndDBSCAN() async throws {
        let emptyKD = KDTree(points: [[]])
        #expect(emptyKD.dimensions == 0)
        #expect(emptyKD.queryRadius(point: [], radius: 1.0).isEmpty)

        // Adversarial KDTree query guards: mismatched dimension, NaN/Inf point, NaN/negative radius
        let validKD = KDTree(points: [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        #expect(validKD.queryRadius(point: [0.0], radius: 5.0).isEmpty)
        #expect(validKD.queryRadius(point: [0.0, .nan], radius: 5.0).isEmpty)
        #expect(validKD.queryRadius(point: [0.0, .infinity], radius: 5.0).isEmpty)
        #expect(validKD.queryRadius(point: [0.0, 0.0], radius: .nan).isEmpty)
        #expect(validKD.queryKNN(point: [0.0], k: 2).isEmpty)
        #expect(validKD.queryKNN(point: [0.0, .nan], k: 2).isEmpty)
        #expect(validKD.queryKNN(point: [0.0, .infinity], k: 2).isEmpty)

        let dbscan = DBSCAN(eps: 0.5, minSamples: 2)
        await #expect(throws: (any Error).self) {
            try await dbscan.fit(features: [[]])
        }
        await #expect(throws: (any Error).self) {
            try await dbscan.fit(features: [[1.0, 2.0], [3.0]])
        }
        await #expect(throws: (any Error).self) {
            try await dbscan.fit(features: [[1.0, .nan], [2.0, 3.0]])
        }
        let badDBSCAN = DBSCAN(eps: -1.0, minSamples: 2)
        await #expect(throws: (any Error).self) {
            try await badDBSCAN.fit(features: [[1.0, 2.0], [1.1, 2.1]])
        }
    }

    @Test("CL-3 & CL-4: TSNE handles UInt64.max seed and KMeans validates tolerance and GPU Float overflow")
    func testCL3TSNEAndCL4KMeans() async throws {
        let tsne = TSNE(nComponents: 2, perplexity: 2.0, learningRate: 50.0, maxIterations: 5, seed: UInt64.max)
        let embedded = try await tsne.fitTransform([[0, 0], [0, 1], [1, 0], [1, 1], [2, 2]])
        #expect(embedded.count == 5)

        #expect(throws: (any Error).self) {
            _ = try KMeans(nClusters: 2, tolerance: -1.0)
        }
        #expect(throws: (any Error).self) {
            _ = try KMeans(nClusters: 2, tolerance: .nan)
        }

        #if canImport(MLX) && !targetEnvironment(simulator)
        let gpuKM = try KMeans(nClusters: 1, maxIterations: 5, device: .gpu)
        await #expect(throws: (any Error).self) {
            try await gpuKM.fit(features: [[1e300, 1.0], [1e300, 2.0]])
        }
        #endif
    }
}
