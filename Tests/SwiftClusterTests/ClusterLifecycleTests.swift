import Foundation
import Testing
@testable import SwiftCluster
#if canImport(MLX)
import MLX
#endif

@Suite("SwiftCluster Lifecycle (Fittable & Persistable)")
struct ClusterLifecycleTests {

    private func temporaryFile(_ prefix: String) -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("\(prefix)-\(UUID().uuidString).json")
    }

    private func fitAndRoundTrip<M: Fittable & Persistable>(
        _ model: M,
        input: M.FitInput
    ) async throws -> (original: M, restored: M) {
        var mutableModel = model
        try await mutableModel.fit(input)
        let url = temporaryFile("cluster-lifecycle")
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

    @Test("KMeans Fittable & Persistable round-trip (CPU)")
    func testKMeansCPULifecycle() async throws {
        let train: [[Double]] = [
            [0.0, 0.1], [0.2, 0.0], [0.1, 0.2],
            [10.0, 10.1], [10.2, 10.0], [9.9, 9.8]
        ]
        let query: [[Double]] = [[0.05, 0.05], [10.1, 10.2], [0.3, 0.1]]

        let (orig, restored) = try await fitAndRoundTrip(
            try KMeans(nClusters: 2, maxIterations: 50, seed: 7, device: .cpu),
            input: train
        )

        let origPred = try await orig.predict(features: query)
        let restPred = try await restored.predict(features: query)
        #expect(origPred == restPred)
        let origCentroids = try #require(await orig.getCentroids())
        let restCentroids = try #require(await restored.getCentroids())
        expectMatrixClose(origCentroids, restCentroids)
    }

    #if canImport(MLX)
    @Test("KMeans Persistable round-trip extracts portable CPU centroids from GPU fit")
    func testKMeansGPUPortablePersistence() async throws {
        let train: [[Double]] = [
            [0.0, 0.0], [0.2, 0.1], [0.1, 0.2],
            [20.0, 20.0], [20.2, 20.1], [19.9, 20.2]
        ]
        let tensor = MLXArray(train.flatMap { $0.map(Float.init) }).reshaped([train.count, 2])
        let model = try KMeans(nClusters: 2, maxIterations: 50, seed: 11, device: .gpu)
        try await model.fit(X: tensor)
        #expect(await model.hasGPUCentroids)

        let url = temporaryFile("kmeans-gpu")
        defer { try? FileManager.default.removeItem(at: url) }
        try await model.save(to: url)

        let restored = try await KMeans.load(from: url)
        let origCentroids = try #require(await model.getCentroids())
        let restCentroids = try #require(await restored.getCentroids())
        expectMatrixClose(origCentroids, restCentroids)

        let query: [[Double]] = [[0.15, 0.05], [20.05, 20.15]]
        let origPred = try await model.predict(features: query)
        let restPred = try await restored.predict(features: query)
        #expect(origPred == restPred)
    }
    #endif

    @Test("DBSCAN Fittable & Persistable round-trip")
    func testDBSCANLifecycle() async throws {
        let features: [[Double]] = [
            [1.0, 1.0], [1.1, 1.0], [1.0, 1.1], [1.1, 1.1],
            [10.0, 10.0], [10.1, 10.0], [10.0, 10.1], [10.1, 10.1],
            [5.0, 5.0]
        ]
        let (orig, restored) = try await fitAndRoundTrip(
            DBSCAN(eps: 0.5, minSamples: 3, device: .cpu),
            input: features
        )
        let origLabels = await orig.labels
        let restLabels = await restored.labels
        let origDevice = await orig.resolvedDevice
        let restDevice = await restored.resolvedDevice
        let origEps = await orig.eps
        let restEps = await restored.eps
        let origMinSamples = await orig.minSamples
        let restMinSamples = await restored.minSamples
        #expect(origLabels == restLabels)
        #expect(origDevice == restDevice)
        #expect(origEps == restEps)
        #expect(origMinSamples == restMinSamples)
    }

    @Test("PCA Parameters Codable & Equatable and PCA Fittable & Persistable round-trip")
    func testPCALifecycle() async throws {
        let params = try PCA.Parameters(
            mean: [1.0, 2.0, 3.0],
            components: [[0.6, 0.8, 0.0], [-0.8, 0.6, 0.0]],
            explainedVariance: [2.5, 0.5],
            totalVariance: 3.5,
            featureNames: ["a", "b", "c"]
        )
        let data = try JSONEncoder().encode(params)
        let decodedParams = try JSONDecoder().decode(PCA.Parameters.self, from: data)
        #expect(decodedParams == params)

        let features: [[Double]] = [
            [1.0, 2.0, 3.0],
            [2.0, 4.1, 5.9],
            [3.0, 5.9, 9.1],
            [4.0, 8.2, 11.8],
            [5.0, 9.8, 15.2]
        ]
        let (orig, restored) = try await fitAndRoundTrip(
            try PCA(nComponents: 2, svdSolver: .full, device: .cpu),
            input: features
        )

        let origParams = try await orig.parameters()
        let restParams = try await restored.parameters()
        let origSolver = await orig.svdSolver
        let restSolver = await restored.svdSolver
        #expect(origParams == restParams)
        #expect(origSolver == restSolver)
        expectMatrixClose(try await orig.transform(features), try await restored.transform(features))

        // PreparedNumericBatch schema provenance round-trip
        let batch = try PreparedNumericBatch(
            columnNames: ["x", "y", "z"],
            columns: [
                [1.0, 2.0, 3.0, 4.0, 5.0],
                [2.0, 3.9, 6.1, 8.0, 10.2],
                [0.5, 1.0, 1.4, 2.1, 2.5]
            ]
        )
        let pcaBatch = try PCA(nComponents: 2, svdSolver: .auto, device: .cpu)
        try await pcaBatch.fit(batch)
        let batchURL = temporaryFile("pca-batch")
        defer { try? FileManager.default.removeItem(at: batchURL) }
        try await pcaBatch.save(to: batchURL)
        let restoredBatchPCA = try await PCA.load(from: batchURL)
        let transformedOrig = try await pcaBatch.transform(batch)
        let transformedRest = try await restoredBatchPCA.transform(batch)
        #expect(transformedOrig.columnNames == transformedRest.columnNames)
        for colIdx in 0..<transformedOrig.columnCount {
            expectClose(transformedOrig.columns[colIdx].values, transformedRest.columns[colIdx].values)
        }
    }

    @Test("TSNE Fittable & Persistable round-trip")
    func testTSNELifecycle() async throws {
        var features: [[Double]] = []
        for i in 0..<6 {
            features.append([Double(i) * 0.1, Double(i) * 0.1, 0.0])
        }
        for i in 0..<6 {
            features.append([10.0 + Double(i) * 0.1, 10.0 + Double(i) * 0.1, 10.0])
        }

        let (orig, restored) = try await fitAndRoundTrip(
            TSNE(nComponents: 2, perplexity: 3.0, learningRate: 100.0, maxIterations: 80, seed: 42),
            input: features
        )

        let origEmb = try #require(await orig.embedding)
        let restEmb = try #require(await restored.embedding)
        expectMatrixClose(origEmb, restEmb)
        let origKL = await orig.klDivergence
        let restKL = await restored.klDivergence
        #expect(origKL == restKL)
    }

    @Test("IsolationForest Persistable round-trip")
    func testIsolationForestLifecycle() async throws {
        var data: [[Double]] = (0..<60).map { i in
            [sin(Double(i)) * 0.5, cos(Double(i)) * 0.5]
        }
        data.append([25.0, 25.0])
        data.append([-25.0, -25.0])

        let forest = try IsolationForest.fit(data: data, nEstimators: 30, contamination: 0.05, seed: 123)
        let url = temporaryFile("isoforest")
        defer { try? FileManager.default.removeItem(at: url) }
        try await forest.save(to: url)

        let restored = try await IsolationForest.load(from: url)
        let query: [[Double]] = [[0.1, -0.1], [25.0, 25.0], [-25.0, -25.0], [0.0, 0.0]]
        let origPred = try forest.predict(data: query)
        let restPred = try restored.predict(data: query)
        #expect(origPred.labels == restPred.labels)
        expectClose(origPred.scores, restPred.scores)
    }

    @Test("Unfitted Cluster models reject save(to:) and invalid checkpoint versions throw")
    func testUnfittedClusterSaveAndInvalidFormatThrow() async throws {
        let url = temporaryFile("cluster-unfitted")
        defer { try? FileManager.default.removeItem(at: url) }

        await #expect(throws: ClusterError.fittingRequired) {
            try await KMeans(nClusters: 2, device: .cpu).save(to: url)
        }
        await #expect(throws: ClusterError.fittingRequired) {
            try await DBSCAN().save(to: url)
        }
        await #expect(throws: ClusterError.fittingRequired) {
            try await PCA(nComponents: 2).save(to: url)
        }
        await #expect(throws: ClusterError.fittingRequired) {
            try await TSNE().save(to: url)
        }
        await #expect(throws: SwiftMLError.modelNotFitted) {
            try await IsolationForest().save(to: url)
        }

        let badJSON = Data(#"{"formatVersion":99,"eps":0.5,"minSamples":3,"requestedDevice":"cpu","resolvedDevice":"cpu","labels":[0,1]}"#.utf8)
        try badJSON.write(to: url)
        await #expect(throws: ClusterError.self) {
            _ = try await DBSCAN.load(from: url)
        }
    }
}
