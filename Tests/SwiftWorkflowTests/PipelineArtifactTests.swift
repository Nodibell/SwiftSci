import Foundation
import Testing
@testable import SwiftWorkflow
import SwiftML

/// 3.16: fitted pipelines survive save/load through the versioned `PipelineArtifact` format.
@Suite("Pipeline artifacts")
struct PipelineArtifactTests {
    static func rows(_ n: Int = 60, missing: Bool = false) -> ([[Double]], [Double]) {
        var x: [[Double]] = [], y: [Double] = []
        for i in 0..<n {
            let k = i % 3
            var row = [Double(k) * 2 + Double(i % 7) * 0.1, Double(i % 5) - Double(k), Double(i % 11) * 0.5]
            if missing, i % 9 == 0 { row[1] = .nan }
            x.append(row); y.append(Double(k))
        }
        return (x, y)
    }

    func url() -> URL { FileManager.default.temporaryDirectory.appendingPathComponent("artifact-\(UUID()).json") }

    func expectSame(_ a: [[Double]], _ b: [[Double]]) {
        #expect(a.count == b.count)
        for (r, s) in zip(a, b) { #expect(zip(r, s).allSatisfy { abs($0 - $1) < 1e-12 }) }
    }

    @Test("Classification pipelines round-trip", arguments: 0..<4)
    func classification(_ variant: Int) async throws {
        let (x, y) = Self.rows(missing: variant == 0)
        let pipeline: ClassificationPipeline
        switch variant {
        case 0: pipeline = ClassificationPipeline(transformers: [Imputer(strategy: .median), StandardScaler()],
                                                  estimator: OneVsRestClassifier(numClasses: 3))
        case 1: pipeline = ClassificationPipeline(transformers: [MinMaxScaler(range: (-1, 1))],
                                                  estimator: RandomForestClassifier(nEstimators: 5, maxDepth: 4))
        case 2: pipeline = ClassificationPipeline(transformers: [Pipeline(steps: [RobustScaler(), Normalizer(norm: .l1)])],
                                                  estimator: DecisionTreeClassifier(maxDepth: 4))
        default: pipeline = ClassificationPipeline(transformers: [StandardScaler()],
                                                   estimator: MLPClassifier(hiddenLayerSizes: [6], maxIter: 20))
        }
        try await pipeline.fit(features: x, targets: y)
        let file = url(); defer { try? FileManager.default.removeItem(at: file) }
        try await pipeline.save(to: file)
        let loaded = try ClassificationPipeline.load(from: file)
        expectSame(try await loaded.predictProbability(features: x), try await pipeline.predictProbability(features: x))
        #expect(try await loaded.predict(features: x) == (try await pipeline.predict(features: x)))
    }

    @Test("Regression pipelines round-trip", arguments: 0..<3)
    func regression(_ variant: Int) async throws {
        let (x, _) = Self.rows()
        let y = x.map { 1.5 * $0[0] - $0[1] + 0.2 * $0[2] }
        let pipeline: RegressionPipeline
        switch variant {
        case 0: pipeline = RegressionPipeline(transformers: [StandardScaler()], estimator: LinearRegression())
        case 1: pipeline = RegressionPipeline(transformers: [MinMaxScaler()],
                                              estimator: try GradientBoostedTreesRegressor(nEstimators: 10, maxDepth: 3))
        default: pipeline = RegressionPipeline(transformers: [RobustScaler()],
                                               estimator: MLPRegressor(hiddenLayerSizes: [5], maxIter: 20))
        }
        try await pipeline.fit(features: x, targets: y)
        let file = url(); defer { try? FileManager.default.removeItem(at: file) }
        try await pipeline.save(to: file)
        let loaded = try RegressionPipeline.load(from: file)
        let a = try await loaded.predict(features: x), b = try await pipeline.predict(features: x)
        #expect(zip(a, b).allSatisfy { abs($0 - $1) < 1e-9 })
    }

    @Test("Prepared-batch feature names are kept")
    func featureNames() async throws {
        let (x, y) = Self.rows()
        let batch = try PreparedNumericBatch(columnNames: ["a", "b", "c"],
                                             columns: [x.map { $0[0] }, x.map { $0[1] }, x.map { $0[2] }])
        let pipeline = ClassificationPipeline(transformers: [StandardScaler()], estimator: DecisionTreeClassifier(maxDepth: 3))
        try await pipeline.fit(features: batch, targets: y)
        let file = url(); defer { try? FileManager.default.removeItem(at: file) }
        try await pipeline.save(to: file)
        let loaded = try ClassificationPipeline.load(from: file)
        #expect(loaded.fittedFeatureNames == ["a", "b", "c"])
        #expect(try await loaded.predict(features: batch) == (try await pipeline.predict(features: batch)))
    }

    @Test("Unsupported parts, wrong kinds and future versions are rejected")
    func rejects() async throws {
        let (x, y) = Self.rows()
        let unsupported = ClassificationPipeline(transformers: [PolynomialFeatures(degree: 2)],
                                                 estimator: DecisionTreeClassifier(maxDepth: 2))
        try await unsupported.fit(features: x, targets: y)
        await #expect(throws: SwiftMLError.self) { try await unsupported.save(to: url()) }
        await #expect(throws: SwiftMLError.self) {
            try await ClassificationPipeline(estimator: DecisionTreeClassifier()).save(to: url())
        }

        let pipeline = ClassificationPipeline(transformers: [StandardScaler()], estimator: DecisionTreeClassifier(maxDepth: 2))
        try await pipeline.fit(features: x, targets: y)
        let file = url(); defer { try? FileManager.default.removeItem(at: file) }
        try await pipeline.save(to: file)
        #expect(throws: SwiftMLError.self) { try RegressionPipeline.load(from: file) }

        var json = try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as! [String: Any]
        #expect(json["formatVersion"] as? Int == 1)
        json["formatVersion"] = 99
        try JSONSerialization.data(withJSONObject: json).write(to: file)
        #expect(throws: SwiftMLError.self) { try ClassificationPipeline.load(from: file) }
    }

    private func trainAndRoundTrip<M: Fittable & Persistable>(
        _ model: M,
        input: M.FitInput
    ) async throws -> M {
        var mutableModel = model
        try await mutableModel.fit(input)
        let file = url()
        defer { try? FileManager.default.removeItem(at: file) }
        try await mutableModel.save(to: file)
        return try await M.load(from: file)
    }

    @Test("Generic Fittable + Persistable round-trip for ClassificationPipeline")
    func genericLifecycle() async throws {
        let (x, y) = Self.rows()
        let batch = try PreparedNumericBatch(
            columnNames: ["a", "b", "c", "target"],
            columns: [x.map { $0[0] }, x.map { $0[1] }, x.map { $0[2] }, y]
        )
        let supervised = try PreparedSupervisedBatch(batch, targetColumn: "target")
        let pipeline = ClassificationPipeline(
            transformers: [StandardScaler()],
            estimator: DecisionTreeClassifier(maxDepth: 4)
        )
        let restored = try await trainAndRoundTrip(pipeline, input: supervised)
        #expect(restored.fittedFeatureNames == ["a", "b", "c"])
        #expect(try await restored.predict(features: x) == y.map(Int.init))
    }
}
