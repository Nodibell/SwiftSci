import CoreML
import Foundation
import Testing
@testable import SwiftML

/// 3.16: whole pipelines (preprocessing + estimator) export to one Core ML model that predicts like SwiftSci.
@Suite("Pipeline Core ML export", .serialized)
struct PipelineCoreMLExportTests {
    static let names = ["a", "b", "c"]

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

    /// Held-out rows with continuous values. Core ML scales by multiplying with the reciprocal, so a training value
    /// that lands exactly on a tree split can fall on the other side by one ULP; continuous rows avoid such ties.
    static func heldOut(_ n: Int = 40, missing: Bool = false) -> [[Double]] {
        var state: UInt64 = 0x9E3779B97F4A7C15
        func next() -> Double {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return Double(state >> 11) / Double(1 << 53)
        }
        return (0..<n).map { i in
            var row = [next() * 4.6, next() * 6 - 2, next() * 5.2]
            if missing, i % 7 == 0 { row[1] = .nan }
            return row
        }
    }

    func compile(_ data: Data) throws -> MLModel {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("Pipeline-\(UUID()).mlmodel")
        defer { try? FileManager.default.removeItem(at: file) }
        try data.write(to: file)
        let compiled = try MLModel.compileModel(at: file)
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuOnly
        return try MLModel(contentsOf: compiled, configuration: configuration)
    }

    func input(_ row: [Double]) throws -> MLDictionaryFeatureProvider {
        try MLDictionaryFeatureProvider(dictionary: Dictionary(uniqueKeysWithValues: zip(Self.names, row.map { $0 as NSNumber })))
    }

    @Test("Classification pipelines predict the same labels and probabilities", arguments: 0..<5)
    func classification(_ variant: Int) async throws {
        let (x, y) = Self.rows(missing: variant == 0)
        let binaryY = y.map { $0 == 0 ? 0.0 : 1.0 }
        let pipeline: ClassificationPipeline
        var targets = y
        switch variant {
        case 0: pipeline = ClassificationPipeline(transformers: [Imputer(strategy: .mean), StandardScaler()],
                                                  estimator: OneVsRestClassifier(numClasses: 3))
        case 1: pipeline = ClassificationPipeline(transformers: [MinMaxScaler(range: (-1, 2))],
                                                  estimator: RandomForestClassifier(nEstimators: 4, maxDepth: 4))
        case 2: pipeline = ClassificationPipeline(transformers: [Pipeline(steps: [RobustScaler(), StandardScaler()])],
                                                  estimator: DecisionTreeClassifier(maxDepth: 4))
        case 3: pipeline = ClassificationPipeline(transformers: [StandardScaler()], estimator: LogisticRegression())
            targets = binaryY
        default: pipeline = ClassificationPipeline(transformers: [RobustScaler(withCentering: false)],
                                                   estimator: OneVsRestClassifier(numClasses: 2))
            targets = binaryY
        }
        try await pipeline.fit(features: x, targets: targets)
        let model = try compile(try await pipeline.exportCoreML(featureNames: Self.names))
        let test = Self.heldOut(missing: variant == 0)
        let labels = try await pipeline.predict(features: test)
        let probabilities = try await pipeline.predictProbability(features: test)
        let classes = Array(Set(targets)).sorted()
        for (i, row) in test.enumerated() {
            let output = try await model.prediction(from: try input(row))
            #expect(output.featureValue(for: "label")?.int64Value == Int64(labels[i]), "row \(i)")
            let dictionary = output.featureValue(for: "classProbability")?.dictionaryValue ?? [:]
            for (j, label) in classes.enumerated() {
                let value = dictionary[NSNumber(value: Int64(label))]?.doubleValue ?? .nan
                #expect(abs(value - probabilities[i][j]) < 1e-6, "row \(i) class \(label)")
            }
        }
    }

    /// Regression: tree classifiers exported one vote for the leaf's majority class, so Core ML reported
    /// probability 1 where `predictProbability` returns the leaf's class distribution (for example 0.6).
    @Test("Decision tree Core ML probabilities equal impure leaf distributions", arguments: [false, true])
    func impureTreeLeaves(_ inPipeline: Bool) async throws {
        let (x, k) = Self.rows()
        let y = k.enumerated().map { i, c in Double([4, 9, 20][(Int(c) + (i % 4 == 0 ? 1 : 0)) % 3]) }
        let tree = DecisionTreeClassifier(maxDepth: 2)
        let pipeline = ClassificationPipeline(transformers: [StandardScaler()], estimator: tree)
        let data: Data
        if inPipeline {
            try await pipeline.fit(features: x, targets: y)
            data = try await pipeline.exportCoreML(featureNames: Self.names)
        } else {
            try await tree.fit(features: x, targets: y)
            data = try await tree.exportCoreML(featureNames: Self.names)
        }
        let model = try compile(data)
        let test = Self.heldOut()
        let labels = inPipeline ? try await pipeline.predict(features: test) : try await tree.predict(features: test)
        let probabilities = inPipeline ? try await pipeline.predictProbability(features: test)
            : try await tree.predictProbability(features: test)
        #expect(probabilities.joined().contains { $0 > 0 && $0 < 1 }, "fixture must reach an impure leaf")
        #expect(probabilities.contains { $0.filter { $0 == 0.5 }.count == 2 }, "fixture must reach a tied leaf")
        for (i, row) in test.enumerated() {
            let output = try await model.prediction(from: try input(row))
            #expect(output.featureValue(for: "label")?.int64Value == Int64(labels[i]), "row \(i) \(probabilities[i])")
            let dictionary = output.featureValue(for: "classProbability")?.dictionaryValue ?? [:]
            for (j, label) in [4, 9, 20].enumerated() {
                let value = dictionary[NSNumber(value: Int64(label))]?.doubleValue ?? .nan
                #expect(abs(value - probabilities[i][j]) < 1e-12, "row \(i) class \(label)")
            }
        }
    }

    @Test("Regression pipelines predict the same values", arguments: 0..<3)
    func regression(_ variant: Int) async throws {
        let (x, _) = Self.rows(missing: variant == 2)
        let y = x.map { 1.5 * $0[0] - ($0[1].isNaN ? 0 : $0[1]) + 0.2 * $0[2] }
        let pipeline: RegressionPipeline
        switch variant {
        case 0: pipeline = RegressionPipeline(transformers: [StandardScaler()], estimator: LinearRegression())
        case 1: pipeline = RegressionPipeline(transformers: [MinMaxScaler()],
                                              estimator: try GradientBoostedTreesRegressor(nEstimators: 8, maxDepth: 3))
        default: pipeline = RegressionPipeline(transformers: [Imputer(strategy: .median), RobustScaler()],
                                               estimator: RandomForestRegressor(nEstimators: 4, maxDepth: 4))
        }
        try await pipeline.fit(features: x, targets: y)
        let model = try compile(try await pipeline.exportCoreML(featureNames: Self.names))
        let test = Self.heldOut(missing: variant == 2)
        let expected = try await pipeline.predict(features: test)
        for (i, row) in test.enumerated() {
            let value = try await model.prediction(from: try input(row)).featureValue(for: "target")?.doubleValue ?? .nan
            #expect(abs(value - expected[i]) < 1e-6 * max(1, abs(expected[i])), "row \(i) \(row) coreml \(value) swift \(expected[i])")
        }
    }

    @Test("Steps and estimators without a Core ML equivalent are rejected")
    func unsupported() async throws {
        let (x, y) = Self.rows()
        let normalizer = ClassificationPipeline(transformers: [Normalizer()], estimator: DecisionTreeClassifier(maxDepth: 2))
        try await normalizer.fit(features: x, targets: y)
        await #expect(throws: SwiftMLError.self) { try await normalizer.exportCoreML(featureNames: Self.names) }
        let mlp = ClassificationPipeline(transformers: [StandardScaler()], estimator: MLPClassifier(maxIter: 2))
        try await mlp.fit(features: x, targets: y)
        await #expect(throws: SwiftMLError.self) { try await mlp.exportCoreML(featureNames: Self.names) }
        await #expect(throws: SwiftMLError.self) { try await mlp.exportCoreML() }      // no feature names
    }
}
