import Foundation
import Testing
@testable import SwiftML

/// 3.16: `LinearSVC`, `HistGradientBoostingClassifier` / `Regressor` and `CalibratedClassifier` survive save/load,
/// directly and inside `EstimatorModelState`.
@Suite("Additional model persistence (3.16)")
struct AdditionalModelPersistenceTests {
    static func data(classes: Int = 2, n: Int = 90) -> ([[Double]], [Double]) {
        var x: [[Double]] = [], y: [Double] = []
        for i in 0..<n {
            let k = i % classes
            x.append([Double(k) * 1.5 + Double(i % 7) * 0.13, Double(i % 5) * 0.4 - Double(k), Double(i % 11) * 0.2])
            y.append(Double(k))
        }
        return (x, y)
    }

    func url() -> URL { FileManager.default.temporaryDirectory.appendingPathComponent("persist-\(UUID().uuidString).json") }

    func expectClose(_ a: [[Double]], _ b: [[Double]]) {
        #expect(a.count == b.count)
        #expect(zip(a, b).allSatisfy { zip($0, $1).allSatisfy { abs($0 - $1) < 1e-12 } })
    }

    @Test("HistGradientBoostingClassifier round-trips binary and multiclass models", arguments: [2, 3])
    func histClassifier(classes: Int) async throws {
        let (x, y) = Self.data(classes: classes)
        let model = try HistGradientBoostingClassifier(nEstimators: 8, maxDepth: 3, minSamplesLeaf: 3)
        try await model.fit(features: x, targets: y.map { $0 * 2 + 1 })   // labels 1, 3, 5
        let file = url(); defer { try? FileManager.default.removeItem(at: file) }
        try await model.save(to: file)
        let loaded = try HistGradientBoostingClassifier.load(from: file)
        expectClose(try await loaded.predictProbability(features: x), try await model.predictProbability(features: x))
        #expect(try await loaded.predict(features: x) == (try await model.predict(features: x)))
        #expect(try await loaded.modelState() == (try await model.modelState()))
    }

    @Test("HistGradientBoostingRegressor round-trips")
    func histRegressor() async throws {
        let (x, _) = Self.data()
        let y = x.map { $0[0] * 2 - $0[1] + 0.5 * $0[2] }
        let model = try HistGradientBoostingRegressor(nEstimators: 10, maxDepth: 3, minSamplesLeaf: 3)
        try await model.fit(features: x, targets: y)
        let file = url(); defer { try? FileManager.default.removeItem(at: file) }
        try await model.save(to: file)
        let loaded = try HistGradientBoostingRegressor.load(from: file)
        let a = try await loaded.predict(features: x), b = try await model.predict(features: x)
        #expect(zip(a, b).allSatisfy { abs($0 - $1) < 1e-12 })
    }

    @Test("Histogram trees that could loop or index out of range are rejected")
    func histRejectsBadTrees() async throws {
        let (x, y) = Self.data()
        let model = try HistGradientBoostingRegressor(nEstimators: 3, maxDepth: 2, minSamplesLeaf: 3)
        try await model.fit(features: x, targets: y)
        let state = try await model.modelState()
        var tree = state.trees[0]
        let root = tree[0]
        #expect(!root.isLeaf)
        tree[0] = HistTreeNode(featureIndex: root.featureIndex, binThreshold: root.binThreshold,
                               continuousThreshold: root.continuousThreshold, leftChild: 0,
                               rightChild: root.rightChild, value: 0, isLeaf: false)
        let looping = HistGradientBoostingRegressorModelState(
            nEstimators: state.nEstimators, learningRate: state.learningRate, maxDepth: state.maxDepth,
            maxBins: state.maxBins, minSamplesLeaf: state.minSamplesLeaf, l2Regularization: state.l2Regularization,
            binEdges: state.binEdges, initialMean: state.initialMean, trees: [tree] + state.trees.dropFirst())
        #expect(throws: SwiftMLError.self) { try HistGradientBoostingRegressor(modelState: looping) }
        await #expect(throws: SwiftMLError.self) { try await HistGradientBoostingRegressor().save(to: url()) }
    }

    @Test("CalibratedClassifier round-trips with its base estimator")
    func calibrated() async throws {
        let (x, y) = Self.data()
        let model = CalibratedClassifier(baseEstimator: DecisionTreeClassifier(maxDepth: 3))
        try await model.fit(features: x, targets: y.map { $0 == 0 ? 2 : 9 })
        let file = url(); defer { try? FileManager.default.removeItem(at: file) }
        try await model.save(to: file)
        let loaded = try CalibratedClassifier.load(from: file)
        expectClose(try await loaded.predictProbability(features: x), try await model.predictProbability(features: x))
        #expect(try await loaded.predict(features: x) == (try await model.predict(features: x)))
        await #expect(throws: SwiftMLError.self) {
            try await CalibratedClassifier(baseEstimator: DecisionTreeClassifier()).save(to: url())
        }
    }

    #if os(macOS)
    @Test("LinearSVC round-trips and works as a calibrated base and pipeline estimator")
    func linearSVC() async throws {
        let (x, y) = Self.data()
        let model = LinearSVC(C: 0.5, device: .cpu)
        try await model.fit(features: x, targets: y)
        let file = url(); defer { try? FileManager.default.removeItem(at: file) }
        try await model.save(to: file)
        let loaded = try LinearSVC.load(from: file)
        #expect(try await loaded.decisionFunction(features: x) == (try await model.decisionFunction(features: x)))
        #expect(try await loaded.predict(features: x) == (try await model.predict(features: x)))
        await #expect(throws: SwiftMLError.self) { try await LinearSVC().save(to: url()) }

        let state = try await EstimatorModelState(classifier: model)
        let rebuilt = try state.makeClassifier()
        #expect(try await rebuilt.predict(features: x) == (try await model.predict(features: x)))

        let calibrated = CalibratedClassifier(baseEstimator: LinearSVC(device: .cpu))
        try await calibrated.fit(features: x, targets: y)
        let restored = try await EstimatorModelState(classifier: calibrated).makeClassifier()
        expectClose(try await restored.predictProbability(features: x), try await calibrated.predictProbability(features: x))
    }
    #endif

    @Test("EstimatorModelState captures and rebuilds histogram models")
    func estimatorState() async throws {
        let (x, y) = Self.data(classes: 3)
        let classifier = try HistGradientBoostingClassifier(nEstimators: 5, maxDepth: 3, minSamplesLeaf: 3)
        try await classifier.fit(features: x, targets: y)
        let encoded = try JSONEncoder().encode(try await EstimatorModelState(classifier: classifier))
        let rebuilt = try JSONDecoder().decode(EstimatorModelState.self, from: encoded).makeClassifier()
        expectClose(try await rebuilt.predictProbability(features: x), try await classifier.predictProbability(features: x))

        let regressor = try HistGradientBoostingRegressor(nEstimators: 5, maxDepth: 3, minSamplesLeaf: 3)
        try await regressor.fit(features: x, targets: y)
        let restored = try await EstimatorModelState(regressor: regressor).makeRegressor()
        #expect(try await restored.predict(features: x) == (try await regressor.predict(features: x)))
    }
}
