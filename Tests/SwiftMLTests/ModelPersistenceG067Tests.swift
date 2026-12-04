import Foundation
import Testing
@testable import SwiftML
import SwiftDataFrame

/// G-067: MLP and one-vs-rest models survive save/load and predict exactly as before.
@Suite("Model persistence for MLP and one-vs-rest (G-067)")
struct ModelPersistenceG067Tests {
    static func data(labels: [Double]) -> ([[Double]], [Double]) {
        var x: [[Double]] = [], y: [Double] = []
        for (k, label) in labels.enumerated() {
            for i in 0..<20 {
                x.append([Double(k) * 3 + Double(i % 5) * 0.2, Double(i % 4) * 0.3 - Double(k)])
                y.append(label)
            }
        }
        return (x, y)
    }

    func tempURL() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("g067-\(UUID().uuidString).json")
    }

    func expectClose(_ a: [[Double]], _ b: [[Double]]) {
        #expect(a.count == b.count)
        for (r, s) in zip(a, b) {
            #expect(r.count == s.count)
            for (u, v) in zip(r, s) { #expect(abs(u - v) < 1e-12) }
        }
    }

    @Test("MLPClassifier round-trips", arguments: [[0.0, 1], [1.0, 3, 7]])
    func mlpClassifier(_ labels: [Double]) async throws {
        let (x, y) = Self.data(labels: labels)
        let model = MLPClassifier(hiddenLayerSizes: [8, 4], maxIter: 30, seed: 3)
        try await model.fit(features: x, targets: y)
        let url = tempURL(); defer { try? FileManager.default.removeItem(at: url) }
        try await model.save(to: url)
        let loaded = try MLPClassifier.load(from: url)
        expectClose(try await loaded.predictProbability(features: x), try await model.predictProbability(features: x))
        #expect(try await loaded.predict(features: x) == (try await model.predict(features: x)))
        let (sizes, seed) = await (loaded.hiddenLayerSizes, loaded.seed)
        #expect(sizes == [8, 4] && seed == 3)
        #expect(await loaded.trainedClasses == labels)
    }

    @Test("MLPRegressor round-trips")
    func mlpRegressor() async throws {
        let (x, _) = Self.data(labels: [0, 1])
        let y = x.map { 2 * $0[0] - $0[1] }
        let model = MLPRegressor(hiddenLayerSizes: [6], activation: .tanh, maxIter: 30)
        try await model.fit(features: x, targets: y)
        let url = tempURL(); defer { try? FileManager.default.removeItem(at: url) }
        try await model.save(to: url)
        let loaded = try MLPRegressor.load(from: url)
        let a = try await loaded.predict(features: x), b = try await model.predict(features: x)
        #expect(zip(a, b).allSatisfy { abs($0 - $1) < 1e-12 })
        #expect(await loaded.activation == .tanh)
    }

    @Test("OneVsRestClassifier round-trips", arguments: [[0.0, 1, 2], [1.0, 3, 7]])
    func oneVsRest(_ labels: [Double]) async throws {
        let (x, y) = Self.data(labels: labels)
        let model = OneVsRestClassifier(numClasses: labels.count)
        try await model.fit(features: x, targets: y, learningRate: 0.5, epochs: 200)
        let url = tempURL(); defer { try? FileManager.default.removeItem(at: url) }
        try await model.save(to: url)
        let loaded = try OneVsRestClassifier.load(from: url)
        expectClose(try await loaded.predictProbability(features: x), try await model.predictProbability(features: x))
        #expect(try await loaded.predict(features: x) == (try await model.predict(features: x)))
        #expect(await loaded.classes == labels)
    }

    @Test("Unfitted models refuse to save")
    func unfitted() async {
        let url = tempURL()
        await #expect(throws: SwiftMLError.self) { try await MLPClassifier().save(to: url) }
        await #expect(throws: SwiftMLError.self) { try await MLPRegressor().save(to: url) }
        await #expect(throws: SwiftMLError.self) { try await OneVsRestClassifier(numClasses: 2).save(to: url) }
        #expect(!FileManager.default.fileExists(atPath: url.path))
    }

    @Test("Corrupt or inconsistent files are rejected")
    func corrupt() async throws {
        let url = tempURL(); defer { try? FileManager.default.removeItem(at: url) }
        try Data("{not json".utf8).write(to: url)
        #expect(throws: (any Error).self) { try MLPClassifier.load(from: url) }
        #expect(throws: (any Error).self) { try MLPRegressor.load(from: url) }
        #expect(throws: (any Error).self) { try OneVsRestClassifier.load(from: url) }

        let (x, y) = Self.data(labels: [0, 1, 2])
        let model = MLPClassifier(hiddenLayerSizes: [4], maxIter: 5)
        try await model.fit(features: x, targets: y)
        let state = try await model.modelState()
        var layers = state.layers
        layers[1] = LayerWeights(W: Array(layers[1].W.dropLast()), b: layers[1].b, inDim: layers[1].inDim, outDim: layers[1].outDim)
        let broken = MLPClassifierModelState(hiddenLayerSizes: state.hiddenLayerSizes, activation: state.activation,
            solver: state.solver, maxIter: state.maxIter, learningRate: state.learningRate, beta1: state.beta1,
            beta2: state.beta2, epsilon: state.epsilon, batchSize: state.batchSize, seed: state.seed,
            layers: layers, classes: state.classes)
        #expect(throws: SwiftMLError.self) { try MLPClassifier(modelState: broken) }
        let wrongClasses = MLPClassifierModelState(hiddenLayerSizes: state.hiddenLayerSizes, activation: state.activation,
            solver: state.solver, maxIter: state.maxIter, learningRate: state.learningRate, beta1: state.beta1,
            beta2: state.beta2, epsilon: state.epsilon, batchSize: state.batchSize, seed: state.seed,
            layers: state.layers, classes: [0, 1, 2, 3])
        #expect(throws: SwiftMLError.self) { try MLPClassifier(modelState: wrongClasses) }
        #expect(throws: SwiftMLError.self) {
            try OneVsRestClassifier(modelState: OneVsRestModelState(numClasses: 2, classes: [0, 1], numFeatures: 2,
                estimators: [LogisticRegressionModelState(weights: [1, 2], bias: 0)]))
        }
    }
}
