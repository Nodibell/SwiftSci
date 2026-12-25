import Foundation
import Testing
@testable import SwiftNLP
import SwiftDataFrame

/// G-067: `NaiveBayesClassifier` survives save/load; 3.16 `predict` returns class labels, not column indices.
@Suite("Naive Bayes persistence and labels (G-067)")
struct NaiveBayesPersistenceTests {
    let features: [[Double]] = [[3, 0, 1], [2, 1, 0], [0, 3, 1], [1, 2, 0], [0, 0, 4], [1, 0, 3]]

    @Test("predict returns the fitted class labels", arguments: [[0.0, 1, 2], [1.0, 3, 7]])
    func predictsLabels(_ labels: [Double]) async throws {
        let targets = [labels[0], labels[0], labels[1], labels[1], labels[2], labels[2]]
        let model = NaiveBayesClassifier()
        try await model.fit(features: features, targets: targets)
        #expect(try await model.predict(features: features) == targets.map { Int($0) })
    }

    @Test("Round-trip keeps probabilities and labels")
    func roundTrip() async throws {
        let model = NaiveBayesClassifier(alpha: 0.5)
        try await model.fit(features: features, targets: [1, 1, 3, 3, 7, 7])
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("nb-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: url) }
        try await model.save(to: url)
        let loaded = try NaiveBayesClassifier.load(from: url)
        let a = try await loaded.predictProbability(features: features)
        let b = try await model.predictProbability(features: features)
        #expect(zip(a, b).allSatisfy { zip($0, $1).allSatisfy { abs($0 - $1) < 1e-12 } })
        #expect(try await loaded.predict(features: features) == (try await model.predict(features: features)))
        let (alpha, classes) = await (loaded.alpha, loaded.classes)
        #expect(alpha == 0.5 && classes == [1, 3, 7])
        #expect(try await loaded.modelState() == (try await model.modelState()))
    }

    @Test("Unfitted and inconsistent states are rejected")
    func rejects() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("nb-\(UUID().uuidString).json")
        await #expect(throws: SwiftMLError.self) { try await NaiveBayesClassifier().save(to: url) }
        #expect(throws: SwiftMLError.self) {
            try NaiveBayesClassifier(modelState: NaiveBayesModelState(alpha: 1, classes: [0, 1], classLogPriors: [-0.7],
                                                                      featureLogProbabilities: [[-1, -1], [-1, -1]]))
        }
        try Data("[]".utf8).write(to: url); defer { try? FileManager.default.removeItem(at: url) }
        #expect(throws: (any Error).self) { try NaiveBayesClassifier.load(from: url) }
    }

    private func trainAndRoundTrip<M: Fittable & Persistable>(
        _ model: M,
        input: M.FitInput
    ) async throws -> M {
        var mutableModel = model
        try await mutableModel.fit(input)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("nb-lifecycle-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: url) }
        try await mutableModel.save(to: url)
        return try await M.load(from: url)
    }

    @Test("Generic Fittable + Persistable round-trip preserves predictions")
    func genericLifecycleRoundTrip() async throws {
        let batch = try PreparedNumericBatch(
            columnNames: ["w1", "w2", "w3", "label"],
            columns: [
                features.map { $0[0] },
                features.map { $0[1] },
                features.map { $0[2] },
                [0.0, 0.0, 1.0, 1.0, 2.0, 2.0],
            ]
        )
        let supervised = try PreparedSupervisedBatch(batch, targetColumn: "label")
        let restored = try await trainAndRoundTrip(NaiveBayesClassifier(alpha: 0.5), input: supervised)
        #expect(try await restored.predict(features: features) == [0, 0, 1, 1, 2, 2])
    }
}

/// 3.16: `ComplementNaiveBayesClassifier` survives save/load and `predict` returns class labels.
@Suite("Complement Naive Bayes persistence and labels")
struct ComplementNaiveBayesPersistenceTests {
    let features: [[Double]] = [[3, 0, 1], [2, 1, 0], [0, 3, 1], [1, 2, 0], [0, 0, 4], [1, 0, 3]]

    @Test("predict returns the fitted class labels", arguments: [[0.0, 1, 2], [1.0, 3, 7]])
    func predictsLabels(_ labels: [Double]) async throws {
        let targets = [labels[0], labels[0], labels[1], labels[1], labels[2], labels[2]]
        let model = ComplementNaiveBayesClassifier()
        try await model.fit(features: features, targets: targets)
        #expect(try await model.predict(features: features) == targets.map { Int($0) })
    }

    @Test("Round-trip keeps probabilities and labels; bad states are rejected")
    func roundTrip() async throws {
        let model = ComplementNaiveBayesClassifier(alpha: 0.5)
        try await model.fit(features: features, targets: [1, 1, 3, 3, 7, 7])
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("cnb-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: url) }
        try await model.save(to: url)
        let loaded = try ComplementNaiveBayesClassifier.load(from: url)
        let a = try await loaded.predictProbability(features: features)
        let b = try await model.predictProbability(features: features)
        #expect(zip(a, b).allSatisfy { zip($0, $1).allSatisfy { abs($0 - $1) < 1e-12 } })
        #expect(try await loaded.predict(features: features) == (try await model.predict(features: features)))
        #expect(try await loaded.modelState() == (try await model.modelState()))
        await #expect(throws: SwiftMLError.self) { try await ComplementNaiveBayesClassifier().save(to: url) }
        #expect(throws: SwiftMLError.self) {
            try ComplementNaiveBayesClassifier(modelState: ComplementNaiveBayesModelState(
                alpha: 1, classes: [0, 1], featureWeights: [[0.1, 0.2]]))
        }
    }
}
