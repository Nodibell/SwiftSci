import Foundation
import Testing
@testable import SwiftML

@Suite("Model Lifecycle (Fittable & Persistable)")
struct ModelLifecycleTests {

    private func temporaryFile(_ prefix: String) -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("\(prefix)-\(UUID().uuidString).json")
    }

    private func trainAndRoundTrip<M: Fittable & Persistable>(
        _ model: M,
        input: M.FitInput
    ) async throws -> M {
        var mutableModel = model
        try await mutableModel.fit(input)
        let url = temporaryFile("lifecycle")
        defer { try? FileManager.default.removeItem(at: url) }
        try await mutableModel.save(to: url)
        return try await M.load(from: url)
    }

    @Test("Generic Fittable + Persistable round-trip for LinearRegression")
    func linearRegressionLifecycle() async throws {
        let batch = try PreparedNumericBatch(
            columnNames: ["x1", "x2", "y"],
            columns: [
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
                [3.0, 6.0, 9.0, 12.0, 15.0, 18.0],
            ]
        )
        let supervised = try PreparedSupervisedBatch(batch, targetColumn: "y")
        let restored = try await trainAndRoundTrip(LinearRegression(device: .cpu), input: supervised)
        let testFeatures = [[2.0, 1.0], [5.0, 2.5]]
        let preds = try await restored.predict(features: testFeatures)
        #expect(preds.count == 2)
        #expect(abs(preds[0] - 6.0) < 1e-4)
        #expect(abs(preds[1] - 15.0) < 1e-4)
    }

    @Test("Generic Fittable + Persistable round-trip for LogisticRegression and DecisionTreeClassifier")
    func classifierLifecycle() async throws {
        let batch = try PreparedNumericBatch(
            columnNames: ["f1", "f2", "label"],
            columns: [
                [0.1, 0.2, 0.3, 4.0, 4.2, 4.5],
                [0.2, 0.1, 0.4, 4.1, 4.3, 4.4],
                [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            ]
        )
        let supervised = try PreparedSupervisedBatch(batch, targetColumn: "label")
        let testFeatures = [[0.15, 0.25], [4.3, 4.2]]

        let logReg = try await trainAndRoundTrip(
            LogisticRegression(device: .cpu),
            input: supervised
        )
        #expect(try await logReg.predict(features: testFeatures) == [0, 1])

        let tree = try await trainAndRoundTrip(
            DecisionTreeClassifier(maxDepth: 3),
            input: supervised
        )
        #expect(try await tree.predict(features: testFeatures) == [0, 1])

        let exportable: any CoreMLExportable = tree
        let mlmodelData = try await exportable.exportCoreML(featureNames: ["f1", "f2"], outputName: "label")
        #expect(!mlmodelData.isEmpty)
    }
}
