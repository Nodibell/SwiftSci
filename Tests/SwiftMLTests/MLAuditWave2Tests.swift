import Foundation
import Testing
import SwiftDataFrame
import SwiftPreprocessing
@testable import SwiftML

@Suite("SwiftML Wave 2 Audit Regression Tests (ML-1..ML-8)")
struct MLAuditWave2Tests {

    @Test("ML-1: RandomForestClassifier and RandomForestRegressor validate inputs, hyperparameters, and predict widths")
    func testML1RandomForestValidation() async throws {
        let rfc = RandomForestClassifier(nEstimators: 3, maxDepth: 2)
        await #expect(throws: SwiftMLError.self) {
            try await rfc.fit(features: [[1.0, 2.0], [3.0]], targets: [0, 1])
        }
        await #expect(throws: SwiftMLError.self) {
            try await rfc.fit(features: [[1.0, .nan], [2.0, 3.0]], targets: [0, 1])
        }
        await #expect(throws: SwiftMLError.self) {
            try await rfc.fit(features: [[1.0, 2.0], [3.0, 4.0]], targets: [0, .nan])
        }
        let badMaxSamples = RandomForestClassifier(nEstimators: 3, maxSamples: 0)
        await #expect(throws: SwiftMLError.self) {
            try await badMaxSamples.fit(features: [[1.0, 2.0], [3.0, 4.0]], targets: [0, 1])
        }
        let badMaxFeatures = RandomForestRegressor(nEstimators: 3, maxFeatures: -1)
        await #expect(throws: SwiftMLError.self) {
            try await badMaxFeatures.fit(features: [[1.0, 2.0], [3.0, 4.0]], targets: [1.0, 2.0])
        }

        // Valid fit, then invalid predict width / NaN throws
        try await rfc.fit(features: [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], targets: [0, 0, 1, 1])
        await #expect(throws: SwiftMLError.self) {
            _ = try await rfc.predict(features: [[1.0]])
        }
        await #expect(throws: SwiftMLError.self) {
            _ = try await rfc.predictProbability(features: [[1.0, .infinity]])
        }
    }

    @Test("ML-2 & ML-3: MLP validates hyperparams/finiteness and handles 1-class probabilities")
    func testML2AndML3MLPValidationAndSingleClass() async throws {
        let badHidden = MLPClassifier(hiddenLayerSizes: [0])
        await #expect(throws: SwiftMLError.self) {
            try await badHidden.fit(features: [[1.0, 2.0], [3.0, 4.0]], targets: [0, 1])
        }
        let badBeta = MLPRegressor(hiddenLayerSizes: [4], beta1: 1.0)
        await #expect(throws: SwiftMLError.self) {
            try await badBeta.fit(features: [[1.0, 2.0], [3.0, 4.0]], targets: [1.0, 2.0])
        }
        let badIter = MLPRegressor(hiddenLayerSizes: [4], maxIter: -1)
        await #expect(throws: SwiftMLError.self) {
            try await badIter.fit(features: [[1.0, 2.0], [3.0, 4.0]], targets: [1.0, 2.0])
        }
        let nanFit = MLPClassifier(hiddenLayerSizes: [4], maxIter: 5)
        await #expect(throws: SwiftMLError.self) {
            try await nanFit.fit(features: [[1.0, .nan], [2.0, 3.0]], targets: [0, 1])
        }

        // ML-3: Single-class targets -> predictProbability returns binary-layout [1.0, 0.0] (matching G-044 contract)
        let singleClass = MLPClassifier(hiddenLayerSizes: [4], maxIter: 5)
        try await singleClass.fit(features: [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], targets: [5.0, 5.0, 5.0])
        let probs = try await singleClass.predictProbability(features: [[1.0, 2.0], [3.0, 4.0]])
        #expect(probs == [[1.0, 0.0], [1.0, 0.0]])
        let preds = try await singleClass.predict(features: [[1.0, 2.0], [3.0, 4.0]])
        #expect(preds == [5, 5])
    }

    @Test("ML-4: HistGradientBoosting validates finite hyperparams, features, and targets")
    func testML4HistGradientBoostingValidation() async throws {
        #expect(throws: SwiftMLError.self) {
            _ = try HistGradientBoostingClassifier(learningRate: .infinity)
        }
        #expect(throws: SwiftMLError.self) {
            _ = try HistGradientBoostingRegressor(l2Regularization: .infinity)
        }
        let clf = try HistGradientBoostingClassifier(nEstimators: 2, maxDepth: 2, minSamplesLeaf: 1)
        await #expect(throws: SwiftMLError.self) {
            try await clf.fit(features: [[1.0], [2.0]], targets: [0.0, .nan])
        }
        await #expect(throws: SwiftMLError.self) {
            try await clf.fit(features: [[.infinity], [2.0]], targets: [0.0, 1.0])
        }
        let reg = try HistGradientBoostingRegressor(nEstimators: 2, maxDepth: 2, minSamplesLeaf: 1)
        await #expect(throws: SwiftMLError.self) {
            try await reg.fit(features: [[1.0], [2.0]], targets: [1.0, .infinity])
        }
    }

    @Test("ML-5 & ML-6: LinearSVCOneVsRest, CalibratedClassifier, and LinearSVC validate targets/params and honor cancellation")
    func testML5AndML6SVCAndCalibrationValidation() async throws {
        let ovrBadClasses = LinearSVCOneVsRest(numClasses: 0)
        await #expect(throws: SwiftMLError.self) {
            try await ovrBadClasses.fit(features: [[1.0], [2.0]], targets: [0, 1])
        }
        let ovr = LinearSVCOneVsRest(numClasses: 2)
        await #expect(throws: SwiftMLError.self) {
            try await ovr.fit(features: [[1.0], [2.0]], targets: [0, .nan])
        }

        let cal = CalibratedClassifier(baseEstimator: LogisticRegression())
        await #expect(throws: SwiftMLError.self) {
            try await cal.fit(features: [[1.0], [2.0]], targets: [0, .infinity])
        }

        let svc = LinearSVC(C: 1.0, device: .cpu)
        await #expect(throws: SwiftMLError.self) {
            try await svc.fit(features: [[1.0], [2.0]], targets: [0, 1], learningRate: -0.1, epochs: 10)
        }
        await #expect(throws: SwiftMLError.self) {
            try await svc.fit(features: [[.nan], [2.0]], targets: [0, 1], learningRate: 0.1, epochs: 10)
        }

        // Cancelled task throws CancellationError
        let cancelledTask = Task {
            try await svc.fit(features: [[1.0], [2.0], [3.0], [4.0]], targets: [0, 0, 1, 1], learningRate: 0.1, epochs: 100)
        }
        cancelledTask.cancel()
        await #expect(throws: CancellationError.self) {
            try await cancelledTask.value
        }
    }

    @Test("ML-7: DecisionTreeRegressor produces a single leaf with zero importances on constant targets")
    func testML7ConstantTargetSingleLeaf() async throws {
        let tree = DecisionTreeRegressor(maxDepth: 5, minSamplesSplit: 2)
        try await tree.fit(
            features: [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]],
            targets: [1.1, 1.1, 1.1, 1.1]
        )
        #expect(await tree.getTreeNodes().count == 1)
        let importances = await tree.featureImportances
        #expect(importances?.allSatisfy { $0 == 0.0 } == true)
    }

    @Test("ML-8: CoreMLExporter.writeMLPackage encodes Manifest.json with JSONSerialization for arbitrary strings")
    func testML8WriteMLPackageManifestJSON() throws {
        let pkgURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("ml8_\(UUID().uuidString).mlpackage", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: pkgURL) }

        let author = "A\"B\\C"
        let desc = "Line1\nLine2\t\"quoted\""
        try CoreMLExporter.writeMLPackage(modelData: Data([0x01, 0x02]), to: pkgURL, author: author, description: desc)

        let manifestData = try Data(contentsOf: pkgURL.appendingPathComponent("Manifest.json"))
        let obj = try JSONSerialization.jsonObject(with: manifestData) as? [String: Any]
        let entries = obj?["itemInfoEntries"] as? [String: Any]
        let modelEntry = entries?["com.apple.CoreML/model.mlmodel"] as? [String: Any]
        #expect(modelEntry?["author"] as? String == author)
        #expect(modelEntry?["description"] as? String == desc)
    }

    @Test("Persistence & 0-feature edge cases: Linear/Logistic load rejects empty/corrupt weights and aligns 0-feature behavior")
    func testPersistenceAndZeroFeatureEdgeCases() async throws {
        let emptyWeightsURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("empty_weights_\(UUID().uuidString).json")
        let nanWeightsURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("nan_weights_\(UUID().uuidString).json")
        defer {
            try? FileManager.default.removeItem(at: emptyWeightsURL)
            try? FileManager.default.removeItem(at: nanWeightsURL)
        }

        try Data(#"{"weights":[],"bias":1.0}"#.utf8).write(to: emptyWeightsURL)
        try Data(#"{"weights":[NaN],"bias":1.0}"#.utf8).write(to: nanWeightsURL)

        #expect(throws: SwiftMLError.self) {
            _ = try LinearRegression.load(from: emptyWeightsURL)
        }
        #expect(throws: SwiftMLError.self) {
            _ = try LogisticRegression.load(from: emptyWeightsURL)
        }
        #expect(throws: (any Error).self) {
            _ = try LinearRegression.load(from: nanWeightsURL)
        }
        #expect(throws: (any Error).self) {
            _ = try LogisticRegression.load(from: nanWeightsURL)
        }

        // 0-feature [[Double]] succeeds as intercept-only; 0-column PreparedNumericBatch throws emptyInput
        let lin = LinearRegression(device: .cpu)
        try await lin.fit(features: [[], [], []], targets: [2.0, 4.0, 6.0])
        let linPreds = try await lin.predict(features: [[], []])
        #expect(linPreds.count == 2 && abs(linPreds[0] - 4.0) < 1e-6)

        let log = LogisticRegression(device: .cpu)
        try await log.fit(features: [[], [], []], targets: [0.0, 1.0, 1.0], learningRate: 0.1, epochs: 20)
        let logProbs = try await log.predictProbability(features: [[]])
        #expect(logProbs.count == 1 && logProbs[0].allSatisfy { $0.isFinite })

        let zeroColBatch = try PreparedNumericBatch(columnNames: [], columns: [])
        await #expect(throws: SwiftMLError.self) {
            try await lin.fit(features: zeroColBatch, targets: [1.0])
        }
        await #expect(throws: SwiftMLError.self) {
            try await log.fit(features: zeroColBatch, targets: [1.0])
        }
    }

    @Test("ML-09 & ML-10: Failed or cancelled refit preserves prior MLPClassifier and RandomForestClassifier state")
    func testML09AndML10TransactionalRefit() async throws {
        let trainX: [[Double]] = [[0.0, 0.0], [0.1, 0.2], [5.0, 5.0], [5.1, 5.2]]
        let trainY: [Double] = [0.0, 0.0, 1.0, 1.0]

        // ML-09: MLPClassifier
        let mlp = MLPClassifier(hiddenLayerSizes: [4], maxIter: 20, seed: 42)
        try await mlp.fit(features: trainX, targets: trainY)
        let mlpBefore = try await mlp.predict(features: [[0.0, 0.0], [5.0, 5.0]])
        await #expect(throws: SwiftMLError.self) {
            try await mlp.fit(features: [[.nan, 0.0], [1.0, 1.0]], targets: [0.0, 1.0])
        }
        let mlpAfter = try await mlp.predict(features: [[0.0, 0.0], [5.0, 5.0]])
        #expect(mlpAfter == mlpBefore)

        // ML-10: RandomForestClassifier
        let rf = RandomForestClassifier(nEstimators: 5, maxDepth: 3, randomState: 42)
        try await rf.fit(features: trainX, targets: trainY)
        let rfBefore = try await rf.predict(features: [[0.0, 0.0], [5.0, 5.0]])
        await #expect(throws: SwiftMLError.self) {
            try await rf.fit(features: [[.nan, 0.0], [1.0, 1.0]], targets: [10.0, 20.0])
        }
        let rfAfter = try await rf.predict(features: [[0.0, 0.0], [5.0, 5.0]])
        #expect(rfAfter == rfBefore)
    }
}
