import Foundation
import Testing
@testable import SwiftML

@Suite("SwiftML Wave 2d-2 Audit (R5-ML-1..R5-ML-10)")
struct MLAuditWave2dTests {

    // MARK: - Helpers

    private static func leaf(_ value: Double) -> FlatTreeNode {
        FlatTreeNode(featureIndex: -1, threshold: 0, leftChild: -1, rightChild: -1, value: value, isLeaf: true)
    }

    private static func split(feature: Int, left: Int, right: Int, threshold: Double = 0.5) -> FlatTreeNode {
        FlatTreeNode(featureIndex: feature, threshold: threshold, leftChild: left, rightChild: right, value: 0, isLeaf: false)
    }

    private static func tempURL() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("ml-r5-\(UUID().uuidString).json")
    }

    private static func twoFeatureData(n: Int = 30) -> ([[Double]], [Double]) {
        var x: [[Double]] = []
        var y: [Double] = []
        for i in 0..<n {
            let a = Double(i % 5)
            let b = Double(i % 7)
            x.append([a, b])
            y.append(b * 2.0 + a * 0.1)
        }
        return (x, y)
    }

    // MARK: - R5-ML-1

    @Test("R5-ML-1: DecisionTreeRegressor.load rejects out-of-range children, bad feature index, and cycles")
    func decisionTreeRegressorRejectsMalformedTrees() async throws {
        let malformed: [[FlatTreeNode]] = [
            [Self.split(feature: 0, left: 99, right: 2), Self.leaf(1), Self.leaf(2)],
            [Self.split(feature: -1, left: 1, right: 2), Self.leaf(1), Self.leaf(2)],
            [Self.split(feature: 7, left: 1, right: 2), Self.leaf(1), Self.leaf(2)],
            [Self.split(feature: 0, left: 0, right: 0)]
        ]
        for nodes in malformed {
            let url = Self.tempURL()
            defer { try? FileManager.default.removeItem(at: url) }
            let model = DecisionTreeRegressor(maxDepth: 2, nodes: nodes, numFeatures: 1)
            try await model.save(to: url)
            #expect(throws: SwiftMLError.self) { _ = try DecisionTreeRegressor.load(from: url) }
        }
    }

    @Test("R5-ML-1: a well-formed persisted tree still round-trips")
    func decisionTreeRegressorValidRoundTrip() async throws {
        let url = Self.tempURL()
        defer { try? FileManager.default.removeItem(at: url) }
        let nodes = [Self.split(feature: 0, left: 1, right: 2), Self.leaf(1), Self.leaf(2)]
        try await DecisionTreeRegressor(maxDepth: 2, nodes: nodes, numFeatures: 1).save(to: url)
        let loaded = try DecisionTreeRegressor.load(from: url)
        let predictions = try await loaded.predict(features: [[0.0], [1.0]])
        #expect(predictions == [1.0, 2.0])
    }

    @Test("R5-ML-1: DecisionTreeClassifier.load rejects leaf class labels outside Int range")
    func decisionTreeClassifierRejectsHugeLeaf() async throws {
        let url = Self.tempURL()
        defer { try? FileManager.default.removeItem(at: url) }
        let model = DecisionTreeClassifier(maxDepth: 1, nodes: [Self.leaf(1e20)], numFeatures: 1, classes: [0, 1])
        try await model.save(to: url)
        #expect(throws: SwiftMLError.self) { _ = try DecisionTreeClassifier.load(from: url) }
    }

    @Test("R5-ML-1: RandomForestClassifier.load rejects negative numClasses and malformed trees")
    func randomForestClassifierRejectsInvalidState() async throws {
        let badClasses = Self.tempURL()
        defer { try? FileManager.default.removeItem(at: badClasses) }
        let forest = RandomForestClassifier(
            nEstimators: 1, maxDepth: 1, trees: [[Self.leaf(0)]], numFeatures: 1, numClasses: 2, classes: [0, 1])
        try await forest.save(to: badClasses)
        // Craft the persisted JSON: drop `classes` and set a negative `numClasses`.
        var json = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: badClasses)) as? [String: Any])
        json.removeValue(forKey: "classes")
        json["numClasses"] = -1
        try JSONSerialization.data(withJSONObject: json).write(to: badClasses)
        #expect(throws: SwiftMLError.self) { _ = try RandomForestClassifier.load(from: badClasses) }

        let badTree = Self.tempURL()
        defer { try? FileManager.default.removeItem(at: badTree) }
        let cyclic = RandomForestClassifier(
            nEstimators: 1, maxDepth: 1, trees: [[Self.split(feature: 0, left: 0, right: 0)]],
            numFeatures: 1, numClasses: 2, classes: [0, 1])
        try await cyclic.save(to: badTree)
        #expect(throws: SwiftMLError.self) { _ = try RandomForestClassifier.load(from: badTree) }
    }

    @Test("R5-ML-1: RandomForestRegressor and GradientBoostedTreesRegressor.load reject malformed trees")
    func forestAndBoostingRejectMalformedTrees() async throws {
        let rfURL = Self.tempURL()
        defer { try? FileManager.default.removeItem(at: rfURL) }
        let rf = RandomForestRegressor(
            nEstimators: 1, maxDepth: 1,
            trees: [[Self.split(feature: 0, left: 5, right: 6), Self.leaf(1)]], numFeatures: 1)
        try await rf.save(to: rfURL)
        #expect(throws: SwiftMLError.self) { _ = try RandomForestRegressor.load(from: rfURL) }

        let gbURL = Self.tempURL()
        defer { try? FileManager.default.removeItem(at: gbURL) }
        let gb = try GradientBoostedTreesRegressor(
            nEstimators: 1, learningRate: 0.1, maxDepth: 1,
            trees: [[Self.split(feature: 5, left: 1, right: 2), Self.leaf(1), Self.leaf(2)]],
            initialPrediction: 0, numFeatures: 2)
        try await gb.save(to: gbURL)
        #expect(throws: SwiftMLError.self) { _ = try GradientBoostedTreesRegressor.load(from: gbURL) }
    }

    // MARK: - R5-ML-2

    @Test("R5-ML-2: GradientBoostedTreesRegressor.fit keeps prior state when validation sets are invalid")
    func gradientBoostingTransactionalFit() async throws {
        let (x, y) = Self.twoFeatureData()
        let model = try GradientBoostedTreesRegressor(nEstimators: 5, learningRate: 0.3, maxDepth: 3)
        try await model.fit(features: x, targets: y)
        let before = try await model.predict(features: x)

        let oneFeature = x.map { [$0[0]] }
        await #expect(throws: SwiftMLError.self) {
            try await model.fit(features: oneFeature, targets: y, validationFeatures: [], validationTargets: [])
        }
        let after = try await model.predict(features: x)
        #expect(after == before)
        #expect(await model.getNumFeatures() == 2)
    }

    // MARK: - R5-ML-3

    @Test("R5-ML-3: a failed refit leaves a fitted ClassificationPipeline and RegressionPipeline usable")
    func pipelineSurvivesFailedRefit() async throws {
        let (x, _) = Self.twoFeatureData()
        let labels = x.map { $0[0] > 2 ? 1.0 : 0.0 }
        let classification = ClassificationPipeline(estimator: DecisionTreeClassifier(maxDepth: 3))
        try await classification.fit(features: x, targets: labels)
        let beforeLabels = try await classification.predict(features: x)
        await #expect(throws: SwiftMLError.self) { try await classification.fit(features: [], targets: []) }
        let afterLabels = try await classification.predict(features: x)
        #expect(afterLabels == beforeLabels)

        let (rx, ry) = Self.twoFeatureData()
        let regression = RegressionPipeline(estimator: DecisionTreeRegressor(maxDepth: 3))
        try await regression.fit(features: rx, targets: ry)
        let beforeValues = try await regression.predict(features: rx)
        await #expect(throws: SwiftMLError.self) { try await regression.fit(features: [], targets: []) }
        let afterValues = try await regression.predict(features: rx)
        #expect(afterValues == beforeValues)
    }

    // MARK: - R5-ML-4

    @Test("R5-ML-4: RandomForestRegressor.fit does not change numFeatures when a refit is cancelled")
    func randomForestRegressorCancelledRefit() async throws {
        let (x, y) = Self.twoFeatureData(n: 60)
        let model = RandomForestRegressor(nEstimators: 5, maxDepth: 3, randomState: 1)
        try await model.fit(features: x, targets: y)

        let wide = x.map { $0 + [$0[0], $0[1]] }
        let task = Task { try await model.fit(features: wide, targets: y) }
        task.cancel()
        let refitThrew: Bool
        do { try await task.value; refitThrew = false } catch { refitThrew = true }
        if refitThrew {
            // The prior two-feature forest must still predict.
            let predictions = try await model.predict(features: x)
            #expect(predictions.count == x.count)
            #expect(await model.getNumFeatures() == 2)
        } else {
            #expect(await model.getNumFeatures() == 4)
        }
    }

    // MARK: - R5-ML-5 / R5-ML-7

    @Test("R5-ML-5: a failed LinearRegression refit keeps resolvedDevice and fallbackReason")
    func linearRegressionFailedRefitKeepsDiagnostics() async throws {
        let (x, y) = Self.twoFeatureData()
        let model = LinearRegression(device: .cpu)
        try await model.fit(features: x, targets: y)
        #expect(await model.fallbackReason == nil)
        let device = await model.resolvedDevice

        await #expect(throws: SwiftMLError.self) {
            try await model.fit(features: [[1e100, 1e100, 1e100]], targets: [1e100], learningRate: 1.0, epochs: 5)
        }
        #expect(await model.fallbackReason == nil)
        #expect(await model.resolvedDevice == device)
        let predictions = try await model.predict(features: x)
        #expect(predictions.count == x.count)
    }

    @Test("R5-ML-7: CPU gradient descent rejects weights that overflow to infinity")
    func linearRegressionGradientDescentOverflow() async throws {
        let model = LinearRegression(device: .cpu)
        await #expect(throws: SwiftMLError.self) {
            try await model.fitCPUGradientDescent(
                features: [[1e153], [2e153]], targets: [1e153, 2e153], learningRate: 1e10, epochs: 1)
        }
    }

    // MARK: - R5-ML-6

    @Test("R5-ML-6: EstimatorModelState rejects empty or non-finite linear weights")
    func estimatorModelStateValidatesLinearWeights() {
        #expect(throws: SwiftMLError.self) {
            _ = try EstimatorModelState.linearRegression(LinearRegressionModelState(weights: [], bias: 0)).makeRegressor()
        }
        #expect(throws: SwiftMLError.self) {
            _ = try EstimatorModelState.linearRegression(
                LinearRegressionModelState(weights: [.nan], bias: 0)).makeRegressor()
        }
        #expect(throws: SwiftMLError.self) {
            _ = try EstimatorModelState.logisticRegression(
                LogisticRegressionModelState(weights: [1.0], bias: .infinity)).makeClassifier()
        }
        #expect(throws: SwiftMLError.self) {
            _ = try EstimatorModelState.logisticRegression(
                LogisticRegressionModelState(weights: [], bias: 0)).makeClassifier()
        }
    }

    // MARK: - R5-ML-8

    @Test("R5-ML-8: classifiers reject class labels outside Int range instead of trapping later")
    func classifiersRejectHugeLabels() async throws {
        let x: [[Double]] = [[0], [1], [2], [3]]
        let y: [Double] = [0, 1, 0, 1e20]

        await #expect(throws: SwiftMLError.self) {
            try await OneVsRestClassifier(numClasses: 2).fit(features: x, targets: y)
        }
        await #expect(throws: SwiftMLError.self) {
            try await MLPClassifier(hiddenLayerSizes: [4], maxIter: 1).fit(features: x, targets: y)
        }
        await #expect(throws: SwiftMLError.self) {
            try await CalibratedClassifier(baseEstimator: LogisticRegression(device: .cpu)).fit(features: x, targets: y)
        }
        #expect(!isIntRepresentableLabel(1e20))
        #expect(isIntRepresentableLabel(3.0))
    }

    // MARK: - R5-ML-10

    @Test("R5-ML-10: stableSoftmax never returns NaN for overflowed logits")
    func stableSoftmaxHandlesInfinity() {
        #expect(stableSoftmax([.infinity, 1, 2]) == [1, 0, 0])
        #expect(stableSoftmax([.infinity, .infinity, 0]) == [0.5, 0.5, 0])
        #expect(stableSoftmax([-.infinity, -.infinity]) == [0.5, 0.5])
        #expect(stableSoftmax([.nan, 1]) == [0.5, 0.5])
        let normal = stableSoftmax([1, 2, 3])
        #expect(abs(normal.reduce(0, +) - 1.0) < 1e-12)
        #expect(normal.allSatisfy { $0.isFinite })
    }

    // MARK: - R5-ML-9

    @Test("R5-ML-9: LinearSVC still trains on unscaled features and reports the resolved device")
    func linearSVCUnscaledFeatures() async throws {
        var x: [[Double]] = []
        var y: [Double] = []
        for i in 0..<40 {
            let v = Double(i) * 25.0
            x.append([v, 1000.0 - v])
            y.append(v > 500 ? 1.0 : 0.0)
        }
        let model = LinearSVC(device: .auto)
        try await model.fit(features: x, targets: y)
        #expect(await model.resolvedDevice != nil)
        let predictions = try await model.predict(features: x)
        let correct = zip(predictions, y).filter { Double($0) == $1 }.count
        #expect(correct >= 30)
    }
}
