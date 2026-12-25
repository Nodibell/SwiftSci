import Foundation
#if canImport(CoreML)
import CoreML
#endif
import SwiftDataFrame
import SwiftML
import Testing
@testable import SwiftOptimize

@Suite("AutoML AM4 — Top-k Ensembles, Persistence, Core ML & Tabular Integration")
struct AutoMLSearchAM4Tests {

    // MARK: - Helpers

    private static func roundTripPersistable<M: Persistable>(_ model: M) async throws -> M {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("automl-am4-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: url) }
        try await model.save(to: url)
        return try await M.load(from: url)
    }

    private static func makeBinaryClassificationData(n: Int = 60) -> ([[Double]], [Double]) {
        var x: [[Double]] = []
        var y: [Double] = []
        for i in 0..<n {
            let label = i % 2
            let center = label == 0 ? -2.0 : 2.0
            let f0 = center + Double(i % 5) * 0.15
            let f1 = center * 0.5 - Double(i % 4) * 0.1
            x.append([f0, f1])
            y.append(Double(label))
        }
        return (x, y)
    }

    private static func makeMulticlassClassificationData(n: Int = 72) -> ([[Double]], [Double]) {
        var x: [[Double]] = []
        var y: [Double] = []
        let centers: [(Double, Double)] = [(-3.0, -3.0), (0.0, 3.0), (3.0, -2.0)]
        for i in 0..<n {
            let label = i % 3
            let (cx, cy) = centers[label]
            x.append([cx + Double(i % 4) * 0.12, cy - Double(i % 5) * 0.1])
            y.append(Double(label))
        }
        return (x, y)
    }

    private static func makeRegressionData(n: Int = 60) -> ([[Double]], [Double]) {
        var x: [[Double]] = []
        var y: [Double] = []
        for i in 0..<n {
            let f0 = Double(i) * 0.1 - 3.0
            let f1 = Double(i % 7) * 0.5 - 1.5
            x.append([f0, f1])
            y.append(2.5 * f0 - 1.4 * f1 + 3.0)
        }
        return (x, y)
    }

    // MARK: - 1. Weighted-Average Blending (Classification & Regression + Persistable)

    @Test("Weighted-average blending ensemble supports classification probabilities, regression, and Persistable round-trip")
    func weightedAverageBlendingAndPersistence() async throws {
        // Classification weighted-average blending
        let (clfX, clfY) = Self.makeBinaryClassificationData(n: 60)
        let clfAutoML = AutoML(
            timeBudgetSeconds: 30,
            strategy: .randomSearch,
            taskType: .classification,
            nFolds: 3,
            budget: SearchBudget(maxTrials: 8, maxConcurrency: 2),
            searchIterations: 2,
            seed: UInt64(42)
        )

        // Building before fit throws AutoMLError
        await #expect(throws: AutoMLError.self) {
            _ = try await clfAutoML.buildEnsemble(features: clfX, targets: clfY, topK: 3, strategy: .weightedAverage)
        }

        _ = try await clfAutoML.fit(features: clfX, targets: clfY)

        // topK < 1 throws AutoMLError
        await #expect(throws: AutoMLError.self) {
            _ = try await clfAutoML.buildEnsemble(features: clfX, targets: clfY, topK: 0, strategy: .weightedAverage)
        }

        let clfEnsemble = try await clfAutoML.buildEnsemble(
            features: clfX,
            targets: clfY,
            topK: 3,
            strategy: .weightedAverage
        )
        #expect(clfEnsemble.taskType == .classification)
        #expect(clfEnsemble.strategy == .weightedAverage)
        #expect(clfEnsemble.members.count == 3)
        #expect(clfEnsemble.memberNames.count == 3)
        #expect(Set(clfEnsemble.memberNames).count == 3)
        #expect(clfEnsemble.metaLearner == nil)
        #expect(clfEnsemble.classes == [0, 1])
        #expect(clfEnsemble.weights.count == 3)
        #expect(clfEnsemble.weights.allSatisfy { $0 > 0.0 })
        #expect(abs(clfEnsemble.weights.reduce(0.0, +) - 1.0) < 1e-12)

        let clfQuery: [[Double]] = [[-2.1, -1.0], [2.2, 1.1], [-1.8, -0.9], [1.9, 0.9]]
        let clfPreds = try await clfEnsemble.predict(features: clfQuery)
        let clfProbs = try await clfEnsemble.predictProbability(features: clfQuery)
        #expect(clfPreds == [0.0, 1.0, 0.0, 1.0])
        #expect(clfProbs.count == clfQuery.count)
        for row in clfProbs {
            #expect(row.count == 2)
            #expect(abs(row.reduce(0.0, +) - 1.0) < 1e-12)
        }

        let reloadedClf = try await Self.roundTripPersistable(clfEnsemble)
        #expect(reloadedClf.memberNames == clfEnsemble.memberNames)
        #expect(reloadedClf.weights == clfEnsemble.weights)
        #expect(try await reloadedClf.predict(features: clfQuery) == clfPreds)
        let reloadedClfProbs = try await reloadedClf.predictProbability(features: clfQuery)
        for (rowA, rowB) in zip(clfProbs, reloadedClfProbs) {
            for (pA, pB) in zip(rowA, rowB) {
                #expect(abs(pA - pB) < 1e-12)
            }
        }

        // Regression weighted-average blending
        let (regX, regY) = Self.makeRegressionData(n: 60)
        let regAutoML = AutoML(
            timeBudgetSeconds: 30,
            strategy: .randomSearch,
            taskType: .regression,
            nFolds: 3,
            budget: SearchBudget(maxTrials: 8, maxConcurrency: 2),
            searchIterations: 2,
            seed: UInt64(42)
        )
        _ = try await regAutoML.fit(features: regX, targets: regY)

        let regEnsemble = try await regAutoML.buildEnsemble(
            features: regX,
            targets: regY,
            topK: 3,
            strategy: .weightedAverage
        )
        #expect(regEnsemble.taskType == .regression)
        #expect(regEnsemble.strategy == .weightedAverage)
        #expect(regEnsemble.members.count == 3)
        #expect(regEnsemble.classes == nil)
        #expect(abs(regEnsemble.weights.reduce(0.0, +) - 1.0) < 1e-12)

        // predictProbability throws on regression ensembles
        await #expect(throws: AutoMLError.self) {
            _ = try await regEnsemble.predictProbability(features: [[0.0, 0.0]])
        }

        let regQuery: [[Double]] = [[-1.0, 0.5], [0.5, -0.5], [1.5, 1.0]]
        let regPreds = try await regEnsemble.predict(features: regQuery)
        #expect(regPreds.count == regQuery.count)
        #expect(regPreds.allSatisfy { $0.isFinite })

        let reloadedReg = try await Self.roundTripPersistable(regEnsemble)
        let reloadedRegPreds = try await reloadedReg.predict(features: regQuery)
        for (a, b) in zip(regPreds, reloadedRegPreds) {
            #expect(abs(a - b) < 1e-12)
        }
    }

    @Test("Weighted-average classification ensemble falls back to discrete class votes when predictProbability is unsupported")
    func weightedAverageVoteFallback() async throws {
        struct VoteOnlyClassifier: ClassifierEstimator {
            let fixedClass: Int
            mutating func fit(_ input: PreparedSupervisedBatch) async throws {}
            func fit(features: [[Double]], targets: [Double]) async throws {}
            func predict(features: [[Double]]) async throws -> [Int] {
                Array(repeating: fixedClass, count: features.count)
            }
        }

        let ensemble = AutoMLEnsemble(
            taskType: .classification,
            strategy: .weightedAverage,
            members: [
                .classifier(VoteOnlyClassifier(fixedClass: 1)),
                .classifier(VoteOnlyClassifier(fixedClass: 0))
            ],
            memberNames: ["VoteOne", "VoteZero"],
            weights: [0.75, 0.25],
            metaLearner: nil,
            classes: [0, 1]
        )

        let probs = try await ensemble.predictProbability(features: [[1.0, 2.0], [3.0, 4.0]])
        #expect(probs.count == 2)
        #expect(abs(probs[0][0] - 0.25) < 1e-12)
        #expect(abs(probs[0][1] - 0.75) < 1e-12)
        let preds = try await ensemble.predict(features: [[1.0, 2.0], [3.0, 4.0]])
        #expect(preds == [1.0, 1.0])
    }

    // MARK: - 2. Out-of-Fold Stacking (Binary, Multiclass, Regression + Persistable)

    @Test("Out-of-fold stacking ensemble supports binary/multiclass classification, regression, and Persistable round-trip")
    func outOfFoldStackingAndPersistence() async throws {
        // Binary classification stacking (LogisticRegression meta-learner)
        let (binX, binY) = Self.makeBinaryClassificationData(n: 60)
        let binAutoML = AutoML(
            timeBudgetSeconds: 30,
            strategy: .modelSelection,
            taskType: .classification,
            nFolds: 3,
            seed: 42
        )
        _ = try await binAutoML.fit(features: binX, targets: binY)

        let binStack = try await binAutoML.buildEnsemble(
            features: binX,
            targets: binY,
            topK: 3,
            strategy: .stacking
        )
        #expect(binStack.strategy == .stacking)
        #expect(binStack.members.count == 3)
        #expect(binStack.classes == [0, 1])
        let binMeta = try #require(binStack.metaLearner)
        if case .classifier(let metaClf) = binMeta {
            #expect(metaClf is LogisticRegression)
        } else {
            Issue.record("Expected classifier metaLearner for binary stacking")
        }

        let binQuery: [[Double]] = [[-2.0, -1.0], [2.0, 1.0]]
        let binPreds = try await binStack.predict(features: binQuery)
        let binProbs = try await binStack.predictProbability(features: binQuery)
        #expect(binPreds == [0.0, 1.0])

        let reloadedBin = try await Self.roundTripPersistable(binStack)
        #expect(try await reloadedBin.predict(features: binQuery) == binPreds)
        let reloadedBinProbs = try await reloadedBin.predictProbability(features: binQuery)
        for (rowA, rowB) in zip(binProbs, reloadedBinProbs) {
            for (pA, pB) in zip(rowA, rowB) {
                #expect(abs(pA - pB) < 1e-12)
            }
        }

        // Multiclass (> 2 classes) classification stacking (OneVsRestClassifier meta-learner)
        let (multiX, multiY) = Self.makeMulticlassClassificationData(n: 72)
        let multiAutoML = AutoML(
            timeBudgetSeconds: 30,
            strategy: .modelSelection,
            taskType: .classification,
            nFolds: 3,
            seed: 42
        )
        _ = try await multiAutoML.fit(features: multiX, targets: multiY)

        let multiStack = try await multiAutoML.buildEnsemble(
            features: multiX,
            targets: multiY,
            topK: 3,
            strategy: .stacking
        )
        #expect(multiStack.classes == [0, 1, 2])
        let multiMeta = try #require(multiStack.metaLearner)
        if case .classifier(let metaClf) = multiMeta {
            #expect(metaClf is OneVsRestClassifier)
        } else {
            Issue.record("Expected OneVsRestClassifier metaLearner for multiclass stacking")
        }

        let multiQuery: [[Double]] = [[-3.0, -3.0], [0.0, 3.0], [3.0, -2.0]]
        let multiPreds = try await multiStack.predict(features: multiQuery)
        let multiProbs = try await multiStack.predictProbability(features: multiQuery)
        #expect(multiPreds == [0.0, 1.0, 2.0])
        #expect(multiProbs.allSatisfy { $0.count == 3 && abs($0.reduce(0.0, +) - 1.0) < 1e-12 })

        let reloadedMulti = try await Self.roundTripPersistable(multiStack)
        #expect(try await reloadedMulti.predict(features: multiQuery) == multiPreds)
        let reloadedMultiProbs = try await reloadedMulti.predictProbability(features: multiQuery)
        for (rowA, rowB) in zip(multiProbs, reloadedMultiProbs) {
            for (pA, pB) in zip(rowA, rowB) {
                #expect(abs(pA - pB) < 1e-12)
            }
        }

        // Regression stacking (LinearRegression meta-learner)
        let (regX, regY) = Self.makeRegressionData(n: 60)
        let regAutoML = AutoML(
            timeBudgetSeconds: 30,
            strategy: .modelSelection,
            taskType: .regression,
            nFolds: 3,
            seed: 42
        )
        _ = try await regAutoML.fit(features: regX, targets: regY)

        let regStack = try await regAutoML.buildEnsemble(
            features: regX,
            targets: regY,
            topK: 3,
            strategy: .stacking
        )
        let regMeta = try #require(regStack.metaLearner)
        if case .regressor(let metaReg) = regMeta {
            #expect(metaReg is LinearRegression)
        } else {
            Issue.record("Expected LinearRegression metaLearner for regression stacking")
        }

        let regQuery: [[Double]] = [[-1.0, 0.0], [0.5, 0.5], [2.0, -1.0]]
        let regPreds = try await regStack.predict(features: regQuery)
        for (row, pred) in zip(regQuery, regPreds) {
            let expected = 2.5 * row[0] - 1.4 * row[1] + 3.0
            #expect(abs(pred - expected) < 0.75)
        }

        let reloadedReg = try await Self.roundTripPersistable(regStack)
        let reloadedRegPreds = try await reloadedReg.predict(features: regQuery)
        for (a, b) in zip(regPreds, reloadedRegPreds) {
            #expect(abs(a - b) < 1e-12)
        }
    }

    // MARK: - 3. DataFrame buildEnsemble End-to-End

    @Test("AutoML.buildEnsemble(dataFrame:targetColumn:) wraps pipelines per member and round-trips through Persistable")
    func dataFrameBuildEnsembleEndToEnd() async throws {
        var xSmall: [Double?] = []
        var xLarge: [Int?] = []
        var target: [Int] = []
        for i in 0..<60 {
            let label = i % 2
            let base = label == 0 ? -1.5 : 1.5
            xSmall.append(i % 10 == 0 ? nil : base * 0.3 + Double(i % 5) * 0.3)
            xLarge.append(i % 12 == 0 ? nil : Int(base * 1000.0 + Double(i * 13)))
            target.append(label)
        }

        let df = try DataFrame(columns: [
            TypedColumn<Double>(name: "x_small", values: xSmall),
            TypedColumn<Int>(name: "x_large", values: xLarge),
            TypedColumn<Int>(name: "label", values: target)
        ])

        let automl = AutoML(
            timeBudgetSeconds: 30,
            strategy: .randomSearch,
            taskType: .auto,
            nFolds: 3,
            budget: SearchBudget(maxTrials: 8, maxConcurrency: 2),
            searchIterations: 2,
            seed: UInt64(17)
        )
        _ = try await automl.fit(dataFrame: df, targetColumn: "label", checkLeakage: true)

        let ensemble = try await automl.buildEnsemble(
            dataFrame: df,
            targetColumn: "label",
            topK: 3,
            strategy: .stacking
        )
        #expect(ensemble.taskType == .classification)
        #expect(ensemble.strategy == .stacking)
        #expect(ensemble.members.count == 3)
        for member in ensemble.members {
            if case .classifier(let clf) = member {
                let pipeline = try #require(clf as? ClassificationPipeline)
                #expect(pipeline.fittedFeatureNames == ["x_small", "x_large"])
            } else {
                Issue.record("Expected ClassificationPipeline ensemble member")
            }
        }

        // Raw features including NaN values work out of the box
        let rawQuery: [[Double]] = [
            [-1.5, -1500.0],
            [1.6, 1600.0],
            [Double.nan, 1600.0]
        ]
        let preds = try await ensemble.predict(features: rawQuery)
        let probs = try await ensemble.predictProbability(features: rawQuery)
        #expect(preds == [0.0, 1.0, 1.0])

        let reloaded = try await Self.roundTripPersistable(ensemble)
        #expect(try await reloaded.predict(features: rawQuery) == preds)
        let reloadedProbs = try await reloaded.predictProbability(features: rawQuery)
        for (rowA, rowB) in zip(probs, reloadedProbs) {
            for (pA, pB) in zip(rowA, rowB) {
                #expect(abs(pA - pB) < 1e-12)
            }
        }
    }

    // MARK: - 4. Pipeline AutoMLFittedModel: Persistable + CoreMLExportable Parity

    #if canImport(CoreML)
    @Test("AutoMLFittedModel with includePreprocessingSearch: true round-trips through Persistable and compiled Core ML with parity")
    func preprocessingPipelinePersistableAndCoreMLParity() async throws {
        let fm = FileManager.default
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly

        // 1. Classification pipeline (Imputer + Scaler + Classifier)
        var clfX: [[Double]] = []
        var clfY: [Double] = []
        for i in 0..<48 {
            let label = i % 2
            let f0 = (label == 0 ? -2.0 : 2.0) + Double(i % 4) * 0.1
            let f1 = (label == 0 ? -1000.0 : 1000.0) + Double(i * 7)
            clfX.append([i % 10 == 0 ? .nan : f0, f1])
            clfY.append(Double(label))
        }

        let clfAutoML = AutoML(
            timeBudgetSeconds: 30,
            strategy: .modelSelection,
            taskType: .classification,
            nFolds: 3,
            seed: 42,
            includePreprocessingSearch: true
        )
        _ = try await clfAutoML.fit(features: clfX, targets: clfY)
        let clfWinner = try await clfAutoML.refitBestModel(features: clfX, targets: clfY)
        if case .classifier(let clf) = clfWinner {
            #expect(clf is ClassificationPipeline)
        } else {
            Issue.record("Expected ClassificationPipeline winner")
        }

        let clfReloaded = try await Self.roundTripPersistable(clfWinner)
        let clfQuery: [[Double]] = [
            [-2.0, -1000.0],
            [2.0, 1000.0],
            [Double.nan, 1000.0]
        ]
        let expectedClfPreds = try await clfWinner.predict(features: clfQuery)
        #expect(try await clfReloaded.predict(features: clfQuery) == expectedClfPreds)

        let clfCompiledURL = fm.temporaryDirectory
            .appendingPathComponent("AutoMLPipeClf-\(UUID().uuidString).mlmodelc", isDirectory: true)
        defer { try? fm.removeItem(at: clfCompiledURL) }
        try await clfWinner.exportCompiledCoreML(
            to: clfCompiledURL,
            featureNames: ["f0", "f1"],
            outputName: "label"
        )
        let mlClf = try MLModel(contentsOf: clfCompiledURL, configuration: config)
        for (i, row) in clfQuery.enumerated() {
            let provider = try MLDictionaryFeatureProvider(dictionary: ["f0": row[0], "f1": row[1]])
            let out = try await mlClf.prediction(from: provider)
            let actualLabel = out.featureValue(for: "label")?.int64Value
            #expect(actualLabel == Int64(expectedClfPreds[i]), "Pipeline classification Core ML mismatch at row \(i)")
        }

        // 2. Regression pipeline (Imputer + Scaler + Regressor)
        var regX: [[Double]] = []
        var regY: [Double] = []
        for i in 0..<48 {
            let f0 = Double(i) * 0.1 - 2.4
            let f1 = Double(i % 6) * 100.0
            regX.append([i % 12 == 0 ? .nan : f0, f1])
            regY.append(3.0 * f0 + 0.01 * f1 + 2.0)
        }

        let regAutoML = AutoML(
            timeBudgetSeconds: 30,
            strategy: .modelSelection,
            taskType: .regression,
            nFolds: 3,
            seed: 42,
            includePreprocessingSearch: true
        )
        _ = try await regAutoML.fit(features: regX, targets: regY)
        let regWinner = try await regAutoML.refitBestModel(features: regX, targets: regY)
        if case .regressor(let reg) = regWinner {
            #expect(reg is RegressionPipeline)
        } else {
            Issue.record("Expected RegressionPipeline winner")
        }

        let regReloaded = try await Self.roundTripPersistable(regWinner)
        let regQuery: [[Double]] = [
            [-1.0, 200.0],
            [1.5, 400.0],
            [Double.nan, 300.0]
        ]
        let expectedRegPreds = try await regWinner.predict(features: regQuery)
        let reloadedRegPreds = try await regReloaded.predict(features: regQuery)
        for (a, b) in zip(expectedRegPreds, reloadedRegPreds) {
            #expect(abs(a - b) < 1e-12)
        }

        let regCompiledURL = fm.temporaryDirectory
            .appendingPathComponent("AutoMLPipeReg-\(UUID().uuidString).mlmodelc", isDirectory: true)
        defer { try? fm.removeItem(at: regCompiledURL) }
        try await regWinner.exportCompiledCoreML(
            to: regCompiledURL,
            featureNames: ["f0", "f1"],
            outputName: "prediction"
        )
        let mlReg = try MLModel(contentsOf: regCompiledURL, configuration: config)
        for (i, row) in regQuery.enumerated() {
            let provider = try MLDictionaryFeatureProvider(dictionary: ["f0": row[0], "f1": row[1]])
            let out = try await mlReg.prediction(from: provider)
            let actual = out.featureValue(for: "prediction")?.doubleValue ?? .nan
            #expect(abs(actual - expectedRegPreds[i]) < 1e-4, "Pipeline regression Core ML mismatch at row \(i)")
        }
    }
    #endif
}
