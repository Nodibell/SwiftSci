import Testing
import Foundation
#if canImport(CoreML)
import CoreML
#endif
import SwiftML
@testable import SwiftOptimize

@Suite("AutoML Model Selection Pipeline Tests")
struct AutoMLTests {

    // MARK: - Fixtures

    private static func separableBinary(n: Int = 24) -> ([[Double]], [Double]) {
        var X: [[Double]] = []
        var y: [Double] = []
        for i in 0..<n {
            if i % 2 == 0 {
                X.append([1.0 + Double(i) * 0.01, 2.0 + Double(i) * 0.1]); y.append(0)
            } else {
                X.append([10.0 + Double(i) * 0.01, 20.0 + Double(i) * 0.1]); y.append(1)
            }
        }
        return (X, y)
    }

    private static func linearRegression(n: Int = 18) -> ([[Double]], [Double]) {
        let X = (0..<n).map { [Double($0), Double($0) * 2.0] }
        let y = (0..<n).map { Double($0) * 3.5 + 1.2 }
        return (X, y)
    }

    // MARK: - Core behaviour

    @Test("Classification: per-fold macroF1 leaderboard, pooled report with confusion matrix")
    func classification() async throws {
        let (X, y) = Self.separableBinary()
        let automl = AutoML(timeBudgetSeconds: 30, nFolds: 3)
        let report = try await automl.fit(features: X, targets: y)

        let leaderboard = await automl.leaderboard
        #expect(leaderboard.count == 4)
        #expect(await automl.resolvedTaskType == .classification)
        for entry in leaderboard {
            #expect(entry.metricName == "macroF1")
            #expect(entry.foldScores.count == 3)
            let mean = entry.foldScores.reduce(0, +) / 3
            #expect(abs(entry.meanScore - mean) < 1e-12)
            #expect(entry.stdScore >= 0)
            #expect(entry.fitDuration >= 0)
        }
        // Ranked best-first
        for (a, b) in zip(leaderboard, leaderboard.dropFirst()) {
            #expect(a.meanScore >= b.meanScore)
        }

        #expect(report.metrics["cv_score"] == leaderboard[0].meanScore)
        #expect(report.metrics["cv_std"] == leaderboard[0].stdScore)
        #expect(report.metrics["accuracy"] != nil)
        #expect(report.metrics["macroF1"] != nil)
        #expect(report.metrics["weightedF1"] != nil)
        #expect(report.confusionMatrix?.count == 2)
        #expect(await automl.bestModelName == leaderboard[0].displayName)
        #expect(await automl.bestScore == leaderboard[0].meanScore)
    }

    @Test("Imbalanced classification ranks by macroF1 and pooled report covers all samples")
    func imbalancedClassification() async throws {
        // 27 majority vs 6 minority samples — minority still ≥ nFolds for stratification
        var X: [[Double]] = []
        var y: [Double] = []
        for i in 0..<27 { X.append([Double(i % 5), 1.0]); y.append(0) }
        for i in 0..<6 { X.append([Double(i % 5) + 20.0, 9.0]); y.append(1) }

        let automl = AutoML(timeBudgetSeconds: 30, nFolds: 3)
        let report = try await automl.fit(features: X, targets: y)
        let leaderboard = await automl.leaderboard
        #expect(leaderboard.allSatisfy { $0.metricName == "macroF1" })
        let cm = try #require(report.confusionMatrix)
        #expect(cm.flatMap { $0 }.reduce(0, +) == 33)
    }

    @Test("Regression: R² ranking, RMSE/MAE in report, no confusion matrix")
    func regression() async throws {
        let (X, y) = Self.linearRegression()
        let automl = AutoML(timeBudgetSeconds: 30)
        let report = try await automl.fit(features: X, targets: y)

        #expect(await automl.resolvedTaskType == .regression)
        let leaderboard = await automl.leaderboard
        #expect(!leaderboard.isEmpty)
        #expect(leaderboard.allSatisfy { $0.metricName == "r2" && $0.foldScores.count == 3 })
        #expect(report.metrics["r2"] != nil)
        #expect(report.metrics["rmse"] != nil)
        #expect(report.metrics["mae"] != nil)
        #expect(report.confusionMatrix == nil)
    }

    @Test("Wide data (n ≤ p + 1) regression does not fail on adjusted R²")
    func wideDataRegression() async throws {
        let n = 12, p = 20
        let X = (0..<n).map { i in (0..<p).map { j in Double(i * p + j).truncatingRemainder(dividingBy: 7) + Double(i) } }
        let y = (0..<n).map { Double($0) * 1.7 + 0.3 }
        let automl = AutoML(timeBudgetSeconds: 30, taskType: .regression)
        let report = try await automl.fit(features: X, targets: y)
        #expect(report.metrics["r2"] != nil)
        #expect(!(await automl.leaderboard).isEmpty)
    }

    @Test("Same seed yields identical leaderboard")
    func determinism() async throws {
        let (X, y) = Self.separableBinary(n: 30)
        let a = AutoML(timeBudgetSeconds: 60, seed: 7)
        let b = AutoML(timeBudgetSeconds: 60, seed: 7)
        _ = try await a.fit(features: X, targets: y)
        _ = try await b.fit(features: X, targets: y)
        let la = await a.leaderboard
        let lb = await b.leaderboard
        #expect(la.map(\.displayName) == lb.map(\.displayName))
        #expect(la.map(\.foldScores) == lb.map(\.foldScores))
    }

    // MARK: - Task type resolution

    @Test(".auto infers classification for few integer classes")
    func autoClassification() async throws {
        let (X, y) = Self.separableBinary()
        let automl = AutoML(timeBudgetSeconds: 30)
        _ = try await automl.fit(features: X, targets: y)
        #expect(await automl.resolvedTaskType == .classification)
    }

    @Test(".auto infers regression for high-cardinality integer targets")
    func autoRegressionHighCardinality() async throws {
        let n = 15
        let X = (0..<n).map { [Double($0)] }
        let y = (0..<n).map { Double($0 * 3 + 1) } // 15 unique > max(10, 7)
        let automl = AutoML(timeBudgetSeconds: 30)
        _ = try await automl.fit(features: X, targets: y)
        #expect(await automl.resolvedTaskType == .regression)
    }

    @Test(".auto throws ambiguousTaskType for mid-cardinality integer targets")
    func autoAmbiguous() async {
        // 12 distinct values, n = 36 → 10 < 12 ≤ 18
        let X = (0..<36).map { [Double($0)] }
        let y = (0..<36).map { Double($0 % 12) }
        let automl = AutoML()
        await #expect(throws: AutoMLError.ambiguousTaskType(uniqueValues: 12, sampleCount: 36)) {
            _ = try await automl.fit(features: X, targets: y)
        }
    }

    @Test("Explicit .classification rejects fractional labels")
    func explicitClassificationRejectsFractional() async {
        let X = (0..<6).map { [Double($0)] }
        let y = [0.0, 1.0, 0.0, 1.0, 0.5, 1.0]
        let automl = AutoML(taskType: .classification)
        await #expect(throws: AutoMLError.nonIntegerClassLabel(0.5)) {
            _ = try await automl.fit(features: X, targets: y)
        }
    }

    @Test("Explicit .regression on integer targets runs regression")
    func explicitRegression() async throws {
        let X = (0..<9).map { [Double($0)] }
        let y = [1.0, 2, 3, 1, 2, 3, 1, 2, 3]
        let automl = AutoML(timeBudgetSeconds: 30, taskType: .regression)
        let report = try await automl.fit(features: X, targets: y)
        #expect(await automl.resolvedTaskType == .regression)
        #expect(report.confusionMatrix == nil)
    }

    // MARK: - Validation

    @Test("Constant target throws constantTarget")
    func constantTarget() async {
        let X = (0..<6).map { [Double($0)] }
        let automl = AutoML()
        await #expect(throws: AutoMLError.constantTarget) {
            _ = try await automl.fit(features: X, targets: Array(repeating: 2.5, count: 6))
        }
    }

    @Test("Class with fewer samples than folds throws insufficientClassSamples")
    func insufficientClassSamples() async {
        let X = (0..<7).map { [Double($0)] }
        let y = [0.0, 0, 0, 0, 0, 1, 1]
        let automl = AutoML(nFolds: 3)
        await #expect(throws: AutoMLError.insufficientClassSamples(label: 1, count: 2, required: 3)) {
            _ = try await automl.fit(features: X, targets: y)
        }
    }

    @Test("Empty, mismatched, too-small inputs and invalid nFolds throw")
    func inputValidation() async {
        let automl = AutoML(nFolds: 3)
        await #expect(throws: AutoMLError.self) { _ = try await automl.fit(features: [], targets: []) }
        await #expect(throws: AutoMLError.self) {
            _ = try await automl.fit(features: [[1], [2], [3]], targets: [1, 2])
        }
        await #expect(throws: AutoMLError.insufficientSamples(count: 2, required: 3)) {
            _ = try await automl.fit(features: [[1], [2]], targets: [0, 1])
        }
        let badFolds = AutoML(nFolds: 1)
        await #expect(throws: AutoMLError.self) {
            _ = try await badFolds.fit(features: [[1], [2], [3]], targets: [0, 1, 0])
        }
    }

    @Test("AutoMLError provides descriptions for every case")
    func errorDescriptions() {
        let errors: [AutoMLError] = [
            .invalidInput("x"), .insufficientSamples(count: 1, required: 3), .constantTarget,
            .ambiguousTaskType(uniqueValues: 12, sampleCount: 36), .nonIntegerClassLabel(0.5),
            .insufficientClassSamples(label: 1, count: 2, required: 3),
            .allCandidatesFailed([AutoMLCandidateFailure(name: "M", reason: "r")])
        ]
        for e in errors { #expect(!(e.errorDescription ?? "").isEmpty) }
    }

    // MARK: - Budget & cancellation

    @Test("Zero time budget evaluates exactly one candidate")
    func zeroTimeBudget() async throws {
        let (X, y) = Self.separableBinary()
        let automl = AutoML(timeBudgetSeconds: 0)
        let report = try await automl.fit(features: X, targets: y)
        #expect(await automl.leaderboard.count == 1)
        #expect(await automl.failedCandidates.isEmpty)
        #expect(report.metrics["cv_score"] != nil)
    }

    @Test("Cancelled parent task throws CancellationError")
    func cancellation() async {
        let (X, y) = Self.separableBinary()
        let automl = AutoML(timeBudgetSeconds: 30)
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await automl.fit(features: X, targets: y)
        }
        await #expect(throws: CancellationError.self) { _ = try await task.value }
    }

    @Test("Display name sorts parameters deterministically")
    func displayName() {
        let entry = AutoMLLeaderboardEntry(
            name: "RandomForestClassifier", parameters: ["nEstimators": "15", "maxDepth": "5"],
            metricName: "macroF1", meanScore: 1, stdScore: 0, foldScores: [1], fitDuration: 0
        )
        #expect(entry.displayName == "RandomForestClassifier (maxDepth: 5, nEstimators: 15)")
    }
}

// MARK: - Winner Refitting & Inference

extension AutoMLTests {

    @Test("AutoML refits the winning model on full data and performs inference")
    func testRefitBestModelAndPredict() async throws {
        var X: [[Double]] = []
        var y: [Double] = []
        for i in 0..<20 {
            if i % 2 == 0 {
                X.append([1.0 + Double(i) * 0.05, 2.0 + Double(i) * 0.05])
                y.append(0.0)
            } else {
                X.append([10.0 + Double(i) * 0.05, 20.0 + Double(i) * 0.05])
                y.append(1.0)
            }
        }

        let automl = AutoML(timeBudgetSeconds: 20, nFolds: 2)

        // Refit before fit throws
        await #expect(throws: AutoMLError.self) {
            _ = try await automl.refitBestModel(features: X, targets: y)
        }

        _ = try await automl.fit(features: X, targets: y)

        let fittedModel = try await automl.refitBestModel(features: X, targets: y)
        let preds1 = try await fittedModel.predict(features: [[1.0, 2.0], [10.0, 20.0]])
        let preds2 = try await automl.predict(features: [[1.0, 2.0], [10.0, 20.0]])

        #expect(preds1 == preds2)
        #expect(preds1 == [0.0, 1.0])
    }

    @Test("AutoMLStrategy and AutoMLTaskType provide Equatable, Hashable, and CustomStringConvertible")
    func extensibleOptionTypes() {
        let strategies: Set<AutoMLStrategy> = [.modelSelection, .modelSelection]
        #expect(strategies.count == 1)
        #expect(AutoMLStrategy.modelSelection.description == "modelSelection")
        #expect(AutoMLStrategy.modelSelection.rawValue == "modelSelection")

        let taskTypes: [AutoMLTaskType] = [.auto, .classification, .regression]
        #expect(Set(taskTypes).count == 3)
        #expect(AutoMLTaskType.auto.description == "auto")
        #expect(AutoMLTaskType.classification.description == "classification")
        #expect(AutoMLTaskType.regression.description == "regression")
        #expect(AutoMLTaskType.auto != .classification)
    }

    private func roundTripPersistable<M: Persistable>(_ model: M) async throws -> M {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("automl-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: url) }
        try await model.save(to: url)
        return try await M.load(from: url)
    }

    @Test("AutoMLFittedModel Persistable save and load round-trip preserves classification and regression predictions")
    func testAutoMLFittedModelPersistableRoundTrip() async throws {
        // Classification
        var clfX: [[Double]] = []
        var clfY: [Double] = []
        for i in 0..<24 {
            if i % 2 == 0 {
                clfX.append([1.0 + Double(i) * 0.03, 2.0 + Double(i) * 0.02])
                clfY.append(0.0)
            } else {
                clfX.append([10.0 + Double(i) * 0.03, 20.0 + Double(i) * 0.02])
                clfY.append(1.0)
            }
        }
        let clfAutoML = AutoML(timeBudgetSeconds: 20, taskType: .classification, nFolds: 2)
        _ = try await clfAutoML.fit(features: clfX, targets: clfY)
        let clfFitted = try await clfAutoML.refitBestModel(features: clfX, targets: clfY)
        let clfReloaded = try await roundTripPersistable(clfFitted)
        let clfQuery = [[1.0, 2.0], [10.0, 20.0]]
        #expect(try await clfReloaded.predict(features: clfQuery) == (try await clfFitted.predict(features: clfQuery)))

        // Regression
        let regX = (0..<24).map { [Double($0), Double($0) * 0.5] }
        let regY = regX.map { 3.0 * $0[0] - 2.0 * $0[1] + 1.0 }
        let regAutoML = AutoML(timeBudgetSeconds: 20, taskType: .regression, nFolds: 2)
        _ = try await regAutoML.fit(features: regX, targets: regY)
        let regFitted = try await regAutoML.refitBestModel(features: regX, targets: regY)
        let regReloaded = try await roundTripPersistable(regFitted)
        let regQuery = [[2.5, 1.25], [12.0, 6.0]]
        let expectedReg = try await regFitted.predict(features: regQuery)
        let actualReg = try await regReloaded.predict(features: regQuery)
        #expect(actualReg.count == expectedReg.count)
        for (a, b) in zip(actualReg, expectedReg) {
            #expect(abs(a - b) < 1e-12)
        }
    }

    #if canImport(CoreML)
    @Test("AutoMLFittedModel exports to Core ML (.mlpackage and compiled .mlmodelc) matching predict()")
    func testAutoMLFittedModelCoreMLExport() async throws {
        // 1. Regression AutoML winner
        let regX = (0..<24).map { [Double($0), Double($0) * 0.5 + 1.0] }
        let regY = regX.map { 3.0 * $0[0] - 2.0 * $0[1] + 1.0 }
        let regAutoML = AutoML(timeBudgetSeconds: 20, taskType: .regression, nFolds: 2)
        _ = try await regAutoML.fit(features: regX, targets: regY)
        let regWinner = try await regAutoML.refitBestModel(features: regX, targets: regY)

        let fm = FileManager.default
        let packageURL = fm.temporaryDirectory.appendingPathComponent("AutoMLReg-\(UUID().uuidString).mlpackage", isDirectory: true)
        defer { try? fm.removeItem(at: packageURL) }

        try await regWinner.writeMLPackage(to: packageURL, featureNames: ["f0", "f1"], outputName: "prediction")
        let compiledURL = try await MLModel.compileModel(at: packageURL)
        defer { try? fm.removeItem(at: compiledURL) }

        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        let mlRegModel = try MLModel(contentsOf: compiledURL, configuration: config)

        let regQuery = [[2.5, 2.25], [12.0, 7.0]]
        let expectedReg = try await regWinner.predict(features: regQuery)
        for (i, row) in regQuery.enumerated() {
            let provider = try MLDictionaryFeatureProvider(dictionary: ["f0": row[0], "f1": row[1]])
            let out = try await mlRegModel.prediction(from: provider)
            let actual = out.featureValue(for: "prediction")?.doubleValue ?? .nan
            #expect(abs(actual - expectedReg[i]) < 1e-4, "AutoML regression Core ML mismatch at row \(i)")
        }

        // 2. Classification AutoML winner
        let (clfX, clfY) = Self.separableBinary(n: 24)
        let clfAutoML = AutoML(timeBudgetSeconds: 20, taskType: .classification, nFolds: 2)
        _ = try await clfAutoML.fit(features: clfX, targets: clfY)
        let clfWinner = try await clfAutoML.refitBestModel(features: clfX, targets: clfY)

        let clfCompiledURL = fm.temporaryDirectory.appendingPathComponent("AutoMLClf-\(UUID().uuidString).mlmodelc", isDirectory: true)
        defer { try? fm.removeItem(at: clfCompiledURL) }
        try await clfWinner.exportCompiledCoreML(to: clfCompiledURL, featureNames: ["f0", "f1"], outputName: "label")

        let mlClfModel = try MLModel(contentsOf: clfCompiledURL, configuration: config)
        let clfQuery = [[1.05, 2.2], [10.05, 20.2]]
        let expectedClf = try await clfWinner.predict(features: clfQuery)
        for (i, row) in clfQuery.enumerated() {
            let provider = try MLDictionaryFeatureProvider(dictionary: ["f0": row[0], "f1": row[1]])
            let out = try await mlClfModel.prediction(from: provider)
            let actualLabel = out.featureValue(for: "label")?.int64Value
            #expect(actualLabel == Int64(expectedClf[i]), "AutoML classification Core ML mismatch at row \(i)")
        }

        // 3. Custom non-exportable estimator throws SwiftMLError.exportFailed
        struct NonExportableClassifier: ClassifierEstimator {
            mutating func fit(_ input: PreparedSupervisedBatch) async throws {}
            func fit(features: [[Double]], targets: [Double]) async throws {}
            func predict(features: [[Double]]) async throws -> [Int] { [] }
            func predictProbability(features: [[Double]]) async throws -> [[Double]] { [] }
        }
        let customWrapped = AutoMLFittedModel.classifier(NonExportableClassifier())
        await #expect(throws: SwiftMLError.self) {
            _ = try await customWrapped.exportCoreML(featureNames: ["f0"])
        }
    }
    #endif
}
