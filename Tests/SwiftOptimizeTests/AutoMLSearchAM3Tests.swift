import Foundation
#if canImport(CoreML)
import CoreML
#endif
import SwiftDataFrame
import SwiftML
import Testing
@testable import SwiftOptimize

@Suite("AutoML AM3 — Leak-Free Tabular AutoML, DataFrame Profiling & Extensible Domain Core")
struct AutoMLSearchAM3Tests {

    // MARK: - Helpers

    private static func roundTripPersistable<M: Persistable>(_ model: M) async throws -> M {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("automl-am3-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: url) }
        try await model.save(to: url)
        return try await M.load(from: url)
    }

    private static func makeTabularClassificationDataFrame(n: Int = 60, includeLeakage: Bool = true) throws -> DataFrame {
        var xSmall: [Double?] = []
        var xLarge: [Int?] = []
        var constantCol: [Double] = []
        var noteCol: [String] = []
        var leakCopy: [Double] = []
        var target: [Int] = []

        for i in 0..<n {
            let label = i % 2
            let base = label == 0 ? -1.5 : 1.5
            let sVal = base + Double(i % 5) * 0.1
            let lVal = Int((base * 1000.0) + Double(i * 17))
            xSmall.append(i % 10 == 0 ? nil : (i % 15 == 0 ? .nan : sVal))
            xLarge.append(i % 12 == 0 ? nil : lVal)
            constantCol.append(42.0)
            noteCol.append("row-\(i)")
            leakCopy.append(Double(label))
            target.append(label)
        }

        var columns: [any AnyColumn] = [
            TypedColumn<Double>(name: "x_small", values: xSmall),
            TypedColumn<Int>(name: "x_large", values: xLarge),
            TypedColumn<Double>(name: "const_col", values: constantCol),
            TypedColumn<String>(name: "note", values: noteCol)
        ]
        if includeLeakage {
            columns.append(TypedColumn<Double>(name: "leak_copy", values: leakCopy))
        }
        columns.append(TypedColumn<Int>(name: "label", values: target))
        return try DataFrame(columns: columns)
    }

    private static func makeTabularRegressionDataFrame(n: Int = 60) throws -> DataFrame {
        var f1: [Double?] = []
        var f2: [Float?] = []
        var constCol: [Int64] = []
        var target: [Double] = []

        for i in 0..<n {
            let v1 = Double(i) * 0.1 - 3.0
            let v2 = Float(i % 7) * 100.0
            f1.append(i % 11 == 0 ? nil : v1)
            f2.append(i % 13 == 0 ? Float.nan : v2)
            constCol.append(7)
            target.append(3.5 * v1 + 0.02 * Double(v2) + 1.25)
        }

        return try DataFrame(columns: [
            TypedColumn<Double>(name: "f1", values: f1),
            TypedColumn<Float>(name: "f2", values: f2),
            TypedColumn<Int64>(name: "const_int", values: constCol),
            TypedColumn<Double>(name: "y", values: target)
        ])
    }

    // MARK: - 1. Zero-Leakage Inside-Fold Preprocessing

    @Test("Inside-fold preprocessing fits scalers/imputers strictly on training folds without validation outlier leakage")
    func zeroLeakagePreprocessingFoldIsolation() async throws {
        // Train rows have clean values in [0, 4]; validation row has an extreme 1_000_000 outlier.
        let trainX: [[Double]] = [
            [0.0, 10.0],
            [2.0, 20.0],
            [Double.nan, 30.0],
            [4.0, 40.0]
        ]
        let valX: [[Double]] = [
            [1_000_000.0, -500_000.0],
            [2.0, Double.nan]
        ]

        let stdConfig = AutoMLPreprocessingConfiguration(imputer: .mean, scaler: .standard)
        let stdFold = try AutoMLPreprocessingConfiguration.fitAndTransformFold(
            configuration: stdConfig,
            trainFeatures: trainX,
            validationFeatures: valX
        )

        #expect(stdFold.fittedTransformers.count == 2)
        let imputer = try #require(stdFold.fittedTransformers[0] as? Imputer)
        let scaler = try #require(stdFold.fittedTransformers[1] as? StandardScaler)
        let imputedStats = try #require(imputer.statistics)
        let means = try #require(scaler.mean)
        let stds = try #require(scaler.std)

        // Train column 0 finite values are [0, 2, 4] -> mean = 2.0 (completely unaffected by valX's 1_000_000).
        #expect(abs(imputedStats[0] - 2.0) < 1e-12)
        #expect(abs(means[0] - 2.0) < 1e-12)
        #expect(stds[0] < 5.0)
        // Train values remain centered around [-1.5, +1.5], whereas valX outlier transforms to huge z-score.
        #expect(stdFold.trainFeatures.allSatisfy { abs($0[0]) < 2.0 })
        #expect(stdFold.validationFeatures[0][0] > 100_000.0)
        // Validation NaN in column 1 is imputed with train mean 25.0, then standardized to 0.0.
        #expect(abs(stdFold.validationFeatures[1][1]) < 1e-12)

        // End-to-end AutoML with includePreprocessingSearch: true wraps winning steps in ClassificationPipeline
        // and predicts directly on raw unscaled features containing NaNs.
        var features: [[Double]] = []
        var targets: [Double] = []
        for i in 0..<48 {
            let label = i % 2
            let f0 = label == 0 ? 1.0 : 5.0
            let f1 = (label == 0 ? 100.0 : 5000.0) + Double(i)
            features.append([i % 9 == 0 ? .nan : f0, f1])
            targets.append(Double(label))
        }

        let automl = AutoML(
            timeBudgetSeconds: 30,
            strategy: .randomSearch,
            taskType: .classification,
            nFolds: 3,
            budget: SearchBudget(maxTrials: 8, maxConcurrency: 2),
            searchIterations: 3,
            seed: UInt64(42),
            includePreprocessingSearch: true
        )
        _ = try await automl.fit(features: features, targets: targets)
        let leaderboard = await automl.leaderboard
        #expect(!leaderboard.isEmpty)
        #expect(leaderboard.allSatisfy { $0.parameters["imputer"] != nil && $0.parameters["scaler"] != nil })

        let fitted = try await automl.refitBestModel(features: features, targets: targets)
        guard case .classifier(let clf) = fitted else {
            Issue.record("Expected classifier AutoMLFittedModel")
            return
        }
        #expect(clf is ClassificationPipeline)

        let rawTest: [[Double]] = [
            [1.0, 102.0],
            [Double.nan, 5010.0]
        ]
        let preds = try await fitted.predict(features: rawTest)
        #expect(preds == [0.0, 1.0])

        let reloaded = try await Self.roundTripPersistable(fitted)
        #expect(try await reloaded.predict(features: rawTest) == preds)
    }

    // MARK: - 2. DataFrame Profiling & TargetLeakageDetector Integration

    @Test("AutoML.profile inspects missing values, constant columns, task type, and TargetLeakageDetector findings")
    func dataFrameProfilingAndLeakageDetection() async throws {
        let clfDF = try Self.makeTabularClassificationDataFrame(n: 40, includeLeakage: true)
        let clfProfile = try AutoML.profile(dataFrame: clfDF, targetColumn: "label")

        #expect(clfProfile.rowCount == 40)
        #expect(clfProfile.targetColumn == "label")
        #expect(clfProfile.featureColumns == ["x_small", "x_large", "const_col", "leak_copy"])
        #expect(clfProfile.inferredTaskType == .classification)
        #expect((clfProfile.missingValueCounts["x_small"] ?? 0) > 0)
        #expect((clfProfile.missingValueCounts["x_large"] ?? 0) > 0)
        #expect(clfProfile.missingValueCounts["const_col"] == nil)
        #expect(clfProfile.constantColumns == ["const_col"])
        #expect(clfProfile.leakageWarnings.contains(where: {
            $0.featureName == "leak_copy" && $0.type == .duplicateTarget
        }))

        // Regression DataFrame profile
        let regDF = try Self.makeTabularRegressionDataFrame(n: 40)
        let regProfile = try AutoML.profile(dataFrame: regDF, targetColumn: "y")
        #expect(regProfile.inferredTaskType == .regression)
        #expect(regProfile.featureColumns == ["f1", "f2", "const_int"])
        #expect(regProfile.constantColumns == ["const_int"])
        #expect((regProfile.missingValueCounts["f1"] ?? 0) > 0)
        #expect((regProfile.missingValueCounts["f2"] ?? 0) > 0)
        #expect(regProfile.leakageWarnings.isEmpty)

        // Missing target column throws cleanly (no silent fallback)
        #expect(throws: SwiftMLError.self) {
            _ = try AutoML.profile(dataFrame: clfDF, targetColumn: "nonexistent")
        }
    }

    // MARK: - 3. End-to-End DataFrame fit + refitBestModel + Persistable

    @Test("AutoML.fit(dataFrame:) and refitBestModel(dataFrame:) handle missing values, unscaled features, and Persistable")
    func dataFrameFitRefitAndPersistableEndToEnd() async throws {
        // Classification with .randomSearch and leakage inspection
        let clfDF = try Self.makeTabularClassificationDataFrame(n: 60, includeLeakage: true)
        let clfAutoML = AutoML(
            timeBudgetSeconds: 30,
            strategy: .randomSearch,
            taskType: .auto,
            nFolds: 3,
            budget: SearchBudget(maxTrials: 8, maxConcurrency: 2),
            searchIterations: 3,
            seed: UInt64(17)
        )
        let clfReport = try await clfAutoML.fit(dataFrame: clfDF, targetColumn: "label", checkLeakage: true)
        #expect(clfReport.metrics["cv_score"] != nil)

        let capturedProfile = try #require(await clfAutoML.lastDataProfile)
        #expect(capturedProfile.inferredTaskType == .classification)
        #expect(!capturedProfile.leakageWarnings.isEmpty)

        // Refit with clean columns (excluding the detected leaky column)
        let cleanFeatures = capturedProfile.featureColumns.filter { name in
            !capturedProfile.leakageWarnings.contains(where: { $0.featureName == name })
        }
        let cleanAutoML = AutoML(
            timeBudgetSeconds: 30,
            strategy: .bayesian,
            taskType: .auto,
            nFolds: 3,
            budget: SearchBudget(maxTrials: 8, maxConcurrency: 2),
            searchIterations: 4,
            seed: UInt64(17)
        )
        _ = try await cleanAutoML.fit(
            dataFrame: clfDF,
            targetColumn: "label",
            featureColumns: cleanFeatures,
            checkLeakage: true
        )
        let cleanProfile = try #require(await cleanAutoML.lastDataProfile)
        #expect(cleanProfile.featureColumns == cleanFeatures)
        #expect(cleanProfile.leakageWarnings.isEmpty)

        let fittedClf = try await cleanAutoML.refitBestModel(dataFrame: clfDF, targetColumn: "label")
        guard case .classifier(let pipelineClf) = fittedClf else {
            Issue.record("Expected classifier pipeline")
            return
        }
        let clfPipeline = try #require(pipelineClf as? ClassificationPipeline)
        #expect(clfPipeline.fittedFeatureNames == cleanFeatures)

        let rawClfQuery: [[Double]] = [
            [-1.4, -1400.0, 42.0],
            [1.6, 1600.0, 42.0],
            [Double.nan, 1600.0, 42.0]
        ]
        let clfPreds = try await fittedClf.predict(features: rawClfQuery)
        #expect(clfPreds == [0.0, 1.0, 1.0])

        let reloadedClf = try await Self.roundTripPersistable(fittedClf)
        #expect(try await reloadedClf.predict(features: rawClfQuery) == clfPreds)

        // Regression DataFrame with .randomSearch + checkLeakage: false
        let regDF = try Self.makeTabularRegressionDataFrame(n: 60)
        let regAutoML = AutoML(
            timeBudgetSeconds: 30,
            strategy: .randomSearch,
            taskType: .auto,
            nFolds: 3,
            budget: SearchBudget(maxTrials: 8, maxConcurrency: 2),
            searchIterations: 3,
            seed: UInt64(42)
        )
        _ = try await regAutoML.fit(dataFrame: regDF, targetColumn: "y", checkLeakage: false)
        let regProfile = try #require(await regAutoML.lastDataProfile)
        #expect(regProfile.inferredTaskType == .regression)
        #expect(regProfile.leakageWarnings.isEmpty)

        let fittedReg = try await regAutoML.refitBestModel(dataFrame: regDF, targetColumn: "y")
        guard case .regressor(let pipelineReg) = fittedReg else {
            Issue.record("Expected regressor pipeline")
            return
        }
        #expect(pipelineReg is RegressionPipeline)

        let rawRegQuery: [[Double]] = [
            [0.0, 300.0, 7.0],
            [Double.nan, 100.0, 7.0]
        ]
        let regPreds = try await fittedReg.predict(features: rawRegQuery)
        let reloadedReg = try await Self.roundTripPersistable(fittedReg)
        let reloadedRegPreds = try await reloadedReg.predict(features: rawRegQuery)
        #expect(regPreds.count == 2 && regPreds.allSatisfy(\.isFinite))
        for (a, b) in zip(regPreds, reloadedRegPreds) {
            #expect(abs(a - b) < 1e-12)
        }
    }

    // MARK: - 4. Expanded Candidate Pool

    @Test("Expanded AutoML candidate pool evaluates LinearSVC, MLPClassifier, HistGradientBoostingRegressor, and MLPRegressor")
    func expandedCandidatePoolEvaluated() async throws {
        var clfX: [[Double]] = []
        var clfY: [Double] = []
        for i in 0..<48 {
            let label = i % 2
            let offset = label == 0 ? -2.0 : 2.0
            clfX.append([offset + Double(i % 4) * 0.1, offset * 0.5 - Double(i % 3) * 0.1])
            clfY.append(Double(label))
        }

        let clfAutoML = AutoML(
            timeBudgetSeconds: 30,
            strategy: .randomSearch,
            taskType: .classification,
            nFolds: 3,
            budget: SearchBudget(maxTrials: 12, maxConcurrency: 2),
            searchIterations: 2,
            seed: UInt64(42)
        )
        _ = try await clfAutoML.fit(features: clfX, targets: clfY)
        let clfFamilies = Set(await clfAutoML.leaderboard.map(\.name))
        #expect(clfFamilies.contains("LinearSVC"))
        #expect(clfFamilies.contains("MLPClassifier"))
        #expect(clfFamilies.contains("LogisticRegression"))
        #expect(clfFamilies.contains("HistGradientBoostingClassifier"))

        let regX = (0..<48).map { [Double($0) * 0.1, sin(Double($0) * 0.2)] }
        let regY = regX.map { 2.0 * $0[0] + 1.5 * $0[1] }

        let regAutoML = AutoML(
            timeBudgetSeconds: 30,
            strategy: .randomSearch,
            taskType: .regression,
            nFolds: 3,
            budget: SearchBudget(maxTrials: 12, maxConcurrency: 2),
            searchIterations: 2,
            seed: UInt64(42)
        )
        _ = try await regAutoML.fit(features: regX, targets: regY)
        let regFamilies = Set(await regAutoML.leaderboard.map(\.name))
        #expect(regFamilies.contains("HistGradientBoostingRegressor"))
        #expect(regFamilies.contains("MLPRegressor"))
        #expect(regFamilies.contains("LinearRegression"))
        #expect(regFamilies.contains("GradientBoostedTreesRegressor"))
    }

    // MARK: - 5. Extensible Domain Protocol (AutoMLCandidateFactory + searchDomain)

    private struct MockDomainCandidateFactory: AutoMLCandidateFactory {
        let name: String
        let parameterSpace: ParameterSpace
        let targetX: Double
        let bonus: Double

        func evaluate(point: ParameterPoint, resource: Int?) async throws -> [Double] {
            let x = point.double("alpha") ?? 0.0
            let k = Double(point.int("order") ?? 1)
            let fidelityPenalty = resource.map { 0.05 / Double($0) } ?? 0.0
            let score = bonus - (x - targetX) * (x - targetX) - 0.1 * (k - 2.0) * (k - 2.0) - fidelityPenalty
            return [score, score - 0.02]
        }
    }

    @Test("AutoML.searchDomain supports gridSearch, randomSearch, bayesian, and hyperband across custom domain factories")
    func extensibleDomainSearchAllStrategies() async throws {
        let forecastCandidate = MockDomainCandidateFactory(
            name: "SeasonalForecaster",
            parameterSpace: ParameterSpace([
                ("alpha", .double(lower: 0.0, upper: 2.0, gridPoints: 5)),
                ("order", .int(lower: 1, upper: 3, step: 1))
            ]),
            targetX: 1.5,
            bonus: 1.0
        )
        let clusterCandidate = MockDomainCandidateFactory(
            name: "DensityClusterer",
            parameterSpace: ParameterSpace([
                ("alpha", .double(lower: 0.0, upper: 2.0, gridPoints: 5)),
                ("order", .int(lower: 1, upper: 3, step: 1))
            ]),
            targetX: 0.5,
            bonus: 0.6
        )
        let factories: [any AutoMLCandidateFactory] = [forecastCandidate, clusterCandidate]

        // 1. Grid Search
        let gridBoard = try await AutoML.searchDomain(
            candidates: factories,
            strategy: .gridSearch,
            budget: SearchBudget(maxConcurrency: 2)
        )
        #expect(gridBoard.count == 30)
        #expect(gridBoard[0].name == "SeasonalForecaster")
        #expect(gridBoard[0].point.double("alpha") == 1.5)
        #expect(gridBoard[0].point.int("order") == 2)
        #expect(gridBoard[0].resource == nil)

        // 2. Random Search (deterministic with fixed seed + maxTrials)
        let rand1 = try await AutoML.searchDomain(
            candidates: factories,
            strategy: .randomSearch,
            iterations: 6,
            seed: 99,
            budget: SearchBudget(maxTrials: 8, maxConcurrency: 2)
        )
        let rand2 = try await AutoML.searchDomain(
            candidates: factories,
            strategy: .randomSearch,
            iterations: 6,
            seed: 99,
            budget: SearchBudget(maxTrials: 8, maxConcurrency: 2)
        )
        #expect(rand1.count == 8)
        #expect(rand1.map(\.displayName) == rand2.map(\.displayName))
        #expect(rand1.map(\.meanScore) == rand2.map(\.meanScore))

        // 3. Bayesian Optimization
        let bayesBoard = try await AutoML.searchDomain(
            candidates: factories,
            strategy: .bayesian,
            iterations: 8,
            seed: 42,
            budget: SearchBudget(maxConcurrency: 2)
        )
        #expect(bayesBoard.count == 16)
        #expect(bayesBoard[0].name == "SeasonalForecaster")
        #expect(bayesBoard[0].meanScore > 0.85)

        // 4. Hyperband (multi-fidelity resource populated & ranked highest-resource first)
        let hbBoard = try await AutoML.searchDomain(
            candidates: factories,
            strategy: .hyperband,
            seed: 42,
            budget: SearchBudget(maxConcurrency: 2)
        )
        #expect(!hbBoard.isEmpty)
        #expect(hbBoard[0].resource == 9)
        #expect(hbBoard[0].name == "SeasonalForecaster")
        for (a, b) in zip(hbBoard, hbBoard.dropFirst()) {
            let ra = a.resource ?? 0
            let rb = b.resource ?? 0
            #expect(ra >= rb)
            if ra == rb {
                #expect(a.meanScore >= b.meanScore)
            }
        }
    }
}
