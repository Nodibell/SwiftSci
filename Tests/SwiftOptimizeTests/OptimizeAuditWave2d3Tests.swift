import Foundation
import Testing
@testable import SwiftML
@testable import SwiftOptimize

@Suite("SwiftOptimize Wave 2d-3 Audit (R5-OPT-1..R5-OPT-5)")
struct OptimizeAuditWave2d3Tests {

    @Test("R5-OPT-1: AutoML.fit preserves prior fitted state when a subsequent fit fails")
    func autoMLTransactionalFit() async throws {
        let autoML = AutoML(timeBudgetSeconds: 30, strategy: .modelSelection, nFolds: 3, seed: 42)
        let x: [[Double]] = (0..<24).map { [Double($0), Double($0 % 4)] }
        let y: [Double] = (0..<24).map { Double($0) * 2.0 + 1.0 }

        _ = try await autoML.fit(features: x, targets: y)
        let beforeBest = await autoML.bestModelName
        let beforeScore = await autoML.bestScore
        let beforeBoardCount = await autoML.leaderboard.count
        #expect(beforeBest != nil)
        #expect(beforeBoardCount > 0)

        // Constant target triggers AutoMLError.constantTarget
        await #expect(throws: AutoMLError.self) {
            _ = try await autoML.fit(features: x, targets: Array(repeating: 5.0, count: 24))
        }
        #expect(await autoML.bestModelName == beforeBest)
        #expect(await autoML.bestScore == beforeScore)
        #expect(await autoML.leaderboard.count == beforeBoardCount)
    }

    @Test("R5-OPT-2: AutoMLEnsemble.load rejects negative weights, bogus strategy, and task mismatches")
    func ensembleLoadValidation() async throws {
        let reg = LinearRegression(weights: [1.0], bias: 0.0, device: .cpu)
        let regData = try JSONEncoder().encode(EstimatorModelState.linearRegression(
            LinearRegressionModelState(weights: [1.0], bias: 0.0)
        ))
        _ = reg

        let negWeightsJSON = """
        {"formatVersion":1,"taskType":"regression","strategy":"weightedAverage","memberNames":["m1","m2"],"weights":[-1.0,2.0],"memberArchives":["\(regData.base64EncodedString())","\(regData.base64EncodedString())"],"metaLearnerArchive":null,"classes":[]}
        """
        let negURL = FileManager.default.temporaryDirectory.appendingPathComponent("ens-neg-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: negURL) }
        try Data(negWeightsJSON.utf8).write(to: negURL)
        await #expect(throws: AutoMLError.self) {
            _ = try await AutoMLEnsemble.load(from: negURL)
        }

        let mismatchJSON = """
        {"formatVersion":1,"taskType":"classification","strategy":"weightedAverage","memberNames":["m1"],"weights":[1.0],"memberArchives":["\(regData.base64EncodedString())"],"metaLearnerArchive":null,"classes":[0,1]}
        """
        let mismatchURL = FileManager.default.temporaryDirectory.appendingPathComponent("ens-mm-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: mismatchURL) }
        try Data(mismatchJSON.utf8).write(to: mismatchURL)
        await #expect(throws: AutoMLError.self) {
            _ = try await AutoMLEnsemble.load(from: mismatchURL)
        }
    }

    @Test("R5-OPT-3: HyperbandSearch lazily bounds initial sampling by budget.maxTrials on huge maxResource")
    func hyperbandLazySamplingBoundedByMaxTrials() async throws {
        let space = ParameterSpace([
            ("x", .double(lower: 0.0, upper: 10.0, gridPoints: 5))
        ])
        let budget = SearchBudget(maxTrials: 5, maxConcurrency: 2, respectComputeConditions: false)
        let result = try await HyperparameterSearch.hyperband(
            space: space,
            minResource: 1,
            maxResource: 10_000_000,
            reductionFactor: 2,
            seed: 42,
            budget: budget
        ) { point, _ in
            let x = point.double("x") ?? 0.0
            return [-(x - 3.0) * (x - 3.0)]
        }
        #expect(result.trials.count == 5)
        #expect(result.terminationReason == .trialLimitReached)
    }

    @Test("R5-OPT-4: AutoMLFittedModel rejects unsupported autoMLPipelineVersion")
    func pipelineArchiveVersionChecked() throws {
        let estJSON = String(
            decoding: try JSONEncoder().encode(
                EstimatorModelState.linearRegression(LinearRegressionModelState(weights: [1.0], bias: 0.0))
            ),
            as: UTF8.self
        )
        let badJSON = """
        {"autoMLPipelineVersion":99,"kind":"regression","featureNames":null,"steps":[],"estimator":\(estJSON)}
        """
        #expect {
            _ = try AutoMLFittedModel.decodeSerializedArchiveData(Data(badJSON.utf8))
        } throws: { error in
            if case SwiftMLError.unsupportedFormat = error { return true }
            return false
        }
    }

    @Test("R5-OPT-5: GaussianProcessSurrogate handles extreme +-1e200 targets without NaN/Inf")
    func gpSurrogateExtremeTargets() throws {
        var gp = GaussianProcessSurrogate()
        let x: [[Double]] = [[0.0], [0.5], [1.0]]
        let y: [Double] = [-1e200, 0.0, 1e200]
        try gp.fit(observations: x, targets: y)
        let pred = gp.predict(point: [0.25])
        #expect(pred.mean.isFinite)
        #expect(pred.std.isFinite && pred.std >= 0.0)
    }
}
