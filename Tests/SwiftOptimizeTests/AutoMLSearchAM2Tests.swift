import Foundation
import SwiftML
import Testing
@testable import SwiftOptimize

@Suite("AutoML AM2 — Bayesian Optimization (GP + EI/UCB) & Successive Halving / Hyperband")
struct AutoMLSearchAM2Tests {

    // MARK: - Helpers

    private static func nonlinearClassification(n: Int = 90) -> ([[Double]], [Double]) {
        var features: [[Double]] = []
        var targets: [Double] = []
        features.reserveCapacity(n)
        targets.reserveCapacity(n)
        for i in 0..<n {
            let x0 = Double(i % 10) - 4.5
            let x1 = Double(i / 10) - 4.0
            let x2 = Double((i * 3) % 7) - 3.0
            let label = ((x0 > 0 && x1 > 0) || (x0 < -1.5 && x2 > 0.5)) ? 1.0 : 0.0
            features.append([x0, x1, x2])
            targets.append(label)
        }
        return (features, targets)
    }

    private static func nonlinearRegression(n: Int = 90) -> ([[Double]], [Double]) {
        var features: [[Double]] = []
        var targets: [Double] = []
        features.reserveCapacity(n)
        targets.reserveCapacity(n)
        for i in 0..<n {
            let x0 = Double(i) * 0.1 - 4.5
            let x1 = cos(Double(i) * 0.35) * 2.0
            let y = sin(x0) * 3.0 + (x1 > 0 ? 2.5 : -2.5) + 0.25 * x0
            features.append([x0, x1])
            targets.append(y)
        }
        return (features, targets)
    }

    private static func roundTripPersistable<M: Persistable>(_ model: M) async throws -> M {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("automl-am2-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: url) }
        try await model.save(to: url)
        return try await M.load(from: url)
    }

    // MARK: - AcquisitionFunction & UnitCubeEncoder

    @Test("AcquisitionFunction exposes extensible static members and validates parameters")
    func acquisitionFunctionMembersAndValidation() {
        let defaultEI = AcquisitionFunction.expectedImprovement
        let customEI = AcquisitionFunction.expectedImprovement(xi: 0.05)
        let defaultUCB = AcquisitionFunction.upperConfidenceBound
        let customUCB = AcquisitionFunction.upperConfidenceBound(kappa: 1.5)

        #expect(defaultEI.rawValue == "expectedImprovement")
        #expect(defaultUCB.rawValue == "upperConfidenceBound")
        #expect(defaultEI != customEI)
        #expect(defaultUCB != customUCB)
        #expect(Set([defaultEI, customEI, defaultUCB, customUCB]).count == 4)
        #expect(customEI.description.contains("0.05"))
        #expect(customUCB.description.contains("1.5"))

        #expect(throws: ValidationError.self) {
            try AcquisitionFunction.expectedImprovement(xi: -0.01).validate()
        }
        #expect(throws: ValidationError.self) {
            try AcquisitionFunction.upperConfidenceBound(kappa: -1.0).validate()
        }
        #expect(throws: ValidationError.self) {
            try AcquisitionFunction.upperConfidenceBound(kappa: .nan).validate()
        }
    }

    @Test("UnitCubeEncoder encodes double, logDouble, int, and categorical dimensions into [0, 1]")
    func unitCubeEncoderMapping() {
        let space = ParameterSpace([
            ("lin", .double(lower: -2.0, upper: 2.0)),
            ("lr", .logDouble(lower: 1e-4, upper: 1.0)),
            ("depth", .int(lower: 2, upper: 10)),
            ("crit", .categorical([.string("gini"), .string("entropy")]))
        ])
        let encoder = UnitCubeEncoder(space: space)
        #expect(encoder.encodedDimension == 5)

        let point = ParameterPoint(values: [
            "lin": .double(0.0),
            "lr": .double(1e-2),
            "depth": .int(6),
            "crit": .string("entropy")
        ])
        let vec = encoder.encode(point)
        #expect(vec.count == 5)
        #expect(abs(vec[0] - 0.5) < 1e-12)
        #expect(abs(vec[1] - 0.5) < 1e-12)
        #expect(abs(vec[2] - 0.5) < 1e-12)
        #expect(vec[3] == 0.0)
        #expect(vec[4] == 1.0)
    }

    // MARK: - Gaussian Process Surrogate

    @Test("GP surrogate matches observed points closely and has low std near data vs high std far away")
    func gaussianProcessSurrogateSanity() throws {
        var gp = GaussianProcessSurrogate(lengthScale: 0.2, signalVariance: 1.0)
        let trainX: [[Double]] = [
            [0.1, 0.1],
            [0.2, 0.8],
            [0.8, 0.2],
            [0.85, 0.85]
        ]
        let trainY: [Double] = [1.0, 2.5, -0.5, 4.0]
        try gp.fit(observations: trainX, targets: trainY)

        for (x, y) in zip(trainX, trainY) {
            let pred = gp.predict(point: x)
            #expect(abs(pred.mean - y) < 1e-2)
            #expect(pred.std >= 0.0 && pred.std < 0.05)
        }

        // Point far from all training points in [0, 1]^2 (center [0.5, 0.5] is ~0.5 away from corners)
        let farPred = gp.predict(point: [0.5, 0.5])
        let nearPred = gp.predict(point: [0.1, 0.1])
        #expect(farPred.mean.isFinite)
        #expect(farPred.std > nearPred.std * 5.0)

        // Exact and near-duplicate points must succeed via jitter escalation without NaN
        var dupGP = GaussianProcessSurrogate(lengthScale: 0.25, signalVariance: 1.0)
        try dupGP.fit(
            observations: [[0.5, 0.5], [0.5, 0.5], [0.5 + 1e-9, 0.5 - 1e-9], [0.2, 0.3]],
            targets: [2.0, 2.0, 2.01, 1.0]
        )
        let dupPred = dupGP.predict(point: [0.5, 0.5])
        #expect(dupPred.mean.isFinite && dupPred.std.isFinite)
        #expect(abs(dupPred.mean - 2.0) < 0.05)
    }

    // MARK: - Bayesian Search

    @Test("HyperparameterSearch bayesianSearch finds near-optimum on 2D smooth objective with EI and UCB")
    func bayesianSearchSmooth2DObjective() async throws {
        let space = ParameterSpace([
            ("x", .double(lower: -2.0, upper: 2.0, gridPoints: 5)),
            ("y", .double(lower: -2.0, upper: 2.0, gridPoints: 5))
        ])

        @Sendable func objective(_ point: ParameterPoint) async -> [Double] {
            let x = point.double("x") ?? 0.0
            let y = point.double("y") ?? 0.0
            // Unique maximum 0.0 at (0.75, -0.5)
            let loss = (x - 0.75) * (x - 0.75) + (y + 0.5) * (y + 0.5)
            return [-loss]
        }

        let eiResult = try await HyperparameterSearch.bayesianSearch(
            space: space,
            iterations: 22,
            initialRandomTrials: 5,
            acquisition: .expectedImprovement(xi: 0.01),
            seed: 42
        ) { point in
            await objective(point)
        }
        #expect(eiResult.terminationReason == .completed)
        #expect(eiResult.trials.count == 22)
        #expect(eiResult.bestScore > -0.1)

        let ucbResult = try await HyperparameterSearch.bayesianSearch(
            space: space,
            iterations: 22,
            initialRandomTrials: 5,
            acquisition: .upperConfidenceBound(kappa: 2.0),
            seed: 42
        ) { point in
            await objective(point)
        }
        #expect(ucbResult.terminationReason == .completed)
        #expect(ucbResult.trials.count == 22)
        #expect(ucbResult.bestScore > -0.1)

        // Determinism with fixed seed
        let eiReplay = try await HyperparameterSearch.bayesianSearch(
            space: space,
            iterations: 22,
            initialRandomTrials: 5,
            acquisition: .expectedImprovement(xi: 0.01),
            seed: 42
        ) { point in
            await objective(point)
        }
        #expect(eiResult.bestPoint == eiReplay.bestPoint)
        #expect(eiResult.trials.map(\.point) == eiReplay.trials.map(\.point))
        #expect(eiResult.trials.map(\.meanScore) == eiReplay.trials.map(\.meanScore))
    }

    @Test("HyperparameterSearch bayesianSearch respects maxTrials and cooperative cancellation")
    func bayesianSearchBudgetsAndCancellation() async throws {
        let space = ParameterSpace([
            ("x", .double(lower: 0.0, upper: 10.0, gridPoints: 5))
        ])

        let capped = try await HyperparameterSearch.bayesianSearch(
            space: space,
            iterations: 20,
            initialRandomTrials: 5,
            seed: 7,
            budget: SearchBudget(maxTrials: 7, maxConcurrency: 2)
        ) { point in
            let x = point.double("x") ?? 0.0
            return [-abs(x - 4.0)]
        }
        #expect(capped.trials.count == 7)
        #expect(capped.terminationReason == .trialLimitReached)

        // Pre-cancelled task throws CancellationError
        let preCancelled = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await HyperparameterSearch.bayesianSearch(
                space: space,
                iterations: 10,
                initialRandomTrials: 2,
                seed: 7
            ) { point in
                [point.double("x") ?? 0.0]
            }
        }
        await #expect(throws: CancellationError.self) {
            _ = try await preCancelled.value
        }

        // Cancelled mid-search after trial 0 returns partial result with .cancelled
        actor Gate {
            var done = 0
            var cont: CheckedContinuation<Void, Never>?
            func markDone() {
                done += 1
                if done == 1, let c = cont {
                    cont = nil
                    c.resume()
                }
            }
            func waitFirst() async {
                if done >= 1 { return }
                await withCheckedContinuation { c in
                    if done >= 1 { c.resume() } else { cont = c }
                }
            }
        }
        let gate = Gate()
        let midTask = Task {
            try await HyperparameterSearch.bayesianSearch(
                space: space,
                iterations: 15,
                initialRandomTrials: 1,
                seed: 7,
                budget: SearchBudget(maxConcurrency: 1)
            ) { point in
                let x = point.double("x") ?? 0.0
                if await gate.done >= 1 {
                    try await Task.sleep(for: .milliseconds(35))
                }
                await gate.markDone()
                return [x]
            }
        }
        await gate.waitFirst()
        midTask.cancel()
        let partial = try await midTask.value
        #expect(partial.terminationReason == .cancelled)
        #expect(partial.trials.count >= 1 && partial.trials.count < 15)
    }

    // MARK: - Successive Halving & Hyperband

    @Test("HyperparameterSearch successiveHalving and hyperband promote true best config and prune poor configs early")
    func successiveHalvingAndHyperbandPromotion() async throws {
        let space = ParameterSpace([
            ("x", .double(lower: 0.0, upper: 10.0, gridPoints: 5)),
            ("mode", .categorical([.string("a"), .string("b")]))
        ])

        actor CallTracker {
            var callsByResource: [Int: [ParameterPoint]] = [:]
            func record(point: ParameterPoint, resource: Int) {
                callsByResource[resource, default: []].append(point)
            }
        }

        let shTracker = CallTracker()
        let shResult = try await HyperparameterSearch.successiveHalving(
            space: space,
            initialCandidates: 9,
            minResource: 1,
            maxResource: 9,
            reductionFactor: 3,
            seed: 42,
            budget: SearchBudget(maxConcurrency: 2)
        ) { point, resource in
            await shTracker.record(point: point, resource: resource)
            let x = point.double("x") ?? 0.0
            let bonus = point.string("mode") == "a" ? 0.5 : 0.0
            // Score improves slightly with higher resource and peaks at x = 6.0, mode = "a"
            return [-(x - 6.0) * (x - 6.0) + bonus - 0.1 / Double(resource)]
        }

        let shCalls = await shTracker.callsByResource
        #expect(shCalls[1]?.count == 9)
        #expect(shCalls[3]?.count == 3)
        #expect(shCalls[9]?.count == 1)
        #expect(shResult.terminationReason == .completed)
        #expect(shResult.trials.count == 13)
        #expect(shCalls[9]?.first == shResult.bestPoint)

        // Determinism on Hyperband + pruning verification
        let hbTracker = CallTracker()
        let hb1 = try await HyperparameterSearch.hyperband(
            space: space,
            minResource: 1,
            maxResource: 9,
            reductionFactor: 3,
            seed: 99,
            budget: SearchBudget(maxConcurrency: 2)
        ) { point, resource in
            await hbTracker.record(point: point, resource: resource)
            let x = point.double("x") ?? 0.0
            let bonus = point.string("mode") == "a" ? 0.5 : 0.0
            return [-(x - 6.0) * (x - 6.0) + bonus - 0.1 / Double(resource)]
        }
        let hb2 = try await HyperparameterSearch.hyperband(
            space: space,
            minResource: 1,
            maxResource: 9,
            reductionFactor: 3,
            seed: 99,
            budget: SearchBudget(maxConcurrency: 2)
        ) { point, resource in
            let x = point.double("x") ?? 0.0
            let bonus = point.string("mode") == "a" ? 0.5 : 0.0
            return [-(x - 6.0) * (x - 6.0) + bonus - 0.1 / Double(resource)]
        }

        let hbCalls = await hbTracker.callsByResource
        // Bracket 2 (9, 3, 1) + Bracket 1 (5, 1) + Bracket 0 (3) => r=1: 9, r=3: 8, r=9: 5
        #expect((hbCalls[1]?.count ?? 0) > (hbCalls[9]?.count ?? 0))
        #expect((hbCalls[9]?.count ?? 0) == 5)
        #expect(hb1.terminationReason == .completed)
        #expect(hb1.bestPoint == hb2.bestPoint)
        #expect(hb1.trials.map(\.point) == hb2.trials.map(\.point))
        #expect(hb1.trials.map(\.meanScore) == hb2.trials.map(\.meanScore))
        #expect((hbCalls[9] ?? []).contains(hb1.bestPoint))
    }

    @Test("HyperparameterSearch successiveHalving and hyperband respect maxTrials and cancellation")
    func multiFidelityBudgetsAndCancellation() async throws {
        let space = ParameterSpace([
            ("x", .double(lower: 0.0, upper: 1.0))
        ])

        let limited = try await HyperparameterSearch.hyperband(
            space: space,
            minResource: 1,
            maxResource: 9,
            reductionFactor: 3,
            seed: 42,
            budget: SearchBudget(maxTrials: 6, maxConcurrency: 2)
        ) { point, resource in
            [Double(resource) + (point.double("x") ?? 0.0)]
        }
        #expect(limited.trials.count == 6)
        #expect(limited.terminationReason == .trialLimitReached)

        // Parameter validation
        await #expect(throws: ValidationError.self) {
            _ = try await HyperparameterSearch.hyperband(
                space: space,
                minResource: 0,
                maxResource: 9,
                reductionFactor: 3
            ) { _, _ in [1.0] }
        }
        await #expect(throws: ValidationError.self) {
            _ = try await HyperparameterSearch.successiveHalving(
                space: space,
                initialCandidates: 4,
                minResource: 5,
                maxResource: 3,
                reductionFactor: 2
            ) { _, _ in [1.0] }
        }
        await #expect(throws: ValidationError.self) {
            _ = try await HyperparameterSearch.hyperband(
                space: space,
                minResource: 1,
                maxResource: 9,
                reductionFactor: 1
            ) { _, _ in [1.0] }
        }

        // Pre-cancelled throws CancellationError
        let preCancelled = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await HyperparameterSearch.successiveHalving(
                space: space,
                initialCandidates: 3,
                minResource: 1,
                maxResource: 3,
                reductionFactor: 3
            ) { _, _ in [1.0] }
        }
        await #expect(throws: CancellationError.self) {
            _ = try await preCancelled.value
        }

        // Mid-search cancellation returns partial best with .cancelled
        actor Gate {
            var count = 0
            var cont: CheckedContinuation<Void, Never>?
            func markDone() {
                count += 1
                if count == 1, let c = cont {
                    cont = nil
                    c.resume()
                }
            }
            func waitFirst() async {
                if count >= 1 { return }
                await withCheckedContinuation { c in
                    if count >= 1 { c.resume() } else { cont = c }
                }
            }
        }
        let gate = Gate()
        let midTask = Task {
            try await HyperparameterSearch.hyperband(
                space: space,
                minResource: 1,
                maxResource: 9,
                reductionFactor: 3,
                seed: 42,
                budget: SearchBudget(maxConcurrency: 1)
            ) { point, resource in
                if await gate.count >= 1 {
                    try await Task.sleep(for: .milliseconds(35))
                }
                await gate.markDone()
                return [(point.double("x") ?? 0.0) * Double(resource)]
            }
        }
        await gate.waitFirst()
        midTask.cancel()
        let partial = try await midTask.value
        #expect(partial.terminationReason == .cancelled)
        #expect(partial.trials.count >= 1 && partial.trials.count < 22)
    }

    // MARK: - AutoML End-to-End (.bayesian & .hyperband)

    @Test("AutoMLStrategy exposes extensible bayesian and hyperband static members")
    func strategyMembers() {
        let strategies: [AutoMLStrategy] = [
            .modelSelection, .gridSearch, .randomSearch, .bayesian, .hyperband
        ]
        #expect(Set(strategies).count == 5)
        #expect(AutoMLStrategy.bayesian.rawValue == "bayesian")
        #expect(AutoMLStrategy.hyperband.rawValue == "hyperband")
    }

    @Test("AutoML .bayesian and .hyperband score >= baseline .modelSelection on classification and regression")
    func autoMLBayesianAndHyperbandEndToEnd() async throws {
        // Classification
        let (clfX, clfY) = Self.nonlinearClassification(n: 90)
        let baseClf = AutoML(timeBudgetSeconds: 30, strategy: .modelSelection, taskType: .classification, nFolds: 3, seed: 42)
        _ = try await baseClf.fit(features: clfX, targets: clfY)
        let baseClfScore = try #require(await baseClf.bestScore)

        let bayesClf = AutoML(
            timeBudgetSeconds: 30,
            strategy: .bayesian,
            taskType: .classification,
            nFolds: 3,
            budget: SearchBudget(maxConcurrency: 2),
            searchIterations: 6,
            seed: UInt64(42)
        )
        _ = try await bayesClf.fit(features: clfX, targets: clfY)
        let bayesClfScore = try #require(await bayesClf.bestScore)
        #expect(bayesClfScore >= baseClfScore - 1e-12)
        #expect(await bayesClf.searchTerminationReason == .completed)

        let hbClf = AutoML(
            timeBudgetSeconds: 30,
            strategy: .hyperband,
            taskType: .classification,
            nFolds: 3,
            budget: SearchBudget(maxConcurrency: 2),
            seed: UInt64(42)
        )
        _ = try await hbClf.fit(features: clfX, targets: clfY)
        let hbClfScore = try #require(await hbClf.bestScore)
        #expect(hbClfScore >= baseClfScore - 1e-12)
        #expect(await hbClf.searchTerminationReason == .completed)

        // Regression
        let (regX, regY) = Self.nonlinearRegression(n: 90)
        let baseReg = AutoML(timeBudgetSeconds: 30, strategy: .modelSelection, taskType: .regression, nFolds: 3, seed: 42)
        _ = try await baseReg.fit(features: regX, targets: regY)
        let baseRegScore = try #require(await baseReg.bestScore)

        let bayesReg = AutoML(
            timeBudgetSeconds: 30,
            strategy: .bayesian,
            taskType: .regression,
            nFolds: 3,
            budget: SearchBudget(maxConcurrency: 2),
            searchIterations: 6,
            seed: UInt64(42)
        )
        _ = try await bayesReg.fit(features: regX, targets: regY)
        let bayesRegScore = try #require(await bayesReg.bestScore)
        #expect(bayesRegScore >= baseRegScore - 1e-12)

        let hbReg = AutoML(
            timeBudgetSeconds: 30,
            strategy: .hyperband,
            taskType: .regression,
            nFolds: 3,
            budget: SearchBudget(maxConcurrency: 2),
            seed: UInt64(42)
        )
        _ = try await hbReg.fit(features: regX, targets: regY)
        let hbRegScore = try #require(await hbReg.bestScore)
        #expect(hbRegScore >= baseRegScore - 1e-12)
    }

    @Test("AutoML .bayesian and .hyperband reproduce identically with fixed seed and support refit + Persistable")
    func autoMLAM2ReproducibilityAndPersistableRoundTrip() async throws {
        let (clfX, clfY) = Self.nonlinearClassification(n: 48)

        let bayesA = AutoML(
            timeBudgetSeconds: 30,
            strategy: .bayesian,
            taskType: .classification,
            nFolds: 3,
            budget: SearchBudget(maxTrials: 12, maxConcurrency: 2),
            searchIterations: 5,
            seed: UInt64(2026)
        )
        let bayesB = AutoML(
            timeBudgetSeconds: 30,
            strategy: .bayesian,
            taskType: .classification,
            nFolds: 3,
            budget: SearchBudget(maxTrials: 12, maxConcurrency: 2),
            searchIterations: 5,
            seed: UInt64(2026)
        )
        _ = try await bayesA.fit(features: clfX, targets: clfY)
        _ = try await bayesB.fit(features: clfX, targets: clfY)
        #expect(await bayesA.searchTerminationReason == .trialLimitReached)

        let lbBayesA = await bayesA.leaderboard
        let lbBayesB = await bayesB.leaderboard
        #expect(!lbBayesA.isEmpty)
        #expect(lbBayesA.map(\.displayName) == lbBayesB.map(\.displayName))
        #expect(lbBayesA.map(\.foldScores) == lbBayesB.map(\.foldScores))

        let hbA = AutoML(
            timeBudgetSeconds: 30,
            strategy: .hyperband,
            taskType: .classification,
            nFolds: 3,
            budget: SearchBudget(maxTrials: 16, maxConcurrency: 2),
            seed: UInt64(2026)
        )
        let hbB = AutoML(
            timeBudgetSeconds: 30,
            strategy: .hyperband,
            taskType: .classification,
            nFolds: 3,
            budget: SearchBudget(maxTrials: 16, maxConcurrency: 2),
            seed: UInt64(2026)
        )
        _ = try await hbA.fit(features: clfX, targets: clfY)
        _ = try await hbB.fit(features: clfX, targets: clfY)
        #expect(await hbA.searchTerminationReason == .trialLimitReached)

        let lbHBA = await hbA.leaderboard
        let lbHBB = await hbB.leaderboard
        #expect(!lbHBA.isEmpty)
        #expect(lbHBA.map(\.displayName) == lbHBB.map(\.displayName))
        #expect(lbHBA.map(\.foldScores) == lbHBB.map(\.foldScores))

        // refitBestModel + Persistable round-trip for both .bayesian and .hyperband
        let bayesFitted = try await bayesA.refitBestModel(features: clfX, targets: clfY)
        let query = Array(clfX.prefix(8))
        let bayesPreds = try await bayesFitted.predict(features: query)
        let bayesReloaded = try await Self.roundTripPersistable(bayesFitted)
        #expect(try await bayesReloaded.predict(features: query) == bayesPreds)

        let (regX, regY) = Self.nonlinearRegression(n: 48)
        let hbReg = AutoML(
            timeBudgetSeconds: 30,
            strategy: .hyperband,
            taskType: .regression,
            nFolds: 3,
            budget: SearchBudget(maxTrials: 16, maxConcurrency: 2),
            seed: UInt64(42)
        )
        _ = try await hbReg.fit(features: regX, targets: regY)
        let hbRegFitted = try await hbReg.refitBestModel(features: regX, targets: regY)
        let regQuery = Array(regX.prefix(8))
        let regPreds = try await hbRegFitted.predict(features: regQuery)
        let regReloaded = try await Self.roundTripPersistable(hbRegFitted)
        let regReloadedPreds = try await regReloaded.predict(features: regQuery)
        #expect(regPreds.count == 8)
        for (a, b) in zip(regPreds, regReloadedPreds) {
            #expect(abs(a - b) < 1e-12)
        }
    }
}
