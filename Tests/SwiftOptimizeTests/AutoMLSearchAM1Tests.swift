import Foundation
import SwiftML
import Testing
@testable import SwiftOptimize

@Suite("AutoML AM1 — ParameterSpace, SearchBudget, HyperparameterSearch & AutoML")
struct AutoMLSearchAM1Tests {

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
            .appendingPathComponent("automl-am1-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: url) }
        try await model.save(to: url)
        return try await M.load(from: url)
    }

    // MARK: - ParameterSpace & ParameterPoint

    @Test("ParameterValue accessors and ParameterPoint typed getters")
    func parameterValueAndPoint() {
        let point = ParameterPoint(values: [
            "depth": .int(6),
            "lr": .double(0.05),
            "criterion": .string("entropy"),
            "warmStart": .bool(true)
        ])

        #expect(point.int("depth") == 6)
        #expect(point.double("depth") == nil)
        #expect(point.double("lr") == 0.05)
        #expect(point.string("criterion") == "entropy")
        #expect(point.bool("warmStart") == true)
        #expect(point["missing"] == nil)
        #expect(ParameterValue.bool(false).description == "false")
        #expect(point.description.contains("criterion: entropy"))
    }

    @Test("ParameterSpace validation catches invalid bounds, steps, log bounds, gridPoints, and categories")
    func parameterSpaceValidation() {
        let invalidSpaces: [ParameterSpace] = [
            ParameterSpace([("a", .int(lower: 5, upper: 2, step: 1))]),
            ParameterSpace([("a", .int(lower: 1, upper: 5, step: 0))]),
            ParameterSpace([("a", .double(lower: 2.0, upper: 1.0, gridPoints: 3))]),
            ParameterSpace([("a", .double(lower: 0.0, upper: 1.0, gridPoints: 1))]),
            ParameterSpace([("a", .double(lower: .nan, upper: 1.0, gridPoints: 3))]),
            ParameterSpace([("a", .logDouble(lower: 0.0, upper: 1.0, gridPoints: 3))]),
            ParameterSpace([("a", .logDouble(lower: -0.1, upper: 1.0, gridPoints: 3))]),
            ParameterSpace([("a", .logDouble(lower: 1.0, upper: 0.5, gridPoints: 3))]),
            ParameterSpace([("a", .logDouble(lower: 0.1, upper: 1.0, gridPoints: 1))]),
            ParameterSpace([("a", .categorical([]))]),
            ParameterSpace([("", .int(lower: 1, upper: 2, step: 1))]),
            ParameterSpace([("dup", .int(lower: 1, upper: 2)), ("dup", .int(lower: 3, upper: 4))])
        ]

        for space in invalidSpaces {
            #expect(throws: ValidationError.self) {
                try space.validate()
            }
        }
    }

    @Test("ParameterSpace gridPoints produces deterministic lexicographic Cartesian product")
    func deterministicGridPoints() throws {
        let spaceOrdered = ParameterSpace([
            ("depth", .int(lower: 2, upper: 6, step: 2)),
            ("lr", .logDouble(lower: 0.01, upper: 1.0, gridPoints: 3)),
            ("criterion", .categorical([.string("gini"), .string("entropy")]))
        ])

        let grid = try spaceOrdered.gridPoints()
        #expect(grid.count == 3 * 3 * 2)
        #expect(grid[0].int("depth") == 2)
        #expect(grid[0].double("lr") == 0.01)
        #expect(grid[0].string("criterion") == "gini")
        #expect(grid[1].string("criterion") == "entropy")
        #expect(abs((grid[2].double("lr") ?? 0) - 0.1) < 1e-12)
        #expect(grid.last?.int("depth") == 6)
        #expect(grid.last?.double("lr") == 1.0)
        #expect(grid.last?.string("criterion") == "entropy")

        let limited = try spaceOrdered.gridPoints(limit: 5)
        #expect(limited == Array(grid.prefix(5)))

        let fromDictA = ParameterSpace([
            "b": .int(lower: 1, upper: 2),
            "a": .categorical([.string("x"), .string("y")])
        ])
        let fromDictB = ParameterSpace([
            "a": .categorical([.string("x"), .string("y")]),
            "b": .int(lower: 1, upper: 2)
        ])
        #expect(try fromDictA.gridPoints() == fromDictB.gridPoints())
    }

    @Test("ParameterSpace samplePoints is deterministic by seed and log-uniform for logDouble")
    func deterministicSamplePointsAndLogUniform() throws {
        let space = ParameterSpace([
            ("lr", .logDouble(lower: 1e-4, upper: 1.0, gridPoints: 5)),
            ("depth", .int(lower: 1, upper: 10, step: 1)),
            ("mode", .categorical([.string("fast"), .string("accurate")]))
        ])

        let runA = try space.samplePoints(count: 200, seed: 2026)
        let runB = try space.samplePoints(count: 200, seed: 2026)
        let runC = try space.samplePoints(count: 200, seed: 9999)

        #expect(runA == runB)
        #expect(runA != runC)
        #expect(runA.count == 200)

        // Geometric midpoint of [1e-4, 1.0] is 1e-2; log-uniform places ~50% below 1e-2
        // (linear uniform would place only ~1% below 1e-2).
        let belowMidpoint = runA.filter { ($0.double("lr") ?? 1.0) < 1e-2 }.count
        #expect(belowMidpoint > 70 && belowMidpoint < 130)
        for point in runA {
            let lr = try #require(point.double("lr"))
            let depth = try #require(point.int("depth"))
            #expect(lr >= 1e-4 && lr <= 1.0)
            #expect(depth >= 1 && depth <= 10)
        }
    }

    // MARK: - SearchBudget

    @Test("SearchBudget respects thermal state and Low Power Mode")
    func searchBudgetComputeConditions() {
        let aware = SearchBudget(maxConcurrency: 4, respectComputeConditions: true)
        #expect(aware.effectiveConcurrency(thermalState: .nominal, isLowPowerModeEnabled: false) == 4)
        #expect(aware.effectiveConcurrency(thermalState: .fair, isLowPowerModeEnabled: false) == 4)
        #expect(aware.effectiveConcurrency(thermalState: .serious, isLowPowerModeEnabled: false) == 1)
        #expect(aware.effectiveConcurrency(thermalState: .critical, isLowPowerModeEnabled: false) == 1)
        #expect(aware.effectiveConcurrency(thermalState: .nominal, isLowPowerModeEnabled: true) == 1)

        let unaware = SearchBudget(maxConcurrency: 4, respectComputeConditions: false)
        #expect(unaware.effectiveConcurrency(thermalState: .critical, isLowPowerModeEnabled: true) == 4)
    }

    // MARK: - HyperparameterSearch

    @Test("HyperparameterSearch gridSearch and randomSearch find known optimum and break ties deterministically")
    func genericGridAndRandomSearch() async throws {
        let space = ParameterSpace([
            ("x", .int(lower: 0, upper: 4, step: 1)),
            ("y", .double(lower: 0.0, upper: 4.0, gridPoints: 5))
        ])

        let gridResult = try await HyperparameterSearch.gridSearch(
            space: space,
            budget: SearchBudget(maxConcurrency: 3)
        ) { point in
            let x = Double(point.int("x") ?? 0)
            let y = point.double("y") ?? 0
            let loss = (x - 3.0) * (x - 3.0) + (y - 2.0) * (y - 2.0)
            return [-loss, -loss - 0.1]
        }

        #expect(gridResult.terminationReason == .completed)
        #expect(gridResult.trials.count == 25)
        #expect(gridResult.bestPoint.int("x") == 3)
        #expect(gridResult.bestPoint.double("y") == 2.0)
        #expect(abs(gridResult.bestScore - (-0.05)) < 1e-12)

        // Deterministic tie-breaking on trialIndex even under concurrency
        let tieResult = try await HyperparameterSearch.gridSearch(
            space: space,
            budget: SearchBudget(maxConcurrency: 4)
        ) { _ in [1.0, 1.0] }
        #expect(tieResult.trials.map(\.trialIndex) == Array(0..<25))
        #expect(tieResult.bestPoint == tieResult.trials[0].point)

        // Random search seed parity
        let rand1 = try await HyperparameterSearch.randomSearch(
            space: space,
            iterations: 12,
            seed: 77,
            budget: SearchBudget(maxConcurrency: 2)
        ) { point in
            let x = Double(point.int("x") ?? 0)
            let y = point.double("y") ?? 0
            return [-((x - 3.0) * (x - 3.0) + (y - 2.0) * (y - 2.0))]
        }
        let rand2 = try await HyperparameterSearch.randomSearch(
            space: space,
            iterations: 12,
            seed: 77,
            budget: SearchBudget(maxConcurrency: 2)
        ) { point in
            let x = Double(point.int("x") ?? 0)
            let y = point.double("y") ?? 0
            return [-((x - 3.0) * (x - 3.0) + (y - 2.0) * (y - 2.0))]
        }
        #expect(rand1.bestPoint == rand2.bestPoint)
        #expect(rand1.trials.map(\.point) == rand2.trials.map(\.point))
        #expect(rand1.trials.map(\.meanScore) == rand2.trials.map(\.meanScore))
    }

    @Test("HyperparameterSearch enforces maxTrials and maxDuration budgets")
    func budgetLimitsEnforcement() async throws {
        let space = ParameterSpace([
            ("a", .int(lower: 1, upper: 20, step: 1))
        ])

        let trialLimited = try await HyperparameterSearch.gridSearch(
            space: space,
            budget: SearchBudget(maxTrials: 5, maxConcurrency: 2)
        ) { point in
            [Double(point.int("a") ?? 0)]
        }
        #expect(trialLimited.trials.count == 5)
        #expect(trialLimited.terminationReason == .trialLimitReached)

        let timeLimited = try await HyperparameterSearch.randomSearch(
            space: space,
            iterations: 50,
            seed: 42,
            budget: SearchBudget(maxDuration: .milliseconds(35), maxConcurrency: 1)
        ) { point in
            try await Task.sleep(for: .milliseconds(25))
            return [Double(point.int("a") ?? 0)]
        }
        #expect(timeLimited.trials.count >= 1 && timeLimited.trials.count < 50)
        #expect(timeLimited.terminationReason == .timeLimitReached)
    }

    @Test("HyperparameterSearch cooperative cancellation returns partial best or throws before first trial")
    func cooperativeCancellation() async throws {
        let space = ParameterSpace([
            ("x", .int(lower: 1, upper: 20, step: 1))
        ])

        // Cancelled before start -> throws CancellationError
        let preCancelled = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await HyperparameterSearch.gridSearch(
                space: space,
                budget: SearchBudget(maxConcurrency: 1)
            ) { point in
                [Double(point.int("x") ?? 0)]
            }
        }
        await #expect(throws: CancellationError.self) {
            _ = try await preCancelled.value
        }

        // Cancelled after trial 0 completes -> stops within 1 trial and returns best so far with .cancelled
        actor TrialGate {
            var count = 0
            private var firstDoneContinuation: CheckedContinuation<Void, Never>?

            func markTrialCompleted() {
                count += 1
                if count == 1, let cont = firstDoneContinuation {
                    firstDoneContinuation = nil
                    cont.resume()
                }
            }

            func waitForFirstTrial() async {
                if count >= 1 { return }
                await withCheckedContinuation { cont in
                    if count >= 1 {
                        cont.resume()
                    } else {
                        firstDoneContinuation = cont
                    }
                }
            }
        }
        let gate = TrialGate()
        let midSearchTask = Task {
            try await HyperparameterSearch.gridSearch(
                space: space,
                budget: SearchBudget(maxConcurrency: 1)
            ) { point in
                let x = point.int("x") ?? 0
                if x > 1 {
                    try await Task.sleep(for: .milliseconds(30))
                }
                await gate.markTrialCompleted()
                return [Double(x)]
            }
        }
        await gate.waitForFirstTrial()
        midSearchTask.cancel()
        let partial = try await midSearchTask.value
        #expect(partial.terminationReason == .cancelled)
        #expect(partial.trials.count >= 1 && partial.trials.count <= 2)
        #expect(partial.bestScore >= 1.0)
    }

    // MARK: - AutoML Integration (Acceptance Criteria 1-3)

    @Test("Acceptance 1: AutoML randomSearch and gridSearch score >= baseline modelSelection on classification and regression")
    func tunedBeatsOrMatchesBaseline() async throws {
        // Classification
        let (clfX, clfY) = Self.nonlinearClassification(n: 90)
        let baseClf = AutoML(timeBudgetSeconds: 30, strategy: .modelSelection, taskType: .classification, nFolds: 3, seed: 42)
        _ = try await baseClf.fit(features: clfX, targets: clfY)
        let baseClfScore = try #require(await baseClf.bestScore)

        let randClf = AutoML(
            timeBudgetSeconds: 30,
            strategy: .randomSearch,
            taskType: .classification,
            nFolds: 3,
            budget: SearchBudget(maxConcurrency: 2),
            searchIterations: 6,
            seed: UInt64(42)
        )
        _ = try await randClf.fit(features: clfX, targets: clfY)
        let randClfScore = try #require(await randClf.bestScore)
        #expect(randClfScore >= baseClfScore - 1e-12)
        #expect(await randClf.searchTerminationReason == .completed)

        let gridClf = AutoML(
            timeBudgetSeconds: 30,
            strategy: .gridSearch,
            taskType: .classification,
            nFolds: 3,
            seed: 42,
            budget: SearchBudget(maxTrials: 16, maxConcurrency: 2)
        )
        _ = try await gridClf.fit(features: clfX, targets: clfY)
        let gridClfScore = try #require(await gridClf.bestScore)
        #expect(gridClfScore >= baseClfScore - 1e-12)
        #expect(await gridClf.leaderboard.count == 16)
        #expect(await gridClf.searchTerminationReason == .trialLimitReached)

        // Regression
        let (regX, regY) = Self.nonlinearRegression(n: 90)
        let baseReg = AutoML(timeBudgetSeconds: 30, strategy: .modelSelection, taskType: .regression, nFolds: 3, seed: 42)
        _ = try await baseReg.fit(features: regX, targets: regY)
        let baseRegScore = try #require(await baseReg.bestScore)

        let randReg = AutoML(
            timeBudgetSeconds: 30,
            strategy: .randomSearch,
            taskType: .regression,
            nFolds: 3,
            budget: SearchBudget(maxConcurrency: 2),
            searchIterations: 6,
            seed: UInt64(42)
        )
        _ = try await randReg.fit(features: regX, targets: regY)
        let randRegScore = try #require(await randReg.bestScore)
        #expect(randRegScore >= baseRegScore - 1e-12)

        let gridReg = AutoML(
            timeBudgetSeconds: 30,
            strategy: .gridSearch,
            taskType: .regression,
            nFolds: 3,
            seed: 42,
            budget: SearchBudget(maxTrials: 16, maxConcurrency: 2)
        )
        _ = try await gridReg.fit(features: regX, targets: regY)
        let gridRegScore = try #require(await gridReg.bestScore)
        #expect(gridRegScore >= baseRegScore - 1e-12)
    }

    @Test("Acceptance 2: Fixed seed reproduces identical AutoML randomSearch and gridSearch leaderboards")
    func autoMLSeedReproducibility() async throws {
        let (clfX, clfY) = Self.nonlinearClassification(n: 48)

        let a = AutoML(
            timeBudgetSeconds: 30,
            strategy: .randomSearch,
            taskType: .classification,
            nFolds: 3,
            budget: SearchBudget(maxTrials: 12, maxConcurrency: 3),
            searchIterations: 5,
            seed: UInt64(1337)
        )
        let b = AutoML(
            timeBudgetSeconds: 30,
            strategy: .randomSearch,
            taskType: .classification,
            nFolds: 3,
            budget: SearchBudget(maxTrials: 12, maxConcurrency: 3),
            searchIterations: 5,
            seed: UInt64(1337)
        )

        _ = try await a.fit(features: clfX, targets: clfY)
        _ = try await b.fit(features: clfX, targets: clfY)

        let la = await a.leaderboard
        let lb = await b.leaderboard
        #expect(!la.isEmpty)
        #expect(la.map(\.displayName) == lb.map(\.displayName))
        #expect(la.map(\.foldScores) == lb.map(\.foldScores))
        #expect(la.map(\.meanScore) == lb.map(\.meanScore))
    }

    @Test("Acceptance 3: refitBestModel predicts accurately and round-trips through Persistable")
    func refitAndPersistableRoundTrip() async throws {
        // Classification
        let (clfX, clfY) = Self.nonlinearClassification(n: 48)
        let clfAutoML = AutoML(
            timeBudgetSeconds: 30,
            strategy: .randomSearch,
            taskType: .classification,
            nFolds: 3,
            budget: SearchBudget(maxTrials: 8, maxConcurrency: 2),
            searchIterations: 4,
            seed: UInt64(42)
        )
        _ = try await clfAutoML.fit(features: clfX, targets: clfY)
        let clfFitted = try await clfAutoML.refitBestModel(features: clfX, targets: clfY)
        let clfQuery = Array(clfX.prefix(8))
        let clfPreds = try await clfFitted.predict(features: clfQuery)
        let clfViaActor = try await clfAutoML.predict(features: clfQuery)
        #expect(clfPreds == clfViaActor)

        let clfCorrect = zip(clfPreds, clfY.prefix(8)).filter { $0 == $1 }.count
        #expect(clfCorrect >= 6)

        let clfReloaded = try await Self.roundTripPersistable(clfFitted)
        #expect(try await clfReloaded.predict(features: clfQuery) == clfPreds)

        // Regression
        let (regX, regY) = Self.nonlinearRegression(n: 48)
        let regAutoML = AutoML(
            timeBudgetSeconds: 30,
            strategy: .randomSearch,
            taskType: .regression,
            nFolds: 3,
            budget: SearchBudget(maxTrials: 8, maxConcurrency: 2),
            searchIterations: 4,
            seed: UInt64(42)
        )
        _ = try await regAutoML.fit(features: regX, targets: regY)
        let regFitted = try await regAutoML.refitBestModel(features: regX, targets: regY)
        let regQuery = Array(regX.prefix(8))
        let regPreds = try await regFitted.predict(features: regQuery)
        let regReloaded = try await Self.roundTripPersistable(regFitted)
        let regReloadedPreds = try await regReloaded.predict(features: regQuery)
        #expect(regPreds.count == 8)
        for (a, b) in zip(regPreds, regReloadedPreds) {
            #expect(abs(a - b) < 1e-12)
        }
    }

    @Test("AutoMLStrategy exposes extensible gridSearch and randomSearch static members")
    func strategyMembers() {
        let strategies: [AutoMLStrategy] = [.modelSelection, .gridSearch, .randomSearch]
        #expect(Set(strategies).count == 3)
        #expect(AutoMLStrategy.gridSearch.rawValue == "gridSearch")
        #expect(AutoMLStrategy.randomSearch.rawValue == "randomSearch")
    }
}
