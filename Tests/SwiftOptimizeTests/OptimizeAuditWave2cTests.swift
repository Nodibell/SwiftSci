import Foundation
import Testing
@testable import SwiftOptimize

@Suite("SwiftOptimize Wave 2c Audit (OPT-01, OPT-02)")
struct OptimizeAuditWave2cTests {

    @Test("OPT-01: gridSearch bounds grid generation to budget.maxTrials on >10M combination space")
    func gridSearchRespectsMaxTrialsWithoutFullMaterialization() async throws {
        // 100 * 100 * 100 * 20 = 20,000,000 combinations
        let hugeSpace = ParameterSpace([
            ("a", .int(lower: 0, upper: 99, step: 1)),
            ("b", .int(lower: 0, upper: 99, step: 1)),
            ("c", .int(lower: 0, upper: 99, step: 1)),
            ("d", .int(lower: 0, upper: 19, step: 1))
        ])
        let budget = SearchBudget(maxTrials: 10, maxConcurrency: 2, respectComputeConditions: false)
        let result = try await HyperparameterSearch.gridSearch(
            space: hugeSpace,
            budget: budget
        ) { point in
            let a = Double(point.int("a") ?? 0)
            let d = Double(point.int("d") ?? 0)
            return [a + d]
        }

        #expect(result.trials.count == 10)
        #expect(result.terminationReason == .trialLimitReached)
        #expect(result.bestScore.isFinite)
        #expect(result.bestPoint.int("a") == 0)
    }

    @Test("OPT-02: ParameterDimension.int samples full Int.min...Int.max range without overflow")
    func intRangeFullSpanSamplingNoOverflow() throws {
        let space = ParameterSpace([
            ("wide", .int(lower: Int.min, upper: Int.max, step: 1)),
            ("wideStep", .int(lower: Int.min, upper: Int.max, step: 7))
        ])
        try space.validate()
        let samples = try space.samplePoints(count: 64, seed: 42)
        #expect(samples.count == 64)
        for sample in samples {
            #expect(sample.int("wide") != nil)
            #expect(sample.int("wideStep") != nil)
        }
    }

    @Test("OPT-02: ParameterDimension.double rejects non-finite span (upper - lower)")
    func doubleRangeNonFiniteSpanRejected() {
        let space = ParameterSpace([
            ("huge", .double(lower: -Double.greatestFiniteMagnitude, upper: Double.greatestFiniteMagnitude, gridPoints: 3))
        ])
        #expect(throws: ValidationError.self) {
            try space.validate()
        }
    }
}
