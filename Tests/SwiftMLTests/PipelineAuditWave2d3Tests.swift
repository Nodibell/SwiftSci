import Foundation
import Testing
@testable import SwiftML

@Suite("EstimatorPipeline Wave 2d-3 Audit (PIPE-01)")
struct PipelineAuditWave2d3Tests {

    @Test("PIPE-01: Mutating transformers on a fitted or restored pipeline requires refit before predict")
    func mutatingTransformersInvalidatesFittedPipeline() async throws {
        let model = LinearRegression(weights: [2.0], bias: 1.0, device: .cpu)
        let restored = RegressionPipeline(
            transformers: [StandardScaler()],
            estimator: model,
            fittedFeatureNames: ["x"]
        )
        restored.transformers = []
        await #expect(throws: SwiftMLError.self) {
            _ = try await restored.predict(features: [[1.0]])
        }
    }

    @Test("PIPE-01: PipelineExecutionState.verifyGeneration detects concurrent mutation during fit")
    func verifyGenerationRejectsMidFitMutation() throws {
        let state = PipelineExecutionState(transformers: [])
        let (_, gen) = try state.beginFit()
        defer { state.endFit() }
        state.transformers = [StandardScaler()]
        #expect(throws: SwiftMLError.self) {
            try state.verifyGeneration(gen)
        }
    }
}
