import Foundation
import Testing
@testable import SwiftOptimize
import SwiftDataFrame
import SwiftML

@Suite("OnlineAdaptivePipelineTests")
struct OnlineAdaptivePipelineTests {
    @Test("End-to-end composition: DriftAwareLearner<RecursiveLeastSquares, ADWINDetector> + PrequentialEvaluator")
    func endToEndAdaptivePipeline() throws {
        var learner = DriftAwareLearner(
            initialModel: try RecursiveLeastSquares(forgettingFactor: 0.96),
            detector: try ADWINDetector(delta: 0.01, maxBuckets: 5, clock: 10, minWindowLength: 10, minSubWindowLength: 5),
            policy: .resetOnDrift,
            makeFreshModel: { try! RecursiveLeastSquares(forgettingFactor: 0.96) }
        )
        var evaluator = try PrequentialEvaluator(windowSize: 40, regressionLoss: .absoluteError)
        for i in 0..<180 {
            let x = Double(i % 7) + 1.0
            let y = i < 90 ? 2.0 * x + 1.0 : -2.0 * x + 10.0
            let obs = OnlineRegressionObservation(features: [x], target: y)
            let pred = learner.model.observationCount > 0 ? (try learner.model.predict([x])) : 0.0
            _ = try evaluator.recordRegression(predicted: pred, actual: y)
            _ = try learner.update(obs) { model, sample in
                guard model.observationCount > 0 else { return 0.0 }
                return abs((try model.predict(sample.features)) - sample.target)
            }
        }
        #expect(evaluator.snapshot().observationCount == 180)
        #expect(learner.driftCount >= 1)
    }
}
