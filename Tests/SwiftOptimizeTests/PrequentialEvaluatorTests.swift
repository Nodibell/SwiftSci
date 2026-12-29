import Testing
@testable import SwiftOptimize
import SwiftDataFrame

@Suite("PrequentialEvaluatorTests")
struct PrequentialEvaluatorTests {
    @Test("Regression cumulative and sliding-window metrics match exact MSE and MAE")
    func regressionMetrics() throws {
        var mse = try PrequentialEvaluator(windowSize: 2, regressionLoss: .squaredError)
        _ = try mse.recordRegression(predicted: 10.0, actual: 10.0) // loss 0
        _ = try mse.recordRegression(predicted: 2.0, actual: 0.0)   // loss 4
        let snap = try mse.recordRegression(predicted: 3.0, actual: 0.0) // loss 9
        #expect(snap.observationCount == 3)
        #expect(abs(snap.cumulativeLoss - 13.0) <= 1e-12)
        #expect(abs(snap.meanLoss - (13.0 / 3.0)) <= 1e-12)
        #expect(abs(snap.windowMeanLoss - 6.5) <= 1e-12)
        #expect(snap.accuracy == nil)
        #expect(snap.windowKappa == nil)

        var mae = try PrequentialEvaluator(windowSize: 2, regressionLoss: .absoluteError)
        _ = try mae.recordRegression(predicted: 1.0, actual: 4.0) // 3
        let m2 = try mae.recordRegression(predicted: 5.0, actual: 4.0) // 1
        #expect(abs(m2.meanLoss - 2.0) <= 1e-12)
    }

    @Test("Classification accuracy and Cohen's Kappa match exact formulas")
    func classificationMetricsAndKappa() throws {
        var eval = try PrequentialEvaluator(windowSize: 4)
        // Pairs: (1,1), (1,1), (0,0), (0,1) -> p_o = 3/4, p_pred={1:0.5, 0:0.5}, p_act={1:0.75, 0:0.25}
        // p_e = 0.5*0.75 + 0.5*0.25 = 0.5, kappa = (0.75 - 0.5) / (1 - 0.5) = 0.5
        _ = try eval.recordClassification(predicted: 1, actual: 1)
        _ = try eval.recordClassification(predicted: 1, actual: 1)
        _ = try eval.recordClassification(predicted: 0, actual: 0)
        let snap = try eval.recordClassification(predicted: 0, actual: 1)
        #expect(snap.observationCount == 4)
        #expect(abs((snap.accuracy ?? -1) - 0.75) <= 1e-12)
        #expect(abs((snap.windowKappa ?? -1) - 0.5) <= 1e-12)

        // Degenerate single-class perfect agreement -> kappa = 1.0
        var deg = try PrequentialEvaluator(windowSize: 3)
        _ = try deg.recordClassification(predicted: 1, actual: 1)
        let dSnap = try deg.recordClassification(predicted: 1, actual: 1)
        #expect(dSnap.windowKappa == 1.0)
    }

    @Test("Rejects invalid parameters, non-finite inputs, and mode mixing; reset unlocks mode")
    func validationAndReset() throws {
        #expect(throws: SwiftMLError.self) {
            _ = try PrequentialEvaluator(windowSize: 0)
        }
        var eval = try PrequentialEvaluator(windowSize: 5)
        #expect(throws: SwiftMLError.self) {
            _ = try eval.recordRegression(predicted: .nan, actual: 1.0)
        }
        #expect(eval.snapshot().observationCount == 0)

        _ = try eval.recordClassification(predicted: 1, actual: 0)
        #expect(throws: SwiftMLError.self) {
            _ = try eval.recordRegression(predicted: 1.0, actual: 1.0)
        }
        eval.reset()
        #expect(eval.snapshot().observationCount == 0)
        let regSnap = try eval.recordRegression(predicted: 2.0, actual: 1.0)
        #expect(regSnap.observationCount == 1)
        #expect(regSnap.meanLoss == 1.0)
    }
}
