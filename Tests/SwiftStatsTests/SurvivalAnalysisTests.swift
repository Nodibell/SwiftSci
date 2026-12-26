import XCTest
@testable import SwiftStats

final class SurvivalAnalysisTests: XCTestCase {
    
    func testKaplanMeierEstimation() {
        let durations = [5.0, 10.0, 15.0, 20.0, 25.0]
        let events = [1, 0, 1, 1, 0]
        
        let km = KaplanMeier(durations: durations, events: events)
        XCTAssertEqual(km.timeline.count, 5)
        
        let initialProb = km.predictSurvivalProbability(at: 0.0)
        XCTAssertEqual(initialProb, 1.0, accuracy: 1e-5)
        
        let probAt5 = km.predictSurvivalProbability(at: 5.0)
        XCTAssertEqual(probAt5, 0.8, accuracy: 1e-3)
        
        let probAt30 = km.predictSurvivalProbability(at: 30.0)
        XCTAssertGreaterThan(probAt30, 0.0)
        XCTAssertLessThanOrEqual(probAt30, 1.0)
    }
    
    func testCoxProportionalHazardsFitting() {
        let features = [
            [1.0, 0.5],
            [2.0, 1.0],
            [0.5, 0.2],
            [3.0, 1.5]
        ]
        let durations = [10.0, 20.0, 5.0, 30.0]
        let events = [1, 1, 1, 1]
        
        var cox = CoxProportionalHazards()
        XCTAssertFalse(cox.isFitted)
        
        cox.fit(features: features, durations: durations, events: events, maxIterations: 20, lr: 0.05)
        XCTAssertTrue(cox.isFitted)
        XCTAssertEqual(cox.coefficients.count, 2)
        
        let hazard = cox.predictPartialHazard(features: [1.0, 0.5])
        XCTAssertGreaterThan(hazard, 0.0)
    }

    func testCoxProportionalHazardsValueSemantics() {
        var original = CoxProportionalHazards()
        original.fit(features: [[0.1], [1.8]], durations: [10.0, 1.0], events: [1, 1], maxIterations: 20, lr: 0.05)
        let originalCoeffs = original.coefficients

        var copy = original
        copy.fit(features: [[1.8], [0.1]], durations: [10.0, 1.0], events: [1, 1], maxIterations: 20, lr: 0.05)

        XCTAssertEqual(original.coefficients, originalCoeffs)
        XCTAssertNotEqual(copy.coefficients, originalCoeffs)

        let unfitted = CoxProportionalHazards()
        var fittedCopy = unfitted
        fittedCopy.fit(features: [[0.1], [1.8]], durations: [10.0, 1.0], events: [1, 1], maxIterations: 20, lr: 0.05)
        XCTAssertFalse(unfitted.isFitted)
        XCTAssertTrue(fittedCopy.isFitted)
    }
}
