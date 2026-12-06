import Testing
import Foundation
@testable import SwiftVision

@Suite("NeuralObjectDetector class filtering (G-055)")
struct DetectorFilteringTests {
    private func box(_ label: String) -> BoundingBox {
        BoundingBox(xMin: 0, yMin: 0, xMax: 1, yMax: 1, confidence: 0.9, classLabel: label)
    }

    @Test("targetClasses: nil keeps all, a set keeps exact matches, an empty set keeps none")
    func filtering() {
        let boxes = [box("car"), box("person"), box("Car"), box("car")]
        #expect(NeuralObjectDetector.filter(boxes, to: nil) == boxes)
        #expect(NeuralObjectDetector.filter(boxes, to: ["car"]).map(\.classLabel) == ["car", "car"])
        #expect(NeuralObjectDetector.filter(boxes, to: []).isEmpty)
    }

    @Test("Filtered evaluation drops off-domain false positives on background images")
    func filteredEvaluationMetrics() throws {
        // Unfiltered: a `person` box on a `car` dataset is a prediction-only false positive.
        let gt = [[box("car")], []]
        let preds = [[box("car")], [box("person")]]
        let raw = try ObjectDetectionEvaluator.evaluate(predictions: preds, groundTruths: gt)
        #expect(raw.precision == 0.5)
        let filtered = preds.map { NeuralObjectDetector.filter($0, to: ["car"]) }
        let clean = try ObjectDetectionEvaluator.evaluate(predictions: filtered, groundTruths: gt)
        #expect(clean.precision == 1.0 && clean.map50 == 1.0 && clean.predictionOnlyClasses.isEmpty)
    }
}
