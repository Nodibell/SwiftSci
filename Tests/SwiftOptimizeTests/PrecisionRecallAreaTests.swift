import Testing
@testable import SwiftOptimize

/// G-065: `prAUC` includes the area below the first threshold's recall, and `averagePrecision` is the step-wise AP.
/// Expected values come from scikit-learn 1.9.1: `average_precision_score(y, s)` and
/// `auc(recall, precision)` on `precision_recall_curve(y, s)`.
@Suite("Precision-recall and ROC areas (G-065, G-066)")
struct PrecisionRecallAreaTests {
    struct Case: Sendable, CustomTestStringConvertible {
        let name: String
        let yTrue: [Int]
        let yScore: [Double]
        let averagePrecision: Double
        let prAUC: Double
        var testDescription: String { name }
    }

    static let cases: [Case] = [
        Case(name: "G-065 example", yTrue: [1, 0, 1, 0], yScore: [0.9, 0.8, 0.7, 0.1],
             averagePrecision: 0.8333333333333333, prAUC: 0.7916666666666666),
        Case(name: "tied scores", yTrue: [1, 1, 0, 1, 0, 0, 1, 0], yScore: [0.8, 0.8, 0.8, 0.6, 0.6, 0.3, 0.2, 0.2],
             averagePrecision: 0.6083333333333334, prAUC: 0.7),
        Case(name: "perfect ranking", yTrue: [0, 0, 1, 1], yScore: [0.1, 0.2, 0.8, 0.9],
             averagePrecision: 1.0, prAUC: 1.0),
        Case(name: "worst ranking", yTrue: [1, 1, 0, 0], yScore: [0.1, 0.2, 0.8, 0.9],
             averagePrecision: 0.41666666666666663, prAUC: 0.29166666666666663),
        Case(name: "single threshold", yTrue: [1, 0, 1], yScore: [0.5, 0.5, 0.5],
             averagePrecision: 0.6666666666666666, prAUC: 0.8333333333333333),
        Case(name: "40 random samples",
             yTrue: [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0,
                     1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1],
             yScore: [0.22, 0.16, 0.61, 0.04, 0.04, 0.51, 0.47, 0.92, 0.63, 0.51, 0.5, 0.25, 0.01, 0.19, 0.69, 0.2,
                      0.37, 0.0, 0.83, 0.15, 0.27, 0.88, 0.51, 0.85, 0.64, 0.74, 0.09, 0.54, 0.51, 0.87, 0.36, 0.6,
                      0.06, 0.39, 0.32, 0.15, 0.82, 0.38, 0.98, 0.59],
             averagePrecision: 0.4589912012072021, prAUC: 0.440661979097392),
    ]

    @Test("averagePrecision matches scikit-learn average_precision_score", arguments: cases)
    func averagePrecisionMatchesReference(_ c: Case) {
        #expect(abs(Metrics.averagePrecision(yTrue: c.yTrue, yScore: c.yScore) - c.averagePrecision) < 1e-12)
    }

    @Test("prAUC matches scikit-learn auc(recall, precision)", arguments: cases)
    func prAUCMatchesReference(_ c: Case) {
        #expect(abs(Metrics.prAUC(yTrue: c.yTrue, yScore: c.yScore) - c.prAUC) < 1e-12)
    }

    /// G-066: labels other than 0 and 1 are negatives in both the false-positive count and the negative total.
    /// Reference: scikit-learn on `y == 1`.
    @Test("Labels other than 0 and 1 count as negatives")
    func nonBinaryLabelsAreNegatives() {
        let yTrue = [1, 2, 1, -1, 0, 2, 1, 0]
        let yScore = [0.9, 0.85, 0.7, 0.6, 0.55, 0.4, 0.3, 0.1]
        let roc = Metrics.rocCurve(yTrue: yTrue, yScore: yScore)
        #expect(roc.last?.fpr == 1.0 && roc.last?.tpr == 1.0)
        #expect(roc.allSatisfy { $0.fpr <= 1.0 })
        #expect(abs(Metrics.rocAUC(yTrue: yTrue, yScore: yScore) - 0.6666666666666666) < 1e-12)
        #expect(abs(Metrics.averagePrecision(yTrue: yTrue, yScore: yScore) - 0.6984126984126985) < 1e-12)
        #expect(abs(Metrics.prAUC(yTrue: yTrue, yScore: yScore) - 0.6547619047619047) < 1e-12)
        #expect(Metrics.rocAUC(yTrue: [1, 2, 2], yScore: [0.9, 0.2, 0.1]) == 1.0)
    }

    @Test("Degenerate inputs give 0")
    func degenerateInputs() {
        #expect(Metrics.averagePrecision(yTrue: [], yScore: []) == 0)
        #expect(Metrics.prAUC(yTrue: [], yScore: []) == 0)
        #expect(Metrics.averagePrecision(yTrue: [0, 0], yScore: [0.3, 0.7]) == 0)
        #expect(Metrics.prAUC(yTrue: [0, 0], yScore: [0.3, 0.7]) == 0)
        #expect(Metrics.averagePrecision(yTrue: [1, 0], yScore: [0.3]) == 0)
        #expect(Metrics.prAUC(yTrue: [1, 0], yScore: [0.3]) == 0)
    }
}
