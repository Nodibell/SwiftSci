import Testing
@testable import SwiftOptimize

/// 3.16: multiclass one-vs-rest ROC / PR metrics. Expected values from scikit-learn 1.9.1:
/// `roc_auc_score` / `average_precision_score` on `label_binarize(y, classes=classes)` with each `average`.
@Suite("Multiclass one-vs-rest ROC and PR")
struct MulticlassCurveMetricsTests {
    struct Case: Sendable, CustomTestStringConvertible {
        let name: String
        let yTrue: [Int]
        let probabilities: [[Double]]
        let classes: [Int]
        let rocPerClass: [Double]
        let apPerClass: [Double]
        let roc: [MulticlassAveraging: Double]
        let ap: [MulticlassAveraging: Double]
        var testDescription: String { name }
    }

    static let cases: [Case] = [
        Case(name: "three", yTrue: [0, 0, 2, 1, 1, 1, 2, 0, 1, 0, 1, 2, 1, 0, 1, 0, 2, 2, 2, 1, 2, 1, 0, 1, 1, 1, 2, 0, 2, 0],
             probabilities: [
            [0.475, 0.174, 0.351],
            [0.635, 0.206, 0.159],
            [0.219, 0.23, 0.552],
            [0.158, 0.693, 0.149],
            [0.177, 0.817, 0.005],
            [0.184, 0.692, 0.123],
            [0.56, 0.089, 0.351],
            [0.713, 0.08, 0.207],
            [0.196, 0.364, 0.44],
            [0.401, 0.346, 0.253],
            [0.604, 0.396, 0.001],
            [0.35, 0.298, 0.353],
            [0.003, 0.34, 0.657],
            [0.52, 0.382, 0.097],
            [0.113, 0.322, 0.565],
            [0.471, 0.152, 0.376],
            [0.045, 0.152, 0.803],
            [0.261, 0.013, 0.727],
            [0.629, 0.013, 0.359],
            [0.039, 0.681, 0.28],
            [0.635, 0.033, 0.332],
            [0.268, 0.452, 0.28],
            [0.446, 0.452, 0.102],
            [0.664, 0.302, 0.034],
            [0.275, 0.308, 0.417],
            [0.166, 0.639, 0.196],
            [0.181, 0.067, 0.752],
            [0.472, 0.393, 0.135],
            [0.297, 0.135, 0.568],
            [0.753, 0.012, 0.235]],
             classes: [0, 1, 2],
             rocPerClass: [0.8333333333333333, 0.9050925925925927, 0.8703703703703703], apPerClass: [0.6590526757193425, 0.8624451936951938, 0.7571669071669074],
             roc: [.macro: 0.8695987654320988, .weighted: 0.8731481481481481, .micro: 0.8819444444444445],
             ap: [.macro: 0.7595549255271479, .weighted: 0.7698439523439525, .micro: 0.7734856314004921]),
        Case(name: "labels1379", yTrue: [7, 1, 7, 9, 1, 1, 9, 1, 9, 3, 9, 1, 7, 9, 3, 7, 1, 1, 1, 3, 7, 1, 1, 7, 3, 1, 1, 1, 7, 1, 9, 7, 3, 7, 1, 3, 3, 7, 1, 3],
             probabilities: [
            [0.044, 0.028, 0.742, 0.187],
            [0.25, 0.026, 0.042, 0.682],
            [0.494, 0.195, 0.253, 0.058],
            [0.419, 0.156, 0.156, 0.269],
            [0.515, 0.149, 0.289, 0.046],
            [0.319, 0.526, 0.105, 0.05],
            [0.23, 0.023, 0.103, 0.644],
            [0.432, 0.031, 0.428, 0.109],
            [0.302, 0.053, 0.162, 0.482],
            [0.397, 0.322, 0.07, 0.212],
            [0.44, 0.012, 0.059, 0.489],
            [0.267, 0.375, 0.144, 0.214],
            [0.145, 0.057, 0.68, 0.119],
            [0.165, 0.024, 0.475, 0.336],
            [0.008, 0.541, 0.241, 0.21],
            [0.102, 0.322, 0.389, 0.186],
            [0.26, 0.185, 0.192, 0.363],
            [0.595, 0.164, 0.158, 0.082],
            [0.408, 0.3, 0.027, 0.265],
            [0.15, 0.324, 0.492, 0.034],
            [0.34, 0.149, 0.413, 0.097],
            [0.286, 0.226, 0.333, 0.155],
            [0.244, 0.032, 0.28, 0.445],
            [0.015, 0.327, 0.603, 0.055],
            [0.197, 0.334, 0.166, 0.303],
            [0.277, 0.034, 0.614, 0.074],
            [0.286, 0.225, 0.088, 0.402],
            [0.259, 0.043, 0.198, 0.499],
            [0.071, 0.027, 0.53, 0.372],
            [0.842, 0.113, 0.003, 0.043],
            [0.063, 0.185, 0.209, 0.543],
            [0.13, 0.562, 0.281, 0.026],
            [0.192, 0.333, 0.45, 0.025],
            [0.135, 0.45, 0.336, 0.079],
            [0.257, 0.362, 0.094, 0.287],
            [0.374, 0.576, 0.019, 0.03],
            [0.327, 0.315, 0.068, 0.29],
            [0.288, 0.162, 0.401, 0.149],
            [0.243, 0.536, 0.187, 0.034],
            [0.107, 0.611, 0.255, 0.026]],
             classes: [1, 3, 7, 9],
             rocPerClass: [0.734375, 0.861328125, 0.8733333333333333, 0.8970588235294118], apPerClass: [0.6441706689236639, 0.6290938228438229, 0.6882988283646179, 0.5479797979797979],
             roc: [.macro: 0.8415238204656862, .weighted: 0.8189077818627452, .micro: 0.8377083333333334],
             ap: [.macro: 0.6273857795279757, .weighted: 0.6377587089263542, .micro: 0.5917575109714441])
    ]

    @Test("Per-class and averaged scores match scikit-learn", arguments: cases)
    func matchesReference(_ c: Case) {
        let explicit = c.classes == Array(0..<c.classes.count) ? nil : c.classes
        let roc = Metrics.rocAUCPerClass(yTrue: c.yTrue, probabilities: c.probabilities, classes: explicit)
        let ap = Metrics.averagePrecisionPerClass(yTrue: c.yTrue, probabilities: c.probabilities, classes: explicit)
        #expect(roc.count == c.rocPerClass.count && ap.count == c.apPerClass.count)
        for (a, b) in zip(roc, c.rocPerClass) { #expect(abs(a - b) < 1e-12) }
        for (a, b) in zip(ap, c.apPerClass) { #expect(abs(a - b) < 1e-12) }
        for average in MulticlassAveraging.allCases {
            let r = Metrics.rocAUC(yTrue: c.yTrue, probabilities: c.probabilities, classes: explicit, average: average)
            let p = Metrics.averagePrecision(yTrue: c.yTrue, probabilities: c.probabilities, classes: explicit,
                                             average: average)
            #expect(abs(r - c.roc[average]!) < 1e-12, "ROC \(average)")
            #expect(abs(p - c.ap[average]!) < 1e-12, "AP \(average)")
        }
    }

    @Test("Per-class curves equal the binary curves of the binarized labels")
    func curvesMatchBinary() {
        let c = Self.cases[1]
        for j in c.classes.indices {
            let binary = c.yTrue.map { $0 == c.classes[j] ? 1 : 0 }
            let scores = c.probabilities.map { $0[j] }
            let roc = Metrics.rocCurve(yTrue: c.yTrue, probabilities: c.probabilities, classIndex: j, classes: c.classes)
            let expectedROC = Metrics.rocCurve(yTrue: binary, yScore: scores)
            #expect(roc.map(\.fpr) == expectedROC.map(\.fpr) && roc.map(\.tpr) == expectedROC.map(\.tpr))
            let pr = Metrics.prCurve(yTrue: c.yTrue, probabilities: c.probabilities, classIndex: j, classes: c.classes)
            let expectedPR = Metrics.prCurve(yTrue: binary, yScore: scores)
            #expect(pr.map(\.precision) == expectedPR.map(\.precision) && pr.map(\.recall) == expectedPR.map(\.recall))
        }
    }

    @Test("Malformed input and undefined classes")
    func edgeCases() {
        let p: [[Double]] = [[0.7, 0.2, 0.1], [0.2, 0.6, 0.2], [0.6, 0.3, 0.1], [0.1, 0.8, 0.1]]
        let y = [0, 1, 0, 1]                        // class 2 never occurs
        let roc = Metrics.rocAUCPerClass(yTrue: y, probabilities: p)
        #expect(roc.count == 3 && roc[0] == 1 && roc[1] == 1 && roc[2].isNaN)
        #expect(Metrics.rocAUC(yTrue: y, probabilities: p) == 1)          // macro skips the undefined class
        #expect(Metrics.averagePrecisionPerClass(yTrue: y, probabilities: p)[2].isNaN)
        #expect(Metrics.rocCurve(yTrue: y, probabilities: p, classIndex: 2).isEmpty)
        #expect(Metrics.rocCurve(yTrue: y, probabilities: p, classIndex: 3).isEmpty)
        #expect(Metrics.rocAUCPerClass(yTrue: [0, 1], probabilities: p).isEmpty)                 // row count
        #expect(Metrics.rocAUCPerClass(yTrue: y, probabilities: p, classes: [0, 1]).isEmpty)     // label count
        #expect(Metrics.rocAUCPerClass(yTrue: y, probabilities: p, classes: [0, 0, 1]).isEmpty)  // duplicates
        #expect(Metrics.rocAUC(yTrue: [], probabilities: []).isNaN)
        #expect(Metrics.averagePrecision(yTrue: y, probabilities: [[1], [2], [3], [4, 5]], average: .micro).isNaN)
    }
}
