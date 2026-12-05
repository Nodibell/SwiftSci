import Foundation

/// How per-class one-vs-rest scores are combined into one multiclass score.
public enum MulticlassAveraging: String, Sendable, CaseIterable, Codable {
    /// Unweighted mean over classes that have both positive and negative samples.
    case macro
    /// Mean over classes weighted by their number of true samples (support).
    case weighted
    /// One binary problem over every (sample, class) pair: pools all one-vs-rest labels and scores.
    case micro
}

// MARK: - Multiclass one-vs-rest ROC and precision-recall

extension Metrics {
    /// One-vs-rest ROC curve for one class of a multiclass probability matrix.
    ///
    /// Samples whose label is `classes[classIndex]` are positives and every other sample is negative.
    /// - Parameters:
    ///   - yTrue: True class labels, one per sample.
    ///   - probabilities: Scores `[sample][class]`, with column `j` belonging to `classes[j]` (as returned by
    ///     `predictProbability` of SwiftML classifiers, whose columns follow the sorted training labels).
    ///   - classIndex: Column to evaluate.
    ///   - classes: Class label of each column; `nil` means `0..<columnCount`.
    /// - Returns: `(fpr, tpr, threshold)` points as in ``rocCurve(yTrue:yScore:)``; empty when the inputs are
    ///   malformed or the class has no positive or no negative samples.
    public static func rocCurve(yTrue: [Int], probabilities: [[Double]], classIndex: Int,
                                classes: [Int]? = nil) -> [(fpr: Double, tpr: Double, threshold: Double)] {
        guard let (binary, scores) = oneVsRest(yTrue: yTrue, probabilities: probabilities, classIndex: classIndex,
                                               classes: classes) else { return [] }
        return rocCurve(yTrue: binary, yScore: scores)
    }

    /// One-vs-rest precision-recall curve for one class of a multiclass probability matrix.
    /// - Parameters:
    ///   - yTrue: True class labels, one per sample.
    ///   - probabilities: Scores `[sample][class]`, with column `j` belonging to `classes[j]`.
    ///   - classIndex: Column to evaluate.
    ///   - classes: Class label of each column; `nil` means `0..<columnCount`.
    /// - Returns: `(precision, recall, threshold)` points as in ``prCurve(yTrue:yScore:)``; empty when the inputs
    ///   are malformed or the class has no positive samples.
    public static func prCurve(yTrue: [Int], probabilities: [[Double]], classIndex: Int,
                               classes: [Int]? = nil) -> [(precision: Double, recall: Double, threshold: Double)] {
        guard let (binary, scores) = oneVsRest(yTrue: yTrue, probabilities: probabilities, classIndex: classIndex,
                                               classes: classes) else { return [] }
        return prCurve(yTrue: binary, yScore: scores)
    }

    /// One-vs-rest ROC-AUC of every class.
    /// - Parameters:
    ///   - yTrue: True class labels, one per sample.
    ///   - probabilities: Scores `[sample][class]`, with column `j` belonging to `classes[j]`.
    ///   - classes: Class label of each column; `nil` means `0..<columnCount`.
    /// - Returns: One AUC per column; `nan` for a class without positive or negative samples; empty when the
    ///   inputs are malformed.
    public static func rocAUCPerClass(yTrue: [Int], probabilities: [[Double]], classes: [Int]? = nil) -> [Double] {
        perClass(yTrue: yTrue, probabilities: probabilities, classes: classes) { binary, scores in
            rocCurve(yTrue: binary, yScore: scores).isEmpty ? .nan : rocAUC(yTrue: binary, yScore: scores)
        }
    }

    /// One-vs-rest average precision of every class.
    /// - Parameters:
    ///   - yTrue: True class labels, one per sample.
    ///   - probabilities: Scores `[sample][class]`, with column `j` belonging to `classes[j]`.
    ///   - classes: Class label of each column; `nil` means `0..<columnCount`.
    /// - Returns: One average precision per column; `nan` for a class without positive samples; empty when the
    ///   inputs are malformed.
    public static func averagePrecisionPerClass(yTrue: [Int], probabilities: [[Double]],
                                                classes: [Int]? = nil) -> [Double] {
        perClass(yTrue: yTrue, probabilities: probabilities, classes: classes) { binary, scores in
            binary.contains(1) ? averagePrecision(yTrue: binary, yScore: scores) : .nan
        }
    }

    /// Multiclass one-vs-rest ROC-AUC, equal to scikit-learn
    /// `roc_auc_score(label_binarize(y, classes=classes), probabilities, average=...)` when every class has both
    /// positive and negative samples.
    ///
    /// Macro and weighted averages skip classes whose AUC is undefined (no positive or no negative samples).
    /// scikit-learn differs there: it returns `nan` for the macro average.
    /// - Parameters:
    ///   - yTrue: True class labels, one per sample.
    ///   - probabilities: Scores `[sample][class]`, with column `j` belonging to `classes[j]`.
    ///   - classes: Class label of each column; `nil` means `0..<columnCount`.
    ///   - average: How per-class scores are combined.
    /// - Returns: The averaged AUC; `nan` when it is undefined or the inputs are malformed.
    public static func rocAUC(yTrue: [Int], probabilities: [[Double]], classes: [Int]? = nil,
                              average: MulticlassAveraging = .macro) -> Double {
        switch average {
        case .micro:
            guard let (binary, scores) = pooled(yTrue: yTrue, probabilities: probabilities, classes: classes),
                  !rocCurve(yTrue: binary, yScore: scores).isEmpty else { return .nan }
            return rocAUC(yTrue: binary, yScore: scores)
        case .macro, .weighted:
            return combine(rocAUCPerClass(yTrue: yTrue, probabilities: probabilities, classes: classes),
                           yTrue: yTrue, probabilities: probabilities, classes: classes, average: average)
        }
    }

    /// Multiclass one-vs-rest average precision, equal to scikit-learn
    /// `average_precision_score(label_binarize(y, classes=classes), probabilities, average=...)` when every class
    /// has positive samples.
    ///
    /// Macro and weighted averages skip classes without positive samples. scikit-learn differs there: it counts
    /// such a class as 0 in the macro average.
    /// - Parameters:
    ///   - yTrue: True class labels, one per sample.
    ///   - probabilities: Scores `[sample][class]`, with column `j` belonging to `classes[j]`.
    ///   - classes: Class label of each column; `nil` means `0..<columnCount`.
    ///   - average: How per-class scores are combined.
    /// - Returns: The averaged precision; `nan` when it is undefined or the inputs are malformed.
    public static func averagePrecision(yTrue: [Int], probabilities: [[Double]], classes: [Int]? = nil,
                                        average: MulticlassAveraging = .macro) -> Double {
        switch average {
        case .micro:
            guard let (binary, scores) = pooled(yTrue: yTrue, probabilities: probabilities, classes: classes),
                  binary.contains(1) else { return .nan }
            return averagePrecision(yTrue: binary, yScore: scores)
        case .macro, .weighted:
            return combine(averagePrecisionPerClass(yTrue: yTrue, probabilities: probabilities, classes: classes),
                           yTrue: yTrue, probabilities: probabilities, classes: classes, average: average)
        }
    }

    // MARK: Helpers

    /// Column labels, or `nil` when the matrix is empty, ragged, mismatched or the labels are not unique.
    private static func columnLabels(yTrue: [Int], probabilities: [[Double]], classes: [Int]?) -> [Int]? {
        guard !yTrue.isEmpty, yTrue.count == probabilities.count, let width = probabilities.first?.count, width > 0,
              probabilities.allSatisfy({ $0.count == width }) else { return nil }
        let labels = classes ?? Array(0..<width)
        guard labels.count == width, Set(labels).count == width else { return nil }
        return labels
    }

    private static func oneVsRest(yTrue: [Int], probabilities: [[Double]], classIndex: Int,
                                  classes: [Int]?) -> ([Int], [Double])? {
        guard let labels = columnLabels(yTrue: yTrue, probabilities: probabilities, classes: classes),
              labels.indices.contains(classIndex) else { return nil }
        let positive = labels[classIndex]
        return (yTrue.map { $0 == positive ? 1 : 0 }, probabilities.map { $0[classIndex] })
    }

    private static func perClass(yTrue: [Int], probabilities: [[Double]], classes: [Int]?,
                                 score: ([Int], [Double]) -> Double) -> [Double] {
        guard let labels = columnLabels(yTrue: yTrue, probabilities: probabilities, classes: classes) else { return [] }
        return labels.indices.map { j in
            score(yTrue.map { $0 == labels[j] ? 1 : 0 }, probabilities.map { $0[j] })
        }
    }

    private static func pooled(yTrue: [Int], probabilities: [[Double]], classes: [Int]?) -> ([Int], [Double])? {
        guard let labels = columnLabels(yTrue: yTrue, probabilities: probabilities, classes: classes) else { return nil }
        var binary: [Int] = [], scores: [Double] = []
        binary.reserveCapacity(yTrue.count * labels.count)
        scores.reserveCapacity(yTrue.count * labels.count)
        for (label, row) in zip(yTrue, probabilities) {
            for (j, value) in row.enumerated() {
                binary.append(label == labels[j] ? 1 : 0)
                scores.append(value)
            }
        }
        return (binary, scores)
    }

    private static func combine(_ values: [Double], yTrue: [Int], probabilities: [[Double]], classes: [Int]?,
                                average: MulticlassAveraging) -> Double {
        guard let labels = columnLabels(yTrue: yTrue, probabilities: probabilities, classes: classes),
              values.count == labels.count else { return .nan }
        var total = 0.0, weightSum = 0.0
        for (j, value) in values.enumerated() where !value.isNaN {
            let weight = average == .weighted ? Double(yTrue.filter { $0 == labels[j] }.count) : 1
            total += weight * value
            weightSum += weight
        }
        return weightSum > 0 ? total / weightSum : .nan
    }
}
