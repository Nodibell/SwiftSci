import Foundation

// MARK: - Classification Report

/// Summary of per-class Precision, Recall, and F1 for a classifier.
public struct ClassificationReport: Sendable {
    /// Per-class evaluation performance metrics struct.
    public struct ClassMetrics: Sendable {
        /// Target class label identifier.
        public let label: Int
        /// Class precision ratio (TP / (TP + FP)).
        public let precision: Double
        /// Class recall ratio (TP / (TP + FN)).
        public let recall: Double
        /// Harmonic mean F1 score (2 * P * R / (P + R)).
        public let f1: Double
        /// Total number of true sample instances for this class.
        public let support: Int
    }

    /// The per class.
    public let perClass: [ClassMetrics]
    /// The accuracy.
    public let accuracy: Double
    /// The macro precision.
    public let macroPrecision: Double
    /// The macro recall.
    public let macroRecall: Double
    /// The macro f1.
    public let macroF1: Double
}

// MARK: - Metrics

/// A collection of evaluation metrics for classification and regression.
public enum Metrics {

    // MARK: Classification

    /// Accuracy score: fraction of correctly predicted labels.
    /// - Parameters:
    ///   - yTrue: Ground-truth true target labels or continuous values.
    ///   - yPred: Predicted target labels or estimated continuous values.
    /// - Returns: Classification accuracy score between 0.0 and 1.0.
    public static func accuracy(yTrue: [Int], yPred: [Int]) -> Double {
        guard !yTrue.isEmpty, yTrue.count == yPred.count else { return 0 }
        let correct = zip(yTrue, yPred).filter { $0 == $1 }.count
        return Double(correct) / Double(yTrue.count)
    }

    /// Precision for a given binary class label.
    /// - Parameters:
    ///   - yTrue: Ground-truth true target labels or continuous values.
    ///   - yPred: Predicted target labels or estimated continuous values.
    ///   - label: Specific class label integer or category.
    /// - Returns: Calculated precision ratio between 0.0 and 1.0.
    public static func precision(yTrue: [Int], yPred: [Int], label: Int) -> Double {
        let tp = zip(yTrue, yPred).filter { $0.1 == label && $0.0 == label }.count
        let fp = zip(yTrue, yPred).filter { $0.1 == label && $0.0 != label }.count
        let denom = tp + fp
        return denom == 0 ? 0 : Double(tp) / Double(denom)
    }

    /// Recall for a given binary class label.
    /// - Parameters:
    ///   - yTrue: Ground-truth true target labels or continuous values.
    ///   - yPred: Predicted target labels or estimated continuous values.
    ///   - label: Specific class label integer or category.
    /// - Returns: Calculated recall sensitivity ratio between 0.0 and 1.0.
    public static func recall(yTrue: [Int], yPred: [Int], label: Int) -> Double {
        let tp = zip(yTrue, yPred).filter { $0.0 == label && $0.1 == label }.count
        let fn = zip(yTrue, yPred).filter { $0.0 == label && $0.1 != label }.count
        let denom = tp + fn
        return denom == 0 ? 0 : Double(tp) / Double(denom)
    }

    /// F1 score (harmonic mean of precision and recall) for a given class label.
    /// - Parameters:
    ///   - yTrue: Ground-truth true target labels or continuous values.
    ///   - yPred: Predicted target labels or estimated continuous values.
    ///   - label: Specific class label integer or category.
    /// - Returns: Calculated harmonic F1 score between 0.0 and 1.0.
    public static func f1Score(yTrue: [Int], yPred: [Int], label: Int) -> Double {
        let p = precision(yTrue: yTrue, yPred: yPred, label: label)
        let r = recall(yTrue: yTrue, yPred: yPred, label: label)
        let denom = p + r
        return denom == 0 ? 0 : 2 * p * r / denom
    }

    /// Full classification report: per-class Precision, Recall, F1 and macro averages.
    /// - Parameters:
    ///   - yTrue: Ground-truth true target labels or continuous values.
    ///   - yPred: Predicted target labels or estimated continuous values.
    /// - Returns: Comprehensive `ClassificationReport` containing per-class and macro metrics.
    public static func classificationReport(yTrue: [Int], yPred: [Int]) -> ClassificationReport {
        let labels = Array(Set(yTrue + yPred)).sorted()
        var perClass = [ClassificationReport.ClassMetrics]()
        for label in labels {
            let p = precision(yTrue: yTrue, yPred: yPred, label: label)
            let r = recall(yTrue: yTrue, yPred: yPred, label: label)
            let f = f1Score(yTrue: yTrue, yPred: yPred, label: label)
            let support = yTrue.filter { $0 == label }.count
            perClass.append(.init(label: label, precision: p, recall: r, f1: f, support: support))
        }
        let acc = accuracy(yTrue: yTrue, yPred: yPred)
        let n = Double(labels.count)
        let macroPrecision = perClass.map(\.precision).reduce(0, +) / n
        let macroRecall    = perClass.map(\.recall).reduce(0, +) / n
        let macroF1        = perClass.map(\.f1).reduce(0, +) / n
        return ClassificationReport(
            perClass: perClass,
            accuracy: acc,
            macroPrecision: macroPrecision,
            macroRecall: macroRecall,
            macroF1: macroF1
        )
    }

    /// Balanced Accuracy: average recall per class.
    /// - Parameters:
    ///   - yTrue: Ground-truth true target labels or continuous values.
    ///   - yPred: Predicted target labels or estimated continuous values.
    /// - Returns: Classification accuracy score between 0.0 and 1.0.
    public static func balancedAccuracy(yTrue: [Int], yPred: [Int]) -> Double {
        let report = classificationReport(yTrue: yTrue, yPred: yPred)
        guard !report.perClass.isEmpty else { return 0 }
        let sumRecall = report.perClass.map(\.recall).reduce(0, +)
        return sumRecall / Double(report.perClass.count)
    }

    /// Matthews Correlation Coefficient (MCC) supporting both binary and multiclass classification (Gorodkin's R_K).
    ///
    /// Computes the correlation coefficient between observed and predicted classifications.
    /// Returns 1.0 for perfect agreement, 0.0 for chance-level predictions, and -1.0 for complete disagreement.
    ///
    /// - Parameters:
    ///   - yTrue: Ground-truth target class labels.
    ///   - yPred: Predicted target class labels.
    /// - Returns: Computed Matthews Correlation Coefficient in [-1.0, 1.0].
    public static func matthewsCorrelationCoefficient(yTrue: [Int], yPred: [Int]) -> Double {
        guard yTrue.count == yPred.count, !yTrue.isEmpty else { return 0 }

        let uniqueLabels = Array(Set(yTrue + yPred)).sorted()
        let k = uniqueLabels.count
        guard k >= 2 else { return 0 }

        var labelToIndex: [Int: Int] = [:]
        labelToIndex.reserveCapacity(k)
        for (i, label) in uniqueLabels.enumerated() {
            labelToIndex[label] = i
        }

        // Build K x K confusion matrix: C[true][pred]
        var cMatrix = [[Double]](repeating: [Double](repeating: 0.0, count: k), count: k)
        for (t, p) in zip(yTrue, yPred) {
            guard let ti = labelToIndex[t], let pi = labelToIndex[p] else { continue }
            cMatrix[ti][pi] += 1.0
        }

        // Total samples (s) and correct predictions trace (c)
        let s = Double(yTrue.count)
        var c = 0.0
        for i in 0..<k {
            c += cMatrix[i][i]
        }

        // Row sums t_k and column sums p_k
        var tSum = [Double](repeating: 0.0, count: k)
        var pSum = [Double](repeating: 0.0, count: k)
        for i in 0..<k {
            for j in 0..<k {
                tSum[i] += cMatrix[i][j]
                pSum[j] += cMatrix[i][j]
            }
        }

        var sumPt = 0.0
        var sumP2 = 0.0
        var sumT2 = 0.0
        for i in 0..<k {
            sumPt += pSum[i] * tSum[i]
            sumP2 += pSum[i] * pSum[i]
            sumT2 += tSum[i] * tSum[i]
        }

        let numerator = c * s - sumPt
        let s2 = s * s
        let denom1 = s2 - sumP2
        let denom2 = s2 - sumT2

        guard denom1 > 0, denom2 > 0 else { return 0 }
        let denominator = sqrt(denom1 * denom2)
        guard denominator > 0 else { return 0 }

        let mcc = numerator / denominator
        return max(-1.0, min(1.0, mcc))
    }

    /// Cohen's Kappa score for inter-rater agreement.
    /// - Parameters:
    ///   - yTrue: Ground-truth true target labels or continuous values.
    ///   - yPred: Predicted target labels or estimated continuous values.
    /// - Returns: Computed numerical scalar value.
    public static func cohenKappa(yTrue: [Int], yPred: [Int]) -> Double {
        guard yTrue.count == yPred.count, !yTrue.isEmpty else { return 0 }
        let po = accuracy(yTrue: yTrue, yPred: yPred)
        let labels = Array(Set(yTrue + yPred)).sorted()
        let n = Double(yTrue.count)
        
        var pe = 0.0
        for label in labels {
            let actualCount = Double(yTrue.filter { $0 == label }.count)
            let predCount = Double(yPred.filter { $0 == label }.count)
            pe += (actualCount / n) * (predCount / n)
        }
        
        let den = 1.0 - pe
        return den == 0 ? 1.0 : (po - pe) / den
    }

    // MARK: Probability & Curve Metrics

    /// Logarithmic Loss (Binary Cross-Entropy).
    /// - Parameters:
    ///   - yTrue: Ground-truth true target labels or continuous values.
    ///   - yScore: Target prediction probability scores or decision margins.
    ///   - eps: Maximum neighborhood radius distance epsilon.
    /// - Returns: Calculated loss or error metric.
    public static func logLoss(yTrue: [Int], yScore: [Double], eps: Double = 1e-15) -> Double {
        guard yTrue.count == yScore.count, !yTrue.isEmpty else { return 0 }
        var loss = 0.0
        for (y, s) in zip(yTrue, yScore) {
            let p = max(eps, min(1.0 - eps, s))
            let yD = Double(y)
            loss += -(yD * log(p) + (1.0 - yD) * log(1.0 - p))
        }
        return loss / Double(yTrue.count)
    }

    /// Brier Score: Mean Squared Error between true binary labels and predicted probabilities.
    /// - Parameters:
    ///   - yTrue: Ground-truth true target labels or continuous values.
    ///   - yScore: Target prediction probability scores or decision margins.
    /// - Returns: Computed numerical scalar value.
    public static func brierScore(yTrue: [Int], yScore: [Double]) -> Double {
        guard yTrue.count == yScore.count, !yTrue.isEmpty else { return 0 }
        let sumSq = zip(yTrue, yScore).map { pow(Double($0) - $1, 2) }.reduce(0, +)
        return sumSq / Double(yTrue.count)
    }

    /// Computes False Positive Rate (FPR), True Positive Rate (TPR), and thresholds for ROC curve.
    /// - Parameters:
    ///   - yTrue: Ground-truth labels: `1` is the positive class and every other value is negative.
    ///   - yScore: Target prediction probability scores or decision margins.
    /// - Returns: The computed [(fpr: Double, tpr: Double, threshold: Double)] result instance; empty when the inputs
    ///   are empty, have different lengths, or lack positive or negative labels.
    public static func rocCurve(yTrue: [Int], yScore: [Double]) -> [(fpr: Double, tpr: Double, threshold: Double)] {
        guard yTrue.count == yScore.count, !yTrue.isEmpty else { return [] }
        let paired = zip(yTrue, yScore).sorted { $0.1 > $1.1 }
        
        let totalP = Double(yTrue.filter { $0 == 1 }.count)
        let totalN = Double(yTrue.count) - totalP          // every label other than 1 is negative, as in the loop below
        guard totalP > 0, totalN > 0 else { return [] }

        var points: [(fpr: Double, tpr: Double, threshold: Double)] = [(0.0, 0.0, Double.infinity)]
        var tp = 0.0, fp = 0.0

        for i in 0..<paired.count {
            if paired[i].0 == 1 { tp += 1 } else { fp += 1 }
            
            if i == paired.count - 1 || paired[i].1 != paired[i + 1].1 {
                points.append((fpr: fp / totalN, tpr: tp / totalP, threshold: paired[i].1))
            }
        }
        return points
    }

    /// Computes Area Under the ROC Curve (ROC-AUC) via trapezoidal integration.
    /// - Parameters:
    ///   - yTrue: Ground-truth labels: `1` is the positive class and every other value is negative.
    ///   - yScore: Target prediction probability scores or decision margins.
    /// - Returns: Calculated area under the curve metric between 0.0 and 1.0.
    public static func rocAUC(yTrue: [Int], yScore: [Double]) -> Double {
        let points = rocCurve(yTrue: yTrue, yScore: yScore)
        guard points.count >= 2 else { return 0 }
        var auc = 0.0
        for i in 1..<points.count {
            let dx = points[i].fpr - points[i - 1].fpr
            let avgY = (points[i].tpr + points[i - 1].tpr) / 2.0
            auc += dx * avgY
        }
        return auc
    }

    /// Computes Precision, Recall, and thresholds for Precision-Recall curve.
    ///
    /// Returns one point per distinct score, from the highest threshold down; it does not add a `(recall 0,
    /// precision 1)` anchor point.
    /// - Parameters:
    ///   - yTrue: Ground-truth labels: `1` is the positive class and every other value is negative.
    ///   - yScore: Target prediction probability scores or decision margins.
    /// - Returns: The computed [(precision: Double, recall: Double, threshold: Double)] result instance.
    public static func prCurve(yTrue: [Int], yScore: [Double]) -> [(precision: Double, recall: Double, threshold: Double)] {
        guard yTrue.count == yScore.count, !yTrue.isEmpty else { return [] }
        let paired = zip(yTrue, yScore).sorted { $0.1 > $1.1 }
        let totalP = Double(yTrue.filter { $0 == 1 }.count)
        guard totalP > 0 else { return [] }

        var points: [(precision: Double, recall: Double, threshold: Double)] = []
        var tp = 0.0, fp = 0.0

        for i in 0..<paired.count {
            if paired[i].0 == 1 { tp += 1 } else { fp += 1 }
            
            if i == paired.count - 1 || paired[i].1 != paired[i + 1].1 {
                let p = tp / (tp + fp)
                let r = tp / totalP
                points.append((precision: p, recall: r, threshold: paired[i].1))
            }
        }
        return points
    }

    // MARK: Regression

    /// Mean Squared Error.
    /// - Parameters:
    ///   - yTrue: Ground-truth true target labels or continuous values.
    ///   - yPred: Predicted target labels or estimated continuous values.
    /// - Returns: The computed arithmetic mean value.
    public static func meanSquaredError(yTrue: [Double], yPred: [Double]) -> Double {
        guard !yTrue.isEmpty, yTrue.count == yPred.count else { return 0 }
        return zip(yTrue, yPred).map { pow($0 - $1, 2) }.reduce(0, +) / Double(yTrue.count)
    }

    /// Root Mean Squared Error.
    /// - Parameters:
    ///   - yTrue: Ground-truth true target labels or continuous values.
    ///   - yPred: Predicted target labels or estimated continuous values.
    /// - Returns: The computed arithmetic mean value.
    public static func rootMeanSquaredError(yTrue: [Double], yPred: [Double]) -> Double {
        return sqrt(meanSquaredError(yTrue: yTrue, yPred: yPred))
    }

    /// Mean Absolute Error.
    /// - Parameters:
    ///   - yTrue: Ground-truth true target labels or continuous values.
    ///   - yPred: Predicted target labels or estimated continuous values.
    /// - Returns: The computed arithmetic mean value.
    public static func meanAbsoluteError(yTrue: [Double], yPred: [Double]) -> Double {
        guard !yTrue.isEmpty, yTrue.count == yPred.count else { return 0 }
        return zip(yTrue, yPred).map { abs($0 - $1) }.reduce(0, +) / Double(yTrue.count)
    }

    /// F-beta score: weighted harmonic mean of precision and recall.
    /// - Parameters:
    ///   - yTrue: Ground-truth true target labels or continuous values.
    ///   - yPred: Predicted target labels or estimated continuous values.
    ///   - label: Specific class label integer or category.
    ///   - beta: Trend smoothing factor parameter beta.
    /// - Returns: Computed numerical scalar value.
    public static func fBetaScore(yTrue: [Int], yPred: [Int], label: Int, beta: Double = 1.0) -> Double {
        let p = precision(yTrue: yTrue, yPred: yPred, label: label)
        let r = recall(yTrue: yTrue, yPred: yPred, label: label)
        let betaSq = beta * beta
        let denom = (betaSq * p) + r
        return denom == 0 ? 0 : (1.0 + betaSq) * (p * r) / denom
    }

    /// Computes Area Under the Precision-Recall Curve (PR-AUC) via trapezoidal integration.
    ///
    /// The curve starts at recall 0 with precision 1 and then follows ``prCurve(yTrue:yScore:)`` (one point per
    /// distinct score), so the area below the first threshold's recall is included. This equals scikit-learn's
    /// `auc(recall, precision)` on `precision_recall_curve`. Linear interpolation between PR points can overestimate
    /// the area; ``averagePrecision(yTrue:yScore:)`` is the step-wise summary that does not interpolate.
    ///
    /// Before 3.15.1 the integration started at the first threshold and left out the area below its recall.
    /// - Parameters:
    ///   - yTrue: Ground-truth binary labels (`1` is the positive class).
    ///   - yScore: Target prediction probability scores or decision margins.
    /// - Returns: Calculated area under the curve between 0.0 and 1.0; `0` when the inputs are empty, have different
    ///   lengths, or contain no positive labels.
    public static func prAUC(yTrue: [Int], yScore: [Double]) -> Double {
        let points = prCurve(yTrue: yTrue, yScore: yScore)
        guard !points.isEmpty else { return 0 }
        var auc = 0.0
        var previous = (precision: 1.0, recall: 0.0)
        for point in points {
            auc += (point.recall - previous.recall) * (point.precision + previous.precision) / 2.0
            previous = (point.precision, point.recall)
        }
        return auc
    }

    /// Average precision (AP): the step-wise area under the precision-recall curve.
    ///
    /// `AP = Σₙ (Rₙ − Rₙ₋₁) · Pₙ` over the thresholds of ``prCurve(yTrue:yScore:)`` with `R₋₁ = 0`, where `Pₙ` and
    /// `Rₙ` are the precision and recall at the n-th distinct score (tied scores form one threshold). This matches
    /// scikit-learn's `average_precision_score` for binary labels.
    /// - Parameters:
    ///   - yTrue: Ground-truth binary labels (`1` is the positive class).
    ///   - yScore: Target prediction probability scores or decision margins.
    /// - Returns: Average precision between 0.0 and 1.0; `0` when the inputs are empty, have different lengths, or
    ///   contain no positive labels.
    public static func averagePrecision(yTrue: [Int], yScore: [Double]) -> Double {
        var ap = 0.0
        var previousRecall = 0.0
        for point in prCurve(yTrue: yTrue, yScore: yScore) {
            ap += (point.recall - previousRecall) * point.precision
            previousRecall = point.recall
        }
        return ap
    }

    /// R² (coefficient of determination): fraction of variance explained.
    /// - Parameters:
    ///   - yTrue: Ground-truth true target labels or continuous values.
    ///   - yPred: Predicted target labels or estimated continuous values.
    /// - Returns: Computed numerical scalar value.
    public static func r2Score(yTrue: [Double], yPred: [Double]) -> Double {
        guard !yTrue.isEmpty, yTrue.count == yPred.count else { return 0 }
        let mean = yTrue.reduce(0, +) / Double(yTrue.count)
        let ssTot = yTrue.map { pow($0 - mean, 2) }.reduce(0, +)
        let ssRes = zip(yTrue, yPred).map { pow($0 - $1, 2) }.reduce(0, +)
        return ssTot == 0 ? 0 : 1.0 - ssRes / ssTot
    }

    /// Adjusted R² Score considering sample size and number of features.
    /// - Parameters:
    ///   - yTrue: Ground-truth true target labels or continuous values.
    ///   - yPred: Predicted target labels or estimated continuous values.
    ///   - numFeatures: Expected number of feature attributes.
    /// - Returns: Computed numerical scalar value.
    public static func adjustedR2Score(yTrue: [Double], yPred: [Double], numFeatures: Int) -> Double {
        let r2 = r2Score(yTrue: yTrue, yPred: yPred)
        let n = Double(yTrue.count)
        let p = Double(numFeatures)
        guard n > p + 1 else { return r2 }
        return 1.0 - (1.0 - r2) * ((n - 1.0) / (n - p - 1.0))
    }

    /// MAPE (Mean Absolute Percentage Error).
    /// - Parameters:
    ///   - yTrue: Ground-truth true target labels or continuous values.
    ///   - yPred: Predicted target labels or estimated continuous values.
    /// - Returns: Computed numerical scalar value.
    public static func mape(yTrue: [Double], yPred: [Double]) -> Double {
        guard !yTrue.isEmpty, yTrue.count == yPred.count else { return 0 }
        var total = 0.0
        var validCount = 0
        for (t, p) in zip(yTrue, yPred) {
            if abs(t) > 1e-12 {
                total += abs((t - p) / t)
                validCount += 1
            }
        }
        return validCount > 0 ? (total / Double(validCount)) * 100.0 : 0.0
    }

    /// Explained Variance Score.
    /// - Parameters:
    ///   - yTrue: Ground-truth true target labels or continuous values.
    ///   - yPred: Predicted target labels or estimated continuous values.
    /// - Returns: The calculated sample or population variance.
    public static func explainedVarianceScore(yTrue: [Double], yPred: [Double]) -> Double {
        guard !yTrue.isEmpty, yTrue.count == yPred.count else { return 0 }
        let residuals = zip(yTrue, yPred).map { $0 - $1 }
        
        let meanY = yTrue.reduce(0, +) / Double(yTrue.count)
        let varY = yTrue.map { pow($0 - meanY, 2) }.reduce(0, +) / Double(yTrue.count)
        
        let meanRes = residuals.reduce(0, +) / Double(residuals.count)
        let varRes = residuals.map { pow($0 - meanRes, 2) }.reduce(0, +) / Double(residuals.count)
        
        return varY == 0 ? 0.0 : 1.0 - (varRes / varY)
    }
}


// MARK: - Pretty Printing Helper

extension ClassificationReport {
    /// Pretty print.
    public func prettyPrint() {
        let labelHeader = "Label".padding(toLength: 10, withPad: " ", startingAt: 0)
        let precisionHeader = "Precision".padding(toLength: 10, withPad: " ", startingAt: 0)
        let recallHeader = "Recall".padding(toLength: 10, withPad: " ", startingAt: 0)
        let f1Header = "F1".padding(toLength: 10, withPad: " ", startingAt: 0)
        let supportHeader = "Support".padding(toLength: 10, withPad: " ", startingAt: 0)
        print("\(labelHeader) \(precisionHeader) \(recallHeader) \(f1Header) \(supportHeader)")
        print(String(repeating: "-", count: 54))
        
        for m in perClass {
            let labelStr = String(format: "%-10d", m.label)
            let precisionStr = String(format: "%10.4f", m.precision)
            let recallStr = String(format: "%10.4f", m.recall)
            let f1Str = String(format: "%10.4f", m.f1)
            let supportStr = String(format: "%10d", m.support)
            print("\(labelStr) \(precisionStr) \(recallStr) \(f1Str) \(supportStr)")
        }
        
        print(String(repeating: "-", count: 54))
        
        let macroLabel = "Macro Avg".padding(toLength: 10, withPad: " ", startingAt: 0)
        let macroPrecisionStr = String(format: "%10.4f", macroPrecision)
        let macroRecallStr = String(format: "%10.4f", macroRecall)
        let macroF1Str = String(format: "%10.4f", macroF1)
        print("\(macroLabel) \(macroPrecisionStr) \(macroRecallStr) \(macroF1Str)")
        
        print(String(format: "Accuracy: %.4f", accuracy))
    }
}
