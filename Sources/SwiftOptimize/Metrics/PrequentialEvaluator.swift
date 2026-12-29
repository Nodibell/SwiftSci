import Foundation
import SwiftDataFrame

/// Regression loss function accumulated by ``PrequentialEvaluator``.
public enum PrequentialRegressionLoss: String, Sendable, Codable, Equatable {
    /// Squared prediction error `(predicted - actual)^2`.
    case squaredError
    /// Absolute prediction error `|predicted - actual|`.
    case absoluteError
}

/// Snapshot of test-then-train (prequential) streaming evaluation metrics.
public struct PrequentialMetrics: Sendable, Codable, Equatable {
    /// Total number of evaluated predictions.
    public let observationCount: Int

    /// Cumulative sum of per-step losses (0/1 error for classification, MSE/MAE loss for regression).
    public let cumulativeLoss: Double

    /// Mean cumulative loss across all evaluated observations (`0.0` before the first record).
    public let meanLoss: Double

    /// Mean loss over the most recent sliding window (`0.0` before the first record).
    public let windowMeanLoss: Double

    /// Cumulative classification accuracy in `[0, 1]`, or `nil` for regression streams.
    public let accuracy: Double?

    /// Cohen's Kappa computed over the sliding window, or `nil` for regression streams.
    public let windowKappa: Double?

    /// Creates a prequential metric snapshot.
    ///
    /// - Parameters:
    ///   - observationCount: Total evaluated observations.
    ///   - cumulativeLoss: Sum of losses across all observations.
    ///   - meanLoss: Cumulative mean loss.
    ///   - windowMeanLoss: Sliding-window mean loss.
    ///   - accuracy: Cumulative classification accuracy, if applicable.
    ///   - windowKappa: Sliding-window Cohen's Kappa, if applicable.
    public init(
        observationCount: Int,
        cumulativeLoss: Double,
        meanLoss: Double,
        windowMeanLoss: Double,
        accuracy: Double?,
        windowKappa: Double?
    ) {
        self.observationCount = observationCount
        self.cumulativeLoss = cumulativeLoss
        self.meanLoss = meanLoss
        self.windowMeanLoss = windowMeanLoss
        self.accuracy = accuracy
        self.windowKappa = windowKappa
    }
}

/// Streaming evaluator computing cumulative and sliding-window metrics in test-then-train order.
///
/// A single evaluator tracks either regression or classification consistently; mixing both modes
/// without calling ``reset()`` throws ``SwiftMLError/invalidInput(_:)``.
public struct PrequentialEvaluator: Sendable, Equatable, Codable {
    private enum Mode: String, Sendable, Equatable, Codable {
        case unset
        case regression
        case classification
    }

    private struct ClassificationPair: Sendable, Equatable, Codable {
        let predicted: Int
        let actual: Int
    }

    /// Maximum number of recent observations retained for sliding-window metrics (`>= 1`).
    public let windowSize: Int

    /// Loss function used by ``recordRegression(predicted:actual:)``.
    public let regressionLoss: PrequentialRegressionLoss

    private var mode: Mode = .unset
    private var observationCount: Int = 0
    private var cumulativeLoss: Double = 0.0
    private var correctCount: Int = 0
    private var lossWindow: [Double] = []
    private var lossWindowHead: Int = 0
    private var lossWindowSum: Double = 0.0
    private var pairWindow: [ClassificationPair] = []
    private var pairWindowHead: Int = 0

    /// Creates a ``PrequentialEvaluator``.
    ///
    /// - Parameters:
    ///   - windowSize: Sliding-window length (`>= 1`, default: `500`).
    ///   - regressionLoss: Regression loss function (default: ``PrequentialRegressionLoss/squaredError``).
    /// - Throws: ``SwiftMLError/invalidParameter(_:)`` if `windowSize < 1`.
    public init(
        windowSize: Int = 500,
        regressionLoss: PrequentialRegressionLoss = .squaredError
    ) throws {
        guard windowSize >= 1 else {
            throw SwiftMLError.invalidParameter("PrequentialEvaluator windowSize must be >= 1, got \(windowSize)")
        }
        self.windowSize = windowSize
        self.regressionLoss = regressionLoss
    }

    /// Records one regression prediction/target pair and returns updated metrics.
    ///
    /// - Parameters:
    ///   - predicted: Model prediction produced before updating on `actual`.
    ///   - actual: Observed ground-truth target.
    /// - Returns: Updated ``PrequentialMetrics`` snapshot.
    /// - Throws: ``SwiftMLError/invalidInput(_:)`` if inputs are non-finite, the loss overflows,
    ///   or the evaluator is already tracking classification.
    @discardableResult
    public mutating func recordRegression(predicted: Double, actual: Double) throws -> PrequentialMetrics {
        guard mode != .classification else {
            throw SwiftMLError.invalidInput("Cannot mix regression and classification records in one PrequentialEvaluator")
        }
        guard predicted.isFinite, actual.isFinite else {
            throw SwiftMLError.invalidInput(
                "PrequentialEvaluator regression inputs must be finite (got predicted: \(predicted), actual: \(actual))"
            )
        }
        let residual = predicted - actual
        let loss: Double = switch regressionLoss {
        case .squaredError: residual * residual
        case .absoluteError: abs(residual)
        }
        let nextCumulative = cumulativeLoss + loss
        guard loss.isFinite, nextCumulative.isFinite else {
            throw SwiftMLError.invalidInput("PrequentialEvaluator regression loss overflowed to a non-finite value")
        }

        mode = .regression
        observationCount += 1
        cumulativeLoss = nextCumulative
        appendLoss(loss)
        return snapshot()
    }

    /// Records one discrete classification prediction/label pair and returns updated metrics.
    ///
    /// - Parameters:
    ///   - predicted: Predicted class label produced before updating on `actual`.
    ///   - actual: Observed ground-truth class label.
    /// - Returns: Updated ``PrequentialMetrics`` snapshot including accuracy and sliding-window Cohen's Kappa.
    /// - Throws: ``SwiftMLError/invalidInput(_:)`` if the evaluator is already tracking regression.
    @discardableResult
    public mutating func recordClassification(predicted: Int, actual: Int) throws -> PrequentialMetrics {
        guard mode != .regression else {
            throw SwiftMLError.invalidInput("Cannot mix classification and regression records in one PrequentialEvaluator")
        }
        let isCorrect = predicted == actual
        let loss = isCorrect ? 0.0 : 1.0

        mode = .classification
        observationCount += 1
        cumulativeLoss += loss
        if isCorrect {
            correctCount += 1
        }
        appendLoss(loss)
        appendPair(ClassificationPair(predicted: predicted, actual: actual))
        return snapshot()
    }

    /// Returns the current ``PrequentialMetrics`` snapshot without mutating state.
    ///
    /// - Returns: Current cumulative and sliding-window metrics.
    public func snapshot() -> PrequentialMetrics {
        guard observationCount > 0 else {
            return PrequentialMetrics(
                observationCount: 0,
                cumulativeLoss: 0.0,
                meanLoss: 0.0,
                windowMeanLoss: 0.0,
                accuracy: nil,
                windowKappa: nil
            )
        }
        let mean = cumulativeLoss / Double(observationCount)
        let windowMean = lossWindow.isEmpty ? 0.0 : lossWindowSum / Double(lossWindow.count)
        switch mode {
        case .classification:
            return PrequentialMetrics(
                observationCount: observationCount,
                cumulativeLoss: cumulativeLoss,
                meanLoss: mean,
                windowMeanLoss: windowMean,
                accuracy: Double(correctCount) / Double(observationCount),
                windowKappa: computeWindowKappa()
            )
        case .regression, .unset:
            return PrequentialMetrics(
                observationCount: observationCount,
                cumulativeLoss: cumulativeLoss,
                meanLoss: mean,
                windowMeanLoss: windowMean,
                accuracy: nil,
                windowKappa: nil
            )
        }
    }

    /// Clears all recorded observations, window buffers, and mode lock.
    public mutating func reset() {
        mode = .unset
        observationCount = 0
        cumulativeLoss = 0.0
        correctCount = 0
        lossWindow.removeAll(keepingCapacity: true)
        lossWindowHead = 0
        lossWindowSum = 0.0
        pairWindow.removeAll(keepingCapacity: true)
        pairWindowHead = 0
    }

    private mutating func appendLoss(_ loss: Double) {
        if lossWindow.count < windowSize {
            lossWindow.append(loss)
            lossWindowSum += loss
        } else {
            lossWindow[lossWindowHead] = loss
            lossWindowHead = (lossWindowHead + 1) % windowSize
            // Periodically recompute to avoid cumulative floating-point drift on eviction.
            lossWindowSum = lossWindow.reduce(0.0, +)
        }
    }

    private mutating func appendPair(_ pair: ClassificationPair) {
        if pairWindow.count < windowSize {
            pairWindow.append(pair)
        } else {
            pairWindow[pairWindowHead] = pair
            pairWindowHead = (pairWindowHead + 1) % windowSize
        }
    }

    private func computeWindowKappa() -> Double {
        let total = pairWindow.count
        guard total > 0 else { return 0.0 }
        var predictedCounts: [Int: Int] = [:]
        var actualCounts: [Int: Int] = [:]
        var agreement = 0

        for pair in pairWindow {
            predictedCounts[pair.predicted, default: 0] += 1
            actualCounts[pair.actual, default: 0] += 1
            if pair.predicted == pair.actual {
                agreement += 1
            }
        }

        let n = Double(total)
        let pObserved = Double(agreement) / n
        var pExpected = 0.0
        for (label, predCount) in predictedCounts {
            if let actCount = actualCounts[label] {
                pExpected += (Double(predCount) / n) * (Double(actCount) / n)
            }
        }

        let denom = 1.0 - pExpected
        if denom <= 0.0 {
            return pObserved >= 1.0 ? 1.0 : 0.0
        }
        return (pObserved - pExpected) / denom
    }
}
