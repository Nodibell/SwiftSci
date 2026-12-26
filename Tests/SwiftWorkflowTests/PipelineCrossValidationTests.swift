import Foundation
import Testing
import SwiftDataFrame
import SwiftML
import SwiftOptimize
import SwiftPreprocessing
@testable import SwiftWorkflow

/// Records which source rows each fit and prediction saw.
final class RecordingClassifier: ClassifierEstimator, @unchecked Sendable {
    private let lock = NSLock()
    private(set) var trainedRows: [Int] = []
    private(set) var predictedRows: [Int] = []
    private(set) var trainingMaxima: [Double] = []
    let log: RecordingLog

    init(log: RecordingLog) { self.log = log }

    func fit(features: PreparedNumericBatch, targets: [Double]) async throws {
        lock.withLock {
            trainedRows = features.originalRowIndices
            trainingMaxima = (0..<features.columnCount).map { features.columnValues(at: $0).compactMap { $0 }.max() ?? .nan }
        }
    }
    func predict(features: PreparedNumericBatch) async throws -> [Int] {
        lock.withLock { predictedRows = features.originalRowIndices }
        log.append(trained: trainedRows, predicted: predictedRows)
        return [Int](repeating: 0, count: features.rowCount)
    }
    func predictProbability(features: PreparedNumericBatch) async throws -> [[Double]] {
        [[Double]](repeating: [1, 0], count: features.rowCount)
    }
    func fit(features: [[Double]], targets: [Double]) async throws {}
    func predict(features: [[Double]]) async throws -> [Int] { [Int](repeating: 0, count: features.count) }
    func predictProbability(features: [[Double]]) async throws -> [[Double]] {
        [[Double]](repeating: [1, 0], count: features.count)
    }
}

final class RecordingLog: @unchecked Sendable {
    private let lock = NSLock()
    private var entries: [(trained: [Int], predicted: [Int])] = []
    func append(trained: [Int], predicted: [Int]) { lock.withLock { entries.append((trained, predicted)) } }
    var all: [(trained: [Int], predicted: [Int])] { lock.withLock { entries } }
}

@Suite("Pipeline cross-validation (SwiftWorkflow)")
struct PipelineCrossValidationTests {

    /// 40 rows, two separable classes on `signal`, plus `noise`.
    private func classificationData() throws -> PreparedSupervisedBatch {
        let n = 40
        let signal: [Double] = (0..<n).map { (i: Int) -> Double in
            let offset: Double = Double(i % 5) * 0.1
            return i < 20 ? -2.0 - offset : 2.0 + offset
        }
        let noise: [Double] = (0..<n).map { (i: Int) -> Double in sin(Double(i)) }
        let label: [Double] = (0..<n).map { (i: Int) -> Double in i < 20 ? 0.0 : 1.0 }
        return try PreparedSupervisedBatch(
            try PreparedNumericBatch(columnNames: ["signal", "noise", "label"], columns: [signal, noise, label]),
            targetColumn: "label")
    }

    @Test("Every fold trains and validates on disjoint rows that together cover the data")
    func noLeakage() async throws {
        let data = try classificationData()
        let log = RecordingLog()
        let candidate = PipelineCandidate<any ClassifierEstimator>(name: "recorder") { RecordingClassifier(log: log) }
        _ = try await PipelineCrossValidation.evaluate(classifiers: [candidate], data: data, folds: 5, seed: 7)
        let entries = log.all
        #expect(entries.count == 5)
        var validated = Set<Int>()
        for entry in entries {
            #expect(Set(entry.trained).isDisjoint(with: entry.predicted))
            #expect(Set(entry.trained).union(entry.predicted) == Set(0..<40))
            #expect(validated.isDisjoint(with: entry.predicted))
            validated.formUnion(entry.predicted)
        }
        #expect(validated == Set(0..<40))
    }

    @Test("Preprocessing inside a pipeline is fit on training rows only")
    func scalerSeesNoValidationRows() async throws {
        // Row 39 carries a sentinel that must never reach a fit in the fold where it is validated.
        var columns: [[Double]] = [(0..<40).map(Double.init), (0..<40).map { Double($0 % 2) }]
        columns[0][39] = 1_000_000
        let data = try PreparedSupervisedBatch(
            try PreparedNumericBatch(columnNames: ["x", "label"], columns: columns), targetColumn: "label")
        let log = RecordingLog()
        _ = try await PipelineCrossValidation.evaluate(
            classifiers: [PipelineCandidate(name: "r") { RecordingClassifier(log: log) }], data: data, folds: 4, seed: 1)
        for entry in log.all where entry.predicted.contains(39) {
            #expect(!entry.trained.contains(39))
        }
    }

    @Test("Real pipelines: separable data scores 1.0 and results are deterministic per seed")
    func realPipelines() async throws {
        let data = try classificationData()
        let candidates: [PipelineCandidate<any ClassifierEstimator>] = [
            PipelineCandidate(name: "logistic") {
                ClassificationPipeline(transformers: [StandardScaler()], estimator: LogisticRegression(device: .cpu))
            },
            PipelineCandidate(name: "tree") { DecisionTreeClassifier(maxDepth: 3) },
        ]
        let a = try await PipelineCrossValidation.evaluate(classifiers: candidates, data: data, folds: 4, seed: 3)
        let b = try await PipelineCrossValidation.evaluate(classifiers: candidates, data: data, folds: 4, seed: 3)
        #expect(a == b)
        #expect(a.count == 2)
        #expect(a.allSatisfy { $0.foldScores.count == 4 })
        #expect(a.first?.meanScore == 1.0)
    }

    @Test("Stratified folds keep both classes in every validation fold")
    func stratification() throws {
        let labels = (0..<30).map { $0 < 24 ? 0 : 1 }
        let assignment = try FoldAssignment.stratified(labels: labels, folds: 3, seed: 9)
        for fold in 0..<3 {
            let rows = assignment.foldOf.indices.filter { assignment.foldOf[$0] == fold }
            #expect(Set(rows.map { labels[$0] }) == [0, 1])
            #expect(rows.count == 10)
        }
    }

    @Test("Regression ranks lower RMSE first and higher R² first")
    func regressionRanking() async throws {
        let x = (0..<30).map(Double.init)
        let data = try PreparedSupervisedBatch(
            try PreparedNumericBatch(columnNames: ["x", "y"], columns: [x, x.map { 3 * $0 + 1 }]), targetColumn: "y")
        let candidates: [PipelineCandidate<any RegressorEstimator>] = [
            PipelineCandidate(name: "shallow-tree") { DecisionTreeRegressor(maxDepth: 1) },
            PipelineCandidate(name: "linear") { LinearRegression(device: .cpu) },
        ]
        let byRMSE = try await PipelineCrossValidation.evaluate(regressors: candidates, data: data, folds: 3, scoring: .rmse)
        #expect(byRMSE.map(\.name) == ["linear", "shallow-tree"])
        #expect(byRMSE[0].meanScore < 1e-6)
        let byR2 = try await PipelineCrossValidation.evaluate(regressors: candidates, data: data, folds: 3, scoring: .r2)
        #expect(byR2.first?.name == "linear")
    }

    @Test("Progress reports every fold and cancellation stops the run")
    func progressAndCancellation() async throws {
        let data = try classificationData()
        let counter = RecordingLog()
        let seen = LockedCounter()
        let candidates = (0..<3).map { i in
            PipelineCandidate<any ClassifierEstimator>(name: "c\(i)") { RecordingClassifier(log: counter) }
        }
        _ = try await PipelineCrossValidation.evaluate(classifiers: candidates, data: data, folds: 2) { p in
            seen.record(p)
        }
        #expect(seen.values.map(\.completed) == Array(1...6))
        #expect(seen.values.allSatisfy { $0.total == 6 })

        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await PipelineCrossValidation.evaluate(classifiers: candidates, data: data, folds: 2)
        }
        await #expect(throws: CancellationError.self) { _ = try await task.value }
    }

    @Test("Invalid settings throw instead of producing reports")
    func validation() async throws {
        let data = try classificationData()
        let tree = PipelineCandidate<any ClassifierEstimator>(name: "t") { DecisionTreeClassifier(maxDepth: 2) }
        for folds in [1, 41] {
            await #expect(throws: SwiftMLError.self) {
                _ = try await PipelineCrossValidation.evaluate(classifiers: [tree], data: data, folds: folds)
            }
        }
        await #expect(throws: SwiftMLError.self) {
            _ = try await PipelineCrossValidation.evaluate(classifiers: [tree, tree], data: data)
        }
        await #expect(throws: SwiftMLError.self) {
            _ = try await PipelineCrossValidation.evaluate(classifiers: [], data: data)
        }
        let fractional = try PreparedSupervisedBatch(
            try PreparedNumericBatch(columnNames: ["x", "y"], columns: [[1, 2, 3, 4], [0, 0.5, 1, 1]]), targetColumn: "y")
        await #expect(throws: SwiftMLError.self) {
            _ = try await PipelineCrossValidation.evaluate(classifiers: [tree], data: fractional, folds: 2)
        }
        let overflowing = try PreparedSupervisedBatch(
            try PreparedNumericBatch(columnNames: ["x", "y"], columns: [[1, 2, 3, 4], [0, 1e100, 1, 1]]), targetColumn: "y")
        await #expect(throws: SwiftMLError.self) {
            _ = try await PipelineCrossValidation.evaluate(classifiers: [tree], data: overflowing, folds: 2)
        }
    }

    @Test("CandidateReport computes mean and sample standard deviation")
    func reportStatistics() {
        let report = CandidateReport(name: "x", foldScores: [1, 2, 3, 4])
        #expect(report.meanScore == 2.5)
        #expect(abs(report.standardDeviation - 1.2909944487358056) < 1e-12)
        #expect(CandidateReport(name: "y", foldScores: [0.7]).standardDeviation == 0)
    }
}

final class LockedCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var items: [CrossValidationProgress] = []
    func record(_ p: CrossValidationProgress) { lock.withLock { items.append(p) } }
    var values: [CrossValidationProgress] { lock.withLock { items } }
}
