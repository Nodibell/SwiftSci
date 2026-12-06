import Testing
import SwiftDataFrame
import SwiftPreprocessing
@testable import SwiftML

private actor PipelineOperationGate {
    private var entries = 0
    private var open = false
    private var blocked: [CheckedContinuation<Void, Never>] = []
    private var observers: [(count: Int, continuation: CheckedContinuation<Void, Never>)] = []

    func enter() async {
        entries += 1
        let ready = observers.filter { $0.count <= entries }
        observers.removeAll { $0.count <= entries }
        for observer in ready { observer.continuation.resume() }
        guard !open else { return }
        await withCheckedContinuation { blocked.append($0) }
    }

    func waitForEntries(_ count: Int) async {
        guard entries < count else { return }
        await withCheckedContinuation { observers.append((count, $0)) }
    }

    func release() {
        open = true
        let continuations = blocked
        blocked.removeAll()
        for continuation in continuations { continuation.resume() }
    }
}

private actor GatedPipelineRegressor: RegressorEstimator {
    let fitGate: PipelineOperationGate?
    let predictionGate: PipelineOperationGate?

    init(fitGate: PipelineOperationGate? = nil, predictionGate: PipelineOperationGate? = nil) {
        self.fitGate = fitGate
        self.predictionGate = predictionGate
    }

    func fit(features: [[Double]], targets: [Double]) async throws {
        guard features.allSatisfy({ $0.allSatisfy(\.isFinite) }) else { throw SwiftMLError.containsNaN }
        if let fitGate { await fitGate.enter() }
    }

    func predict(features: [[Double]]) async throws -> [Double] {
        if let predictionGate { await predictionGate.enter() }
        return features.map { $0[0] * 2.0 + 1.0 }
    }
}

private actor GatedPipelineClassifierSanity: ClassifierEstimator {
    let fitGate: PipelineOperationGate?

    init(fitGate: PipelineOperationGate? = nil) {
        self.fitGate = fitGate
    }

    func fit(features: [[Double]], targets: [Double]) async throws {
        if let fitGate { await fitGate.enter() }
    }

    func predict(features: [[Double]]) async throws -> [Int] {
        features.map { $0[0] > 0.5 ? 1 : 0 }
    }

    func predictProbability(features: [[Double]]) async throws -> [[Double]] {
        features.map { $0[0] > 0.5 ? [0.2, 0.8] : [0.8, 0.2] }
    }
}

private struct RegressionOffsetTransformer: PreprocessingTransformer {
    let value: Double
    mutating func fit(_ data: [[Double]]) throws {}
    func transform(_ data: [[Double]]) throws -> [[Double]] {
        data.map { row in row.map { $0 + value } }
    }
}

@Suite("Pipeline Concurrency Tests")
struct PipelineConcurrencyTests {

    @Test("RegressionPipeline serves concurrent predictions safely after fitting")
    func regressionConcurrentPredict() async throws {
        let pipeline = RegressionPipeline(
            transformers: [RegressionOffsetTransformer(value: 3.0)],
            estimator: GatedPipelineRegressor()
        )
        let batch = try PreparedNumericBatch(columnNames: ["x"], columns: [[1.0, 2.0, 3.0]])
        try await pipeline.fit(features: batch, targets: [9.0, 11.0, 13.0])
        #expect(pipeline.preparedFeatureNames == ["x"])

        let predictions = try await withThrowingTaskGroup(of: [Double].self) { group in
            for _ in 0..<16 {
                group.addTask {
                    try await pipeline.predict(features: [[1.0], [2.0], [3.0]])
                }
            }
            var collected: [[Double]] = []
            for try await output in group {
                collected.append(output)
            }
            return collected
        }
        #expect(predictions.count == 16)
        for output in predictions {
            #expect(output == [9.0, 11.0, 13.0])
        }
    }

    @Test("RegressionPipeline active fit rejects competing fits and predictions", arguments: [false, true])
    func regressionFitRejectsConcurrentFitAndPredict(prepared: Bool) async throws {
        let gate = PipelineOperationGate()
        let pipeline = RegressionPipeline(estimator: GatedPipelineRegressor(fitGate: gate))
        let batch = try PreparedNumericBatch(columnNames: ["x"], columns: [[1.0, 2.0]])
        let fitting = Task {
            if prepared {
                try await pipeline.fit(features: batch, targets: [3.0, 5.0])
            } else {
                try await pipeline.fit(features: [[1.0], [2.0]], targets: [3.0, 5.0])
            }
        }
        await gate.waitForEntries(1)

        await #expect(throws: SwiftMLError.self) {
            try await pipeline.fit(features: batch, targets: [3.0, 5.0])
        }
        await #expect(throws: SwiftMLError.self) {
            try await pipeline.fit(features: [[1.0], [2.0]], targets: [3.0, 5.0])
        }
        await #expect(throws: SwiftMLError.modelNotFitted) {
            _ = try await pipeline.predict(features: batch)
        }
        await #expect(throws: SwiftMLError.modelNotFitted) {
            _ = try await pipeline.predict(features: [[1.0], [2.0]])
        }

        await gate.release()
        try await fitting.value
        #expect(try await pipeline.predict(features: batch) == [3.0, 5.0])
    }

    @Test("RegressionPipeline concurrent predictions exclude active fits and hold configuration snapshots")
    func regressionConcurrentPredictionsExcludeFit() async throws {
        let gate = PipelineOperationGate()
        let pipeline = RegressionPipeline(estimator: GatedPipelineRegressor(predictionGate: gate))
        let batch = try PreparedNumericBatch(columnNames: ["x"], columns: [[1.0, 2.0]])
        try await pipeline.fit(features: batch, targets: [3.0, 5.0])

        let predA = Task { try await pipeline.predict(features: batch) }
        let predB = Task { try await pipeline.predict(features: [[1.0], [2.0]]) }
        await gate.waitForEntries(2)

        await #expect(throws: SwiftMLError.self) {
            try await pipeline.fit(features: batch, targets: [3.0, 5.0])
        }
        pipeline.transformers = [RegressionOffsetTransformer(value: 2.0)]
        await gate.release()

        #expect(try await predA.value == [3.0, 5.0])
        #expect(try await predB.value == [3.0, 5.0])
        await #expect(throws: SwiftMLError.modelNotFitted) {
            _ = try await pipeline.predict(features: batch)
        }
        try await pipeline.fit(features: batch, targets: [7.0, 9.0])
        #expect(try await pipeline.predict(features: batch) == [7.0, 9.0])
    }

    @Test("ClassificationPipeline shared execution state sanity under concurrent fit/predict")
    func classificationSanityWithSharedState() async throws {
        let gate = PipelineOperationGate()
        let pipeline = ClassificationPipeline(estimator: GatedPipelineClassifierSanity(fitGate: gate))
        let fitting = Task {
            try await pipeline.fit(features: [[0.0], [1.0]], targets: [0.0, 1.0])
        }
        await gate.waitForEntries(1)
        await #expect(throws: SwiftMLError.self) {
            try await pipeline.fit(features: [[0.0], [1.0]], targets: [0.0, 1.0])
        }
        await gate.release()
        try await fitting.value

        let results = try await withThrowingTaskGroup(of: [Int].self) { group in
            for _ in 0..<8 {
                group.addTask { try await pipeline.predict(features: [[0.0], [1.0]]) }
            }
            var all: [[Int]] = []
            for try await item in group { all.append(item) }
            return all
        }
        #expect(results.count == 8)
        #expect(results.allSatisfy { $0 == [0, 1] })
    }
}
