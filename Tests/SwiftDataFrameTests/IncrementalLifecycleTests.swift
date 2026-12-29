import Foundation
import Testing
@testable import SwiftDataFrame

private struct CountingSumLearner: IncrementalFittable {
    typealias Observation = Double
    private(set) var observationCount: Int = 0
    private(set) var sum: Double = 0.0

    mutating func update(_ observation: Double) throws {
        guard observation.isFinite else {
            throw SwiftMLError.invalidInput("Non-finite observation rejected")
        }
        sum += observation
        observationCount += 1
    }
}

private struct DummyPayload: Codable, Sendable, Equatable {
    let weights: [Double]
    let bias: Double
}

@Suite("IncrementalLifecycleTests")
struct IncrementalLifecycleTests {
    @Test("Synchronous update and sequence convenience track exact counts and roll back on error")
    func syncUpdateAndRollback() throws {
        var learner = CountingSumLearner()
        try learner.update(contentsOf: [1.0, 2.5, 4.0])
        #expect(learner.observationCount == 3)
        #expect(learner.sum == 7.5)

        #expect(throws: SwiftMLError.self) {
            try learner.update(.nan)
        }
        #expect(learner.observationCount == 3)
        #expect(learner.sum == 7.5)

        #expect(throws: SwiftMLError.self) {
            try learner.update(contentsOf: [2.0, .infinity, 9.0])
        }
        // Stops cleanly at failing element without corrupting prior valid updates.
        #expect(learner.observationCount == 4)
        #expect(learner.sum == 9.5)
    }

    @Test("updateBatch honors cooperative task cancellation")
    func updateBatchCancellation() async {
        let task = Task { () throws -> Int in
            var learner = CountingSumLearner()
            try await learner.updateBatch(Array(repeating: 1.0, count: 100))
            return learner.observationCount
        }
        task.cancel()
        await #expect(throws: CancellationError.self) {
            _ = try await task.value
        }
    }

    @Test("OnlineModelStateEnvelope roundtrips deterministically and validates headers")
    func envelopeRoundTripAndValidation() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftsci-envelope-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let url = tempDir.appendingPathComponent("state.json")
        let envelope = OnlineModelStateEnvelope(
            modelKind: "dummy_v1",
            featureCount: 2,
            observationCount: 10,
            rngState: 42,
            payload: DummyPayload(weights: [1.0, -2.0], bias: 0.5)
        )
        try OnlineModelStateEnvelope.save(envelope, to: url)

        let loaded = try OnlineModelStateEnvelope<DummyPayload>.load(
            from: url,
            expectedModelKind: "dummy_v1"
        )
        #expect(loaded == envelope)

        // Wrong modelKind
        #expect(throws: SwiftMLError.self) {
            _ = try OnlineModelStateEnvelope<DummyPayload>.load(from: url, expectedModelKind: "other_v1")
        }

        // maxBytes exceeded on save and load
        #expect(throws: SwiftMLError.self) {
            try OnlineModelStateEnvelope.save(envelope, to: tempDir.appendingPathComponent("tiny.json"), maxBytes: 8)
        }
        #expect(throws: SwiftMLError.self) {
            _ = try OnlineModelStateEnvelope<DummyPayload>.load(from: url, expectedModelKind: "dummy_v1", maxBytes: 8)
        }

        // Schema version mismatch
        let badVersionURL = tempDir.appendingPathComponent("bad_version.json")
        let badVersion = OnlineModelStateEnvelope(
            schemaVersion: 99,
            modelKind: "dummy_v1",
            featureCount: 2,
            observationCount: 10,
            payload: DummyPayload(weights: [1.0, 2.0], bias: 0.0)
        )
        try OnlineModelStateEnvelope.save(badVersion, to: badVersionURL)
        #expect(throws: SwiftMLError.self) {
            _ = try OnlineModelStateEnvelope<DummyPayload>.load(from: badVersionURL, expectedModelKind: "dummy_v1")
        }

        // Negative observationCount
        let badCountURL = tempDir.appendingPathComponent("bad_count.json")
        let badCount = OnlineModelStateEnvelope(
            modelKind: "dummy_v1",
            featureCount: 2,
            observationCount: -1,
            payload: DummyPayload(weights: [1.0, 2.0], bias: 0.0)
        )
        try OnlineModelStateEnvelope.save(badCount, to: badCountURL)
        #expect(throws: SwiftMLError.self) {
            _ = try OnlineModelStateEnvelope<DummyPayload>.load(from: badCountURL, expectedModelKind: "dummy_v1")
        }

        // Corrupted JSON bytes
        let corruptURL = tempDir.appendingPathComponent("corrupt.json")
        try Data("{not json".utf8).write(to: corruptURL)
        #expect(throws: SwiftMLError.self) {
            _ = try OnlineModelStateEnvelope<DummyPayload>.load(from: corruptURL, expectedModelKind: "dummy_v1")
        }
    }
}
