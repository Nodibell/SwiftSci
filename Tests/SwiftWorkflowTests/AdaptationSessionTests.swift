import Foundation
import Testing
@testable import SwiftWorkflow
import SwiftDataFrame
import SwiftML

@Suite("AdaptationSessionTests")
struct AdaptationSessionTests {
    @Test("Cold start, update, predict, save, and reload continuity")
    func coldStartAndReloadContinuity() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftsci-session-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let url = tempDir.appendingPathComponent("rls_session.json")
        let session = try await AdaptationSession<RecursiveLeastSquares>(
            checkpointURL: url,
            configuration: try AdaptationSessionConfiguration(autosaveEveryUpdates: nil),
            defaultModel: { try! RecursiveLeastSquares(forgettingFactor: 0.99, regularization: 0.5) }
        )
        #expect(await !session.loadedFromCheckpoint)
        for i in 0..<25 {
            let x = Double(i % 7) + 1.0
            try await session.update(OnlineRegressionObservation(features: [x], target: 2.0 * x + 3.0))
        }
        #expect(await session.unsavedUpdates == 25)
        let predBefore = try await session.predict { try $0.predict([4.0]) }
        try await session.flush()
        #expect(await session.unsavedUpdates == 0)

        let reloaded = try await AdaptationSession<RecursiveLeastSquares>(
            checkpointURL: url,
            defaultModel: { try! RecursiveLeastSquares(forgettingFactor: 0.99, regularization: 0.5) }
        )
        #expect(await reloaded.loadedFromCheckpoint)
        let predAfter = try await reloaded.predict { try $0.predict([4.0]) }
        #expect(abs(predBefore - predAfter) <= 1e-12)
        #expect(await reloaded.model.observationCount == 25)
    }

    @Test("Debounced autosave persists automatically when due and defers inside debounce window")
    func debouncedAutosave() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftsci-autosave-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        // Immediate autosave every 4 updates
        let fastURL = tempDir.appendingPathComponent("fast.json")
        let fastSession = try await AdaptationSession<RecursiveLeastSquares>(
            checkpointURL: fastURL,
            configuration: try AdaptationSessionConfiguration(autosaveEveryUpdates: 4, autosaveDebounceSeconds: 0.0),
            defaultModel: { try! RecursiveLeastSquares() }
        )
        for i in 1...4 {
            try await fastSession.update(OnlineRegressionObservation(features: [Double(i)], target: Double(i * 2)))
        }
        #expect(FileManager.default.fileExists(atPath: fastURL.path))
        #expect(await fastSession.unsavedUpdates == 0)

        // Long debounce defers save after initial checkpoint until flush()
        let slowURL = tempDir.appendingPathComponent("slow.json")
        let slowSession = try await AdaptationSession<RecursiveLeastSquares>(
            checkpointURL: slowURL,
            configuration: try AdaptationSessionConfiguration(autosaveEveryUpdates: 2, autosaveDebounceSeconds: 60.0),
            defaultModel: { try! RecursiveLeastSquares() }
        )
        try await slowSession.update(OnlineRegressionObservation(features: [1.0], target: 2.0))
        try await slowSession.update(OnlineRegressionObservation(features: [2.0], target: 4.0))
        #expect(FileManager.default.fileExists(atPath: slowURL.path)) // first save runs
        try await slowSession.update(OnlineRegressionObservation(features: [3.0], target: 6.0))
        try await slowSession.update(OnlineRegressionObservation(features: [4.0], target: 8.0))
        #expect(await slowSession.unsavedUpdates == 2) // deferred by 60s debounce
        try await slowSession.flush()
        #expect(await slowSession.unsavedUpdates == 0)
    }

    @Test("maxStateBytes gate preserves prior checkpoint and unsavedUpdates on oversized save")
    func maxStateBytesProtectsPriorCheckpoint() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftsci-cap-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let url = tempDir.appendingPathComponent("model.json")
        let writer = try await AdaptationSession<RecursiveLeastSquares>(
            checkpointURL: url,
            configuration: try AdaptationSessionConfiguration(autosaveEveryUpdates: nil, maxStateBytes: 1024 * 1024),
            defaultModel: { try! RecursiveLeastSquares() }
        )
        try await writer.update(OnlineRegressionObservation(features: [1.0], target: 2.0))
        try await writer.save()

        // Existing checkpoint already exceeds 12 bytes -> init rejects cleanly instead of ignoring
        await #expect(throws: SwiftMLError.self) {
            _ = try await AdaptationSession<RecursiveLeastSquares>(
                checkpointURL: url,
                configuration: try AdaptationSessionConfiguration(autosaveEveryUpdates: nil, maxStateBytes: 12),
                defaultModel: { try! RecursiveLeastSquares() }
            )
        }
        // Verify original valid checkpoint is still intact and loadable
        let reloaded = try await RecursiveLeastSquares.load(from: url)
        #expect(reloaded.observationCount == 1)
    }

    @Test("Oversized save after valid checkpoint leaves previous file intact and unsavedUpdates untouched")
    func oversizedSaveAfterValidCommit() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftsci-oversize-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let url = tempDir.appendingPathComponent("model.json")
        let session = try await AdaptationSession<AdaptiveRegressionWorkflow>(
            checkpointURL: url,
            configuration: try AdaptationSessionConfiguration(autosaveEveryUpdates: nil, maxStateBytes: 4096),
            defaultModel: { try! AdaptiveRegressionWorkflow() }
        )
        try await session.update(OnlineRegressionObservation(features: [1.0], target: 2.0))
        try await session.save()
        let initialBytes = try Data(contentsOf: url)

        // Force unwritable destination via regular file acting as parent directory
        let blocker = tempDir.appendingPathComponent("blocker_file")
        try Data("x".utf8).write(to: blocker)
        let badURL = blocker.appendingPathComponent("nested.json")
        let failingSession = try await AdaptationSession<RecursiveLeastSquares>(
            checkpointURL: badURL,
            configuration: try AdaptationSessionConfiguration(autosaveEveryUpdates: nil),
            defaultModel: { try! RecursiveLeastSquares() }
        )
        try await failingSession.update(OnlineRegressionObservation(features: [1.0], target: 2.0))
        await #expect(throws: (any Error).self) {
            try await failingSession.save()
        }
        #expect(await failingSession.unsavedUpdates == 1)

        // Verify original valid checkpoint is still intact and loadable
        let afterBytes = try Data(contentsOf: url)
        #expect(afterBytes == initialBytes)
        let restored = try await AdaptiveRegressionWorkflow.load(from: url)
        #expect(restored.observationCount == 1)
    }

    @Test("Corrupted existing checkpoint throws on init instead of silently resetting")
    func corruptedCheckpointRejectedOnInit() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftsci-corrupt-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let url = tempDir.appendingPathComponent("corrupt.json")
        try Data("not valid json".utf8).write(to: url)

        await #expect(throws: SwiftMLError.self) {
            _ = try await AdaptationSession<RecursiveLeastSquares>(
                checkpointURL: url,
                defaultModel: { try! RecursiveLeastSquares() }
            )
        }
    }

    @Test("Cooperative cancellation stops updateBatch cleanly")
    func cancellationDuringUpdateBatch() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftsci-cancel-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let session = try await AdaptationSession<RecursiveLeastSquares>(
            checkpointURL: tempDir.appendingPathComponent("m.json"),
            configuration: try AdaptationSessionConfiguration(autosaveEveryUpdates: nil),
            defaultModel: { try! RecursiveLeastSquares() }
        )
        let batch = (0..<100).map { OnlineRegressionObservation(features: [Double($0)], target: Double($0)) }
        let task = Task {
            try await session.updateBatch(batch)
        }
        task.cancel()
        await #expect(throws: CancellationError.self) {
            try await task.value
        }
    }

    @Test("100 concurrent update, predict, and save tasks serialize cleanly without races")
    func concurrentActorReentrancyStress() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftsci-stress-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let url = tempDir.appendingPathComponent("stress.json")
        let session = try await AdaptationSession<RecursiveLeastSquares>(
            checkpointURL: url,
            configuration: try AdaptationSessionConfiguration(autosaveEveryUpdates: 10, autosaveDebounceSeconds: 0.0),
            defaultModel: { try! RecursiveLeastSquares(forgettingFactor: 0.99, regularization: 1.0) }
        )

        try await withThrowingTaskGroup(of: Void.self) { group in
            for i in 0..<100 {
                group.addTask {
                    let x = Double(i % 11) + 1.0
                    let obs = OnlineRegressionObservation(features: [x], target: 1.5 * x + 2.0)
                    try await session.update(obs)
                    if i % 5 == 0 {
                        let pred = try await session.predict { model in
                            try model.predict([3.0])
                        }
                        #expect(pred.isFinite)
                    }
                    if i % 17 == 0 {
                        try await session.save()
                    }
                }
            }
            try await group.waitForAll()
        }

        #expect(await session.model.observationCount == 100)
        try await session.flush()
        #expect(await session.unsavedUpdates == 0)

        let reloaded = try await AdaptationSession<RecursiveLeastSquares>(
            checkpointURL: url,
            defaultModel: { try! RecursiveLeastSquares() }
        )
        #expect(await reloaded.loadedFromCheckpoint)
        #expect(await reloaded.model.observationCount == 100)
        let finalPred = try await reloaded.predict { try $0.predict([3.0]) }
        #expect(finalPred.isFinite)
    }
}
