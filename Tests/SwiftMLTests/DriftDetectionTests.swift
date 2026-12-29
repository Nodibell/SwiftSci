import Foundation
import Testing
@testable import SwiftML
import SwiftDataFrame

private struct TrackingLearner: IncrementalFittable, Equatable {
    typealias Observation = Double
    private(set) var observationCount: Int = 0
    private(set) var sum: Double = 0.0
    var failOnValue: Double? = nil

    mutating func update(_ observation: Double) throws {
        guard observation.isFinite else {
            throw SwiftMLError.invalidInput("non-finite")
        }
        if let failOnValue, observation == failOnValue {
            throw SwiftMLError.invalidInput("forced failure")
        }
        observationCount += 1
        sum += observation
    }
}

@Suite("DriftDetectionTests")
struct DriftDetectionTests {
    @Test("ADWINDetector stays stable on stationary stream, detects shift, and never auto-resets")
    func adwinStationaryAndShift() throws {
        var adwin = try ADWINDetector(delta: 0.002, warningDelta: 0.05, maxBuckets: 5, clock: 10, minWindowLength: 10, minSubWindowLength: 5)
        var falseDrifts = 0
        for i in 0..<200 {
            let x = 0.1 + Double(i % 2) * 0.02
            if try adwin.update(x) == .drift { falseDrifts += 1 }
        }
        #expect(falseDrifts == 0)
        #expect(adwin.observationCount == 200)

        var detected = false
        var countAtDrift = 0
        for _ in 0..<200 {
            let status = try adwin.update(1.0)
            if status == .drift {
                detected = true
                countAtDrift = adwin.observationCount
                break
            }
        }
        #expect(detected)
        #expect(adwin.status == .drift)
        // Must NOT auto-reset observationCount on drift.
        #expect(adwin.observationCount == countAtDrift)
        #expect(adwin.observationCount > 200)

        // Transactional NaN/Inf rejection
        let before = adwin
        #expect(throws: SwiftMLError.self) { _ = try adwin.update(.nan) }
        #expect(throws: SwiftMLError.self) { _ = try adwin.update(.infinity) }
        #expect(adwin == before)

        adwin.reset()
        #expect(adwin.observationCount == 0)
        #expect(adwin.windowWidth == 0)
        #expect(adwin.status == .stable)
    }

    @Test("PageHinkleyDetector detects upward shift, stays silent on stationary data, and never auto-resets")
    func pageHinkleyBehavior() throws {
        var ph = try PageHinkleyDetector(delta: 0.005, lambda: 15.0, minInstances: 20, alpha: 1.0)
        for i in 0..<150 {
            let status = try ph.update(0.1 + Double(i % 2) * 0.02)
            #expect(status == .stable)
        }

        var sawWarning = false
        var detected = false
        for _ in 0..<200 {
            let status = try ph.update(0.9)
            if status == .warning { sawWarning = true }
            if status == .drift {
                detected = true
                break
            }
        }
        #expect(sawWarning)
        #expect(detected)
        #expect(ph.status == .drift)
        #expect(ph.observationCount > 150)

        let before = ph
        #expect(throws: SwiftMLError.self) { _ = try ph.update(-.infinity) }
        #expect(ph == before)

        ph.reset()
        #expect(ph.observationCount == 0)
        #expect(ph.statistic == 0.0)
        #expect(ph.status == .stable)
    }

    @Test("ADWIN and PageHinkley satisfy restart equivalence and reject tampered persistence")
    func detectorRestartEquivalenceAndValidation() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftsci-drift-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let stream: [Double] = (0..<120).map { i in i < 60 ? 0.1 + Double(i % 3) * 0.01 : 0.85 }

        // ADWIN
        var adwinCont = try ADWINDetector(delta: 0.002, maxBuckets: 5, clock: 8)
        for v in stream { _ = try adwinCont.update(v) }

        var adwinSplit = try ADWINDetector(delta: 0.002, maxBuckets: 5, clock: 8)
        for v in stream[0..<50] { _ = try adwinSplit.update(v) }
        let adwinURL = tempDir.appendingPathComponent("adwin.json")
        try await adwinSplit.save(to: adwinURL)
        var adwinRestored = try await ADWINDetector.load(from: adwinURL)
        for v in stream[50..<120] { _ = try adwinRestored.update(v) }
        #expect(adwinRestored == adwinCont)

        // Page-Hinkley
        var phCont = try PageHinkleyDetector(delta: 0.005, lambda: 10.0, minInstances: 10)
        for v in stream { _ = try phCont.update(v) }

        var phSplit = try PageHinkleyDetector(delta: 0.005, lambda: 10.0, minInstances: 10)
        for v in stream[0..<50] { _ = try phSplit.update(v) }
        let phURL = tempDir.appendingPathComponent("ph.json")
        try await phSplit.save(to: phURL)
        var phRestored = try await PageHinkleyDetector.load(from: phURL)
        for v in stream[50..<120] { _ = try phRestored.update(v) }
        #expect(phRestored == phCont)

        // Swapped modelKind rejected
        await #expect(throws: SwiftMLError.self) {
            _ = try await PageHinkleyDetector.load(from: adwinURL)
        }
        await #expect(throws: SwiftMLError.self) {
            _ = try await ADWINDetector.load(from: phURL)
        }

        // Invalid bucket width in ADWIN JSON rejected
        let badAdwinURL = tempDir.appendingPathComponent("bad_adwin.json")
        let badAdwinJSON = """
        {"featureCount":0,"modelKind":"adwin_detector_v1","observationCount":5,"payload":{"buckets":[[{"total":1.0,"variance":0.0,"width":2}]],"clock":8,"delta":0.002,"maxBuckets":5,"minSubWindowLength":5,"minWindowLength":10,"status":"stable"},"schemaVersion":1}
        """
        try Data(badAdwinJSON.utf8).write(to: badAdwinURL)
        await #expect(throws: SwiftMLError.self) {
            _ = try await ADWINDetector.load(from: badAdwinURL)
        }
    }

    @Test("DriftAwareLearner supports notifyOnly, resetOnDrift, shadowReplace, and transactional rollback")
    func driftAwareLearnerPolicies() throws {
        // notifyOnly keeps accumulating without resetting active model
        var notify = DriftAwareLearner(
            initialModel: TrackingLearner(),
            detector: try PageHinkleyDetector(delta: 0.0, lambda: 1.0, minInstances: 3),
            policy: .notifyOnly,
            makeFreshModel: { TrackingLearner() }
        )
        for x in [0.0, 0.0, 0.0, 5.0, 5.0, 5.0] {
            _ = try notify.update(x) { _, obs in obs }
        }
        #expect(notify.driftCount >= 1)
        #expect(notify.model.observationCount == 6)

        // resetOnDrift replaces model on drift
        var resetLearner = DriftAwareLearner(
            initialModel: TrackingLearner(),
            detector: try PageHinkleyDetector(delta: 0.0, lambda: 1.0, minInstances: 3),
            policy: .resetOnDrift,
            makeFreshModel: { TrackingLearner() }
        )
        for x in [0.0, 0.0, 0.0, 5.0, 5.0, 5.0] {
            _ = try resetLearner.update(x) { _, obs in obs }
        }
        #expect(resetLearner.driftCount >= 1)
        #expect(resetLearner.model.observationCount < 6)

        // shadowReplace promotes shadow model on drift
        var shadow = DriftAwareLearner(
            initialModel: TrackingLearner(),
            detector: try PageHinkleyDetector(delta: 0.0, lambda: 2.0, warningLambda: 0.5, minInstances: 3),
            policy: .shadowReplace,
            makeFreshModel: { TrackingLearner() }
        )
        for x in [0.0, 0.0, 0.0, 1.0, 1.0, 4.0, 4.0] {
            _ = try shadow.update(x) { _, obs in obs }
        }
        #expect(shadow.driftCount >= 1)
        #expect(shadow.shadowModel == nil)
        #expect(shadow.model.observationCount < 7)

        // Transactional rollback when model.update throws
        var failing = TrackingLearner()
        failing.failOnValue = 99.0
        var guarded = DriftAwareLearner(
            initialModel: failing,
            detector: try PageHinkleyDetector(delta: 0.0, lambda: 1.0, minInstances: 2),
            policy: .notifyOnly,
            makeFreshModel: { TrackingLearner() }
        )
        _ = try guarded.update(1.0) { _, obs in obs }
        let beforeObs = guarded.detector.observationCount
        let beforeModel = guarded.model
        #expect(throws: SwiftMLError.self) {
            _ = try guarded.update(99.0) { _, obs in obs }
        }
        #expect(guarded.detector.observationCount == beforeObs)
        #expect(guarded.model == beforeModel)
    }
}
