import Foundation
import Testing
@testable import SwiftPreprocessing
import SwiftDataFrame

@Suite("OnlineStandardScalerTests")
struct OnlineStandardScalerTests {
    private static func approx(_ a: Double, _ b: Double, tol: Double = 1e-12) -> Bool {
        abs(a - b) <= tol
    }

    @Test("Welford online moments match batch StandardScaler within 1e-12")
    func welfordParityWithBatch() throws {
        let rows: [[Double]] = [
            [1.0, 100.0, 7.0],
            [2.0, 105.0, 7.0],
            [3.0, 110.0, 7.0],
            [5.0, 120.0, 7.0],
            [9.0, 140.0, 7.0],
            [12.0, 155.0, 7.0]
        ]
        var batch = StandardScaler()
        try batch.fit(rows)
        let batchTransformed = try batch.transform(rows)

        var online = try OnlineStandardScaler()
        try online.update(contentsOf: rows)
        let onlineTransformed = try online.transform(rows)

        #expect(online.featureCount == 3)
        #expect(online.observationCount == rows.count)
        // Constant third column uses 1.0 floor matching StandardScaler.
        #expect(online.standardDeviations[2] == 1.0)

        for r in 0..<rows.count {
            for c in 0..<3 {
                #expect(Self.approx(onlineTransformed[r][c], batchTransformed[r][c], tol: 1e-12))
            }
            let recovered = try online.inverseTransform(onlineTransformed[r])
            for c in 0..<3 {
                #expect(Self.approx(recovered[c], rows[r][c], tol: 1e-11))
            }
        }
    }

    @Test("Chan parallel merge matches sequential updates within 1e-12")
    func chanParallelMergeParity() throws {
        let rows: [[Double]] = (0..<80).map { i in
            let x = Double(i) * 0.37 - 12.0
            let y = sin(Double(i) * 0.21) * 50.0 + 1000.0
            return [x, y]
        }

        var seq = try OnlineStandardScaler()
        try seq.update(contentsOf: rows)

        var partA = try OnlineStandardScaler()
        var partB = try OnlineStandardScaler()
        try partA.update(contentsOf: rows[0..<27])
        try partB.update(contentsOf: rows[27..<80])
        try partA.merge(partB)

        #expect(partA.observationCount == seq.observationCount)
        for j in 0..<2 {
            #expect(Self.approx(partA.means[j], seq.means[j], tol: 1e-12))
            #expect(Self.approx(partA.variances[j], seq.variances[j], tol: 1e-12))
            #expect(Self.approx(partA.standardDeviations[j], seq.standardDeviations[j], tol: 1e-12))
        }
    }

    @Test("Non-finite and mismatched inputs throw transactionally without mutating state")
    func transactionalValidation() throws {
        var scaler = try OnlineStandardScaler()
        #expect(throws: SwiftMLError.modelNotFitted) {
            _ = try scaler.transform([1.0, 2.0])
        }
        try scaler.update([1.0, 2.0])
        let snapshot = scaler

        #expect(throws: SwiftMLError.emptyInput) {
            try scaler.update([])
        }
        #expect(throws: SwiftMLError.self) {
            try scaler.update([.nan, 3.0])
        }
        #expect(throws: SwiftMLError.self) {
            try scaler.update([3.0, .infinity])
        }
        #expect(throws: SwiftMLError.dimensionMismatch(expected: 2, got: 3)) {
            try scaler.update([1.0, 2.0, 3.0])
        }
        #expect(scaler == snapshot)
    }

    @Test("Persistence satisfies exact restart equivalence and rejects tampered state")
    func restartEquivalenceAndAdversarialLoad() async throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("swiftsci-onlinescaler-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let rows: [[Double]] = (0..<60).map { i in
            [Double(i) * 1.3, cos(Double(i) * 0.4) * 10.0]
        }

        var continuous = try OnlineStandardScaler()
        try continuous.update(contentsOf: rows)

        var split = try OnlineStandardScaler()
        try split.update(contentsOf: rows[0..<25])
        let url = tempDir.appendingPathComponent("scaler.json")
        try await split.save(to: url)

        var restored = try await OnlineStandardScaler.load(from: url)
        try restored.update(contentsOf: rows[25..<60])

        #expect(restored.observationCount == continuous.observationCount)
        for j in 0..<2 {
            #expect(Self.approx(restored.means[j], continuous.means[j], tol: 1e-12))
            #expect(Self.approx(restored.standardDeviations[j], continuous.standardDeviations[j], tol: 1e-12))
        }

        // Tampered negative m2 must be rejected
        let badURL = tempDir.appendingPathComponent("bad_m2.json")
        let badJSON = """
        {"featureCount":2,"modelKind":"online_standard_scaler_v1","observationCount":5,"payload":{"m2":[1.0,-0.5],"means":[0.0,0.0]},"schemaVersion":1}
        """
        try Data(badJSON.utf8).write(to: badURL)
        await #expect(throws: SwiftMLError.self) {
            _ = try await OnlineStandardScaler.load(from: badURL)
        }

        // Version mismatch rejected
        let badVerURL = tempDir.appendingPathComponent("bad_ver.json")
        let badVerJSON = """
        {"featureCount":2,"modelKind":"online_standard_scaler_v1","observationCount":5,"payload":{"m2":[1.0,1.0],"means":[0.0,0.0]},"schemaVersion":7}
        """
        try Data(badVerJSON.utf8).write(to: badVerURL)
        await #expect(throws: SwiftMLError.self) {
            _ = try await OnlineStandardScaler.load(from: badVerURL)
        }
    }
}
