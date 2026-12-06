#if canImport(MLX)
import Foundation
import MLX
import Testing
@testable import SwiftVision
@testable import SwiftYOLO

/// G-063 measurement on a real dataset: one YOLOv8n epoch at 640 px, batch 16, with the default 1 GiB cache limit,
/// starting from a lower limit left by other MLX work. Enabled when `SWIFTSCI_YOLO_MEMORY_DATASET` points to a YOLO
/// split with `images/` and `labels/` (for example a COCO validation split); prints the measured memory.
@Suite("YOLO training memory measurement (G-063)", .serialized,
       .enabled(if: ProcessInfo.processInfo.environment["SWIFTSCI_YOLO_MEMORY_DATASET"] != nil))
struct YOLOMemoryMeasurementTests {
    final class Peak: @unchecked Sendable {
        let lock = NSLock()
        var cache = 0, active = 0, batches = 0
    }

    private func measure(limit: Int?) async throws -> (peakCache: Int, peakActive: Int, cacheAfter: Int, restored: Bool, seconds: Double) {
        let root = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["SWIFTSCI_YOLO_MEMORY_DATASET"]))
        let samples = try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: root.appendingPathComponent("images"),
                                                                   labelsDirectory: root.appendingPathComponent("labels"),
                                                                   classLabels: ["car"])
        Memory.clearCache()
        Memory.cacheLimit = 64 << 20            // a low limit left by earlier MLX work (e.g. LLM inference)
        let before = Memory.cacheLimit
        let detector = YOLODetector(scale: .detection(.n), classLabels: ["car"])
        let configuration = YOLODetectionTrainingConfiguration(epochs: 1, batchSize: 16, imageSize: 640, mlxCacheLimit: limit)
        let peak = Peak()
        let start = Date()
        _ = try await detector.train(on: samples, configuration: configuration, batchProgress: { p in
            peak.lock.withLock {
                peak.cache = max(peak.cache, p.cacheMemoryBytes)
                peak.active = max(peak.active, p.activeMemoryBytes)
                peak.batches += 1
            }
        })
        return (peak.cache, peak.active, Memory.cacheMemory, Memory.cacheLimit == before, Date().timeIntervalSince(start))
    }

    @Test("The training cache stays within the limit, is released afterwards, and the previous limit returns")
    func boundedVersusUnbounded() async throws {
        let gib = { (b: Int) in String(format: "%.2f GiB", Double(b) / 1_073_741_824) }
        let bounded = try await measure(limit: 1 << 30)
        let unbounded = try await measure(limit: 64 << 30)   // effectively MLX's own (device-sized) limit
        print("G-063 bounded (1 GiB):   peak cache \(gib(bounded.peakCache)), peak active \(gib(bounded.peakActive)), "
              + "cache after \(gib(bounded.cacheAfter)), \(String(format: "%.0f", bounded.seconds)) s")
        print("G-063 unbounded (64 GiB): peak cache \(gib(unbounded.peakCache)), peak active \(gib(unbounded.peakActive)), "
              + "cache after \(gib(unbounded.cacheAfter)), \(String(format: "%.0f", unbounded.seconds)) s")
        // MLX trims its cache to the limit when it next allocates, so between allocations the cache can exceed the limit
        // by the buffers freed since; allow 25 %.
        #expect(Double(bounded.peakCache) <= 1.25 * Double(1 << 30))
        #expect(unbounded.peakCache > 4 * bounded.peakCache)
        #expect(bounded.cacheAfter == 0 && unbounded.cacheAfter == 0)
        #expect(bounded.restored && unbounded.restored)
    }
}
#endif // canImport(MLX)
