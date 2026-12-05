import Testing
import Foundation
@testable import SwiftDetection
@testable import SwiftVision

/// G-054: sampling cap, deterministic splits, and empty-vs-missing label semantics for YOLO datasets.
@Suite("YOLO dataset sampling & label semantics (G-054)")
struct YOLODatasetSamplingTests {

    /// Builds `images/` + `labels/` with `positives` labelled, `negatives` empty-label, and `unlabeled` images.
    private func makeDataset(positives: Int, negatives: Int, unlabeled: Int) throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("g054-\(UUID().uuidString)")
        let images = root.appendingPathComponent("images")
        let labels = root.appendingPathComponent("labels")
        try FileManager.default.createDirectory(at: images, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: labels, withIntermediateDirectories: true)
        func image(_ name: String) throws { try Data([0xFF, 0xD8, 0xFF]).write(to: images.appendingPathComponent("\(name).jpg")) }
        for i in 0..<positives {
            try image("pos_\(i)")
            try "0 0.5 0.5 0.2 0.2\n".write(to: labels.appendingPathComponent("pos_\(i).txt"), atomically: true, encoding: .utf8)
        }
        for i in 0..<negatives {
            try image("neg_\(i)")
            try "".write(to: labels.appendingPathComponent("neg_\(i).txt"), atomically: true, encoding: .utf8)
        }
        for i in 0..<unlabeled { try image("unl_\(i)") }
        try "names:\n  0: car\n".write(to: root.appendingPathComponent("data.yaml"), atomically: true, encoding: .utf8)
        return root
    }

    @Test("Empty label files are negative examples; missing label files are unannotated")
    func emptyVersusMissing() throws {
        let root = try makeDataset(positives: 2, negatives: 2, unlabeled: 2)
        defer { try? FileManager.default.removeItem(at: root) }
        let samples = try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: root.appendingPathComponent("images"))
        #expect(samples.count == 6)
        for sample in samples {
            let name = sample.imageURL.deletingPathExtension().lastPathComponent
            switch name.prefix(3) {
            case "pos":
                #expect(sample.hasLabelFile && !sample.isNegativeExample)
                #expect(sample.groundTruth.map(\.classLabel) == ["car"])
            case "neg":
                #expect(sample.hasLabelFile && sample.isNegativeExample && sample.groundTruth.isEmpty)
            default:
                #expect(!sample.hasLabelFile && !sample.isNegativeExample && sample.groundTruth.isEmpty)
            }
        }
    }

    @Test("parseDataset output is unchanged and matches the sample scan")
    func legacyParity() throws {
        let root = try makeDataset(positives: 3, negatives: 2, unlabeled: 1)
        defer { try? FileManager.default.removeItem(at: root) }
        let images = root.appendingPathComponent("images")
        let legacy = try YOLOAnnotationParser.parseDataset(imagesDirectory: images)
        let samples = try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: images)
        #expect(legacy.map(\.imageURL) == samples.map(\.imageURL))
        #expect(legacy.map(\.groundTruth) == samples.map(\.groundTruth))
    }

    @Test("maxImages draws a deterministic seeded subset in scan order")
    func maxImagesSampling() throws {
        let root = try makeDataset(positives: 20, negatives: 10, unlabeled: 0)
        defer { try? FileManager.default.removeItem(at: root) }
        let images = root.appendingPathComponent("images")
        let all = try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: images)
        let a = try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: images, maxImages: 7, seed: 1)
        let b = try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: images, maxImages: 7, seed: 1)
        let c = try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: images, maxImages: 7, seed: 2)
        #expect(a.count == 7)
        #expect(a == b)
        #expect(a != c)
        let order = Dictionary(uniqueKeysWithValues: all.enumerated().map { ($0.element.imageURL, $0.offset) })
        let positions = a.map { order[$0.imageURL]! }
        #expect(positions == positions.sorted())
        #expect(try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: images, maxImages: 100) == all)
        #expect(try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: images, maxImages: 0).isEmpty)
        #expect(throws: VisionError.self) {
            try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: images, maxImages: -1)
        }
    }

    @Test("Sampling selects uniformly: every image appears across seeds")
    func samplingCoverage() {
        let elements = Array(0..<10)
        var counts = [Int](repeating: 0, count: 10)
        for seed in 0..<2000 {
            for e in YOLODatasetSampling.sample(elements, count: 3, seed: UInt64(seed)) { counts[e] += 1 }
        }
        // Expected 600 per element; a 5-sigma band (±~100) rejects positional bias.
        #expect(counts.allSatisfy { abs($0 - 600) < 110 }, "\(counts)")
    }

    @Test("splitDataset is stratified by positive / negative / unannotated and deterministic")
    func stratifiedSplit() throws {
        let root = try makeDataset(positives: 20, negatives: 10, unlabeled: 5)
        defer { try? FileManager.default.removeItem(at: root) }
        let samples = try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: root.appendingPathComponent("images"))
        let split = try YOLOAnnotationParser.splitDataset(samples, validationFraction: 0.2, seed: 9)
        #expect(split.validation.filter { !$0.groundTruth.isEmpty }.count == 4)
        #expect(split.validation.filter(\.isNegativeExample).count == 2)
        #expect(split.validation.filter { !$0.hasLabelFile }.count == 1)
        #expect(split.train.count + split.validation.count == samples.count)
        #expect(Set(split.train.map(\.imageURL)).isDisjoint(with: split.validation.map(\.imageURL)))
        #expect(try YOLOAnnotationParser.splitDataset(samples, validationFraction: 0.2, seed: 9) == split)
        #expect(try YOLOAnnotationParser.splitDataset(samples, validationFraction: 0).validation.isEmpty)
        #expect(try YOLOAnnotationParser.splitDataset(samples, validationFraction: 1).train.isEmpty)
        for bad in [-0.1, 1.1, Double.nan] {
            #expect(throws: VisionError.self) { try YOLOAnnotationParser.splitDataset(samples, validationFraction: bad) }
        }
    }

    @Test("Negative-only validation sets evaluate without errors")
    func negativeOnlyEvaluation() throws {
        let metrics = try ObjectDetectionEvaluator.evaluate(predictions: [[], []], groundTruths: [[], []])
        #expect(metrics.map50 == 0 && metrics.totalGroundTruths == 0 && metrics.totalDetections == 0)
        let falsePositive = BoundingBox(xMin: 0, yMin: 0, xMax: 1, yMax: 1, confidence: 0.9, classLabel: "car")
        let fp = try ObjectDetectionEvaluator.evaluate(predictions: [[falsePositive], []], groundTruths: [[], []])
        #expect(fp.totalDetections == 1 && fp.predictionOnlyClasses == ["car"] && fp.precision == 0)
    }
}
