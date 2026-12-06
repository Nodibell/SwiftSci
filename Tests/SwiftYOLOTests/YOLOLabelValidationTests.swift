#if canImport(MLX)
import Foundation
import Testing
@testable import SwiftVision
@testable import SwiftYOLO

/// A malformed YOLO label throws (file and line named) instead of turning its image into background (audit A-030).
@Suite("YOLO dataset scanning rejects malformed labels")
struct YOLOLabelValidationTests {
    /// `images/` + `labels/` with a good image, an empty-label negative, and one image per entry of `bad`.
    private func makeDataset(bad: [String: String]) throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("a030-\(UUID().uuidString)")
        let images = root.appendingPathComponent("images")
        let labels = root.appendingPathComponent("labels")
        try FileManager.default.createDirectory(at: images, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: labels, withIntermediateDirectories: true)
        let all = bad.merging(["good": "0 0.5 0.5 0.2 0.2\n# comment\n\n1 0.25 0.25 0.1 0.1 0.9\n", "neg": ""]) { $1 }
        for (name, text) in all {
            try Data([0xFF, 0xD8, 0xFF]).write(to: images.appendingPathComponent("\(name).jpg"))
            try text.write(to: labels.appendingPathComponent("\(name).txt"), atomically: true, encoding: .utf8)
        }
        try "names:\n  0: car\n  1: bus\n".write(to: root.appendingPathComponent("data.yaml"), atomically: true, encoding: .utf8)
        return root
    }

    @Test("Well-formed datasets parse as before")
    func validDataset() throws {
        let root = try makeDataset(bad: [:])
        defer { try? FileManager.default.removeItem(at: root) }
        let samples = try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: root.appendingPathComponent("images"))
        #expect(samples.count == 2)
        let good = try #require(samples.first { $0.imageURL.lastPathComponent == "good.jpg" })
        #expect(good.groundTruth.map(\.classLabel) == ["car", "bus"])
    }

    @Test("Each kind of malformed line throws with file and line", arguments: [
        ("0 0.5 0.5 0.2\n", "4 fields"),
        ("0 0.1 0.1 0.2 0.1 0.3 0.3 0.1\n", "polygon"),
        ("car 0.5 0.5 0.2 0.2\n", "not an integer"),
        ("-1 0.5 0.5 0.2 0.2\n", "negative class"),
        ("7 0.5 0.5 0.2 0.2\n", "outside the 2 known classes"),
        ("0 0.5 nan 0.2 0.2\n", "finite"),
        ("0 0.5 0.5 0.2 x\n", "finite"),
        ("0 120 80 40 40\n", "normalized"),
    ])
    func malformedThrows(label: String, reason: String) throws {
        let root = try makeDataset(bad: ["bad": "0 0.5 0.5 0.2 0.2\n" + label])
        defer { try? FileManager.default.removeItem(at: root) }
        let images = root.appendingPathComponent("images")
        for scan in [
            { _ = try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: images) },
            { _ = try YOLOAnnotationParser.parseDataset(imagesDirectory: images) },
        ] {
            #expect {
                try scan()
            } throws: { error in
                let message = "\(error)"
                return message.contains("bad.txt:2") && message.contains(reason)
            }
        }
    }

    @Test("skipMalformedLabels drops the image instead of returning it as background")
    func skipDropsImage() throws {
        let root = try makeDataset(bad: ["bad": "0 0.5 0.5\n"])
        defer { try? FileManager.default.removeItem(at: root) }
        let images = root.appendingPathComponent("images")
        let samples = try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: images, skipMalformedLabels: true)
        #expect(samples.map(\.imageURL.lastPathComponent).sorted() == ["good.jpg", "neg.jpg"])
        let pairs = try YOLOAnnotationParser.parseDataset(imagesDirectory: images, skipMalformedLabels: true)
        #expect(pairs.count == 2)
        #expect(throws: VisionError.self) {
            _ = try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: images, skipMalformedLabels: false)
        }
    }

    @Test("Without known classes any non-negative class index is accepted")
    func unknownClassesAccepted() throws {
        let boxes = try YOLOAnnotationParser.validatedBoxes(text: "12 0.5 0.5 0.2 0.2\n", classLabels: [], source: "x.txt")
        #expect(boxes.map(\.classLabel) == ["class_12"])
    }

    @Test("parse(text:) stays lenient")
    func lenientParse() {
        #expect(YOLOAnnotationParser.parse(text: "0 0.5\n0 0.5 0.5 0.2 0.2\n").count == 1)
    }
}
#endif // canImport(MLX)
