#if canImport(MLX)
import Foundation
import Testing
import SwiftDataFrame
import SwiftSafeTensors
@testable import SwiftVision

@Suite("YOLOXDetector", .serialized)
struct YOLOXDetectorTests {

    private static func randomModel() throws -> YOLOXModel {
        let directory = try #require(Bundle.module.url(forResource: "Fixtures", withExtension: nil))
        let model = YOLOXModel(configuration: .init(depth: 0.33, width: 0.0625, numClasses: 3))
        try model.loadWeights(SafeTensorsFile(contentsOf: directory.appendingPathComponent(
            "yolox-tiny-random.weights.safetensors")))
        return model
    }

    private static func gradient(width: Int, height: Int) -> ImageDataset {
        var data: [Double] = []
        for c in 0..<3 {
            for y in 0..<height {
                for x in 0..<width { data.append(Double((x * 3 + y * 5 + c * 50) % 256) / 255) }
            }
        }
        return ImageDataset(width: width, height: height, channels: 3, data: data)
    }

    @Test("Invalid class names or input sizes are rejected")
    func validation() throws {
        let model = try Self.randomModel()
        #expect(throws: VisionError.self) {
            try YOLOXDetector(model: model, classNames: ["a", "b"], inputWidth: 64, inputHeight: 64)
        }
        #expect(throws: VisionError.self) {
            try YOLOXDetector(model: model, classNames: ["a", "b", "c"], inputWidth: 60, inputHeight: 64)
        }
        #expect(yoloxCOCOClassNames.count == 80 && yoloxCOCOClassNames[2] == "car")
    }

    @Test("Detections are in image pixels, inside the image, sorted, and the same alone or batched")
    func detection() throws {
        let detector = try YOLOXDetector(model: Self.randomModel(), classNames: ["a", "b", "c"],
                                         inputWidth: 96, inputHeight: 64, confidenceThreshold: 0.0,
                                         iouThreshold: 0.5)
        let wide = Self.gradient(width: 150, height: 70)
        let tall = Self.gradient(width: 40, height: 90)
        let single = try detector.detect(image: wide)
        let batch = try detector.detect(images: [wide, tall])
        #expect(!single.isEmpty)
        #expect(single.count == batch[0].count)
        for (a, b) in zip(single, batch[0]) {
            #expect(abs(a.xMin - b.xMin) < 1e-3 && abs(a.yMax - b.yMax) < 1e-3 && a.classLabel == b.classLabel)
        }
        for (image, boxes) in zip([wide, tall], batch) {
            #expect(boxes.allSatisfy {
                $0.xMin >= 0 && $0.yMin >= 0 && $0.xMax <= Double(image.width) && $0.yMax <= Double(image.height)
            })
            #expect(zip(boxes, boxes.dropFirst()).allSatisfy { $0.confidence >= $1.confidence })
            #expect(Set(boxes.map(\.classLabel)).isSubset(of: ["a", "b", "c"]))
        }
        #expect(try detector.detect(images: []).isEmpty)
    }

    private func roundTripPersistable<M: Persistable>(_ model: M) async throws -> M {
        let file = FileManager.default.temporaryDirectory
            .appendingPathComponent("yolox-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: file) }
        try await model.save(to: file)
        return try await M.load(from: file)
    }

    @Test("YOLOXDetector Persistable save and load round-trip preserves configuration and detections")
    func persistableRoundTrip() async throws {
        let detector = try YOLOXDetector(
            model: Self.randomModel(),
            classNames: ["a", "b", "c"],
            inputWidth: 96,
            inputHeight: 64,
            confidenceThreshold: 0.0,
            iouThreshold: 0.45,
            classAgnosticNMS: true
        )
        let reloaded = try await roundTripPersistable(detector)
        #expect(reloaded.classNames == ["a", "b", "c"])
        #expect(reloaded.inputWidth == 96)
        #expect(reloaded.inputHeight == 64)
        #expect(reloaded.confidenceThreshold == 0.0)
        #expect(reloaded.iouThreshold == 0.45)
        #expect(reloaded.classAgnosticNMS == true)

        let image = Self.gradient(width: 120, height: 80)
        let originalBoxes = try detector.detect(image: image)
        let reloadedBoxes = try reloaded.detect(image: image)
        #expect(originalBoxes.count == reloadedBoxes.count)
        for (a, b) in zip(originalBoxes, reloadedBoxes) {
            #expect(a.classLabel == b.classLabel)
            #expect(abs(a.confidence - b.confidence) < 1e-5)
            #expect(abs(a.xMin - b.xMin) < 1e-4 && abs(a.yMax - b.yMax) < 1e-4)
        }
    }

    @Test("Letterboxed network input is BGR from 0 to 255 with grey 114 padding")
    func networkInput() throws {
        let red = ImageDataset(width: 2, height: 1, channels: 3, data: [1, 1, 0, 0, 0, 0])
        let (pixels, geometry) = try YOLOXDetector.letterbox(red, width: 4, height: 4)
        #expect(geometry.scale == 2)
        #expect(Array(pixels[0..<3]) == [0, 0, 255])     // top-left: BGR of pure red
        #expect(Array(pixels[(2 * 4 * 3)..<(2 * 4 * 3 + 3)]) == [114, 114, 114])  // row 2: padding
    }

    // MARK: - End to end against PyTorch YOLOX

    /// Set `SWIFTSCI_YOLOX_WEIGHTS` (converted weights and the `yolox_<size>.e2e-<dataset>.json` files
    /// from `make_detector_fixtures.py --dataset`) and `SWIFTSCI_YOLOX_E2E_DATASET` (the dataset root).
    static let weightsDirectory = ProcessInfo.processInfo.environment["SWIFTSCI_YOLOX_WEIGHTS"]
    static let datasetDirectory = ProcessInfo.processInfo.environment["SWIFTSCI_YOLOX_E2E_DATASET"]

    @Test("On a COCO-derived dataset, mAP matches PyTorch YOLOX end to end",
          .enabled(if: weightsDirectory != nil && datasetDirectory != nil,
                   "Set SWIFTSCI_YOLOX_WEIGHTS and SWIFTSCI_YOLOX_E2E_DATASET to run"),
          arguments: YOLOXModelSize.allCases)
    func endToEnd(size: YOLOXModelSize) throws {
        let weights = URL(fileURLWithPath: try #require(Self.weightsDirectory))
        let root = URL(fileURLWithPath: try #require(Self.datasetDirectory))
        let reference = weights.appendingPathComponent("yolox_\(size.rawValue).e2e-\(root.lastPathComponent).json")
        guard FileManager.default.fileExists(atPath: reference.path) else { return }

        let samples = try YOLOAnnotationParser.parseDatasetSamples(
            imagesDirectory: root.appendingPathComponent("images/val"),
            labelsDirectory: root.appendingPathComponent("labels/val"), classLabels: ["car"])
        let pytorch = try JSONDecoder().decode([String: [[Double]]].self, from: Data(contentsOf: reference))
        let pytorchPredictions = samples.map { sample in
            (pytorch[sample.imageURL.lastPathComponent] ?? []).compactMap { row -> BoundingBox? in
                let label = yoloxCOCOClassNames[Int(row[5])]
                guard label == "car" else { return nil }
                return BoundingBox(xMin: row[0], yMin: row[1], xMax: row[2], yMax: row[3],
                                   confidence: row[4], classLabel: label)
            }
        }
        let pytorchMetrics = try ObjectDetectionEvaluator.evaluate(
            predictions: pytorchPredictions, groundTruths: samples.map(\.groundTruth))

        let detector = try YOLOXDetector(size: size, weightsURL: weights.appendingPathComponent(
            "yolox_\(size.rawValue).safetensors"))
        let swiftMetrics = try detector.evaluate(samples: samples, targetClasses: ["car"])

        print("YOLOX-\(size.rawValue) on \(samples.count) images: mAP50 Swift \(swiftMetrics.map50) "
              + "PyTorch \(pytorchMetrics.map50); mAP50-95 Swift \(swiftMetrics.map50_95) "
              + "PyTorch \(pytorchMetrics.map50_95)")
        #expect(abs(swiftMetrics.map50 - pytorchMetrics.map50) < 0.01)
        #expect(abs(swiftMetrics.map50_95 - pytorchMetrics.map50_95) < 0.01)
    }
}
#endif
