#if canImport(MLX)
import Foundation
import MLX
import MLXNN
import Testing
@testable import SwiftVision
@testable import SwiftYOLO

@Suite("YOLO checkpoints and inference size (G-059, G-060)")
struct YOLOCheckpointTests {

    private func temporaryFile(_ name: String) -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("yolo-ckpt-\(UUID().uuidString)-\(name)")
    }

    @Test("Model size is inferred from the first convolution for every size and both layouts")
    func sizeInference() throws {
        for size in YOLOSize.allCases {
            let width = YOLOScale.detection(size).channels(64)
            let ultralytics = try YOLOCheckpointInfo.describe(
                shapes: ["model.0.conv.weight": [width, 3, 3, 3], "model.22.cv3.0.2.bias": [5]],
                metadata: ["task": "detect", "imgsz": "[320, 320]", "names": "{0: 'a', 1: 'b', 2: 'c', 3: 'd', 4: 'e'}"])
            #expect(ultralytics == YOLOCheckpointInfo(task: .detect, size: size, classLabels: ["a", "b", "c", "d", "e"],
                                                      imageSize: 320))
            let swiftsci = try YOLOCheckpointInfo.describe(
                shapes: ["b0.conv.weight": [width, 3, 3, 3], "head.linear.bias": [2]], metadata: [:])
            #expect(swiftsci == YOLOCheckpointInfo(task: .classify, size: size, classLabels: ["class_0", "class_1"],
                                                   imageSize: nil))
        }
        #expect(throws: VisionError.self) {
            _ = try YOLOCheckpointInfo.describe(shapes: ["model.0.conv.weight": [16, 3, 3, 3]], metadata: [:])
        }
        #expect(throws: VisionError.self) {
            _ = try YOLOCheckpointInfo.describe(shapes: ["model.0.conv.weight": [24, 3, 3, 3], "model.22.cv3.0.2.bias": [1]],
                                                metadata: [:])
        }
    }

    @Test("A saved detector reopens with its size, class names and input size, and identical outputs")
    func detectorRoundTrip() async throws {
        MLXRandom.seed(11)
        let detector = YOLODetector(scale: .detection(.s), classLabels: ["car", "bus"], imageSize: 96)
        #expect(await detector.imageSize == 96)
        let file = temporaryFile("det.safetensors")
        defer { try? FileManager.default.removeItem(at: file) }
        try await detector.saveWeights(to: file)
        #expect(try YOLOCheckpointInfo.read(contentsOf: file)
                == YOLOCheckpointInfo(task: .detect, size: .s, classLabels: ["car", "bus"], imageSize: 96))

        let reopened = try await YOLODetector.load(contentsOf: file, confidenceThreshold: 0)
        #expect(reopened.scale == .detection(.s))
        #expect(await reopened.classLabels == ["car", "bus"])
        #expect(await reopened.imageSize == 96)
        let image = ImageDataset(width: 120, height: 80, channels: 3,
                                 data: (0..<(120 * 80 * 3)).map { Double($0 % 251) / 251 })
        let a = try await YOLODetector(scale: .detection(.s), confidenceThreshold: 0, classLabels: ["car", "bus"],
                                         imageSize: 96).withWeights(from: file).detect(image: image)
        let b = try await reopened.detect(image: image)
        #expect(a == b)
        #expect(!b.isEmpty && b.allSatisfy { $0.xMin >= 0 && $0.xMax <= 1 && $0.yMin >= 0 && $0.yMax <= 1 })

        let onnx = temporaryFile("det.onnx")
        defer { try? FileManager.default.removeItem(at: onnx) }
        try await reopened.exportONNX(to: onnx)   // defaults to the detector's 96 px
        #expect(try YOLOCheckpointInfo.read(contentsOf: onnx)
                == YOLOCheckpointInfo(task: .detect, size: .s, classLabels: ["car", "bus"], imageSize: 96))
        await #expect(throws: VisionError.self) { _ = try await YOLOClassifier.load(contentsOf: file) }
    }

    @Test("A saved classifier reopens with its size, class names and input size")
    func classifierRoundTrip() async throws {
        let classifier = YOLOClassifier(scale: .classification(.m), classLabels: ["cat", "dog", "fox"], imageSize: 64)
        let file = temporaryFile("cls.safetensors")
        defer { try? FileManager.default.removeItem(at: file) }
        try await classifier.saveWeights(to: file)
        let reopened = try await YOLOClassifier.load(contentsOf: file)
        #expect(reopened.scale == .classification(.m))
        #expect(reopened.preprocessor.size == 64)
        #expect(await reopened.classLabels == ["cat", "dog", "fox"])
        await #expect(throws: VisionError.self) { _ = try await YOLODetector.load(contentsOf: file) }
    }

    private func roundTripPersistable<M: Persistable>(_ model: M, ext: String = "safetensors") async throws -> M {
        let file = temporaryFile("persistable.\(ext)")
        defer { try? FileManager.default.removeItem(at: file) }
        try await model.save(to: file)
        return try await M.load(from: file)
    }

    @Test("YOLODetector and YOLOClassifier conform to Persistable")
    func persistableConformanceRoundTrip() async throws {
        MLXRandom.seed(33)
        let detector = YOLODetector(scale: .detection(.n), classLabels: ["car", "truck"], imageSize: 64)
        let reopenedDetector = try await roundTripPersistable(detector)
        #expect(reopenedDetector.scale == .detection(.n))
        #expect(await reopenedDetector.classLabels == ["car", "truck"])
        #expect(await reopenedDetector.imageSize == 64)

        let classifier = YOLOClassifier(scale: .classification(.n), classLabels: ["a", "b"], imageSize: 64)
        let image = ImageDataset(width: 64, height: 64, channels: 3, data: [Double](repeating: 0.5, count: 64 * 64 * 3))
        let expectedProbs = try await classifier.probabilities(image: image)
        let reopenedClassifier = try await roundTripPersistable(classifier)
        let actualProbs = try await reopenedClassifier.probabilities(image: image)
        #expect(zip(expectedProbs, actualProbs).allSatisfy { abs($0 - $1) < 1e-6 })
    }

    @Test("Converted Ultralytics SafeTensors and classifier ONNX exports describe and reopen correctly")
    func ultralyticsAndONNXClassifier() async throws {
        MLXRandom.seed(21)
        let original = YOLOClassifier(scale: .classification(.s), classLabels: ["cat", "dog"], imageSize: 64)
        let image = ImageDataset(width: 70, height: 50, channels: 3, data: (0..<(70 * 50 * 3)).map { Double($0 % 89) / 89 })
        let expected = try await original.probabilities(image: image)

        // An Ultralytics state dict as `yolo_checkpoint_to_safetensors.py` writes it: `model.N…` keys, PyTorch layout.
        let saved = temporaryFile("own.safetensors")
        defer { try? FileManager.default.removeItem(at: saved) }
        try await original.saveWeights(to: saved)
        let (ownArrays, _) = try MLX.loadArraysAndMetadata(url: saved)
        var converted: [String: MLXArray] = [:]
        for (key, value) in ownArrays {
            let name = key.replacingOccurrences(of: "head.conv", with: "model.9.conv")
                .replacingOccurrences(of: "head.linear", with: "model.9.linear")
                .replacingOccurrences(of: "bottleneckList", with: "m")
                .replacingOccurrences(of: #"^b(\d)"#, with: "model.$1", options: .regularExpression)
            converted[name] = value.ndim == 4 ? value.transposed(0, 3, 1, 2) : value
        }
        let ultralytics = temporaryFile("ultra.safetensors")
        defer { try? FileManager.default.removeItem(at: ultralytics) }
        try MLX.save(arrays: converted, metadata: ["names": "{0: 'cat', 1: 'dog'}"], url: ultralytics)
        #expect(try YOLOCheckpointInfo.read(contentsOf: ultralytics)
                == YOLOCheckpointInfo(task: .classify, size: .s, classLabels: ["cat", "dog"], imageSize: nil))
        let reopened = try await YOLOClassifier.load(contentsOf: ultralytics)
        #expect(reopened.preprocessor.size == 224)   // no recorded size: the classification default
        let sameSize = YOLOClassifier(scale: .classification(.s), classLabels: ["cat", "dog"], imageSize: 64)
        try await sameSize.loadWeights(contentsOf: ultralytics)
        let got = try await sameSize.probabilities(image: image)
        #expect(zip(expected, got).allSatisfy { abs($0 - $1) < 1e-6 })

        let onnx = temporaryFile("cls.onnx")
        defer { try? FileManager.default.removeItem(at: onnx) }
        try await original.exportONNX(to: onnx)
        #expect(try YOLOCheckpointInfo.read(contentsOf: onnx)
                == YOLOCheckpointInfo(task: .classify, size: .s, classLabels: ["cat", "dog"], imageSize: 64))
        let fromONNX = try await YOLOClassifier.load(contentsOf: onnx)
        let onnxProbabilities = try await fromONNX.probabilities(image: image)
        #expect(zip(expected, onnxProbabilities).allSatisfy { abs($0 - $1) < 1e-4 })
    }

    @Test("Broken, truncated and non-YOLO files fail with VisionError; missing class metadata gives placeholders")
    func invalidFiles() throws {
        let garbage = temporaryFile("garbage.onnx")
        let truncated = temporaryFile("truncated.safetensors")
        let foreign = temporaryFile("foreign.safetensors")
        defer { for f in [garbage, truncated, foreign] { try? FileManager.default.removeItem(at: f) } }
        try Data((0..<4096).map { UInt8(truncatingIfNeeded: $0 &* 2654435761 >> 7) }).write(to: garbage)
        try Data([0x10, 0, 0, 0, 0, 0, 0, 0, 0x7B]).write(to: truncated)
        try MLX.save(arrays: ["encoder.weight": MLXArray.zeros([4, 4])], url: foreign)
        for file in [garbage, truncated, foreign, temporaryFile("missing.safetensors"), temporaryFile("weights.pt")] {
            #expect(throws: VisionError.self) { _ = try YOLOCheckpointInfo.read(contentsOf: file) }
        }
        let anonymous = try YOLOCheckpointInfo.describe(
            shapes: ["model.0.conv.weight": [16, 3, 3, 3], "model.22.cv3.0.2.bias": [3]], metadata: [:])
        #expect(anonymous.classLabels == ["class_0", "class_1", "class_2"] && anonymous.imageSize == nil)
    }

    @Test("Inference sizes round up to a multiple of 32")
    func sizeRounding() async {
        #expect(await YOLODetector(scale: .detection(.n), imageSize: 100).imageSize == 128)
        #expect(await YOLODetector(scale: .detection(.n), imageSize: 0).imageSize == 32)
        #expect(await YOLODetector().imageSize == 640)
    }
}

@Suite("YOLO training checkpoints and cancellation (G-064)")
struct YOLOTrainingCheckpointTests {
    private func folder(_ name: String) -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("yolo-g064-\(UUID().uuidString)-\(name)")
    }

    /// Image-folder split with solid red (`car`) and blue (`background`) images.
    private func classificationSet(_ root: URL, count: Int) throws -> YOLOClassificationDataset {
        for (name, value) in [("background", 0.2), ("car", 0.8)] {
            let dir = root.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            for i in 0..<count {
                let png = try #require(ImageDataset(width: 16, height: 16, channels: 3,
                                                    data: [Double](repeating: value + Double(i) * 0.001, count: 768)).toPNGData())
                try png.write(to: dir.appendingPathComponent("\(i).png"))
            }
        }
        return try YOLOClassificationDataset(directory: root)
    }

    private func probe(_ classifier: YOLOClassifier) async throws -> [Double] {
        try await classifier.probabilities(image: ImageDataset(width: 20, height: 20, channels: 3,
                                                               data: (0..<1200).map { Double($0 % 97) / 97 }))
    }

    @Test("Checkpoints: last, best and periodic epochs are written and best reopens to the kept model")
    func checkpointsWritten() async throws {
        let root = folder("cls")
        defer { try? FileManager.default.removeItem(at: root) }
        let data = try classificationSet(root.appendingPathComponent("data"), count: 4)
        let checkpoints = root.appendingPathComponent("weights")
        let classifier = YOLOClassifier(scale: .classification(.n), classLabels: data.classNames, imageSize: 32)
        var configuration = YOLOClassificationTrainingConfiguration(epochs: 3, batchSize: 4, workers: 2,
                                                                    checkpointDirectory: checkpoints, checkpointPeriod: 2)
        configuration.optimization.warmupEpochs = 0
        let report = try await classifier.train(on: data, validation: data, configuration: configuration)
        let files = Set(try FileManager.default.contentsOfDirectory(atPath: checkpoints.path))
        #expect(files == ["last.safetensors", "best.safetensors", "epoch_2.safetensors", "last.training.safetensors"])
        #expect(report.bestCheckpoint == checkpoints.appendingPathComponent("best.safetensors"))
        #expect(report.trainingCheckpoint == checkpoints.appendingPathComponent("last.training.safetensors"))
        #expect(report.epochs.map { $0.checkpoint?.lastPathComponent } == [nil, "epoch_2.safetensors", nil])
        #expect(report.epochs.filter(\.isBest).last?.epoch == report.selectedEpoch)
        let reopened = try await YOLOClassifier.load(contentsOf: try #require(report.bestCheckpoint))
        let a = try await probe(classifier), b = try await probe(reopened)
        #expect(zip(a, b).allSatisfy { abs($0 - $1) < 1e-6 })
        #expect(try YOLOCheckpointInfo.read(contentsOf: try #require(report.lastCheckpoint)).classLabels == ["background", "car"])
    }

    @Test("Cancelling after an epoch keeps the best epoch; cancelling inside the first epoch restores the start")
    func cancellation() async throws {
        let root = folder("cancel")
        defer { try? FileManager.default.removeItem(at: root) }
        let data = try classificationSet(root.appendingPathComponent("data"), count: 4)
        let checkpoints = root.appendingPathComponent("weights")

        let afterEpoch = YOLOClassifier(scale: .classification(.n), classLabels: data.classNames, imageSize: 32)
        let configuration = YOLOClassificationTrainingConfiguration(epochs: 5, batchSize: 4, workers: 2,
                                                                    checkpointDirectory: checkpoints)
        await #expect(throws: CancellationError.self) {
            _ = try await afterEpoch.train(on: data, validation: data, configuration: configuration, progress: { _ in
                withUnsafeCurrentTask { $0?.cancel() }
            })
        }
        let best = try await YOLOClassifier.load(contentsOf: checkpoints.appendingPathComponent("best.safetensors"))
        let kept = try await probe(afterEpoch), saved = try await probe(best)
        #expect(zip(kept, saved).allSatisfy { abs($0 - $1) < 1e-6 })

        let early = YOLOClassifier(scale: .classification(.n), classLabels: data.classNames, imageSize: 32)
        let before = try await probe(early)
        await #expect(throws: CancellationError.self) {
            _ = try await early.train(on: data, configuration: YOLOClassificationTrainingConfiguration(epochs: 3, batchSize: 2,
                                                                                                    workers: 2),
                                      batchProgress: { _ in withUnsafeCurrentTask { $0?.cancel() } })
        }
        let after = try await probe(early)
        #expect(zip(before, after).allSatisfy { abs($0 - $1) < 1e-6 })
    }

    @Test("A training failure after an epoch leaves the best epoch in the model and rethrows")
    func failureKeepsBest() async throws {
        let root = folder("fail")
        defer { try? FileManager.default.removeItem(at: root) }
        let dataRoot = root.appendingPathComponent("data")
        let data = try classificationSet(dataRoot, count: 4)
        let checkpoints = root.appendingPathComponent("weights")
        let classifier = YOLOClassifier(scale: .classification(.n), classLabels: data.classNames, imageSize: 32)
        let configuration = YOLOClassificationTrainingConfiguration(epochs: 4, batchSize: 4, workers: 2,
                                                                    checkpointDirectory: checkpoints)
        let images = data.samples.map(\.url)
        await #expect(throws: VisionError.self) {
            _ = try await classifier.train(on: data, validation: data, configuration: configuration, progress: { _ in
                // Corrupt every training image after the first epoch: the next epoch fails to decode.
                for url in images { try? Data("not an image".utf8).write(to: url) }
            })
        }
        let best = try await YOLOClassifier.load(contentsOf: checkpoints.appendingPathComponent("best.safetensors"))
        let kept = try await probe(classifier), saved = try await probe(best)
        #expect(zip(kept, saved).allSatisfy { abs($0 - $1) < 1e-6 })
    }

    @Test("Detector training writes checkpoints that reopen with the training size")
    func detectorCheckpoints() async throws {
        let root = folder("det")
        defer { try? FileManager.default.removeItem(at: root) }
        let images = root.appendingPathComponent("images"), labels = root.appendingPathComponent("labels")
        try FileManager.default.createDirectory(at: images, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: labels, withIntermediateDirectories: true)
        for i in 0..<4 {
            var pixels = [Double](repeating: 0.5, count: 64 * 64 * 3)
            for y in 16..<40 { for x in (8 + i)..<(32 + i) { pixels[y * 64 + x] = 1; pixels[4096 + y * 64 + x] = 0 } }
            try #require(ImageDataset(width: 64, height: 64, channels: 3, data: pixels).toPNGData())
                .write(to: images.appendingPathComponent("\(i).png"))
            try String(format: "0 %.4f 0.4375 0.375 0.375", (20.0 + Double(i)) / 64)
                .write(to: labels.appendingPathComponent("\(i).txt"), atomically: true, encoding: .utf8)
        }
        let samples = try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: images, labelsDirectory: labels,
                                                                   classLabels: ["box"])
        let checkpoints = root.appendingPathComponent("weights")
        let detector = YOLODetector(scale: .detection(.n), classLabels: ["box"])
        let report = try await detector.train(on: samples, validation: samples, configuration: YOLODetectionTrainingConfiguration(
            epochs: 2, batchSize: 4, imageSize: 64, workers: 2, checkpointDirectory: checkpoints, checkpointPeriod: 1))
        #expect(Set(try FileManager.default.contentsOfDirectory(atPath: checkpoints.path))
                == ["last.safetensors", "best.safetensors", "epoch_1.safetensors", "epoch_2.safetensors",
                    "last.training.safetensors"])
        #expect(report.trainingCheckpoint == checkpoints.appendingPathComponent("last.training.safetensors"))
        let reopened = try await YOLODetector.load(contentsOf: try #require(report.bestCheckpoint))
        #expect(await reopened.imageSize == 64)
        #expect(await reopened.classLabels == ["box"])
    }
}

extension YOLODetector {
    /// Loads weights and returns the detector, for concise tests.
    func withWeights(from url: URL) throws -> YOLODetector {
        try loadWeights(contentsOf: url)
        return self
    }
}

@Suite("YOLO model names (G-069)")
struct YOLOModelNameTests {
    @Test("Scales, models and checkpoint descriptions report Ultralytics-style names")
    func names() {
        #expect(YOLOScale.detection(.n).displayName == "YOLOv8n")
        #expect(YOLOScale.detection(.s, architecture: .yolo11).displayName == "YOLO11s")
        #expect(YOLOScale.classification(.x, architecture: .yolo11).displayName == "YOLO11x")
        #expect(YOLODetector(scale: .detection(.n, architecture: .yolo11)).modelName == "YOLO11n")
        #expect(YOLOClassifier(scale: .classification(.m), numClasses: 2, imageSize: 32).modelName == "YOLOv8m-cls")
        let detect = YOLOCheckpointInfo(task: .detect, size: .l, classLabels: [], imageSize: nil, architecture: .yolo11)
        let classify = YOLOCheckpointInfo(task: .classify, size: .s, classLabels: [], imageSize: nil)
        #expect(detect.modelName == "YOLO11l")
        #expect(classify.modelName == "YOLOv8s-cls")
    }

    @Test("YOLOSize and YOLOArchitecture preserve RawRepresentable, CaseIterable, Hashable, and single-string Codable")
    func yoloOptionStructs() throws {
        #expect(YOLOSize.allCases == [.n, .s, .m, .l, .x])
        #expect(YOLOArchitecture.allCases == [.yolov8, .yolo11])
        #expect(Set(YOLOSize.allCases).count == 5)
        #expect(Set(YOLOArchitecture.allCases).count == 2)
        #expect(YOLOSize(rawValue: "unknown") == nil)
        #expect(YOLOArchitecture(rawValue: "yolov99") == nil)

        let encoder = JSONEncoder()
        let decoder = JSONDecoder()

        for size in YOLOSize.allCases {
            #expect(YOLOSize(rawValue: size.rawValue) == size)
            let encoded = try encoder.encode(size)
            #expect(String(data: encoded, encoding: .utf8) == "\"\(size.rawValue)\"")
            #expect(try decoder.decode(YOLOSize.self, from: encoded) == size)
        }
        #expect(throws: DecodingError.self) {
            _ = try decoder.decode(YOLOSize.self, from: Data(#""xxl""#.utf8))
        }

        for arch in YOLOArchitecture.allCases {
            #expect(YOLOArchitecture(rawValue: arch.rawValue) == arch)
            let encoded = try encoder.encode(arch)
            #expect(String(data: encoded, encoding: .utf8) == "\"\(arch.rawValue)\"")
            #expect(try decoder.decode(YOLOArchitecture.self, from: encoded) == arch)
        }
        #expect(throws: DecodingError.self) {
            _ = try decoder.decode(YOLOArchitecture.self, from: Data(#""yolov99""#.utf8))
        }
    }
}
#endif // canImport(MLX)
