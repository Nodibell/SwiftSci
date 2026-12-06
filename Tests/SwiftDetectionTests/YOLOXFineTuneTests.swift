#if canImport(MLX) && canImport(ImageIO) && canImport(CoreGraphics)
import Foundation
import Testing
import SwiftSafeTensors
@testable import SwiftDetection

/// Opt-in fine-tuning runs for comparing ``YOLOXTrainer`` with PyTorch YOLOX
/// (`scripts/yolox/finetune_reference.py`). Set `SWIFTSCI_YOLOX_FINETUNE` to a JSON spec:
///
/// ```json
/// {"classes": ["car"], "size": "nano", "weights": "yolox_nano.safetensors",
///  "trainList": "train.txt", "trainLabels": "labels/train", "validation": "images/val",
///  "validationLabels": "labels/val", "epochs": 20, "warmupEpochs": 1, "noAugmentationEpochs": 3,
///  "batchSize": 16, "inputSize": 416, "multiscale": true, "seed": 0, "output": "swift.safetensors",
///  "evaluate": ["swift.safetensors", "pytorch.safetensors"]}
/// ```
///
/// With `epochs` > 0 it trains and writes the averaged weights to `output`; then it scores
/// every file in `evaluate` on the validation images with the same evaluator.
@Suite("YOLOX fine-tuning (opt-in)")
struct YOLOXFineTuneTests {

    struct Spec: Decodable {
        var classes: [String]
        var size: String
        var weights: String
        var trainList: String?
        var trainLabels: String?
        var validation: String
        var validationLabels: String?
        var epochs: Int
        var warmupEpochs: Int?
        var noAugmentationEpochs: Int?
        var batchSize: Int?
        var inputSize: Int?
        var multiscale: Bool?
        var seed: UInt64?
        var output: String?
        var evaluate: [String]?
        /// Writes each evaluated model's detections on this many validation images to `<weights>.detections.json`.
        var detections: Int?
    }

    private static var spec: Spec? {
        guard let path = ProcessInfo.processInfo.environment["SWIFTSCI_YOLOX_FINETUNE"] else { return nil }
        return try? JSONDecoder().decode(Spec.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
    }

    private static func size(_ name: String) throws -> YOLOXModelSize {
        let sizes: [String: YOLOXModelSize] = ["nano": .nano, "tiny": .tiny, "s": .s, "m": .m, "l": .l, "x": .x]
        return try #require(sizes[name], "unknown size \(name)")
    }

    @Test("Fine-tune and evaluate from SWIFTSCI_YOLOX_FINETUNE", .enabled(if: spec != nil))
    func fineTune() throws {
        let spec = try #require(Self.spec)
        setvbuf(stdout, nil, _IOLBF, 0)  // progress lines as they come, also into a log file
        let size = try Self.size(spec.size)
        var configuration = YOLOXTrainingConfiguration(size: size)
        configuration.epochs = max(spec.epochs, 1)
        configuration.warmupEpochs = spec.warmupEpochs ?? configuration.warmupEpochs
        configuration.noAugmentationEpochs = spec.noAugmentationEpochs ?? configuration.noAugmentationEpochs
        configuration.batchSize = spec.batchSize ?? configuration.batchSize
        configuration.seed = spec.seed ?? 0
        configuration.inputSize = spec.inputSize ?? configuration.inputSize
        if spec.multiscale == false { configuration.multiscaleRange = nil }
        configuration.evaluationInterval = 0

        let validation = try YOLOAnnotationParser.parseDatasetSamples(
            imagesDirectory: URL(fileURLWithPath: spec.validation),
            labelsDirectory: spec.validationLabels.map { URL(fileURLWithPath: $0) }, classLabels: spec.classes)

        if spec.epochs > 0 {
            let listPath = try #require(spec.trainList, "trainList is required for training")
            let paths = try String(contentsOfFile: listPath, encoding: .utf8).split(separator: "\n").map(String.init)
            let directory = URL(fileURLWithPath: paths[0]).deletingLastPathComponent()
            let all = try YOLOAnnotationParser.parseDatasetSamples(
                imagesDirectory: directory, labelsDirectory: spec.trainLabels.map { URL(fileURLWithPath: $0) },
                classLabels: spec.classes)
            let byPath = Dictionary(all.map { ($0.imageURL.standardizedFileURL.path, $0) }, uniquingKeysWith: { a, _ in a })
            let train = try paths.map { try #require(byPath[URL(fileURLWithPath: $0).standardizedFileURL.path], "\($0)") }

            let model = YOLOXModel(configuration: .init(size: size, numClasses: spec.classes.count))
            model.initializeBiases()
            let skipped = try model.loadPretrainedWeights(SafeTensorsFile(contentsOf: URL(fileURLWithPath: spec.weights)))
            print("YOLOX fine-tune: \(train.count) training images, \(validation.count) validation; not loaded: \(skipped.count)")
            let trainer = try YOLOXTrainer(model: model, classNames: spec.classes, configuration: configuration)
            let start = Date()
            var window: [Float] = []
            let result = try trainer.train(on: train, progress: { p in
                window.append(p.totalLoss)
                if p.iteration == p.iterationsPerEpoch || p.iteration % 50 == 0 || ProcessInfo.processInfo.environment["SWIFTSCI_YOLOX_FINETUNE_VERBOSE"] != nil {
                    let mean = window.reduce(0, +) / Float(window.count)
                    print(String(format: "epoch %d/%d iter %d/%d lr %.2e size %d loss %.3f (iou %.3f obj %.3f cls %.3f l1 %.3f) %.2fs/it (data %.2fs)",
                                 p.epoch, configuration.epochs, p.iteration, p.iterationsPerEpoch, p.learningRate,
                                 p.inputSize, mean, p.iouLoss, p.objectnessLoss, p.classificationLoss, p.l1Loss, p.seconds,
                                 p.dataSeconds))
                    window = []
                }
            })
            print("YOLOX fine-tune: \(result.iterations) iterations in \(Int(Date().timeIntervalSince(start))) s")
            if let output = spec.output {
                try trainer.trainedModel(best: false).saveWeights(to: URL(fileURLWithPath: output))
            }
        }

        for path in spec.evaluate ?? [] {
            let model = try YOLOXModel(configuration: .init(size: size, numClasses: spec.classes.count),
                                       weightsURL: URL(fileURLWithPath: path))
            let detector = try YOLOXDetector(model: model, classNames: spec.classes, inputWidth: configuration.inputSize,
                                             inputHeight: configuration.inputSize)
            if let count = spec.detections {
                let rows: [[String: Any]] = try validation.prefix(count).map { sample in
                    let boxes = try detector.detect(imageURL: sample.imageURL)
                    return ["image": sample.imageURL.path,
                            "boxes": boxes.map { [$0.xMin, $0.yMin, $0.xMax, $0.yMax, $0.confidence] }]
                }
                try JSONSerialization.data(withJSONObject: rows, options: [.prettyPrinted])
                    .write(to: URL(fileURLWithPath: path + ".detections.json"))
            }
            let metrics = try detector.evaluate(samples: validation, batchSize: 16)
            print(String(format: "EVAL %@: mAP50 %.4f mAP50:95 %.4f precision %.4f recall %.4f",
                         URL(fileURLWithPath: path).lastPathComponent, metrics.map50, metrics.map50_95,
                         metrics.precision, metrics.recall))
        }
    }
}
#endif
