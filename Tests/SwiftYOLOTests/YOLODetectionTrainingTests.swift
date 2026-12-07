#if canImport(MLX)
import Foundation
import MLX
import MLXNN
import Testing
@testable import SwiftVision
@testable import SwiftYOLO

@Suite("YOLO detection training")
struct YOLODetectionTrainingTests {

    @Test("Gradient steps on one fixed batch drive the detection loss down (overfit check)")
    func overfitsOneBatch() {
        MLXRandom.seed(1)
        let network = YOLODetectionNetwork(backbone: YOLOBackbone(scale: .detection(.n)), neck: YOLONeck(scale: .detection(.n)),
                                           head: YOLOHead(numClasses: 1, inputChannels: [64, 128, 256]))
        network.head.initializeBiases()
        let boxes: [[[Float]]] = [[[8, 8, 30, 30]], [[30, 20, 56, 50], [4, 40, 20, 60]], [[20, 10, 44, 34]], [[2, 2, 26, 26]]]
        let images = boxes.map { image(width: 64, height: 64, boxes: $0) }
        let batch = YOLODetectionBatch(size: 64, pixels: images.flatMap(\.pixels), boxes: boxes,
                                       classes: boxes.map { $0.map { _ in 0 } }, placements: [])
        let (labels, gt, mask) = batch.targets()
        let x = batch.images()
        let (anchors, strides) = yoloAnchors(imageSize: 64)
        let criterion = YOLODetectionLoss(numClasses: 1, regMax: 16)
        let step = valueAndGrad(model: network) { (m: YOLODetectionNetwork, arrays: [MLXArray]) -> [MLXArray] in
            let (dist, logits) = m.raw(arrays[0])
            return [criterion(distributions: dist, logits: logits, anchors: anchors, strides: strides,
                              gtLabels: labels, gtBoxes: gt, gtMask: mask).total]
        }
        let optimizer = YOLOOptimizer(kind: .adamW)
        network.train(true)
        var losses: [Float] = []
        for _ in 0..<60 {
            let (values, grads) = step(network, [x])
            let updated = optimizer.step(parameters: Dictionary(uniqueKeysWithValues: network.trainableParameters().flattened()),
                                         gradients: Dictionary(uniqueKeysWithValues: grads.flattened()),
                                         learningRates: [.decayed: 0.002, .normalization: 0.002, .bias: 0.002],
                                         momentum: 0.9, weightDecay: 0)
            network.update(parameters: ModuleParameters.unflattened(updated))
            MLX.eval(values + Array(updated.values) + optimizer.state)
            losses.append(values[0].item(Float.self))
        }
        let late = losses.suffix(5).reduce(0, +) / 5, peak = losses.max()!
        #expect(late.isFinite && late < 0.5 * peak, "losses \(losses)")
    }

    /// A gray image with one colored square per box.
    private func image(width: Int, height: Int, boxes: [[Float]]) -> YOLODetectionImage {
        var pixels = [Float](repeating: 0.5, count: 3 * width * height)
        for b in boxes {
            for y in Int(b[1])..<Int(b[3]) {
                for x in Int(b[0])..<Int(b[2]) {
                    pixels[y * width + x] = 1; pixels[width * height + y * width + x] = 0
                    pixels[2 * width * height + y * width + x] = 0
                }
            }
        }
        return YOLODetectionImage(width: width, height: height, pixels: pixels, boxes: boxes, classes: boxes.map { _ in 0 })
    }

    @Test("Mosaic, affine and flips keep boxes inside the image and on the drawn object")
    func augmentationGeometry() {
        let img = image(width: 64, height: 48, boxes: [[10, 8, 30, 28], [40, 20, 60, 44]])
        var random = YOLORandom(seed: 5)
        let aug = YOLODetectionAugmentation(degrees: 10, shear: 5)
        for _ in 0..<20 {
            let out = aug.apply([img, img, img, img], size: 64, random: &random)
            #expect(out.width == 64 && out.height == 64 && out.pixels.count == 3 * 64 * 64)
            for b in out.boxes {
                #expect(b[0] >= 0 && b[1] >= 0 && b[2] <= 64 && b[3] <= 64 && b[2] > b[0] && b[3] > b[1])
            }
        }
        // Without rotation/shear the box centre lands on the red square (no HSV so colors stay exact).
        let plain = YOLODetectionAugmentation(hue: 0, saturation: 0, value: 0)
        for _ in 0..<10 {
            let out = plain.apply([img], size: 64, random: &random)
            for b in out.boxes {
                let cx = Int((b[0] + b[2]) / 2), cy = Int((b[1] + b[3]) / 2)
                #expect(out.pixels[cy * 64 + cx] > 0.9 && out.pixels[64 * 64 + cy * 64 + cx] < 0.1)
            }
        }
        var flipped = img
        plain.flip(&flipped, horizontal: true)
        #expect(flipped.boxes[0] == [34, 8, 54, 28])
        #expect(flipped.pixels[10 * 64 + 63 - 15] == 1)
    }

    @Test("Letterbox keeps aspect ratio and shifts boxes by the padding")
    func letterbox() {
        let img = image(width: 64, height: 32, boxes: [[0, 0, 16, 16]])
        let out = img.letterboxed(size: 64)
        #expect(out.boxes[0] == [0, 16, 16, 32])
        #expect(out.pixels[0] == YOLODetectionImage.fill)
    }

    /// Writes PNG images with one or two red squares and the matching YOLO label files.
    private func makeDataset(_ root: URL, count: Int, seed: UInt64) throws -> [YOLODatasetSample] {
        let images = root.appendingPathComponent("images"), labels = root.appendingPathComponent("labels")
        try FileManager.default.createDirectory(at: images, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: labels, withIntermediateDirectories: true)
        var random = YOLORandom(seed: seed)
        for i in 0..<count {
            var boxes: [[Float]] = []
            for _ in 0..<(1 + i % 2) {
                let s = Float(random.uniform(14...26)), x = Float(random.uniform(0...Double(64 - s))), y = Float(random.uniform(0...Double(64 - s)))
                boxes.append([x.rounded(), y.rounded(), (x + s).rounded(), (y + s).rounded()])
            }
            let img = image(width: 64, height: 64, boxes: boxes)
            let data = img.pixels.map(Double.init)
            let png = try #require(ImageDataset(width: 64, height: 64, channels: 3, data: data).toPNGData())
            try png.write(to: images.appendingPathComponent("\(i).png"))
            let lines = boxes.map { b in
                String(format: "0 %.6f %.6f %.6f %.6f", (b[0] + b[2]) / 128, (b[1] + b[3]) / 128, (b[2] - b[0]) / 64, (b[3] - b[1]) / 64)
            }
            try lines.joined(separator: "\n").write(to: labels.appendingPathComponent("\(i).txt"), atomically: true, encoding: .utf8)
        }
        return try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: images, labelsDirectory: labels,
                                                            classLabels: ["square"])
    }

    @Test("Training runs end to end; checkpoints round-trip and transfer to a new class count")
    func endToEnd() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("yolo-det-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let train = try makeDataset(root.appendingPathComponent("train"), count: 16, seed: 1)
        let val = try makeDataset(root.appendingPathComponent("val"), count: 4, seed: 2)
        #expect(train.count == 16 && train.allSatisfy { !$0.groundTruth.isEmpty })

        MLXRandom.seed(0)
        let detector = YOLODetector(scale: .detection(.n), classLabels: ["square"])
        var configuration = YOLODetectionTrainingConfiguration(epochs: 3, batchSize: 4, imageSize: 64, workers: 4)
        configuration.augmentation.closeMosaicEpochs = 1
        let epochs = LockedDetectionReports()
        let report = try await detector.train(on: train, validation: val, configuration: configuration) { epochs.add($0) }
        #expect(report.epochs.count == 3 && epochs.values.map(\.epoch) == [1, 2, 3])
        #expect(await detector.imageSize == 64)   // G-060: detects at the training size afterwards
        #expect(report.epochs.allSatisfy { $0.validation != nil && $0.boxLoss.isFinite && $0.classificationLoss.isFinite })

        let file = root.appendingPathComponent("det.safetensors")
        try await detector.saveWeights(to: file)
        let reloaded = YOLODetector(scale: .detection(.n), classLabels: ["square"])
        try await reloaded.loadSafeTensorsWeights(contentsOf: file)
        let a = try await detector.evaluate(on: val, imageSize: 64), b = try await reloaded.evaluate(on: val, imageSize: 64)
        #expect(a == b)

        let three = YOLODetector(scale: .detection(.n), classLabels: ["a", "b", "c"])
        let transfer = try await three.loadPretrainedWeights(contentsOf: file)
        #expect(transfer.reinitialized.allSatisfy { $0.hasPrefix("head.cv3_") && ($0.hasSuffix("_2.weight") || $0.hasSuffix("_2.bias")) })
        #expect(transfer.reinitialized.count == 6)
        #expect(YOLODetectionNetwork(backbone: YOLOBackbone(), neck: YOLONeck(), head: YOLOHead(numClasses: 1))
                    .trainableParameters().flattened().allSatisfy { !$0.0.hasSuffix("dflProj") })
        let small = YOLODetector(scale: .detection(.s), classLabels: ["square"])
        await #expect(throws: VisionError.self) { try await small.loadPretrainedWeights(contentsOf: file) }
        await #expect(throws: VisionError.self) { try await three.loadSafeTensorsWeights(contentsOf: file) }
    }

    @Test("NeuralObjectDetector.trainYOLO returns a working detector and validates labels")
    func neuralObjectDetectorTraining() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("yolo-nod-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let train = try makeDataset(root, count: 4, seed: 3)
        let updates = LockedBatchProgress()
        let result = try await NeuralObjectDetector.trainYOLO(
            classLabels: ["square"], training: train,
            configuration: YOLODetectionTrainingConfiguration(epochs: 1, batchSize: 2, imageSize: 64, workers: 2),
            batchProgress: { updates.add($0) })
        #expect(result.report.epochs.count == 1)
        #expect(updates.values.map(\.batch) == [1, 2])
        #expect(updates.values.allSatisfy { Set($0.runningLosses.keys) == ["box", "cls", "dfl"] && $0.batchesPerEpoch == 2 })
        let boxes = try await result.detector.detect(imageURL: train[0].imageURL)
        #expect(boxes.allSatisfy { $0.classLabel == "square" })
        await #expect(throws: VisionError.self) {
            _ = try await NeuralObjectDetector.trainYOLO(classLabels: ["a", "a"], training: train)
        }
    }

    @Test("Checkpoints with another class-branch width load, and transfer keeps the hidden class layers")
    func classBranchWidth() async throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("yolo-wide-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: file) }
        // An 80-class COCO head has an 80-wide class branch; a 1-class head built from YAML would be 64 wide.
        let wide = YOLODetector(scale: .detection(.n), classLabels: ["car"])
        await wide.withNetwork { $0.head.rebuildClassBranch(hiddenWidth: 80) }
        try await wide.saveWeights(to: file)
        let fresh = YOLODetector(scale: .detection(.n), classLabels: ["car"])
        try await fresh.loadWeights(contentsOf: file)
        #expect(await fresh.classBranchWidthForTesting == 80)
        let two = YOLODetector(scale: .detection(.n), classLabels: ["car", "bus"])
        let transfer = try await two.loadPretrainedWeights(contentsOf: file)
        #expect(await two.classBranchWidthForTesting == 80)
        #expect(transfer.reinitialized.count == 6)
    }
}

final class LockedDetectionReports: @unchecked Sendable {
    private let lock = NSLock()
    private var items: [YOLODetectionEpochReport] = []
    func add(_ r: YOLODetectionEpochReport) { lock.withLock { items.append(r) } }
    var values: [YOLODetectionEpochReport] { lock.withLock { items } }
}

extension YOLODetector {
    var classBranchWidthForTesting: Int { head.classBranchWidth }
}
#endif // canImport(MLX)
