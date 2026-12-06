#if canImport(MLX)
import Foundation
import MLX
import MLXNN
import Testing
@testable import SwiftVision
@testable import SwiftYOLO

@Suite("YOLO ONNX export")
struct YOLOExportTests {

    private func temporaryFile(_ name: String) -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("yolo-export-\(UUID().uuidString)-\(name)")
    }

    /// Gives BatchNorm layers non-trivial statistics so fusing is actually exercised.
    private func randomizeBatchNorm(_ module: Module) {
        for (_, child) in module.namedModules() {
            guard let block = child as? ConvBlock else { continue }
            let c = block.bn.featureCount
            block.bn.update(parameters: ModuleParameters.unflattened([
                "weight": MLXRandom.uniform(low: 0.5, high: 1.5, [c]), "bias": MLXRandom.normal([c]) * 0.1,
                "running_mean": MLXRandom.normal([c]) * 0.1, "running_var": MLXRandom.uniform(low: 0.5, high: 2, [c]),
            ]))
        }
    }

    @Test("Classifier export reloads with the same probabilities and class names", arguments: YOLOArchitecture.allCases)
    func classifierRoundTrip(architecture: YOLOArchitecture) async throws {
        MLXRandom.seed(4)
        let scale = YOLOScale.classification(.n, architecture: architecture)
        let classifier = YOLOClassifier(scale: scale, classLabels: ["cat", "dog's", "fox"], imageSize: 64)
        await classifier.withModel { randomizeBatchNorm($0) }
        let file = temporaryFile("cls.onnx")
        defer { try? FileManager.default.removeItem(at: file) }
        try await classifier.exportONNX(to: file)
        let metadata = ONNXWeightReader.metadata(data: try Data(contentsOf: file))
        #expect(metadata["task"] == "classify" && metadata["imgsz"] == "[64, 64]")

        #expect(metadata["architecture"] == architecture.rawValue)
        let reloaded = YOLOClassifier(scale: scale, numClasses: 3, imageSize: 64)
        try await reloaded.loadWeights(contentsOf: file)
        #expect(await reloaded.classLabels == ["cat", "dog's", "fox"])
        let image = ImageDataset(width: 80, height: 60, channels: 3, data: (0..<(80 * 60 * 3)).map { Double($0 % 97) / 97 })
        let p1 = try await classifier.probabilities(image: image), p2 = try await reloaded.probabilities(image: image)
        #expect(zip(p1, p2).allSatisfy { abs($0 - $1) < 1e-4 }, "\(p1) vs \(p2)")
    }

    @Test("Detector export reloads with the same raw outputs", arguments: YOLOArchitecture.allCases)
    func detectorRoundTrip(architecture: YOLOArchitecture) async throws {
        MLXRandom.seed(5)
        let scale = YOLOScale.detection(.n, architecture: architecture)
        let detector = YOLODetector(scale: scale, classLabels: ["a", "b"])
        await detector.withNetwork { randomizeBatchNorm($0) }
        let file = temporaryFile("det.onnx")
        defer { try? FileManager.default.removeItem(at: file) }
        try await detector.exportONNX(to: file, imageSize: 64)
        let reloaded = try await YOLODetector.load(contentsOf: file)
        #expect(reloaded.scale == scale)
        let a = await detector.rawForTesting(seed: 9), b = await reloaded.rawForTesting(seed: 9)
        #expect(zip(a.0, b.0).map { abs($0 - $1) }.max()! < 1e-3)
        #expect(zip(a.1, b.1).map { abs($0 - $1) }.max()! < 1e-3)
    }

    @Test("Writer rejects image sizes that are not multiples of 32")
    func invalidSize() async {
        let detector = YOLODetector()
        await #expect(throws: VisionError.self) { try await detector.exportONNX(to: temporaryFile("x.onnx"), imageSize: 100) }
    }
}

extension YOLOClassifier {
    func withModel(_ body: (YOLOClassificationModel) -> Void) { body(model) }
}

extension YOLODetector {
    func withNetwork(_ body: (YOLODetectionNetwork) -> Void) { body(network) }
    func rawForTesting(seed: UInt64) -> ([Float], [Float]) {
        setTraining(false)
        let x = MLXRandom.uniform(low: 0, high: 1, [1, 64, 64, 3], key: MLXRandom.key(seed))
        let (d, l) = network.raw(x)
        return (d.asArray(Float.self), l.asArray(Float.self))
    }
}
#endif // canImport(MLX)
