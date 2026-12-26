#if canImport(MLX)
#if canImport(CoreML) && canImport(CoreGraphics)
import CoreML
import Foundation
import MLX
import MLXNN
import Testing
@testable import SwiftVision
@testable import SwiftYOLO

@Suite("YOLO Core ML export")
struct YOLOCoreMLExportTests {

    private func temporaryFile(_ name: String) -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("yolo-coreml-\(UUID().uuidString)-\(name)")
    }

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

    /// A deterministic 8-bit test image.
    private func testImage(_ size: Int) -> ImageDataset {
        ImageDataset(width: size, height: size, channels: 3,
                     data: (0..<(size * size * 3)).map { Double(($0 * 37 + $0 / size * 11) % 256) / 255 })
    }

    private func predict(_ url: URL, image: ImageDataset) throws -> [Float] {
        let compiled = try MLModel.compileModel(at: url)
        defer { try? FileManager.default.removeItem(at: compiled) }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuOnly
        let model = try MLModel(contentsOf: compiled, configuration: configuration)
        let cgImage = try #require(image.toCGImage())
        let input = try MLFeatureValue(cgImage: cgImage, pixelsWide: image.width, pixelsHigh: image.height,
                                       pixelFormatType: kCVPixelFormatType_32BGRA, options: nil)
        let out = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["image": input]))
        let array = try #require(out.featureValue(for: "output0")?.multiArrayValue)
        return (0..<array.count).map { array[$0].floatValue }
    }

    @Test("Classifier Core ML export compiles and matches MLX probabilities", arguments: YOLOArchitecture.allCases)
    func classifier(architecture: YOLOArchitecture) async throws {
        MLXRandom.seed(6)
        let classifier = YOLOClassifier(scale: .classification(.n, architecture: architecture), classLabels: ["a", "b", "c", "d"], imageSize: 64)
        await classifier.withModel { randomizeBatchNorm($0) }
        let file = temporaryFile("cls.mlmodel")
        defer { try? FileManager.default.removeItem(at: file) }
        try await classifier.exportCoreML(to: file)
        let image = testImage(64)
        let coreml = try predict(file, image: image)
        let mlx = try await classifier.probabilities(image: image).map(Float.init)
        #expect(coreml.count == 4)
        #expect(zip(coreml, mlx).allSatisfy { abs($0 - $1) < 2e-3 }, "\(coreml) vs \(mlx)")
    }

    @Test("Detector Core ML export compiles and matches MLX boxes and scores", arguments: YOLOArchitecture.allCases)
    func detector(architecture: YOLOArchitecture) async throws {
        MLXRandom.seed(7)
        let detector = YOLODetector(scale: .detection(.n, architecture: architecture), classLabels: ["a", "b"])
        await detector.withNetwork { randomizeBatchNorm($0) }
        let file = temporaryFile("det.mlmodel")
        defer { try? FileManager.default.removeItem(at: file) }
        try await detector.exportCoreML(to: file, imageSize: 64)
        let image = testImage(64)
        let coreml = try predict(file, image: image)
        let (boxes, scores) = await detector.decodedForTesting(image: image)
        let anchors = 84
        #expect(coreml.count == (4 + 2) * anchors)
        var maxBoxError: Float = 0, maxScoreError: Float = 0
        for a in 0..<anchors {
            let x1 = boxes[a * 4], y1 = boxes[a * 4 + 1], x2 = boxes[a * 4 + 2], y2 = boxes[a * 4 + 3]
            let expected = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
            for k in 0..<4 { maxBoxError = max(maxBoxError, abs(coreml[k * anchors + a] - expected[k])) }
            for c in 0..<2 { maxScoreError = max(maxScoreError, abs(coreml[(4 + c) * anchors + a] - scores[a * 2 + c])) }
        }
        #expect(maxBoxError < 0.05 && maxScoreError < 2e-3, "box \(maxBoxError) score \(maxScoreError)")
    }
}

extension YOLODetector {
    /// Decoded pixel `xyxy` boxes and sigmoid scores for an image already at the network size.
    func decodedForTesting(image: ImageDataset) -> ([Float], [Float]) {
        setTraining(false)
        let planes = YOLOClassificationPreprocessor.rgbPlanes(image).flatMap { $0 }
        let x = MLXArray(planes, [1, 3, image.height, image.width]).transposed(0, 2, 3, 1)
        let out = head(neck(backbone(x)))
        return (out.boxes.asArray(Float.self), out.scores.asArray(Float.self))
    }
}
#endif
#endif // canImport(MLX)
