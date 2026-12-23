#if canImport(MLX) && canImport(CoreML)
import CoreGraphics
import CoreML
import Foundation
import MLX
import Testing
import SwiftSafeTensors
@testable import SwiftVision

/// Exports small random-weight YOLOX models to Core ML, runs them with Core ML on the CPU and
/// compares the outputs with the MLX network. `scripts/yolox/check_onnx_export.py` does the same
/// for the ONNX file with onnxruntime.
@Suite("YOLOX Core ML and ONNX export", .serialized)
struct YOLOXExportTests {

    private static func model(_ name: String) throws -> YOLOXModel {
        let directory = try #require(Bundle.module.url(forResource: "Fixtures", withExtension: nil))
        let weights = try SafeTensorsFile(contentsOf: directory.appendingPathComponent("yolox-\(name).weights.safetensors"))
        let model = YOLOXModel(configuration: .init(
            depth: 0.33, width: 0.0625, depthwise: weights.metadata["depthwise"] == "true", numClasses: 3))
        try model.loadWeights(weights)
        return model
    }

    private static func temporaryURL(_ fileExtension: String) -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("yolox-export-\(UUID().uuidString).\(fileExtension)")
    }

    /// Runs a compiled export with a `[1, 3, height, width]` BGR input; returns `[anchors · channels]`.
    private static func predict(_ url: URL, nchw: [Float], height: Int, width: Int) throws -> (shape: [Int], values: [Float]) {
        let compiled = try MLModel.compileModel(at: url)
        defer { try? FileManager.default.removeItem(at: compiled) }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuOnly
        let model = try MLModel(contentsOf: compiled, configuration: configuration)
        let array = try MLMultiArray(shape: [1, 3, height, width].map { NSNumber(value: $0) }, dataType: .float32)
        let pointer = array.dataPointer.bindMemory(to: Float.self, capacity: nchw.count)
        for (i, value) in nchw.enumerated() { pointer[i] = value }
        let output = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["images": array]))
        let result = try #require(output.featureValue(for: "output")?.multiArrayValue)
        let values = (0..<result.count).map { result[$0].floatValue }
        return (result.shape.map(\.intValue), values)
    }

    @Test("Core ML export matches the MLX network (decoded and raw, standard and depthwise)",
          arguments: [("tiny-random", true), ("tiny-random", false), ("tiny-random-dw", true)])
    func coreMLParity(name: String, decode: Bool) throws {
        let model = try Self.model(name)
        let (height, width) = (64, 96)
        let nhwc = MLXRandom.uniform(low: 0, high: 255, [1, height, width, 3], key: MLXRandom.key(7))
        let expected = (decode ? model(nhwc) : model.rawOutputs(nhwc)).asArray(Float.self)
        let nchw = nhwc.transposed(0, 3, 1, 2).asArray(Float.self)

        let url = Self.temporaryURL("mlmodel")
        defer { try? FileManager.default.removeItem(at: url) }
        try model.exportCoreML(to: url, inputWidth: width, inputHeight: height, input: .multiArray,
                               decode: decode, classNames: ["a", "b", "c"])
        let (shape, actual) = try Self.predict(url, nchw: nchw, height: height, width: width)

        let anchors = (height / 8) * (width / 8) + (height / 16) * (width / 16) + (height / 32) * (width / 32)
        #expect(shape == [1, anchors, 8])
        #expect(actual.count == expected.count)
        var worst: Float = 0
        for (a, e) in zip(actual, expected) { worst = max(worst, abs(a - e) / max(1, abs(e))) }
        #expect(worst < 1e-3, "\(name) decode=\(decode): relative error \(worst)")
    }

    @Test("Core ML image input reads BGR pixels and records the classes")
    func coreMLImageInput() throws {
        let model = try Self.model("tiny-random")
        let (height, width) = (64, 96)
        let url = Self.temporaryURL("mlmodel")
        defer { try? FileManager.default.removeItem(at: url) }
        try model.exportCoreML(to: url, inputWidth: width, inputHeight: height, classNames: ["a", "b", "c"])
        let compiled = try MLModel.compileModel(at: url)
        defer { try? FileManager.default.removeItem(at: compiled) }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuOnly
        let loaded = try MLModel(contentsOf: compiled, configuration: configuration)
        let input = try #require(loaded.modelDescription.inputDescriptionsByName["images"])
        #expect(input.type == .image)
        #expect(input.imageConstraint?.pixelsWide == width)
        let metadata = loaded.modelDescription.metadata[.creatorDefinedKey] as? [String: String]
        #expect(metadata?["classes"] == "a\nb\nc")

        // An RGBA image with a different value in each channel, so a channel swap shows.
        var generator = SystemRandomNumberGenerator()
        var rgba = [UInt8](repeating: 255, count: height * width * 4)
        for i in 0..<(height * width) {
            rgba[4 * i] = UInt8.random(in: 0...255, using: &generator)
            rgba[4 * i + 1] = UInt8.random(in: 0...127, using: &generator)
            rgba[4 * i + 2] = UInt8.random(in: 128...255, using: &generator)
        }
        let image = try #require(rgba.withUnsafeMutableBytes { bytes -> CGImage? in
            CGContext(data: bytes.baseAddress, width: width, height: height, bitsPerComponent: 8,
                      bytesPerRow: width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)?.makeImage()
        })
        let feature = try MLFeatureValue(cgImage: image, constraint: try #require(input.imageConstraint))
        let output = try loaded.prediction(from: MLDictionaryFeatureProvider(dictionary: ["images": feature]))
        let result = try #require(output.featureValue(for: "output")?.multiArrayValue)
        let actual = (0..<result.count).map { result[$0].floatValue }

        var bgr = [Float](repeating: 0, count: height * width * 3)
        for i in 0..<(height * width) {
            bgr[3 * i] = Float(rgba[4 * i + 2])
            bgr[3 * i + 1] = Float(rgba[4 * i + 1])
            bgr[3 * i + 2] = Float(rgba[4 * i])
        }
        let expected = model(MLXArray(bgr, [1, height, width, 3])).asArray(Float.self)
        var worst: Float = 0
        for (a, e) in zip(actual, expected) { worst = max(worst, abs(a - e) / max(1, abs(e))) }
        #expect(worst < 1e-3, "image input: relative error \(worst)")
    }

    @Test("Official weights export to Core ML and match the MLX network",
          .enabled(if: ProcessInfo.processInfo.environment["SWIFTSCI_YOLOX_WEIGHTS"] != nil),
          arguments: [YOLOXModelSize.nano, .s])
    func officialWeights(size: YOLOXModelSize) throws {
        let directory = try #require(ProcessInfo.processInfo.environment["SWIFTSCI_YOLOX_WEIGHTS"])
        let model = try YOLOXModel(configuration: .init(size: size),
                                   weightsURL: URL(fileURLWithPath: directory)
                                       .appendingPathComponent("yolox_\(size.rawValue).safetensors"))
        let side = size.inputSize
        let nhwc = MLXRandom.uniform(low: 0, high: 255, [1, side, side, 3], key: MLXRandom.key(3))
        let expected = model(nhwc).asArray(Float.self)
        let url = Self.temporaryURL("mlmodel")
        defer { try? FileManager.default.removeItem(at: url) }
        try model.exportCoreML(to: url, inputWidth: side, inputHeight: side, input: .multiArray)
        let (_, actual) = try Self.predict(url, nchw: nhwc.transposed(0, 3, 1, 2).asArray(Float.self),
                                           height: side, width: side)
        var worst: Float = 0
        for (a, e) in zip(actual, expected) { worst = max(worst, abs(a - e) / max(1, abs(e))) }
        #expect(worst < 1e-3, "\(size): relative error \(worst)")
        print("YOLOX-\(size) Core ML vs MLX: relative error \(worst)")
    }

    @Test("ONNX export writes a model and rejects sizes that are not multiples of 32")
    func onnxFileAndValidation() throws {
        let model = try Self.model("tiny-random")
        let url = Self.temporaryURL("onnx")
        defer { try? FileManager.default.removeItem(at: url) }
        try model.exportONNX(to: url, inputWidth: 96, inputHeight: 64)
        let data = try Data(contentsOf: url)
        #expect(data.count > 10_000)
        #expect(data.first == 0x08)   // field 1 (ir_version), varint
        #expect(throws: VisionError.self) {
            try model.exportONNX(to: url, inputWidth: 100, inputHeight: 64)
        }
        #expect(throws: VisionError.self) {
            try model.exportCoreML(to: url, inputWidth: 64, inputHeight: 0)
        }
    }

    /// With `YOLOX_EXPORT_CHECK_DIR` set, writes ONNX files with inputs and MLX outputs for
    /// `scripts/yolox/check_onnx_export.py`, which runs them with onnxruntime.
    @Test("ONNX check files for onnxruntime",
          .enabled(if: ProcessInfo.processInfo.environment["YOLOX_EXPORT_CHECK_DIR"] != nil))
    func onnxCheckFiles() throws {
        let directory = URL(fileURLWithPath: try #require(ProcessInfo.processInfo.environment["YOLOX_EXPORT_CHECK_DIR"]))
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let (height, width) = (64, 96)
        let nhwc = MLXRandom.uniform(low: 0, high: 255, [1, height, width, 3], key: MLXRandom.key(11))
        func raw(_ values: [Float]) -> Data { values.withUnsafeBytes { Data($0) } }
        try raw(nhwc.transposed(0, 3, 1, 2).asArray(Float.self)).write(to: directory.appendingPathComponent("input.f32"))
        for name in ["tiny-random", "tiny-random-dw"] {
            let model = try Self.model(name)
            for decode in [true, false] {
                let stem = "\(name)-\(decode ? "decoded" : "raw")"
                try model.exportONNX(to: directory.appendingPathComponent("\(stem).onnx"),
                                     inputWidth: width, inputHeight: height, decode: decode)
                let expected = (decode ? model(nhwc) : model.rawOutputs(nhwc)).asArray(Float.self)
                try raw(expected).write(to: directory.appendingPathComponent("\(stem).f32"))
            }
        }
    }

    @Test("YOLOXDetector writes .mlpackage and compiles .mlmodelc on-device")
    func detectorMLPackageAndCompiledCoreML() async throws {
        let model = try Self.model("tiny-random")
        let detector = try YOLOXDetector(model: model, classNames: ["a", "b", "c"], inputWidth: 64, inputHeight: 64)

        let packageURL = Self.temporaryURL("mlpackage")
        defer { try? FileManager.default.removeItem(at: packageURL) }
        try detector.writeMLPackage(to: packageURL, input: .image)
        #expect(FileManager.default.fileExists(atPath: packageURL.appendingPathComponent("Manifest.json").path))

        let compiledURL = Self.temporaryURL("mlmodelc")
        defer { try? FileManager.default.removeItem(at: compiledURL) }
        let outURL = try await detector.exportCompiledCoreML(to: compiledURL, input: .multiArray)
        #expect(outURL == compiledURL)

        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        let loaded = try MLModel(contentsOf: compiledURL, configuration: config)
        let inputDesc = try #require(loaded.modelDescription.inputDescriptionsByName["images"])
        #expect(inputDesc.type == .multiArray)
    }
}
#endif
