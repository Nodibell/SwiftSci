#if canImport(MLX)
import Foundation
import MLX
import Testing
import SwiftSafeTensors
@testable import SwiftDetection

/// Compares the Swift/MLX port with Megvii's PyTorch YOLOX, using fixtures written by
/// `scripts/yolox/make_parity_fixtures.py`.
@Suite("YOLOX architecture matches PyTorch YOLOX", .serialized)
struct YOLOXParityTests {

    private static func fixture(_ name: String) throws -> SafeTensorsFile {
        let directory = try #require(Bundle.module.url(forResource: "Fixtures", withExtension: nil))
        return try SafeTensorsFile(contentsOf: directory.appendingPathComponent(name))
    }

    private static func array(_ file: SafeTensorsFile, _ key: String) throws -> MLXArray {
        let tensor = try #require(file.tensors[key], "missing \(key)")
        return MLXArray(try tensor.floats(), tensor.shape)
    }

    /// The largest error relative to `max(1, |expected|)`.
    private static func relativeError(_ actual: MLXArray, _ expected: MLXArray) -> Float {
        let scale = maximum(abs(expected), MLXArray(Float(1)))
        return (abs(actual - expected) / scale).max().item(Float.self)
    }

    private static func checkParity(model: YOLOXModel, outputs: SafeTensorsFile, tolerance: Float,
                                    label: String) throws {
        let input = try array(outputs, "input")
        let (d3, d4, d5) = model.backbone.backbone(input)
        let pan = model.backbone(input)
        let raw = model.rawOutputs(input)
        let decoded = model(input)
        let actual: [(String, MLXArray)] = [
            ("dark3", d3), ("dark4", d4), ("dark5", d5),
            ("pan0", pan[0]), ("pan1", pan[1]), ("pan2", pan[2]),
            ("raw", raw), ("decoded", decoded),
        ]
        for (key, value) in actual {
            let expected = try array(outputs, key)
            #expect(value.shape == expected.shape, "\(label) \(key) shape")
            let error = relativeError(value, expected)
            #expect(error < tolerance, "\(label) \(key): relative error \(error)")
        }
    }

    @Test("Random-weight models (standard and depthwise) match layer by layer",
          arguments: ["tiny-random", "tiny-random-dw"])
    func randomWeights(name: String) throws {
        let weights = try Self.fixture("yolox-\(name).weights.safetensors")
        let outputs = try Self.fixture("yolox-\(name).outputs.safetensors")
        let configuration = YOLOXConfiguration(
            depth: 0.33, width: 0.0625, depthwise: weights.metadata["depthwise"] == "true", numClasses: 3)
        let model = YOLOXModel(configuration: configuration)
        try model.loadWeights(weights)
        try Self.checkParity(model: model, outputs: outputs, tolerance: 1e-3, label: name)
    }

    @Test("Decoded boxes use the grid and stride of each level")
    func decoding() throws {
        let model = YOLOXModel(configuration: .init(depth: 0.33, width: 0.0625, numClasses: 2))
        // One level of 2x3 cells at stride 8, offsets 0.5 and log-size 0 (size = stride).
        let raw = MLXArray(Array(repeating: [Float(0.5), 0.5, 0, 0, 0.9, 0.1, 0.2], count: 6).flatMap { $0 },
                           [1, 6, 7])
        let decoded = model.head.decode(raw, sizes: [(2, 3)])
        let boxes = decoded[0, 0..., 0..<4].asArray(Float.self)
        // Row-major cells: (x, y) = (0,0), (1,0), (2,0), (0,1), (1,1), (2,1).
        let centres: [(Float, Float)] = [(4, 4), (12, 4), (20, 4), (4, 12), (12, 12), (20, 12)]
        for (index, centre) in centres.enumerated() {
            #expect(Array(boxes[(index * 4)..<(index * 4 + 4)]) == [centre.0, centre.1, 8, 8])
        }
        #expect(decoded[0, 0..., 4...].asArray(Float.self) == Array(repeating: [Float(0.9), 0.1, 0.2], count: 6).flatMap { $0 })
    }

    @Test("Each official size has the parameter count the YOLOX README reports")
    func parameterCounts() {
        // README table, in millions; trainable parameters (BatchNorm running statistics excluded).
        let readme: [YOLOXModelSize: Double] = [.nano: 0.91, .tiny: 5.06, .s: 9.0, .m: 25.3, .l: 54.2, .x: 99.1]
        for size in YOLOXModelSize.allCases {
            let model = YOLOXModel(configuration: .init(size: size))
            let count = model.trainableParameters().flattened().reduce(0) { $0 + $1.1.size }
            let millions = Double(count) / 1e6
            #expect(abs(millions - readme[size]!) < 0.06, "\(size): \(millions)M parameters")
        }
    }

    @Test("Weights for another architecture are rejected with a precise error")
    func mismatchedWeights() throws {
        let weights = try Self.fixture("yolox-tiny-random.weights.safetensors")

        let moreClasses = YOLOXModel(configuration: .init(depth: 0.33, width: 0.0625, numClasses: 5))
        #expect {
            try moreClasses.loadWeights(weights)
        } throws: { error in
            guard case .shapeMismatch(let name, let expected, let actual) = error as? YOLOXError else { return false }
            return name.hasPrefix("head.cls_preds.") && expected.first == 5 && actual.first == 3
        }

        let depthwise = YOLOXModel(configuration: .init(depth: 0.33, width: 0.0625, depthwise: true, numClasses: 3))
        #expect {
            try depthwise.loadWeights(weights)
        } throws: { error in
            if case .unexpectedWeights = error as? YOLOXError { return true }
            return false
        }

        var partial = weights
        partial.tensors.removeValue(forKey: "head.obj_preds.0.bias")
        let model = YOLOXModel(configuration: .init(depth: 0.33, width: 0.0625, numClasses: 3))
        #expect(throws: YOLOXError.missingWeights(["head.obj_preds.0.bias"])) { try model.loadWeights(partial) }
    }

    @Test("Depth multipliers round like Python's round")
    func roundingMatchesPython() {
        #expect(pythonRound(0.99) == 1)
        #expect(pythonRound(2.01) == 2)
        #expect(pythonRound(3.99) == 4)
        #expect(pythonRound(2.5) == 2)
        #expect(pythonRound(3.5) == 4)
    }

    // MARK: - Official weights

    /// Point `SWIFTSCI_YOLOX_WEIGHTS` at the directory with the converted weights and the
    /// `yolox_<size>.parity.safetensors` files from `make_parity_fixtures.py --pretrained-dir`.
    static let weightsDirectory = ProcessInfo.processInfo.environment["SWIFTSCI_YOLOX_WEIGHTS"]

    @Test("Official weights reproduce PyTorch YOLOX outputs",
          .enabled(if: weightsDirectory != nil, "Set SWIFTSCI_YOLOX_WEIGHTS to run"),
          arguments: YOLOXModelSize.allCases)
    func officialWeights(size: YOLOXModelSize) throws {
        let directory = URL(fileURLWithPath: try #require(Self.weightsDirectory))
        let parityURL = directory.appendingPathComponent("yolox_\(size.rawValue).parity.safetensors")
        guard FileManager.default.fileExists(atPath: parityURL.path) else { return }
        let model = try YOLOXModel(configuration: .init(size: size),
                                   weightsURL: directory.appendingPathComponent("yolox_\(size.rawValue).safetensors"))
        try Self.checkParity(model: model, outputs: SafeTensorsFile(contentsOf: parityURL),
                             tolerance: 1e-3, label: size.rawValue)
    }
}
#endif
