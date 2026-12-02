import Foundation
import MLX
import MLXNN
import Testing
@testable import SwiftVision

@Suite("YOLOv8 scales, classifier and reference resampling")
struct YOLOScaleAndClassifierTests {

    private func parameterCount(_ module: Module) -> Int {
        module.trainableParameters().flattened().reduce(0) { $0 + $1.1.size }
    }

    /// Trainable parameter counts of Ultralytics 8.4 `yolov8{size}.yaml` / `-cls.yaml` models (80 / 1000 classes).
    static let ultralyticsDetection: [YOLOv8Size: Int] = [
        .n: 3_157_200, .s: 11_166_560, .m: 25_902_640, .l: 43_691_520, .x: 68_229_648,
    ]
    static let ultralyticsClassification: [YOLOv8Size: Int] = [
        .n: 2_719_288, .s: 6_361_736, .m: 17_053_336, .l: 37_480_744, .x: 57_422_840,
    ]

    @Test("Detection networks have exactly the Ultralytics parameter count for every size", arguments: YOLOv8Size.allCases)
    func detectionParameterCounts(size: YOLOv8Size) {
        let scale = YOLOv8Scale.detection(size)
        let total = parameterCount(YOLOBackbone(scale: scale)) + parameterCount(YOLONeck(scale: scale))
            + parameterCount(YOLOHead(numClasses: 80, inputChannels: [scale.channels(256), scale.channels(512), scale.channels(1024)]))
        #expect(total == Self.ultralyticsDetection[size])
    }

    @Test("Classification networks have exactly the Ultralytics parameter count for every size", arguments: YOLOv8Size.allCases)
    func classificationParameterCounts(size: YOLOv8Size) {
        let model = YOLOv8ClassificationModel(scale: .classification(size), numClasses: 1000)
        #expect(parameterCount(model) == Self.ultralyticsClassification[size])
    }

    @Test("Scale arithmetic follows Ultralytics make_divisible and depth rounding")
    func scaleArithmetic() {
        #expect(YOLOv8Scale.detection(.n).channels(1024) == 256)
        #expect(YOLOv8Scale.detection(.m).channels(1024) == 576)   // min(1024, 768) × 0.75
        #expect(YOLOv8Scale.detection(.x).channels(1024) == 640)   // min(1024, 512) × 1.25
        #expect(YOLOv8Scale.classification(.x).channels(1024) == 1280)
        #expect(YOLOv8Scale.detection(.n).repeats(3) == 1)
        #expect(YOLOv8Scale.detection(.m).repeats(6) == 4)
        #expect(YOLOv8Scale.detection(.l).repeats(1) == 1)
        #expect(YOLOv8Detector(scale: .detection(.s)).scale == .detection(.s))
    }

    @Test("Detection head widths follow Ultralytics Detect, including more than 100 classes")
    func headWidths() {
        let head = YOLOHead(numClasses: 120, inputChannels: [320, 640, 640])
        let shapes = Dictionary(uniqueKeysWithValues: head.parameters().flattened().map { ($0.0, $0.1.shape) })
        #expect(shapes["cv2_0_0.conv.weight"]?[0] == 80)    // max(16, 320 / 4, 64)
        #expect(shapes["cv3_0_0.conv.weight"]?[0] == 320)   // max(320, min(120, 100))
        #expect(shapes["cv3_0_2.weight"]?[0] == 120)
    }

    @Test("Ultralytics `names` metadata parses into ordered class names")
    func namesMetadata() {
        #expect(ONNXWeightReader.classNames(fromNamesMetadata: "{0: 'tench', 1: \"potter's wheel\", 2: 'a\\'b'}")
                == ["tench", "potter's wheel", "a'b"])
        #expect(ONNXWeightReader.classNames(fromNamesMetadata: "{1: 'gap'}") == nil)
        #expect(ONNXWeightReader.classNames(fromNamesMetadata: "not a dict") == nil)
        #expect(ONNXWeightReader.classNames(fromNamesMetadata: "{0: 'unterminated}") == nil)
    }

    @Test("Antialiased bilinear matches Pillow on a 4→2 downscale; linear matches OpenCV")
    func resampling() {
        // Values verified against Pillow 12 `Image.resize((2, 1), BILINEAR)` and OpenCV `INTER_LINEAR`.
        // Pillow: support 2 → output 0 weights inputs 0...2 by 3/7, 3/7, 1/7.
        let row: [Float] = [0, 64, 128, 255].map { $0 / 255 }
        let pil = ImageResampling.resizeAntialiasedBilinear(row, width: 4, height: 1, toWidth: 2, toHeight: 1)
        #expect(pil.map { Int(($0 * 255).rounded()) } == [46, 173])
        // OpenCV INTER_LINEAR 4→2 samples at 0.5 and 2.5 → (0+64)/2 and (128+255)/2.
        let cv = ImageResampling.resizeLinear(row, width: 4, height: 1, toWidth: 2, toHeight: 1)
        #expect(cv.map { Int(($0 * 255).rounded()) } == [32, 192])
        // Values off the 8-bit grid are not rounded: a constant plane keeps its exact value (letterbox contract).
        let constant = [Float](repeating: 0.125, count: 6)
        #expect(ImageResampling.resizeLinear(constant, width: 3, height: 2, toWidth: 7, toHeight: 5).allSatisfy { abs($0 - 0.125) < 1e-6 })
        #expect(ImageResampling.resizeAntialiasedBilinear(constant, width: 3, height: 2, toWidth: 2, toHeight: 1)
                    .allSatisfy { abs($0 - 0.125) < 1e-6 })
        // Identity sizes return the input unchanged.
        #expect(ImageResampling.resizeLinear(row, width: 4, height: 1, toWidth: 4, toHeight: 1) == row)
    }

    @Test("Classifier validated loading rejects weights for another size or class count")
    func classifierValidation() async throws {
        let small = YOLOv8ClassificationModel(scale: .classification(.s), numClasses: 10)
        // Build a checkpoint-shaped dictionary from the `s` model's own (unfused) parameters.
        var specs: [(name: String, values: [Float], shape: [Int])] = []
        for (key, value) in small.parameters().flattened() {
            let source = key
                .replacingOccurrences(of: "head.conv", with: "model.9.conv")
                .replacingOccurrences(of: "head.linear", with: "model.9.linear")
                .replacingOccurrences(of: "bottleneckList", with: "m")
                .replacingOccurrences(of: #"^b(\d)"#, with: "model.$1", options: .regularExpression)
            specs.append((source, value.asArray(Float.self), value.shape))
        }
        // `YOLOWeightLoader` holds non-Sendable MLX arrays, so each actor call receives its own loader built from
        // plain (Sendable) values.
        let frozen = specs
        @Sendable func loader() -> YOLOWeightLoader {
            YOLOWeightLoader(weights: Dictionary(uniqueKeysWithValues: frozen.map { ($0.name, MLXArray($0.values, $0.shape)) }))
        }
        let wrongSize = YOLOv8Classifier(scale: .classification(.n), classLabels: (0..<10).map { "c\($0)" })
        await #expect(throws: VisionError.self) { try await wrongSize.loadWeights(validating: loader()) }
        let wrongClasses = YOLOv8Classifier(scale: .classification(.s), classLabels: ["a", "b"])
        await #expect(throws: VisionError.self) { try await wrongClasses.loadWeights(validating: loader()) }
        let matching = YOLOv8Classifier(scale: .classification(.s), classLabels: (0..<10).map { "c\($0)" })
        try await matching.loadWeights(validating: loader())
        let image = ImageDataset(width: 40, height: 30, channels: 3, data: [Double](repeating: 0.5, count: 40 * 30 * 3))
        let prediction = try await matching.classify(image: image, topK: 3)
        #expect(prediction.probabilities.count == 3)
        #expect(abs(try await matching.probabilities(image: image).reduce(0, +) - 1) < 1e-5)
    }
}
