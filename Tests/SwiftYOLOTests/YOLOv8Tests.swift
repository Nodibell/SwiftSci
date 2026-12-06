#if canImport(MLX)
import Testing
import Foundation
import MLX
import MLXNN
import SwiftML
@testable import SwiftVision
@testable import SwiftYOLO

@Suite("YOLOv8 Real Inference Tests")
struct YOLOv8Tests {

    // MARK: - ONNXWeightReader / YOLOWeightLoader (existing)

    @Test("ONNXWeightReader parses binary ONNX weight initializers")
    func testONNXWeightReader() throws {
        let binaryONNX = ONNXExporter.exportBinaryONNX(name: "yolo_test", inputs: ["X"], output: "Y", weights: [0.5, 0.7], bias: 0.1)
        let loader = YOLOWeightLoader.loadFromONNX(data: binaryONNX)
        let weight = loader.get("yolo_test_weight")
        #expect(weight != nil)
    }

    // MARK: - Backbone / Neck / Head (existing)

    @Test("YOLOBackbone outputs expected multi-scale P3, P4, P5 shapes")
    func testYOLOBackbone() throws {
        let backbone = YOLOBackbone()
        let dummyInput = MLXArray.zeros([1, 640, 640, 3])
        let output = backbone(dummyInput)
        eval(output.p3, output.p4, output.p5)
        #expect(output.p3.shape == [1, 80, 80, 64])
        #expect(output.p4.shape == [1, 40, 40, 128])
        #expect(output.p5.shape == [1, 20, 20, 256])
    }

    @Test("YOLONeck outputs expected feature pyramid shapes")
    func testYOLONeck() throws {
        let backbone = YOLOBackbone()
        let neck = YOLONeck()
        let dummyInput = MLXArray.zeros([1, 640, 640, 3])
        let bbOut = backbone(dummyInput)
        let neckOut = neck(bbOut)
        eval(neckOut.headP3, neckOut.headP4, neckOut.headP5)
        #expect(neckOut.headP3.shape == [1, 80, 80, 64])
        #expect(neckOut.headP4.shape == [1, 40, 40, 128])
        #expect(neckOut.headP5.shape == [1, 20, 20, 256])
    }

    @Test("YOLOHead decodes 8400 anchor predictions and class scores")
    func testYOLOHead() throws {
        let backbone = YOLOBackbone()
        let neck = YOLONeck()
        let head = YOLOHead(numClasses: 80)
        let dummyInput = MLXArray.zeros([1, 640, 640, 3])
        let bbOut = backbone(dummyInput)
        let neckOut = neck(bbOut)
        let headOut = head(neckOut)
        eval(headOut.boxes, headOut.scores)
        #expect(headOut.boxes.shape == [1, 8400, 4])
        #expect(headOut.scores.shape == [1, 8400, 80])
    }

    // MARK: - YOLOPreprocessor (existing + new edge cases)

    @Test("YOLOPreprocessor resizes and pads landscape image to 640x640")
    func testYOLOPreprocessorLandscape() throws {
        let prep = YOLOPreprocessor(targetWidth: 640, targetHeight: 640)
        let img = try ImageDataset(width: 100, height: 50, channels: 1, data: [Double](repeating: 0.8, count: 5000))
        let tensor = prep.preprocess(image: img)
        eval(tensor)
        #expect(tensor.shape == [1, 640, 640, 3])
    }

    @Test("YOLOPreprocessor handles square input without distortion")
    func testYOLOPreprocessorSquare() throws {
        let prep = YOLOPreprocessor(targetWidth: 320, targetHeight: 320)
        let img = try ImageDataset(width: 320, height: 320, channels: 1, data: [Double](repeating: 0.5, count: 320 * 320))
        let tensor = prep.preprocess(image: img)
        eval(tensor)
        #expect(tensor.shape == [1, 320, 320, 3])
    }

    @Test("YOLOPreprocessor handles portrait image with letterbox padding")
    func testYOLOPreprocessorPortrait() throws {
        let prep = YOLOPreprocessor(targetWidth: 640, targetHeight: 640)
        let img = try ImageDataset(width: 100, height: 300, channels: 1, data: [Double](repeating: 0.3, count: 30000))
        let tensor = prep.preprocess(image: img)
        eval(tensor)
        #expect(tensor.shape == [1, 640, 640, 3])
    }

    @Test("YOLOPreprocessor respects custom paddingColor value zero")
    func testYOLOPreprocessorCustomPadding() throws {
        let prep = YOLOPreprocessor(targetWidth: 64, targetHeight: 64, paddingColor: 0.0)
        let img = try ImageDataset(width: 10, height: 10, channels: 1, data: [Double](repeating: 1.0, count: 100))
        let tensor = prep.preprocess(image: img)
        eval(tensor)
        #expect(tensor.shape == [1, 64, 64, 3])
    }

    @Test("YOLOPreprocessor handles 1280x720 HD landscape")
    func testYOLOPreprocessorHD() throws {
        let prep = YOLOPreprocessor()
        let img = try ImageDataset(width: 1280, height: 720, channels: 1, data: [Double](repeating: 0.6, count: 1280 * 720))
        let tensor = prep.preprocess(image: img)
        eval(tensor)
        #expect(tensor.shape == [1, 640, 640, 3])
    }

    // MARK: - YOLODetector (existing)

    @Test("YOLODetector end-to-end forward pass executes successfully")
    func testYOLOv8DetectorForwardPass() async throws {
        let detector = YOLODetector(confidenceThreshold: 0.1, iouThreshold: 0.45)
        let img = try ImageDataset(width: 128, height: 128, channels: 1, data: [Double](repeating: 0.5, count: 128 * 128))
        let boxes = try await detector.detect(image: img)
        #expect(boxes.count >= 0)
    }

    // MARK: - ONNXWeightReader edge cases

    @Test("ONNXWeightReader returns empty dict for empty data")
    func testONNXWeightReaderEmpty() {
        let result = ONNXWeightReader.parse(data: Data())
        #expect(result.isEmpty)
    }

    @Test("ONNXWeightReader does not crash on random garbage bytes")
    func testONNXWeightReaderGarbage() {
        let garbage = Data([0xFF, 0xFE, 0x00, 0x01, 0x80, 0x7F, 0xAA, 0xBB])
        let result = ONNXWeightReader.parse(data: garbage)
        #expect(result.count >= 0) // Must not crash; empty is fine
    }

    @Test("ONNXWeightReader weight+bias tensors are correctly keyed")
    func testONNXWeightReaderPackedFloatPath() {
        let data = ONNXExporter.exportBinaryONNX(
            name: "packed_test",
            inputs: ["in"],
            output: "out",
            weights: [1.0, 2.0, 3.0, 4.0],
            bias: 0.5
        )
        let loader = YOLOWeightLoader.loadFromONNX(data: data)
        #expect(loader.get("packed_test_weight") != nil)
        #expect(loader.get("packed_test_bias") != nil)
    }

    @Test("ONNXWeightReader ignores initializer without name field")
    func testONNXWeightReaderNoName() {
        // Manually encode a minimal GraphProto (field 7, len-prefixed) containing
        // an initializer TensorProto (field 5) that has data_type=1 but NO name field.
        // parseTensor should return nil → result dict stays empty.
        var tensorProto = Data()
        // field 2 (data_type=FLOAT=1), wire 0: tag = (2<<3)|0 = 16, value = 1
        tensorProto.append(contentsOf: [16, 1])

        var graphProto = Data()
        // field 5, wire 2: tag = (5<<3)|2 = 42
        graphProto.append(42)
        graphProto.append(UInt8(tensorProto.count))
        graphProto.append(contentsOf: tensorProto)

        var modelProto = Data()
        // field 7, wire 2: tag = (7<<3)|2 = 58
        modelProto.append(58)
        modelProto.append(UInt8(graphProto.count))
        modelProto.append(contentsOf: graphProto)

        let result = ONNXWeightReader.parse(data: modelProto)
        #expect(result.isEmpty)
    }

    // MARK: - YOLOWeightLoader.normalizeKey

    @Test("normalizeKey strips model.model. double prefix")
    func testNormalizeKeyDoubleModel() {
        #expect(YOLOWeightLoader.normalizeKey("model.model.0.conv.weight") == "0.conv.weight")
    }

    @Test("normalizeKey strips single model. prefix")
    func testNormalizeKeySingleModel() {
        #expect(YOLOWeightLoader.normalizeKey("model.0.conv.bias") == "0.conv.bias")
    }

    @Test("normalizeKey leaves key without known prefix unchanged")
    func testNormalizeKeyNoPrefix() {
        let key = "backbone.layer1.weight"
        #expect(YOLOWeightLoader.normalizeKey(key) == key)
    }

    @Test("YOLOWeightLoader.get falls back to normalizeKey lookup")
    func testWeightLoaderFallbackNormalize() {
        let weights: [String: MLXArray] = ["0.conv.weight": MLXArray([1.0, 2.0])]
        let loader = YOLOWeightLoader(weights: weights)
        // Query with model. prefix → normalizeKey strips it → found
        #expect(loader.get("model.0.conv.weight") != nil)
        // Non-existent key → nil
        #expect(loader.get("nonexistent.key") == nil)
    }

    @Test("YOLODetector nonMaximumSuppression is class-aware across identical bounding boxes")
    func testYOLOv8ClassAwareNMS() async {
        let detector = YOLODetector(confidenceThreshold: 0.25, iouThreshold: 0.45)
        let boxA = BoundingBox(xMin: 0, yMin: 0, xMax: 100, yMax: 100, confidence: 0.90, classLabel: "person")
        let boxASameClass = BoundingBox(xMin: 0, yMin: 0, xMax: 100, yMax: 100, confidence: 0.80, classLabel: "person")
        let boxBDiffClass = BoundingBox(xMin: 0, yMin: 0, xMax: 100, yMax: 100, confidence: 0.85, classLabel: "bicycle")

        let sameClassFiltered = await detector.nonMaximumSuppression(boxes: [boxA, boxASameClass])
        #expect(sameClassFiltered.count == 1)
        #expect(sameClassFiltered[0].classLabel == "person")
        #expect(sameClassFiltered[0].confidence == 0.90)

        let multiClassFiltered = await detector.nonMaximumSuppression(boxes: [boxA, boxBDiffClass, boxASameClass])
        #expect(multiClassFiltered.count == 2)
        #expect(multiClassFiltered.map(\.classLabel) == ["person", "bicycle"])
    }

    @Test("YOLODetector un-letterboxes non-square 640x360 and 360x640 images to normalized [0, 1] coordinates")
    func testYOLOv8NonSquareUnletterboxing() async throws {
        // Configure deterministic P5 weights with distance = 1 * 32 = 32px so padding-only boxes filter out
        // and interior boxes map accurately into [0, 1] original image coordinates.
        var weights: [String: MLXArray] = [:]
        weights["model.22.cv3.0.2.weight"] = MLXArray.zeros([1, 1, 1, 64])
        weights["model.22.cv3.0.2.bias"] = MLXArray([-10.0] as [Float])
        weights["model.22.cv3.1.2.weight"] = MLXArray.zeros([1, 1, 1, 64])
        weights["model.22.cv3.1.2.bias"] = MLXArray([-10.0] as [Float])
        weights["model.22.cv3.2.2.weight"] = MLXArray.zeros([1, 1, 1, 64])
        weights["model.22.cv3.2.2.bias"] = MLXArray([5.0] as [Float])
        weights["model.22.cv2.2.2.weight"] = MLXArray.zeros([64, 1, 1, 64])
        var boxBias = [Float](repeating: -20.0, count: 64)
        for side in 0..<4 {
            boxBias[side * 16 + 1] = 20.0 // bin 1 -> distance 32px at P5 stride 32
        }
        weights["model.22.cv2.2.2.bias"] = MLXArray(boxBias)

        let detector = YOLODetector(confidenceThreshold: 0.5, iouThreshold: 0.45, classLabels: ["target"])
        await detector.loadWeights(YOLOWeightLoader(weights: weights))

        // Landscape 640x360 (padX = 0, padY = 140, newW = 640, newH = 360)
        let landscape = ImageDataset(width: 640, height: 360, channels: 3, data: [Double](repeating: 0.5, count: 640 * 360 * 3))
        let landscapeBoxes = try await detector.detect(image: landscape)
        #expect(!landscapeBoxes.isEmpty)
        for box in landscapeBoxes {
            #expect(box.xMin >= 0.0 && box.xMin < box.xMax && box.xMax <= 1.0)
            #expect(box.yMin >= 0.0 && box.yMin < box.yMax && box.yMax <= 1.0)
        }

        // Portrait 360x640 (padX = 140, padY = 0, newW = 360, newH = 640)
        let portrait = ImageDataset(width: 360, height: 640, channels: 3, data: [Double](repeating: 0.5, count: 360 * 640 * 3))
        let portraitBoxes = try await detector.detect(image: portrait)
        #expect(!portraitBoxes.isEmpty)
        for box in portraitBoxes {
            #expect(box.xMin >= 0.0 && box.xMin < box.xMax && box.xMax <= 1.0)
            #expect(box.yMin >= 0.0 && box.yMin < box.yMax && box.yMax <= 1.0)
        }
    }
}
#endif // canImport(MLX)
