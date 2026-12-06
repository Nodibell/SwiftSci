import Foundation
import Testing
import SwiftSafeTensors
@testable import SwiftDetection

@Suite("Letterbox and non-maximum suppression")
struct LetterboxAndNMSTests {

    private static func fixture(_ name: String) throws -> SafeTensorsFile {
        let directory = try #require(Bundle.module.url(forResource: "Fixtures", withExtension: nil))
        return try SafeTensorsFile(contentsOf: directory.appendingPathComponent(name))
    }

    /// HWC BGR bytes -> planar RGB in [0, 1], as `ImageDataset.load` produces.
    private static func image(fromBGR tensor: SafeTensor) -> ImageDataset {
        let (h, w) = (tensor.shape[0], tensor.shape[1])
        let bytes = [UInt8](tensor.data)
        var data = [Double](repeating: 0, count: h * w * 3)
        for p in 0..<(h * w) {
            data[p] = Double(bytes[p * 3 + 2]) / 255
            data[h * w + p] = Double(bytes[p * 3 + 1]) / 255
            data[2 * h * w + p] = Double(bytes[p * 3]) / 255
        }
        return ImageDataset(width: w, height: h, channels: 3, data: data)
    }

    @Test("Letterboxing matches YOLOX preproc (OpenCV INTER_LINEAR) within one grey level")
    func letterboxMatchesOpenCV() throws {
        let file = try Self.fixture("yolox-letterbox.safetensors")
        for index in 0..<4 {
            let source = try #require(file.tensors["image\(index)"])
            let expected = try #require(file.tensors["letterboxed\(index)"])
            let (th, tw) = (expected.shape[0], expected.shape[1])
            let (boxed, geometry) = try Letterbox.apply(to: Self.image(fromBGR: source), width: tw, height: th)
            #expect(abs(geometry.scale - Double(file.metadata["ratio\(index)"]!)!) < 1e-12)
            #expect(geometry.offsetX == 0 && geometry.offsetY == 0)

            let want = [UInt8](expected.data)
            var maxDifference = 0
            var differing = 0
            for p in 0..<(th * tw) {
                for (c, plane) in [(2, 0), (1, 1), (0, 2)] {  // BGR byte c <- RGB plane
                    let actual = Int((boxed.data[plane * th * tw + p] * 255).rounded())
                    let difference = abs(actual - Int(want[p * 3 + c]))
                    maxDifference = max(maxDifference, difference)
                    if difference > 0 { differing += 1 }
                }
            }
            #expect(maxDifference <= 1, "case \(index): max difference \(maxDifference)")
            #expect(Double(differing) / Double(th * tw * 3) < 0.3, "case \(index): \(differing) values differ")
        }
    }

    @Test("Centred letterbox splits the padding and maps boxes back, clipped to the image")
    func geometry() throws {
        let image = ImageDataset(width: 200, height: 100, channels: 1, data: Array(repeating: 0.5, count: 20_000))
        let (boxed, geometry) = try Letterbox.apply(to: image, width: 100, height: 100, fill: 0, alignment: .center)
        #expect(geometry.scale == 0.5 && geometry.offsetX == 0 && geometry.offsetY == 25)
        #expect(boxed.data[0] == 0 && boxed.data[30 * 100] != 0)

        let back = geometry.toOriginal(BoundingBox(xMin: -5, yMin: 25, xMax: 50, yMax: 200, confidence: 0.9, classLabel: "a"))
        #expect(back.xMin == 0 && back.yMin == 0 && back.xMax == 100 && back.yMax == 100)
        #expect(back.confidence == 0.9 && back.classLabel == "a")

        #expect(throws: VisionError.self) {
            try Letterbox.apply(to: ImageDataset(width: 2, height: 2, channels: 3, data: [0]), width: 4, height: 4)
        }
        #expect(throws: VisionError.self) { try Letterbox.apply(to: image, width: 0, height: 4) }
    }

    @Test("NMS keeps the best box, drops overlaps above the threshold, and respects classes")
    func suppression() {
        let boxes: [SIMD4<Float>] = [
            SIMD4(0, 0, 10, 10), SIMD4(1, 1, 11, 11), SIMD4(20, 20, 30, 30), SIMD4(0, 0, 10, 10),
        ]
        let scores: [Float] = [0.9, 0.8, 0.7, 0.85]
        // Box 1 overlaps box 0 with IoU 81/119 = 0.68; box 3 is identical to box 0.
        #expect(NonMaximumSuppression.select(boxes: boxes, scores: scores, iouThreshold: 0.5) == [0, 2])
        #expect(NonMaximumSuppression.select(boxes: boxes, scores: scores, iouThreshold: 0.7) == [0, 1, 2])
        #expect(NonMaximumSuppression.select(boxes: boxes, scores: scores, iouThreshold: 0.5,
                                             classIDs: [0, 0, 0, 1]) == [0, 3, 2])
        #expect(NonMaximumSuppression.select(boxes: boxes, scores: scores, iouThreshold: 0.5, maxDetections: 1) == [0])
        #expect(NonMaximumSuppression.select(boxes: [], scores: [], iouThreshold: 0.5).isEmpty)
        // Equal scores keep input order.
        #expect(NonMaximumSuppression.select(boxes: [boxes[2], boxes[0]], scores: [0.5, 0.5], iouThreshold: 0.5) == [0, 1])
        #expect(NonMaximumSuppression.iou(SIMD4(0, 0, 0, 0), SIMD4(0, 0, 0, 0)) == 0)

        let labelled = [
            BoundingBox(xMin: 0, yMin: 0, xMax: 10, yMax: 10, confidence: 0.6, classLabel: "car"),
            BoundingBox(xMin: 0, yMin: 0, xMax: 10, yMax: 10, confidence: 0.9, classLabel: "bus"),
        ]
        #expect(NonMaximumSuppression.apply(labelled, iouThreshold: 0.5).map(\.classLabel) == ["bus", "car"])
        #expect(NonMaximumSuppression.apply(labelled, iouThreshold: 0.5, classAware: false).map(\.classLabel) == ["bus"])
    }

    @Test("Thresholds and NMS match YOLOX postprocess on YOLOX-Nano candidates")
    func postprocessMatchesYOLOX() throws {
        let file = try Self.fixture("yolox-postprocess.safetensors")
        let candidates = try #require(file.tensors["candidates"])
        let rows = try candidates.floats()
        for (name, conf, nms, agnostic) in [("eval", Float(0.01), Float(0.65), false), ("demo", 0.3, 0.3, true)] {
            let expected = try #require(file.tensors[name])
            let want = try expected.floats()
            let got = YOLOXPostprocess.run(predictions: rows, rowLength: candidates.shape[1],
                                           confidenceThreshold: conf, iouThreshold: nms, classAgnostic: agnostic)
            #expect(got.count == expected.shape[0], "\(name): \(got.count) vs \(expected.shape[0]) detections")
            for (index, candidate) in got.enumerated() where index < expected.shape[0] {
                let row = Array(want[(index * 7)..<(index * 7 + 7)])
                let box = [candidate.box[0], candidate.box[1], candidate.box[2], candidate.box[3]]
                #expect(zip(box, row[0..<4]).allSatisfy { abs($0 - $1) < 1e-3 }, "\(name) #\(index) box")
                #expect(abs(candidate.objectness - row[4]) < 1e-6 && abs(candidate.classScore - row[5]) < 1e-6,
                        "\(name) #\(index) scores")
                #expect(candidate.classID == Int(row[6]), "\(name) #\(index) class")
            }
        }
    }
}
