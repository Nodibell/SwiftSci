#if canImport(MLX)
import Foundation
import SwiftSafeTensors
import Testing
import SwiftVision
@testable import SwiftYOLO

@Suite("SwiftYOLO Wave 2d-3 Audit (ONNX-02, R5-YOLO-01)")
struct YOLOAuditWave2d3Tests {

    @Test("ONNX-02: ONNXWeightReader.parseValidated is publicly accessible and throws on malformed input")
    func publicParseValidatedRejectsMalformed() {
        #expect(throws: VisionError.self) {
            _ = try ONNXWeightReader.parseValidated(data: Data([0x80, 0x80]))
        }
    }

    @Test("R5-YOLO-01: YOLOTrainingCheckpoint.load rejects invalid rngState accumulate and momentum")
    func checkpointRejectsCorruptRNGState() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("yolo-r5-\(UUID().uuidString).training.safetensors")
        defer { try? FileManager.default.removeItem(at: url) }

        let badMeta: [String: String] = [
            "format": "swiftsci-yolo-training-v1",
            "task": "detect",
            "size": "n",
            "architecture": "yolov8",
            "numClasses": "2",
            "optimizerKind": "sgd",
            "step": "1",
            "emaUpdates": "1",
            "completedEpoch": "1",
            "globalStep": "1",
            "bestFitness": "0.5",
            "bestEpoch": "1",
            "rngState": #"{"seed":1,"accumulate":0,"lastStep":-1,"momentum":0.9}"#
        ]
        let file = SafeTensorsFile(tensors: [:], metadata: badMeta)
        try file.write(to: url)

        #expect(throws: VisionError.self) {
            _ = try YOLOTrainingCheckpoint.load(
                from: url,
                expectedTask: .detect,
                expectedScale: YOLOScale(size: .n, depthMultiple: 0.33, widthMultiple: 0.25, maxChannels: 1024, architecture: .yolov8),
                expectedNumClasses: 2,
                expectedOptimizerKind: .sgd,
                modelShapes: [:],
                trainableShapes: [:],
                loadSiblingBest: { _ in [:] }
            )
        }
    }
}
#endif // canImport(MLX)
