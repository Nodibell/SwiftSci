#if canImport(MLX)
import Foundation
import Testing
@testable import SwiftVision
@testable import SwiftYOLO

@Suite("ONNX Weight Reader Wave 2c Audit (YOLO-01)")
struct ONNXAuditWave2cTests {

    private static func encodeVarint(_ value: UInt64) -> [UInt8] {
        var v = value
        var out: [UInt8] = []
        repeat {
            var byte = UInt8(v & 0x7F)
            v >>= 7
            if v != 0 { byte |= 0x80 }
            out.append(byte)
        } while v != 0
        return out
    }

    private static func encodeLengthDelimited(fieldNumber: UInt64, payload: [UInt8]) -> [UInt8] {
        encodeVarint((fieldNumber << 3) | 2) + encodeVarint(UInt64(payload.count)) + payload
    }

    @Test("Truncated varint throws VisionError.invalidInput")
    func truncatedVarintRejected() {
        let data = Data([0x80, 0x80])
        #expect(throws: VisionError.self) {
            try ONNXWeightReader.parseValidated(data: data)
        }
        #expect(ONNXWeightReader.parse(data: data).isEmpty)
    }

    @Test("Varint exceeding 10 bytes throws VisionError.invalidInput")
    func oversizedVarintRejected() {
        let data = Data(repeating: 0x80, count: 11) + Data([0x01])
        #expect(throws: VisionError.self) {
            try ONNXWeightReader.parseValidated(data: data)
        }
    }

    @Test("Length-delimited field exceeding buffer bounds throws VisionError.invalidInput")
    func outOfBoundsLengthRejected() {
        // Field 7 (GraphProto), wire type 2, claiming 100 bytes when only 2 bytes remain.
        let bytes: [UInt8] = Self.encodeVarint((7 << 3) | 2) + Self.encodeVarint(100) + [0x08, 0x01]
        let data = Data(bytes)
        #expect(throws: VisionError.self) {
            try ONNXWeightReader.parseValidated(data: data)
        }
    }

    @Test("Skipped length-delimited field exceeding buffer bounds throws VisionError.invalidInput")
    func skippedOutOfBoundsLengthRejected() {
        // Field 1 (ir_version, skipped as wire type 2) claiming 64 bytes with 1 byte remaining.
        let bytes: [UInt8] = Self.encodeVarint((1 << 3) | 2) + Self.encodeVarint(64) + [0x00]
        #expect(throws: VisionError.self) {
            try ONNXWeightReader.parseValidated(data: Data(bytes))
        }
    }

    @Test("TensorProto with overflowing dims multiplication throws VisionError.invalidInput")
    func overflowingTensorDimsRejected() {
        let largeDim = UInt64(1) << 40
        var tensor: [UInt8] = []
        // field 8: name = "t"
        tensor += Self.encodeLengthDelimited(fieldNumber: 8, payload: Array("t".utf8))
        // field 1: dims = largeDim, largeDim (product = 2^80 > Int.max)
        tensor += Self.encodeVarint((1 << 3) | 0) + Self.encodeVarint(largeDim)
        tensor += Self.encodeVarint((1 << 3) | 0) + Self.encodeVarint(largeDim)
        // field 2: data_type = 1 (FLOAT)
        tensor += Self.encodeVarint((2 << 3) | 0) + Self.encodeVarint(1)

        let graph = Self.encodeLengthDelimited(fieldNumber: 5, payload: tensor)
        let model = Self.encodeLengthDelimited(fieldNumber: 7, payload: graph)
        #expect(throws: VisionError.self) {
            try ONNXWeightReader.parseValidated(data: Data(model))
        }
    }

    @Test("Unsupported wire type throws VisionError.invalidInput")
    func unsupportedWireTypeRejected() {
        // Field 1, wire type 6 (invalid in protobuf)
        let data = Data(Self.encodeVarint((1 << 3) | 6))
        #expect(throws: VisionError.self) {
            try ONNXWeightReader.parseValidated(data: data)
        }
    }
}
#endif // canImport(MLX)
