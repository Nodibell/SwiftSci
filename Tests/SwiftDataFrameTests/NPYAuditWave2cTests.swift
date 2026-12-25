import Foundation
import Testing
@testable import SwiftDataFrame

@Suite("NPY Reader Wave 2c Audit (DF-15)")
struct NPYAuditWave2cTests {

    private static func makeNPY(descr: String, shape: String, payload: Data) -> Data {
        var data = Data([0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59, 0x01, 0x00])
        let dict = "{'descr': '\(descr)', 'fortran_order': False, 'shape': \(shape), }\n"
        let padLen = max(64, dict.utf8.count)
        let padded = dict.padding(toLength: padLen, withPad: " ", startingAt: 0)
        let headerLen = UInt16(padded.utf8.count)
        data.append(UInt8(headerLen & 0xFF))
        data.append(UInt8((headerLen >> 8) & 0xFF))
        data.append(Data(padded.utf8))
        data.append(payload)
        return data
    }

    @Test("Truncated payload throws SwiftMLError.parseError")
    func truncatedPayloadRejected() {
        let shortPayload = Data(repeating: 0, count: 16) // expects 3 * 8 = 24 bytes
        let bytes = Self.makeNPY(descr: "<f8", shape: "(3,)", payload: shortPayload)
        #expect(throws: SwiftMLError.self) {
            try NPYReader.read(data: bytes)
        }
    }

    @Test("Oversized payload with trailing bytes throws SwiftMLError.parseError")
    func oversizedPayloadRejected() {
        let extraPayload = Data(repeating: 0, count: 32) // expects 3 * 8 = 24 bytes
        let bytes = Self.makeNPY(descr: "<f8", shape: "(3,)", payload: extraPayload)
        #expect(throws: SwiftMLError.self) {
            try NPYReader.read(data: bytes)
        }
    }

    @Test("Big-endian dtype >f8 throws SwiftMLError.unsupportedFormat")
    func bigEndianDTypeRejected() {
        let payload = Data(repeating: 0, count: 16)
        let bytes = Self.makeNPY(descr: ">f8", shape: "(2,)", payload: payload)
        #expect {
            try NPYReader.read(data: bytes)
        } throws: { error in
            if case SwiftMLError.unsupportedFormat = error { return true }
            return false
        }
    }

    @Test("Unsupported string/complex dtype throws SwiftMLError.unsupportedFormat")
    func unsupportedDTypeRejected() {
        for descr in ["<U4", "<c16", "|S8", "<f2", ">i4"] {
            let bytes = Self.makeNPY(descr: descr, shape: "(1,)", payload: Data(repeating: 0, count: 16))
            #expect {
                try NPYReader.read(data: bytes)
            } throws: { error in
                if case SwiftMLError.unsupportedFormat = error { return true }
                return false
            }
        }
    }

    @Test("Valid exact-length little-endian and native dtypes succeed")
    func validDTypesSucceed() throws {
        var f8: Double = 42.5
        let f8Payload = withUnsafeBytes(of: &f8) { Data($0) }
        let arrF8 = try NPYReader.read(data: Self.makeNPY(descr: "<f8", shape: "(1,)", payload: f8Payload))
        #expect(arrF8.toDoubles() == [42.5])

        let arrNative = try NPYReader.read(data: Self.makeNPY(descr: "f8", shape: "(1,)", payload: f8Payload))
        #expect(arrNative.toDoubles() == [42.5])

        let arrBool = try NPYReader.read(data: Self.makeNPY(descr: "|b1", shape: "(2,)", payload: Data([0, 1])))
        #expect(arrBool.toInt64s() == [0, 1])

        let arrEmpty = try NPYReader.read(data: Self.makeNPY(descr: "<f4", shape: "(0, 3)", payload: Data()))
        #expect(arrEmpty.elementCount == 0)
    }

    @Test("NPYArray.toDataFrame validates payload even when constructed directly")
    func toDataFrameValidatesPayload() {
        let truncated = NPYArray(shape: [2, 2], descr: "<f8", fortranOrder: false, data: Data(repeating: 0, count: 8))
        #expect(throws: SwiftMLError.self) {
            try truncated.toDataFrame()
        }

        let bigEndian = NPYArray(shape: [2], descr: ">f8", fortranOrder: false, data: Data(repeating: 0, count: 16))
        #expect(throws: SwiftMLError.self) {
            try bigEndian.toDataFrame()
        }
    }
}
