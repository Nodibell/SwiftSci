import Foundation
import Testing
@testable import SwiftSafeTensors

@Suite("SafeTensors reading and writing")
struct SafeTensorsFileTests {

    /// Builds a file by hand, the way another implementation would.
    private func rawFile(header: String, payload: Data) -> Data {
        let headerData = Data(header.utf8)
        var file = Data()
        withUnsafeBytes(of: UInt64(headerData.count).littleEndian) { file.append(contentsOf: $0) }
        file.append(headerData)
        file.append(payload)
        return file
    }

    private func bytes<T>(_ values: [T]) -> Data {
        values.withUnsafeBytes { Data($0) }
    }

    @Test("Every dtype survives a write and read round trip, with metadata")
    func roundTripAllDTypes() throws {
        var tensors: [String: SafeTensor] = [:]
        for (index, dtype) in SafeTensorsDType.allCases.enumerated() {
            let shape = [2, 3]
            let data = Data((0..<(6 * dtype.byteSize)).map { UInt8(truncatingIfNeeded: $0 &* 31 &+ index) })
            tensors["t.\(dtype.rawValue)"] = try SafeTensor(dtype: dtype, shape: shape, data: data)
        }
        tensors["scalar"] = try SafeTensor(float32: [42], shape: [])
        tensors["empty"] = try SafeTensor(dtype: .float32, shape: [0, 4], data: Data())
        let file = SafeTensorsFile(tensors: tensors, metadata: ["format": "pt", "source": "a/b"])

        let encoded = try file.serialized()
        let decoded = try SafeTensorsFile(data: encoded)
        #expect(decoded == file)
        #expect(decoded.metadata == ["format": "pt", "source": "a/b"])
        #expect(try decoded.serialized() == encoded, "Serialization is deterministic")

        let headerLength = encoded.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
        #expect(headerLength % 8 == 0, "The data buffer starts on an 8-byte boundary")
    }

    @Test("Writing to disk and reading back memory-maps the same tensors")
    func fileRoundTrip() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("st-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let file = SafeTensorsFile(tensors: ["w": try SafeTensor(float32: [1, -2.5, 3.25, 0], shape: [2, 2])])
        try file.write(to: url)
        let read = try SafeTensorsFile(contentsOf: url)
        #expect(read == file)
        #expect(try read.tensors["w"]?.floats() == [1, -2.5, 3.25, 0])
    }

    @Test("Parsing a Data slice whose indices do not start at zero")
    func parsesSlices() throws {
        let file = SafeTensorsFile(tensors: ["x": try SafeTensor(float32: [7, 8, 9], shape: [3])])
        let padded = Data([0xAA, 0xBB, 0xCC]) + (try file.serialized()) + Data([0xDD])
        let slice = padded[3..<(padded.count - 1)]
        #expect(try SafeTensorsFile(data: slice).tensors["x"]?.floats() == [7, 8, 9])
    }

    @Test("Half, brain-float and double tensors decode to Float exactly")
    func floatDecoding() throws {
        let halfBits: [UInt16] = [0x3C00, 0xC000, 0x7BFF, 0x0001, 0x8000, 0x7C00, 0xFC00, 0x3555]
        let half = try SafeTensor(dtype: .float16, shape: [8], data: bytes(halfBits.map(\.littleEndian))).floats()
        #expect(half[0] == 1)
        #expect(half[1] == -2)
        #expect(half[2] == 65504)
        #expect(half[3] == 0x1p-24, "Smallest subnormal")
        #expect(half[4] == 0 && half[4].sign == .minus)
        #expect(half[5] == .infinity && half[6] == -.infinity)
        #expect(half[7] == 0.333251953125)

        let nan = try SafeTensor(dtype: .float16, shape: [1], data: bytes([UInt16(0x7E00).littleEndian])).floats()
        #expect(nan[0].isNaN)

        let brain = try SafeTensor(dtype: .bfloat16, shape: [3],
                                   data: bytes([UInt16(0x3F80), 0xC040, 0x0000].map(\.littleEndian))).floats()
        #expect(brain == [1, -3, 0])

        let double = try SafeTensor(dtype: .float64, shape: [2],
                                    data: bytes([Double(0.5).bitPattern.littleEndian, Double(-1e10).bitPattern.littleEndian])).floats()
        #expect(double == [0.5, -1e10])
    }

    @Test("Decoding an integer tensor as floats throws")
    func integerFloatsThrow() throws {
        let tensor = try SafeTensor(dtype: .int32, shape: [1], data: Data(count: 4))
        #expect(throws: SafeTensorsError.notFloatingPoint(.int32)) { try tensor.floats() }
    }

    @Test("A tensor whose bytes do not match its shape is rejected")
    func constructorValidation() {
        #expect(throws: SafeTensorsError.byteCountMismatch(tensor: "", expected: 8, actual: 4)) {
            try SafeTensor(dtype: .float32, shape: [2], data: Data(count: 4))
        }
        #expect(throws: SafeTensorsError.invalidShape(tensor: "", shape: [-1])) {
            try SafeTensor(dtype: .uint8, shape: [-1], data: Data())
        }
    }

    @Test("Malformed files throw a precise error instead of trapping or skipping entries")
    func malformed() throws {
        #expect(throws: SafeTensorsError.fileTooSmall(byteCount: 3)) { try SafeTensorsFile(data: Data([1, 2, 3])) }

        var hostile = Data()
        withUnsafeBytes(of: UInt64.max.littleEndian) { hostile.append(contentsOf: $0) }
        hostile.append(Data(count: 8))
        #expect(throws: SafeTensorsError.invalidHeaderLength(.max)) { try SafeTensorsFile(data: hostile) }

        let cases: [(String, Data, SafeTensorsError)] = [
            (#"{"x":{"dtype":"F12","shape":[1],"data_offsets":[0,1]}}"#, Data(count: 1),
             .unsupportedDType(tensor: "x", dtype: "F12")),
            (#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[4,2]}}"#, Data(count: 4),
             .offsetsOutOfBounds(tensor: "x")),
            (#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[-1,1]}}"#, Data(count: 2),
             .offsetsOutOfBounds(tensor: "x")),
            (#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[0,9]}}"#, Data(count: 2),
             .offsetsOutOfBounds(tensor: "x")),
            (#"{"x":{"dtype":"U8","shape":[1],"data_offsets":[0]}}"#, Data(count: 2),
             .offsetsOutOfBounds(tensor: "x")),
            (#"{"x":{"dtype":"F32","shape":[2,2],"data_offsets":[0,8]}}"#, Data(count: 8),
             .byteCountMismatch(tensor: "x", expected: 16, actual: 8)),
            (#"{"x":{"dtype":"F32","shape":[-1,4],"data_offsets":[0,4]}}"#, Data(count: 4),
             .invalidShape(tensor: "x", shape: [-1, 4])),
            (#"{"x":{"dtype":"F32","shape":[4611686018427387904,4],"data_offsets":[0,4]}}"#, Data(count: 4),
             .invalidShape(tensor: "x", shape: [4611686018427387904, 4])),
            (#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[2],"data_offsets":[2,4]}}"#,
             Data(count: 4), .overlappingTensors("a", "b")),
        ]
        for (header, payload, expected) in cases {
            #expect(throws: expected) { try SafeTensorsFile(data: rawFile(header: header, payload: payload)) }
        }

        for header in [#"[1,2]"#, #"{"x":{"dtype":"U8"}}"#, #"{"__metadata__":{"n":1}}"#, "{not json"] {
            #expect {
                try SafeTensorsFile(data: rawFile(header: header, payload: Data()))
            } throws: { error in
                if case .invalidHeader = error as? SafeTensorsError { return true }
                return false
            }
        }
    }

    @Test("A header padded with spaces, null metadata and empty tensors at shared offsets are accepted")
    func lenientValidFiles() throws {
        let header = #"{"__metadata__":null,"e":{"dtype":"F32","shape":[0],"data_offsets":[0,0]},"x":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}   "#
        let file = try SafeTensorsFile(data: rawFile(header: header, payload: Data([5, 6])))
        #expect(file.tensors["x"]?.data.elementsEqual([5, 6]) == true)
        #expect(file.tensors["e"]?.elementCount == 0)
    }
}
