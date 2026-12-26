import Foundation
import Testing
@testable import SwiftDataFrame

@Suite("SwiftDataFrame Wave 2d-3 Audit (R5-DF-01..05, NPZ-01, MM-01)")
struct DataFrameAuditWave2d3Tests {

    private static func makeMinimalStoredNPZ(entryName: String = "a.npy", flags: UInt16 = 0, payload: Data) -> Data {
        var zip = Data()
        let nameBytes = Data(entryName.utf8)
        // Local File Header: PK\x03\x04
        zip.append(contentsOf: [0x50, 0x4B, 0x03, 0x04])
        zip.append(contentsOf: [20, 0]) // version needed
        zip.append(UInt8(flags & 0xFF)); zip.append(UInt8((flags >> 8) & 0xFF))
        zip.append(contentsOf: [0, 0]) // method: stored (0)
        zip.append(contentsOf: [0, 0, 0, 0]) // mod time/date
        zip.append(contentsOf: [0, 0, 0, 0]) // crc32
        let size = UInt32(payload.count)
        for shift in stride(from: 0, through: 24, by: 8) { zip.append(UInt8((size >> shift) & 0xFF)) }
        for shift in stride(from: 0, through: 24, by: 8) { zip.append(UInt8((size >> shift) & 0xFF)) }
        let nameLen = UInt16(nameBytes.count)
        zip.append(UInt8(nameLen & 0xFF)); zip.append(UInt8((nameLen >> 8) & 0xFF))
        zip.append(contentsOf: [0, 0]) // extra len
        zip.append(nameBytes)
        zip.append(payload)
        return zip
    }

    private static func makeValidNPY() -> Data {
        var npy = Data([0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59, 0x01, 0x00])
        let dict = "{'descr': '<f8', 'fortran_order': False, 'shape': (1,), }\n"
        let padded = dict.padding(toLength: 64, withPad: " ", startingAt: 0)
        let len = UInt16(padded.utf8.count)
        npy.append(UInt8(len & 0xFF)); npy.append(UInt8((len >> 8) & 0xFF))
        npy.append(Data(padded.utf8))
        var val: Double = 3.25
        withUnsafeBytes(of: &val) { npy.append(contentsOf: $0) }
        return npy
    }

    @Test("R5-DF-01: ThriftCompact.Reader reads from explicit offset without copying tail")
    func thriftOffsetReader() throws {
        var data = Data([0xAA, 0xBB, 0xCC, 0xDD])
        // Field 1, i32 (type 5 -> 0x15), zigzag(42) = 84 = 0x54, stop = 0x00
        data.append(contentsOf: [0x15, 0x54, 0x00])
        let reader = ThriftCompact.Reader(data: data, offset: 4)
        let field = try reader.readFieldBegin()
        #expect(field.fieldId == 1 && field.type == .i32)
        #expect(try reader.readZigZagI32() == 42)
        let stop = try reader.readFieldBegin()
        #expect(stop.type == .stop)
        #expect(reader.offset == 3)
    }

    @Test("R5-DF-02: ThriftCompact.Reader.skip enforces recursion depth limit and rejects unknown TypeId")
    func thriftSkipDepthAndUnknownTypes() throws {
        // 200 nested structs: field delta 1, type struct (12 -> 0x1C)
        let deep = Data(repeating: 0x1C, count: 200)
        let deepReader = ThriftCompact.Reader(data: deep)
        #expect(throws: SwiftMLError.self) {
            try deepReader.skip(type: .struct)
        }

        // List with invalid element TypeId 0x0F (unknown)
        let badList = ThriftCompact.Reader(bytes: [0x1F])
        #expect(throws: SwiftMLError.self) {
            try badList.skip(type: .list)
        }

        // Map with size 1 and invalid key/value TypeId 0xFF
        let badMap = ThriftCompact.Reader(bytes: [0x01, 0xFF])
        #expect(throws: SwiftMLError.self) {
            try badMap.skip(type: .map)
        }
    }

    @Test("R5-DF-03 & NPZ-01: NPZReader handles non-zero startIndex Data slices and rejects flag bit 3")
    func npzSliceAndBit3() throws {
        let validNPZ = Self.makeMinimalStoredNPZ(payload: Self.makeValidNPY())
        var prefixed = Data([0x01, 0x02, 0x03, 0x04])
        prefixed.append(validNPZ)
        let slice = prefixed.dropFirst(4)
        #expect(slice.startIndex == 4)

        let arrays = try NPZReader.read(data: slice)
        #expect(arrays["a"]?.toDoubles() == [3.25])

        let bit3NPZ = Self.makeMinimalStoredNPZ(flags: 0x0008, payload: Self.makeValidNPY())
        #expect(throws: SwiftMLError.self) {
            _ = try NPZReader.read(data: bit3NPZ)
        }
    }

    @Test("R5-DF-04 & MM-01: MemoryMappedReader clamps out-of-bounds ranges and guards partitionByLines")
    func memoryMappedSafety() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("mmap-r5-\(UUID().uuidString).txt")
        defer { try? FileManager.default.removeItem(at: url) }
        try Data("line1\nline2\n".utf8).write(to: url)

        let reader = try MemoryMappedReader(url: url)
        #expect(reader.data(in: (reader.size + 10)..<(reader.size + 20)).isEmpty)
        #expect(reader.data(in: -10..<(-2)).isEmpty)
        #expect(reader.data(in: 0..<5) == Data("line1".utf8))

        let zeroChunkRanges = reader.partitionByLines(targetChunkByteSize: 0)
        #expect(!zeroChunkRanges.isEmpty)
        #expect(zeroChunkRanges.last?.upperBound == reader.size)

        let hugeChunkRanges = reader.partitionByLines(targetChunkByteSize: Int.max)
        #expect(hugeChunkRanges == [0..<reader.size])
    }

    @Test("R5-DF-05: ParquetReader throws on missing dictionary and truncated PLAIN payload")
    func parquetMissingDictAndTruncatedPlain() throws {
        let schema = ParquetReader.SchemaElem(
            name: "x", type: 1, repetitionType: 0, numChildren: nil, convertedType: nil
        )
        // Missing dictionary for RLE_DICTIONARY (encoding 8)
        #expect(throws: SwiftMLError.self) {
            _ = try ParquetReader.decodeDataPagePayload(
                payload: Data([0x02, 0x00]),
                schema: schema,
                numValues: 2,
                encoding: 8,
                dictionary: [],
                expectedRowCount: 2
            )
        }

        // Truncated PLAIN INT32 payload (2 bytes instead of 8 bytes for 2 values)
        #expect(throws: SwiftMLError.self) {
            _ = try ParquetReader.decodePlainValues(payload: Data([0x01, 0x00]), schema: schema, count: 2)
        }
    }
}
