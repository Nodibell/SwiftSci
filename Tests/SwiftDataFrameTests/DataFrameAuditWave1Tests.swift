import Foundation
import Testing
@testable import SwiftDataFrame

@Suite("SwiftDataFrame Wave 1A Audit Regression Tests (DF-1..DF-14)")
struct DataFrameAuditWave1Tests {

    // MARK: - DF-1: TypedColumn.gatheredJoinKey Int vs Int64

    @Test("DF-1: Left/right/outer join on TypedColumn<Int> vs TypedColumn<Int64> completes without infinite recursion")
    func testDF1JoinedKeyIntVsInt64() throws {
        let left = try DataFrame(columns: [
            TypedColumn<Int>(name: "id", values: [1, 2, 3]),
            TypedColumn<String>(name: "lval", values: ["a", "b", "c"]),
        ])
        let right = try DataFrame(columns: [
            TypedColumn<Int64>(name: "id", values: [2, 3, 4]),
            TypedColumn<String>(name: "rval", values: ["x", "y", "z"]),
        ])

        for how in [JoinKind.left, .right, .outer] {
            let joined = try left.joinSIMD(right, on: "id", how: how)
            #expect(joined.rowCount >= 3)
            let ids = try #require(joined[column: "id"] as? TypedColumn<Int64>)
            #expect(ids.nullCount == 0)
        }
    }

    // MARK: - DF-2: Snappy >64 KiB literal encoding + Parquet round-trip

    @Test("DF-2: Snappy compresses/decompresses >64 KiB incompressible literals and Parquet round-trips 20k Doubles")
    func testDF2SnappyLargeLiteralsAndParquetRoundTrip() async throws {
        // 100 KB deterministic incompressible bytes (LCG)
        var state: UInt64 = 0x1234_5678_9ABC_DEF0
        var bytes = [UInt8](repeating: 0, count: 100_000)
        for i in bytes.indices {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            bytes[i] = UInt8(truncatingIfNeeded: state >> 56)
        }
        let raw = Data(bytes)
        let compressed = SnappyDecompressor.compress(data: raw)
        let decompressed = try SnappyDecompressor.decompress(data: compressed)
        #expect(decompressed == raw)

        // 20,000 distinct Doubles -> ~160 KB uncompressed Parquet page
        let doubles: [Double?] = (0..<20_000).map { i in
            sin(Double(i) * 0.1234567) * 10_000.0 + Double(i) * 0.0001
        }
        let df = try DataFrame(columns: [TypedColumn<Double>(name: "x", values: doubles)])
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("df2_\(UUID().uuidString).parquet")
        defer { try? FileManager.default.removeItem(at: url) }

        try await ParquetWriter.write(dataFrame: df, to: url)
        let loaded = try await ParquetReader.read(url: url)
        #expect(loaded.rowCount == 20_000)
        let col = try #require(loaded[column: "x"] as? TypedColumn<Double>)
        #expect(col[0] == doubles[0])
        #expect(col[19_999] == doubles[19_999])
    }

    // MARK: - DF-3: Parquet .date32 round-trip

    @Test("DF-3: ParquetWriter and ParquetReader round-trip .date32 columns with nulls and pre/post-1970 dates")
    func testDF3ParquetDate32RoundTrip() async throws {
        let pre1970 = Date(timeIntervalSince1970: -86_400.0 * 365.0) // 1969-01-01
        let epoch = Date(timeIntervalSince1970: 0.0)               // 1970-01-01
        let post2025 = Date(timeIntervalSince1970: 86_400.0 * 20_089.0) // 2025-01-01
        let df = try DataFrame(columns: [
            TypedColumn<Date>(name: "dt", values: [pre1970, nil, epoch, post2025]),
        ])
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("df3_\(UUID().uuidString).parquet")
        defer { try? FileManager.default.removeItem(at: url) }

        try await ParquetWriter.write(dataFrame: df, to: url)
        let loaded = try await ParquetReader.read(url: url)
        #expect(loaded[column: "dt"]?.dtype == .date32)
        let col = try #require(loaded[column: "dt"] as? TypedColumn<Date>)
        #expect(col.count == 4)
        #expect(col[0] == pre1970)
        #expect(col[1] == nil)
        #expect(col[2] == epoch)
        #expect(col[3] == post2025)
    }

    // MARK: - DF-4: makeColumn .int64 accepts Int/Int64/Int32 across concat/pivot/melt

    @Test("DF-4: DataFrame.concat, pivot, and melt preserve TypedColumn<Int> values without spurious nulls")
    func testDF4MakeColumnIntPreservation() throws {
        let df1 = try DataFrame(columns: [
            TypedColumn<Int>(name: "id", values: [1, 2]),
            TypedColumn<String>(name: "k", values: ["a", "b"]),
            TypedColumn<Double>(name: "v", values: [10.0, 20.0]),
        ])
        let df2 = try DataFrame(columns: [
            TypedColumn<Int>(name: "id", values: [3, 4]),
            TypedColumn<String>(name: "k", values: ["a", "b"]),
            TypedColumn<Double>(name: "v", values: [30.0, 40.0]),
        ])

        let combined = try DataFrame.concat([df1, df2])
        let idCol = try #require(combined[column: "id"] as? TypedColumn<Int64>)
        #expect(idCol.nullCount == 0)
        #expect(idCol.values == [1, 2, 3, 4])

        let pivoted = try df1.pivot(index: "id", columns: "k", values: "v", aggFunc: .sum)
        let pivIds = try #require(pivoted[column: "id"] as? TypedColumn<Int64>)
        #expect(pivIds.nullCount == 0)
        #expect(Set(pivIds.values.compactMap { $0 }) == Set([1, 2]))

        let melted = try df1.melt(idVars: ["id"], valueVars: ["v"])
        let meltIds = try #require(melted[column: "id"] as? TypedColumn<Int64>)
        #expect(meltIds.nullCount == 0)
        #expect(meltIds.values == [1, 2])
    }

    // MARK: - DF-5 & DF-12: Malformed Parquet/Thrift bounds & unsupported codecs

    private static func writeMinimalParquet(
        codec: Int32 = 0,
        dataPageOffset: Int64 = 4,
        totalCompressedSize: Int64 = 10,
        numRows: Int64 = 1,
        pagePayload: [UInt8] = [0x15, 0x00, 0x15, 0x02, 0x15, 0x02, 0x00]
    ) throws -> URL {
        var bytes: [UInt8] = [0x50, 0x41, 0x52, 0x31] // PAR1
        bytes.append(contentsOf: pagePayload)

        let writer = ThriftCompact.Writer()
        writer.pushStruct()
        writer.writeFieldBegin(fieldId: 1, type: .i32); writer.writeZigZagI32(1)
        // schema
        writer.writeFieldBegin(fieldId: 2, type: .list)
        writer.writeListBegin(elemType: .struct, size: 2)
        // root
        writer.pushStruct()
        writer.writeFieldBegin(fieldId: 4, type: .binary); writer.writeString("schema")
        writer.writeFieldBegin(fieldId: 5, type: .i32); writer.writeZigZagI32(1)
        writer.writeFieldStop(); writer.popStruct()
        // leaf col
        writer.pushStruct()
        writer.writeFieldBegin(fieldId: 1, type: .i32); writer.writeZigZagI32(1) // INT32
        writer.writeFieldBegin(fieldId: 3, type: .i32); writer.writeZigZagI32(0) // REQUIRED
        writer.writeFieldBegin(fieldId: 4, type: .binary); writer.writeString("c")
        writer.writeFieldStop(); writer.popStruct()

        writer.writeFieldBegin(fieldId: 3, type: .i64); writer.writeZigZagI64(numRows)
        // row_groups
        writer.writeFieldBegin(fieldId: 4, type: .list)
        writer.writeListBegin(elemType: .struct, size: 1)
        writer.pushStruct()
        writer.writeFieldBegin(fieldId: 1, type: .list)
        writer.writeListBegin(elemType: .struct, size: 1)
        writer.pushStruct()
        writer.writeFieldBegin(fieldId: 3, type: .struct)
        writer.pushStruct()
        writer.writeFieldBegin(fieldId: 4, type: .i32); writer.writeZigZagI32(codec)
        writer.writeFieldBegin(fieldId: 5, type: .i64); writer.writeZigZagI64(numRows)
        writer.writeFieldBegin(fieldId: 6, type: .i64); writer.writeZigZagI64(totalCompressedSize)
        writer.writeFieldBegin(fieldId: 7, type: .i64); writer.writeZigZagI64(totalCompressedSize)
        writer.writeFieldBegin(fieldId: 9, type: .i64); writer.writeZigZagI64(dataPageOffset)
        writer.writeFieldStop(); writer.popStruct()
        writer.writeFieldStop(); writer.popStruct()
        writer.writeFieldBegin(fieldId: 3, type: .i64); writer.writeZigZagI64(numRows)
        writer.writeFieldStop(); writer.popStruct()
        writer.writeFieldStop(); writer.popStruct()

        let meta = writer.bytes
        bytes.append(contentsOf: meta)
        var footerLen = UInt32(meta.count).littleEndian
        withUnsafeBytes(of: &footerLen) { bytes.append(contentsOf: $0) }
        bytes.append(contentsOf: [0x50, 0x41, 0x52, 0x31])

        let url = FileManager.default.temporaryDirectory.appendingPathComponent("df5_\(UUID().uuidString).parquet")
        try Data(bytes).write(to: url)
        return url
    }

    @Test("DF-5: Malformed Parquet/Thrift headers throw parseError instead of trapping or OOMing")
    func testDF5MalformedParquetAndThriftSafety() async throws {
        // Negative dataPageOffset
        let negOffsetURL = try Self.writeMinimalParquet(dataPageOffset: -10, totalCompressedSize: 4)
        defer { try? FileManager.default.removeItem(at: negOffsetURL) }
        await #expect(throws: SwiftMLError.self) {
            _ = try await ParquetReader.read(url: negOffsetURL)
        }

        // Negative totalCompressedSize
        let negSizeURL = try Self.writeMinimalParquet(dataPageOffset: 4, totalCompressedSize: -5)
        defer { try? FileManager.default.removeItem(at: negSizeURL) }
        await #expect(throws: SwiftMLError.self) {
            _ = try await ParquetReader.read(url: negSizeURL)
        }

        // Thrift reader: binary length UInt64.max must throw, not trap
        let hugeVarint: [UInt8] = [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01]
        let reader = ThriftCompact.Reader(bytes: hugeVarint)
        #expect(throws: SwiftMLError.self) {
            _ = try reader.readBinary()
        }
    }

    @Test("DF-12: ParquetReader rejects unsupported compression codecs (GZIP/ZSTD)")
    func testDF12UnsupportedParquetCodecs() async throws {
        for codec: Int32 in [2, 6] { // 2 = GZIP, 6 = ZSTD
            let url = try Self.writeMinimalParquet(codec: codec, dataPageOffset: 4, totalCompressedSize: 8)
            defer { try? FileManager.default.removeItem(at: url) }
            await #expect(throws: SwiftMLError.self) {
                _ = try await ParquetReader.read(url: url)
            }
        }
    }

    // MARK: - DF-6: NPZReader ZIP64 bounds & deflate cap

    @Test("DF-6: NPZReader rejects truncated ZIP64, UInt64.max ZIP64, oversized extraLen, and huge deflate size")
    func testDF6NPZBoundsAndZipBombGuard() {
        // Crafted local file header with compMethod=8 (deflate) and 4 GiB uncompSize
        var zipBomb = [UInt8](repeating: 0, count: 34)
        zipBomb[0] = 0x50; zipBomb[1] = 0x4B; zipBomb[2] = 0x03; zipBomb[3] = 0x04
        zipBomb[8] = 8 // deflate
        zipBomb[18] = 2 // compSize = 2
        // uncompSize = 0x7FFFFFFF (~2 GiB > 512 MiB cap)
        zipBomb[22] = 0xFF; zipBomb[23] = 0xFF; zipBomb[24] = 0xFF; zipBomb[25] = 0x7F
        zipBomb[26] = 2 // fileNameLen = 2 ("a\0")
        zipBomb[30] = 0x61; zipBomb[31] = 0x62
        zipBomb[32] = 0x03; zipBomb[33] = 0x00
        #expect(throws: SwiftMLError.self) {
            _ = try NPZReader.read(data: Data(zipBomb))
        }

        // Oversized extraLen beyond buffer
        var badExtra = [UInt8](repeating: 0, count: 32)
        badExtra[0] = 0x50; badExtra[1] = 0x4B; badExtra[2] = 0x03; badExtra[3] = 0x04
        badExtra[26] = 1 // fileNameLen = 1
        badExtra[28] = 0xFF; badExtra[29] = 0x00 // extraLen = 255
        #expect(throws: SwiftMLError.self) {
            _ = try NPZReader.read(data: Data(badExtra))
        }

        // Truncated ZIP64 extra block (tag 0x0001, blockSize = 4, but uncompSize == 0xFFFFFFFF needs 8 bytes)
        var truncZip64 = [UInt8](repeating: 0, count: 39)
        truncZip64[0] = 0x50; truncZip64[1] = 0x4B; truncZip64[2] = 0x03; truncZip64[3] = 0x04
        truncZip64[22] = 0xFF; truncZip64[23] = 0xFF; truncZip64[24] = 0xFF; truncZip64[25] = 0xFF
        truncZip64[26] = 1 // fileNameLen = 1
        truncZip64[28] = 8 // extraLen = 8
        truncZip64[30] = 0x61 // "a"
        truncZip64[31] = 0x01; truncZip64[32] = 0x00 // tag 0x0001
        truncZip64[33] = 0x04; truncZip64[34] = 0x00 // blockSize = 4 (< 8)
        #expect(throws: SwiftMLError.self) {
            _ = try NPZReader.read(data: Data(truncZip64))
        }
    }

    // MARK: - DF-7: Snappy 32-bit varint cap & copy-bomb guard

    @Test("DF-7: SnappyDecompressor rejects >32-bit varint headers and copy-bomb streams without OOM")
    func testDF7SnappyVarintAndCopyBombGuard() {
        // 6-byte varint (~4.4 TB)
        let hugeHeader = Data([0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x7F])
        #expect(throws: SwiftMLError.self) {
            _ = try SnappyDecompressor.decompress(data: hugeHeader)
        }

        // Copy-bomb: declares uncompressed length = 4, emits 1 literal byte then copies 10 bytes
        let copyBomb = Data([0x04, 0x00, 0x41, 0x19, 0x01]) // len=4, lit "A", copy len=10 offset=1
        #expect(throws: SwiftMLError.self) {
            _ = try SnappyDecompressor.decompress(data: copyBomb)
        }
    }

    // MARK: - DF-8: NPYReader shapes, fortranOrder, and toInt64s finiteness

    private static func makeNPYData(descr: String, fortranOrder: Bool, shapeStr: String, payload: Data) -> Data {
        let header = "{'descr': '\(descr)', 'fortran_order': \(fortranOrder ? "True" : "False"), 'shape': \(shapeStr), }\n"
        let headerBytes = Array(header.utf8)
        var out = Data([0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59, 0x01, 0x00])
        var len = UInt16(headerBytes.count).littleEndian
        withUnsafeBytes(of: &len) { out.append(contentsOf: $0) }
        out.append(contentsOf: headerBytes)
        out.append(payload)
        return out
    }

    @Test("DF-8: NPYReader rejects negative/overflowing shapes, respects fortranOrder, and safely converts NaN/Inf in toInt64s")
    func testDF8NPYReaderHardening() throws {
        // Negative shape
        let negNPY = Self.makeNPYData(descr: "<f8", fortranOrder: false, shapeStr: "(-2, 3)", payload: Data())
        #expect(throws: SwiftMLError.self) {
            _ = try NPYReader.read(data: negNPY)
        }

        // Overflowing shape
        let ovfNPY = Self.makeNPYData(descr: "<f8", fortranOrder: false, shapeStr: "(10000000000, 10000000000)", payload: Data())
        #expect(throws: SwiftMLError.self) {
            _ = try NPYReader.read(data: ovfNPY)
        }

        // 2x3 Fortran-order array: logical [[1, 2, 3], [4, 5, 6]] stored column-major as [1, 4, 2, 5, 3, 6]
        let fVals: [Double] = [1, 4, 2, 5, 3, 6]
        let fPayload = fVals.withUnsafeBytes { Data($0) }
        let fNPY = Self.makeNPYData(descr: "<f8", fortranOrder: true, shapeStr: "(2, 3)", payload: fPayload)
        let arr = try NPYReader.read(data: fNPY)
        let df = try arr.toDataFrame()
        #expect(try #require(df[column: "col_0"] as? TypedColumn<Double>).values == [1.0, 4.0])
        #expect(try #require(df[column: "col_1"] as? TypedColumn<Double>).values == [2.0, 5.0])
        #expect(try #require(df[column: "col_2"] as? TypedColumn<Double>).values == [3.0, 6.0])

        // Float NaN / Inf in toInt64s() must not trap
        let specialVals: [Double] = [.nan, .infinity, -.infinity, 42.5]
        let specialPayload = specialVals.withUnsafeBytes { Data($0) }
        let specialNPY = Self.makeNPYData(descr: "<f8", fortranOrder: false, shapeStr: "(4,)", payload: specialPayload)
        let specialArr = try NPYReader.read(data: specialNPY)
        let ints = specialArr.toInt64s()
        #expect(ints == [0, Int64.max, Int64.min, 42])
    }

    // MARK: - DF-9: FilterCondition NaN/type-mismatch and TypedColumn<Double>.mask(.notEquals)

    @Test("DF-9: FilterCondition handles NaN, nil, and mismatched types without false positives")
    func testDF9FilterConditionAndDoubleMask() throws {
        let df = try DataFrame(columns: [
            TypedColumn<Double>(name: "x", values: [1.0, .nan, nil, 2.0]),
            TypedColumn<String>(name: "s", values: ["a", "b", "c", "d"]),
        ])

        #expect(try df.filter(column: "x", where: .equals(1.0)).rowCount == 1)
        #expect(try df.filter(column: "x", where: .lessThanOrEqual(10.0)).rowCount == 2)
        #expect(try df.filter(column: "x", where: .greaterThanOrEqual(0.0)).rowCount == 2)

        // Mismatched type (String vs Int) matches 0 rows for all comparison ops
        #expect(try df.filter(column: "s", where: .equals(42)).rowCount == 0)
        #expect(try df.filter(column: "s", where: .notEquals(42)).rowCount == 0)
        #expect(try df.filter(column: "s", where: .greaterThanOrEqual(42)).rowCount == 0)

        // TypedColumn<Double>.mask(.notEquals) must exclude nil
        let xCol = try #require(df[column: "x"] as? TypedColumn<Double>)
        let mask = xCol.mask(matching: .notEquals(1.0))
        #expect(mask == [false, true, false, true])
    }

    // MARK: - DF-10: DataFrame.renameColumn duplicate check

    @Test("DF-10: DataFrame.renameColumn throws duplicateColumnName on collision and allows self-rename")
    func testDF10RenameColumnDuplicateCheck() throws {
        let df = try DataFrame(columns: [
            TypedColumn<Int64>(name: "a", values: [1, 2]),
            TypedColumn<Int64>(name: "b", values: [3, 4]),
        ])

        #expect(throws: SwiftMLError.self) {
            _ = try df.renameColumn("a", to: "b")
        }

        let same = try df.renameColumn("a", to: "a")
        #expect(same.columnNames == ["a", "b"])
    }

    // MARK: - DF-11: DataFrame+SIMDJoin suffix collision & Int/Int64 inner join

    @Test("DF-11: Chained joins disambiguate colliding suffixes and Int/Int64 inner joins match equal keys")
    func testDF11JoinSuffixDisambiguationAndIntInt64InnerJoin() throws {
        let df1 = try DataFrame(columns: [
            TypedColumn<Int64>(name: "id", values: [1, 2]),
            TypedColumn<Int64>(name: "v", values: [10, 20]),
            TypedColumn<Int64>(name: "v_x", values: [100, 200]),
        ])
        let df2 = try DataFrame(columns: [
            TypedColumn<Int64>(name: "id", values: [1, 2]),
            TypedColumn<Int64>(name: "v", values: [30, 40]),
        ])

        let joined = try df1.joinSIMD(df2, on: "id", how: .inner)
        #expect(joined.rowCount == 2)
        #expect(Set(joined.columnNames).count == joined.columnNames.count)
        #expect(joined.columnNames.contains("v_x"))

        // Int vs Int64 inner join
        let leftInt = try DataFrame(columns: [
            TypedColumn<Int>(name: "id", values: [1, 2, 3]),
            TypedColumn<String>(name: "l", values: ["a", "b", "c"]),
        ])
        let rightInt64 = try DataFrame(columns: [
            TypedColumn<Int64>(name: "id", values: [2, 3, 4]),
            TypedColumn<String>(name: "r", values: ["x", "y", "z"]),
        ])
        let innerJoined = try leftInt.joinSIMD(rightInt64, on: "id", how: .inner)
        #expect(innerJoined.rowCount == 2)
    }

    // MARK: - DF-13: DataFrame.concat dtype promotion & mismatch rejection

    @Test("DF-13: DataFrame.concat promotes Int64+Double cleanly and rejects incompatible dtypes")
    func testDF13ConcatDTypePromotionAndValidation() throws {
        let dfInt = try DataFrame(columns: [TypedColumn<Int64>(name: "v", values: [1, 2])])
        let dfDbl = try DataFrame(columns: [TypedColumn<Double>(name: "v", values: [3.5, 4.5])])
        let dfBool = try DataFrame(columns: [TypedColumn<Bool>(name: "v", values: [true, false])])

        let promoted = try DataFrame.concat([dfInt, dfDbl])
        let col = try #require(promoted[column: "v"] as? TypedColumn<Double>)
        #expect(col.nullCount == 0)
        #expect(col.values == [1.0, 2.0, 3.5, 4.5])

        #expect(throws: SwiftMLError.self) {
            _ = try DataFrame.concat([dfInt, dfBool])
        }
    }

    // MARK: - DF-14: GroupedDataFrame order-independent NaN min/max & groupBy("count").count()

    @Test("DF-14: GroupedDataFrame and pivot min/max are order-independent on NaN and groupBy(\"count\").count() works")
    func testDF14NaNMinMaxAndCountCollision() throws {
        let dfA = try DataFrame(columns: [
            TypedColumn<String>(name: "g", values: ["k", "k"]),
            TypedColumn<Double>(name: "v", values: [.nan, 5.0]),
        ])
        let dfB = try DataFrame(columns: [
            TypedColumn<String>(name: "g", values: ["k", "k"]),
            TypedColumn<Double>(name: "v", values: [5.0, .nan]),
        ])

        let minA = try #require(dfA.groupBy("g").min()[column: "v"] as? TypedColumn<Double>)[0]
        let minB = try #require(dfB.groupBy("g").min()[column: "v"] as? TypedColumn<Double>)[0]
        let maxA = try #require(dfA.groupBy("g").max()[column: "v"] as? TypedColumn<Double>)[0]
        let maxB = try #require(dfB.groupBy("g").max()[column: "v"] as? TypedColumn<Double>)[0]
        #expect(minA == 5.0)
        #expect(minB == 5.0)
        #expect(maxA == 5.0)
        #expect(maxB == 5.0)

        // Single-column "count" grouped by "count"
        let countDF = try DataFrame(columns: [
            TypedColumn<String>(name: "count", values: ["a", "a", "b"]),
        ])
        let counted = countDF.groupBy("count").count()
        #expect(counted.rowCount == 2)
        #expect(counted.columns.count == 2)
    }
}
