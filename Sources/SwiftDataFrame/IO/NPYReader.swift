import Foundation

/// A high-performance, pure-Swift parser for NumPy binary tensor files (`.npy`).
///
/// Supports NumPy NPY format version 1.0 and 2.0 with multidimensional arrays,
/// arbitrary shapes, little-endian primitive numerical types (`<f8`, `<f4`, `<i8`, `<i4`, `|u1`, `|b1`),
/// and zero-copy conversion into `DataFrame` columnar tables.
public struct NPYArray: Sendable {
    /// The dimension extents of the tensor (e.g. `[100, 8, 8]` or `[500, 10]`).
    public let shape: [Int]
    /// The NumPy type descriptor string (e.g. `'<f8'`, `'<i8'`, `'<f4'`).
    public let descr: String
    /// Whether the array was written in Fortran column-major order.
    public let fortranOrder: Bool
    /// The raw binary payload following the NPY header.
    public let data: Data

    /// Total number of scalar elements in the multidimensional array.
    public var elementCount: Int {
        var total = 1
        for dim in shape {
            guard dim >= 0 else { return 0 }
            let (prod, overflow) = total.multipliedReportingOverflow(by: dim)
            guard !overflow else { return 0 }
            total = prod
        }
        return total
    }

    private static func elementSize(for descr: String) -> Int? {
        switch descr {
        case "<f8", "=f8", "f8", "<i8", "=i8", "i8":
            return 8
        case "<f4", "=f4", "f4", "<i4", "=i4", "i4":
            return 4
        case "|u1", "<u1", "=u1", "u1", "|b1", "<b1", "=b1", "b1":
            return 1
        default:
            return nil
        }
    }

    private enum DTypeKind {
        case f8, f4, i8, i4, u1
    }

    private static func dtypeKind(for descr: String) -> DTypeKind? {
        switch descr {
        case "<f8", "=f8", "f8": return .f8
        case "<f4", "=f4", "f4": return .f4
        case "<i8", "=i8", "i8": return .i8
        case "<i4", "=i4", "i4": return .i4
        case "|u1", "<u1", "=u1", "u1", "|b1", "<b1", "=b1", "b1": return .u1
        default: return nil
        }
    }

    /// Validates that `descr` is a supported little-endian/native dtype and that `data.count`
    /// matches `elementCount * elementSize` exactly (no truncation or padding).
    internal static func validatePayload(descr: String, shape: [Int], data: Data) throws {
        guard let itemSize = elementSize(for: descr) else {
            throw SwiftMLError.unsupportedFormat(
                "Unsupported or big-endian NPY dtype '\(descr)'; supported dtypes are little-endian/native f8, f4, i8, i4, u1, b1."
            )
        }
        var total = 1
        for dim in shape {
            guard dim >= 0 else {
                throw SwiftMLError.parseError(line: 0, description: "Negative NPY shape dimension \(dim)")
            }
            let (prod, overflow) = total.multipliedReportingOverflow(by: dim)
            guard !overflow else {
                throw SwiftMLError.parseError(line: 0, description: "NPY shape element count overflows Int")
            }
            total = prod
        }
        let (expectedBytes, byteOverflow) = total.multipliedReportingOverflow(by: itemSize)
        guard !byteOverflow else {
            throw SwiftMLError.parseError(line: 0, description: "NPY payload byte count overflows Int")
        }
        guard data.count == expectedBytes else {
            throw SwiftMLError.parseError(
                line: 0,
                description: "NPY payload length mismatch: expected \(expectedBytes) bytes for shape \(shape) and dtype '\(descr)', got \(data.count)."
            )
        }
    }

    /// Converts the binary payload into an array of `Double` values.
    /// - Returns: Array of computed numeric values.
    public func toDoubles() -> [Double] {
        guard let kind = Self.dtypeKind(for: descr) else { return [] }
        let total = elementCount
        guard total > 0, !data.isEmpty else { return [] }

        return data.withUnsafeBytes { rawBuf in
            guard let basePtr = rawBuf.baseAddress else { return [] }

            switch kind {
            case .f8:
                let (expected, overflow) = total.multipliedReportingOverflow(by: 8)
                guard !overflow, rawBuf.count == expected else { return [] }
                var result = [Double](repeating: 0.0, count: total)
                _ = result.withUnsafeMutableBytes { dst in
                    memcpy(dst.baseAddress!, basePtr, expected)
                }
                return result
            case .f4:
                let (expected, overflow) = total.multipliedReportingOverflow(by: 4)
                guard !overflow, rawBuf.count == expected else { return [] }
                var floats = [Float](repeating: 0.0, count: total)
                _ = floats.withUnsafeMutableBytes { dst in
                    memcpy(dst.baseAddress!, basePtr, expected)
                }
                return floats.map { Double($0) }
            case .i8:
                let (expected, overflow) = total.multipliedReportingOverflow(by: 8)
                guard !overflow, rawBuf.count == expected else { return [] }
                var ints = [Int64](repeating: 0, count: total)
                _ = ints.withUnsafeMutableBytes { dst in
                    memcpy(dst.baseAddress!, basePtr, expected)
                }
                return ints.map { Double($0) }
            case .i4:
                let (expected, overflow) = total.multipliedReportingOverflow(by: 4)
                guard !overflow, rawBuf.count == expected else { return [] }
                var ints = [Int32](repeating: 0, count: total)
                _ = ints.withUnsafeMutableBytes { dst in
                    memcpy(dst.baseAddress!, basePtr, expected)
                }
                return ints.map { Double($0) }
            case .u1:
                guard rawBuf.count == total else { return [] }
                let bytes = rawBuf.bindMemory(to: UInt8.self)
                return bytes.prefix(total).map { Double($0) }
            }
        }
    }

    /// Converts the binary payload into an array of `Int64` values.
    /// - Returns: The computed [Int64] result instance.
    public func toInt64s() -> [Int64] {
        guard let kind = Self.dtypeKind(for: descr) else { return [] }
        let total = elementCount
        guard total > 0, !data.isEmpty else { return [] }

        return data.withUnsafeBytes { rawBuf in
            guard let basePtr = rawBuf.baseAddress else { return [] }

            switch kind {
            case .i8:
                let (expected, overflow) = total.multipliedReportingOverflow(by: 8)
                guard !overflow, rawBuf.count == expected else { return [] }
                var result = [Int64](repeating: 0, count: total)
                _ = result.withUnsafeMutableBytes { dst in
                    memcpy(dst.baseAddress!, basePtr, expected)
                }
                return result
            case .i4:
                let (expected, overflow) = total.multipliedReportingOverflow(by: 4)
                guard !overflow, rawBuf.count == expected else { return [] }
                var ints = [Int32](repeating: 0, count: total)
                _ = ints.withUnsafeMutableBytes { dst in
                    memcpy(dst.baseAddress!, basePtr, expected)
                }
                return ints.map { Int64($0) }
            case .f8:
                let (expected, overflow) = total.multipliedReportingOverflow(by: 8)
                guard !overflow, rawBuf.count == expected else { return [] }
                var doubles = [Double](repeating: 0.0, count: total)
                _ = doubles.withUnsafeMutableBytes { dst in
                    memcpy(dst.baseAddress!, basePtr, expected)
                }
                return doubles.map { Self.safeDoubleToInt64($0) }
            case .f4:
                let (expected, overflow) = total.multipliedReportingOverflow(by: 4)
                guard !overflow, rawBuf.count == expected else { return [] }
                var floats = [Float](repeating: 0.0, count: total)
                _ = floats.withUnsafeMutableBytes { dst in
                    memcpy(dst.baseAddress!, basePtr, expected)
                }
                return floats.map { Self.safeDoubleToInt64(Double($0)) }
            case .u1:
                guard rawBuf.count == total else { return [] }
                let bytes = rawBuf.bindMemory(to: UInt8.self)
                return bytes.prefix(total).map { Int64($0) }
            }
        }
    }

    /// Converts this tensor array into a `DataFrame`.
    ///
    /// - 1D array `(N,)`: yields a single column `"value"` of length `N`.
    /// - 2D array `(N, M)`: yields `M` columns (`"col_0" ... "col_M-1"`) with `N` rows each.
    /// - 3D+ array `(N, D1, D2, ...)`: flattens inner dimensions to `(N, D1*D2)` columns (`"pixel_0" ...`).
    /// - Parameters:
    ///   - columnPrefix: Prefix string prepended to generated column names.
    /// - Throws: `SwiftMLError` or `SwiftMLError` if column lengths mismatch, names collide, or I/O fails.
    /// - Returns: A new `DataFrame` containing the transformed columns and computed results.
    public func toDataFrame(columnPrefix: String = "col") throws -> DataFrame {
        try Self.validatePayload(descr: descr, shape: shape, data: data)
        guard !shape.isEmpty else { return DataFrame.empty }

        if shape.count == 1 {
            let values = toDoubles()
            let col = TypedColumn(name: "value", values: values)
            return try DataFrame(columns: [col])
        }

        let numRows = shape[0]
        guard numRows >= 0 else {
            throw SwiftMLError.parseError(line: 0, description: "Negative NPY row count \(numRows)")
        }
        var numCols = 1
        for dim in shape.dropFirst() {
            guard dim >= 0 else {
                throw SwiftMLError.parseError(line: 0, description: "Negative NPY dimension \(dim)")
            }
            let (prod, overflow) = numCols.multipliedReportingOverflow(by: dim)
            guard !overflow else {
                throw SwiftMLError.parseError(line: 0, description: "NPY column count overflows Int")
            }
            numCols = prod
        }
        let doubles = toDoubles()

        var cols: [any AnyColumn] = []
        cols.reserveCapacity(numCols)

        for colIdx in 0..<numCols {
            var colVals: [Double] = []
            colVals.reserveCapacity(numRows)
            for rowIdx in 0..<numRows {
                let idx = fortranOrder ? (colIdx * numRows + rowIdx) : (rowIdx * numCols + colIdx)
                colVals.append(idx < doubles.count ? doubles[idx] : 0.0)
            }
            let name = shape.count > 2 ? "pixel_\(colIdx)" : "\(columnPrefix)_\(colIdx)"
            cols.append(TypedColumn(name: name, values: colVals))
        }

        return try DataFrame(columns: cols)
    }

    private static func safeDoubleToInt64(_ value: Double) -> Int64 {
        guard value.isFinite else {
            if value.isNaN { return 0 }
            return value > 0 ? Int64.max : Int64.min
        }
        if value >= Double(Int64.max) { return Int64.max }
        if value <= Double(Int64.min) { return Int64.min }
        return Int64(value)
    }
}

/// Pure-Swift reader for `.npy` files.
public enum NPYReader: Sendable {

    /// Reads a `.npy` file from a local URL.
    /// - Parameters:
    ///   - url: File or network URL endpoint.
    /// - Throws: `SwiftMLError` or `SwiftMLError` if column lengths mismatch, names collide, or I/O fails.
    /// - Returns: The computed NPYArray result instance.
    public static func read(url: URL) throws -> NPYArray {
        let data = try SecurityScopedFileAccess.withAccess(to: url) {
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw SwiftMLError.fileNotFound(url)
            }
            return try Data(contentsOf: url, options: .mappedIfSafe)
        }
        return try read(data: data)
    }

    /// Reads an NPY tensor array from raw data bytes.
    /// - Parameters:
    ///   - data: Raw input data array or matrix for transformation.
    /// - Throws: `SwiftMLError` or `SwiftMLError` if column lengths mismatch, names collide, or I/O fails.
    /// - Returns: The computed NPYArray result instance.
    public static func read(data: Data) throws -> NPYArray {
        guard data.count >= 10 else {
            throw SwiftMLError.parseError(line: 0, description: "NPY file too small (< 10 bytes)")
        }

        // 1. Verify magic: \x93NUMPY
        let magic = data.subdata(in: 0..<6)
        let expectedMagic = Data([0x93, 0x4E, 0x55, 0x4D, 0x50, 0x59])
        guard magic == expectedMagic else {
            throw SwiftMLError.parseError(line: 0, description: "Invalid NPY magic prefix; expected '\\x93NUMPY'")
        }

        let major = data[6]
        let headerLen: Int
        let headerStart: Int

        if major == 1 {
            headerLen = Int(data[8]) | (Int(data[9]) << 8)
            headerStart = 10
        } else if major == 2 {
            guard data.count >= 14 else {
                throw SwiftMLError.parseError(line: 0, description: "Corrupted NPY v2 header length")
            }
            headerLen = Int(data[8]) | (Int(data[9]) << 8) | (Int(data[10]) << 16) | (Int(data[11]) << 24)
            headerStart = 12
        } else {
            throw SwiftMLError.parseError(line: 0, description: "Unsupported NPY major version \(major)")
        }

        guard headerLen >= 0, headerLen <= data.count - headerStart else {
            throw SwiftMLError.parseError(line: 0, description: "NPY header exceeds data bounds")
        }
        let headerEnd = headerStart + headerLen

        let headerData = data.subdata(in: headerStart..<headerEnd)
        guard let headerStr = String(data: headerData, encoding: .ascii) else {
            throw SwiftMLError.parseError(line: 0, description: "Failed to decode ASCII NPY header dictionary")
        }

        // 2. Parse dictionary attributes: 'descr', 'fortran_order', 'shape'
        let descr = parseDescr(from: headerStr)
        let fortranOrder = parseFortranOrder(from: headerStr)
        let shape = try parseShape(from: headerStr)

        // 3. Payload — validate supported dtype and exact byte length before returning.
        let payload = data.subdata(in: headerEnd..<data.count)
        try NPYArray.validatePayload(descr: descr, shape: shape, data: payload)

        return NPYArray(shape: shape, descr: descr, fortranOrder: fortranOrder, data: payload)
    }

    private static func parseDescr(from str: String) -> String {
        guard let range = str.range(of: "'descr':") ?? str.range(of: "\"descr\":") else { return "<f8" }
        let after = str[range.upperBound...]
        if let quote1 = after.firstIndex(where: { $0 == "'" || $0 == "\"" }) {
            let start = after.index(after: quote1)
            if let quote2 = after[start...].firstIndex(where: { $0 == "'" || $0 == "\"" }) {
                return String(after[start..<quote2])
            }
        }
        return "<f8"
    }

    private static func parseFortranOrder(from str: String) -> Bool {
        guard let range = str.range(of: "fortran_order") else { return false }
        let after = str[range.upperBound...]
        if let colon = after.firstIndex(of: ":") {
            let valStr = after[after.index(after: colon)...].prefix(10).lowercased()
            return valStr.contains("true")
        }
        return false
    }

    private static func parseShape(from str: String) throws -> [Int] {
        guard let range = str.range(of: "shape") else { return [] }
        let after = str[range.upperBound...]
        guard let openParen = after.firstIndex(of: "("),
              let closeParen = after[openParen...].firstIndex(of: ")") else {
            return []
        }
        let innerStart = after.index(after: openParen)
        let tupleContent = after[innerStart..<closeParen]
        let tokens = tupleContent.components(separatedBy: ",")
        var dims: [Int] = []
        var product = 1
        for token in tokens {
            let trimmed = token.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            guard let dim = Int(trimmed), dim >= 0 else {
                throw SwiftMLError.parseError(line: 0, description: "Invalid NPY shape dimension '\(trimmed)'")
            }
            let (nextProd, overflow) = product.multipliedReportingOverflow(by: dim)
            guard !overflow else {
                throw SwiftMLError.parseError(line: 0, description: "NPY shape element count overflows Int")
            }
            product = nextProd
            dims.append(dim)
        }
        return dims
    }
}
