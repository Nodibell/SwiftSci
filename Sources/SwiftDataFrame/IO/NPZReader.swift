import Foundation
#if canImport(Compression)
import Compression
#endif

/// A high-performance, zero-dependency pure-Swift reader for NumPy NPZ archives (`.npz`).
///
/// NPZ files are zip archives containing named `.npy` tensor array files.
/// `NPZReader` parses the zip container format, extracts uncompressed and deflate-compressed
/// tensor arrays, and provides direct conversions into `DataFrame` tables.
public enum NPZReader: Sendable {

    /// Reads an NPZ archive from a local URL, returning a dictionary of named `NPYArray` instances.
    ///
    /// - Parameter url: The file URL of the `.npz` archive.
    /// - Returns: A dictionary mapping array names (without `.npy` suffix) to `NPYArray` objects.
    /// - Throws: `SwiftMLError.fileNotFound` for a missing file, or `SwiftMLError.unsupportedFormat` naming the entry
    ///   when an entry is truncated, uses a compression method other than stored or deflate, or is not a readable
    ///   `.npy` array. No entry is skipped silently.
    public static func read(url: URL) throws -> [String: NPYArray] {
        let data = try SecurityScopedFileAccess.withAccess(to: url) {
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw SwiftMLError.fileNotFound(url)
            }
            return try Data(contentsOf: url, options: .mappedIfSafe)
        }
        return try read(data: data)
    }

    /// Reads an NPZ archive from raw data bytes.
    /// - Parameters:
    ///   - data: Raw input data array or matrix for transformation.
    /// - Throws: `SwiftMLError.unsupportedFormat` naming the entry when an entry is truncated, uses a compression
    ///   method other than stored or deflate, or is not a readable `.npy` array. No entry is skipped silently.
    /// - Returns: A dictionary mapping array names (without `.npy` suffix) to `NPYArray` objects.
    private static let maxArchiveEntryCount = 4_096
    private static let maxTotalDecompressedBytes = 256 * 1024 * 1024

    public static func read(data: Data) throws -> [String: NPYArray] {
        var arrays: [String: NPYArray] = [:]
        let base = data.startIndex
        let byteCount = data.count
        var offset = 0
        var entryCount = 0
        var totalDecompressedBytes = 0

        while offset + 30 <= byteCount {
            // Check for Local File Header signature: PK\x03\x04 (0x04034B50)
            let sig0 = data[base + offset]
            let sig1 = data[base + offset + 1]
            let sig2 = data[base + offset + 2]
            let sig3 = data[base + offset + 3]

            if sig0 == 0x50 && sig1 == 0x4B && sig2 == 0x03 && sig3 == 0x04 {
                entryCount += 1
                guard entryCount <= maxArchiveEntryCount else {
                    throw SwiftMLError.resourceLimitExceeded(
                        resource: .inputSize,
                        detail: "NPZ archive entry count exceeds safety limit (\(maxArchiveEntryCount))"
                    )
                }
                let flags = UInt16(data[base + offset + 6]) | (UInt16(data[base + offset + 7]) << 8)
                let compMethod = UInt16(data[base + offset + 8]) | (UInt16(data[base + offset + 9]) << 8)
                var compSize = Int(UInt32(data[base + offset + 18]) | (UInt32(data[base + offset + 19]) << 8) | (UInt32(data[base + offset + 20]) << 16) | (UInt32(data[base + offset + 21]) << 24))
                var uncompSize = Int(UInt32(data[base + offset + 22]) | (UInt32(data[base + offset + 23]) << 8) | (UInt32(data[base + offset + 24]) << 16) | (UInt32(data[base + offset + 25]) << 24))
                let fileNameLen = Int(UInt16(data[base + offset + 26]) | (UInt16(data[base + offset + 27]) << 8))
                let extraLen = Int(UInt16(data[base + offset + 28]) | (UInt16(data[base + offset + 29]) << 8))

                offset += 30
                guard fileNameLen <= byteCount - offset else {
                    throw SwiftMLError.unsupportedFormat("NPZ archive is truncated inside a local file header")
                }

                let nameBytes = data.subdata(in: (base + offset)..<(base + offset + fileNameLen))
                let rawName = String(decoding: nameBytes, as: UTF8.self)
                let cleanName = rawName.replacingOccurrences(of: ".npy", with: "")
                offset += fileNameLen

                if (flags & 0x0008) != 0 {
                    throw SwiftMLError.unsupportedFormat(
                        "NPZ entry '\(rawName)' uses streaming ZIP data descriptors (flag bit 3), which are unsupported"
                    )
                }

                guard extraLen <= byteCount - offset else {
                    throw SwiftMLError.unsupportedFormat("NPZ entry '\(rawName)' has truncated extra field")
                }

                // Parse ZIP64 extra field if sizes are 0xFFFFFFFF
                if extraLen >= 4 {
                    let extraData = data.subdata(in: (base + offset)..<(base + offset + extraLen))
                    var extraIdx = 0
                    while extraIdx + 4 <= extraData.count {
                        let tag = UInt16(extraData[extraIdx]) | (UInt16(extraData[extraIdx + 1]) << 8)
                        let blockSize = Int(UInt16(extraData[extraIdx + 2]) | (UInt16(extraData[extraIdx + 3]) << 8))
                        extraIdx += 4
                        guard blockSize <= extraData.count - extraIdx else {
                            throw SwiftMLError.unsupportedFormat("NPZ entry '\(rawName)' has truncated extra field block")
                        }
                        let blockEnd = extraIdx + blockSize
                        if tag == 0x0001 {
                            // ZIP64 extended information
                            var pos = extraIdx
                            if uncompSize == -1 || UInt32(truncatingIfNeeded: uncompSize) == 0xFFFFFFFF {
                                guard pos + 8 <= blockEnd else {
                                    throw SwiftMLError.unsupportedFormat("NPZ entry '\(rawName)' has truncated ZIP64 uncompressed size")
                                }
                                var val: UInt64 = 0
                                for b in 0..<8 { val |= UInt64(extraData[pos + b]) << (b * 8) }
                                guard let parsed = Int(exactly: val) else {
                                    throw SwiftMLError.unsupportedFormat("NPZ entry '\(rawName)' ZIP64 uncompressed size exceeds Int.max")
                                }
                                uncompSize = parsed
                                pos += 8
                            }
                            if compSize == -1 || UInt32(truncatingIfNeeded: compSize) == 0xFFFFFFFF {
                                guard pos + 8 <= blockEnd else {
                                    throw SwiftMLError.unsupportedFormat("NPZ entry '\(rawName)' has truncated ZIP64 compressed size")
                                }
                                var val: UInt64 = 0
                                for b in 0..<8 { val |= UInt64(extraData[pos + b]) << (b * 8) }
                                guard let parsed = Int(exactly: val) else {
                                    throw SwiftMLError.unsupportedFormat("NPZ entry '\(rawName)' ZIP64 compressed size exceeds Int.max")
                                }
                                compSize = parsed
                                pos += 8
                            }
                            break
                        }
                        extraIdx = blockEnd
                    }
                }
                offset += extraLen

                guard compSize >= 0, compSize <= byteCount - offset else {
                    throw SwiftMLError.unsupportedFormat("NPZ entry '\(rawName)' is truncated: \(compSize) bytes "
                                                         + "declared, \(byteCount - offset) available")
                }
                let entryPayload = data.subdata(in: (base + offset)..<(base + offset + compSize))
                offset += compSize

                // Decompress payload
                let npyBytes: Data
                if compMethod == 0 {
                    // Stored (uncompressed)
                    let (nextTotal, totalOverflow) = totalDecompressedBytes.addingReportingOverflow(entryPayload.count)
                    guard !totalOverflow, nextTotal <= maxTotalDecompressedBytes else {
                        throw SwiftMLError.resourceLimitExceeded(
                            resource: .inputSize,
                            detail: "NPZ archive aggregate decompressed size exceeds safety limit (\(maxTotalDecompressedBytes) bytes)"
                        )
                    }
                    totalDecompressedBytes = nextTotal
                    npyBytes = entryPayload
                } else if compMethod == 8 {
                    // Deflate compressed
                    let (nextTotal, totalOverflow) = totalDecompressedBytes.addingReportingOverflow(max(0, uncompSize))
                    guard !totalOverflow, nextTotal <= maxTotalDecompressedBytes else {
                        throw SwiftMLError.resourceLimitExceeded(
                            resource: .inputSize,
                            detail: "NPZ archive aggregate decompressed size exceeds safety limit (\(maxTotalDecompressedBytes) bytes)"
                        )
                    }
                    npyBytes = try decompressDeflate(data: entryPayload, expectedSize: uncompSize)
                    totalDecompressedBytes += npyBytes.count
                } else {
                    throw SwiftMLError.unsupportedFormat(
                        "NPZ entry '\(rawName)' uses unsupported ZIP compression method \(compMethod); "
                        + "only stored (0) and deflate (8) are supported")
                }

                // Directory entries carry no array.
                if rawName.hasSuffix("/") && npyBytes.isEmpty { continue }
                do {
                    arrays[cleanName] = try NPYReader.read(data: npyBytes)
                } catch {
                    throw SwiftMLError.unsupportedFormat("NPZ entry '\(rawName)' is not a readable .npy array: \(error)")
                }
            } else if sig0 == 0x50 && sig1 == 0x4B && (sig2 == 0x01 || sig2 == 0x05) {
                // Central Directory or End of Central Directory reached
                break
            } else {
                offset += 1
            }
        }

        return arrays
    }

    /// Reads an NPZ archive directly into a `DataFrame`.
    ///
    /// If an array named `"x_train"` or `"features"` is present along with `"y_train"` or `"label"`,
    /// they are combined into features and target columns automatically.
    /// - Parameters:
    ///   - url: File or network URL endpoint.
    ///   - preferredArray: Preferred array format or memory representation.
    /// - Throws: `SwiftMLError` or `SwiftMLError` if column lengths mismatch, names collide, or I/O fails.
    /// - Returns: A new `DataFrame` containing the transformed columns and computed results.
    public static func readDataFrame(url: URL, preferredArray: String? = nil) throws -> DataFrame {
        let arrays = try read(url: url)
        guard !arrays.isEmpty else { return DataFrame.empty }

        // 1. If explicit array requested
        if let name = preferredArray, let arr = arrays[name] {
            return try arr.toDataFrame(columnPrefix: name)
        }

        // 2. Check for typical feature + label pairs (e.g. mnist: x_train + y_train)
        if let xArr = arrays["x_train"] ?? arrays["features"] ?? arrays["X"] {
            var df = try xArr.toDataFrame(columnPrefix: "pixel")
            if let yArr = arrays["y_train"] ?? arrays["labels"] ?? arrays["label"] ?? arrays["y"] {
                let labels = yArr.toDoubles()
                if labels.count == df.rowCount {
                    let lblCol = TypedColumn(name: "label", values: labels)
                    var cols = df.columns
                    cols.append(lblCol)
                    df = try DataFrame(columns: cols)
                }
            }
            return df
        }

        // 3. Fallback to first available array
        if let first = arrays.first {
            return try first.value.toDataFrame(columnPrefix: first.key)
        }

        return DataFrame.empty
    }

    private static let maxDecompressedEntryBytes = 512 * 1024 * 1024 // 512 MiB cap against ZIP bombs

    private static func decompressDeflate(data: Data, expectedSize: Int) throws -> Data {
        guard expectedSize >= 0, expectedSize <= maxDecompressedEntryBytes else {
            throw SwiftMLError.unsupportedFormat(
                "NPZ entry declared uncompressed size \(expectedSize) exceeds safety limit (\(maxDecompressedEntryBytes) bytes)"
            )
        }
        if expectedSize == 0 {
            return Data()
        }
        #if canImport(Compression)
        var destination = [UInt8](repeating: 0, count: expectedSize)
        let decompressedSize = data.withUnsafeBytes { srcBuf in
            destination.withUnsafeMutableBytes { dstBuf in
                guard let src = srcBuf.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let dst = dstBuf.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return 0 }
                return compression_decode_buffer(
                    dst,
                    expectedSize,
                    src,
                    data.count,
                    nil,
                    COMPRESSION_ZLIB
                )
            }
        }
        guard decompressedSize > 0 else {
            throw SwiftMLError.parseError(line: 0, description: "Deflate decompression failed for NPZ entry")
        }
        return Data(destination.prefix(decompressedSize))
        #else
        throw SwiftMLError.parseError(line: 0, description: "Compression framework unavailable for Deflate NPZ")
        #endif
    }
}

// MARK: - DataFrame Initializers

extension DataFrame {
    /// Reads a NumPy binary array (`.npy`) into a `DataFrame`.
    public init(npy url: URL) throws {
        let arr = try NPYReader.read(url: url)
        self = try arr.toDataFrame()
    }

    /// Reads a NumPy tensor archive (`.npz`) into a `DataFrame`.
    public init(npz url: URL, arrayName: String? = nil) throws {
        self = try NPZReader.readDataFrame(url: url, preferredArray: arrayName)
    }
}
