import Foundation
#if canImport(SwiftDataFrame)
import SwiftDataFrame
#endif

/// Parser for the GGUF (GGML Unified Format) file format.
/// Decodes the metadata headers and keeps each tensor block packed in a ``QuantizedTensor``; needs no MLX.
public enum GGUFParser {
    
    /// Represents metadata for a GGUF quantized model tensor.
    public struct TensorInfo {
        /// Identifier name of the tensor.
        public let name: String
        /// Dimension shape vector.
        public let shape: [Int]
        /// GGUF numeric quantization type code.
        public let type: UInt32
        /// Byte offset within the GGUF binary payload.
        public let offset: UInt64
    }
    
    private static func readInt<T: FixedWidthInteger>(_ type: T.Type, from data: Data, offset: inout Int) -> T {
        let size = MemoryLayout<T>.size
        let val = data.withUnsafeBytes { ptr -> T in
            ptr.loadUnaligned(fromByteOffset: offset, as: T.self)
        }
        offset += size
        return T(littleEndian: val)
    }
    
    /// Parses a GGUF file and extracts semantic QuantizedTensor instances without eager float expansion.
    /// - Parameters:
    ///   - url: The file URL of the GGUF file.
    /// - Throws: An error if the operation fails.
    /// - Returns: A dictionary of tensor names to QuantizedTensor representations.
    public static func parse(url: URL) throws -> [String: QuantizedTensor] {
        let fileData = try SecurityScopedFileAccess.readData(from: url, options: .mappedIfSafe)
        
        guard fileData.count >= 24 else {
            throw SwiftMLError.invalidInput("GGUF file too small (must be at least 24 bytes)")
        }
        
        // 1. Read header magic: "GGUF" in ASCII
        let magic = fileData.subdata(in: 0..<4)
        guard magic == Data([0x47, 0x47, 0x55, 0x46]) else {
            throw SwiftMLError.invalidInput("Invalid GGUF magic number")
        }
        
        var offset = 4
        
        let version = readInt(UInt32.self, from: fileData, offset: &offset)
        guard version == 1 || version == 2 || version == 3 else {
            throw SwiftMLError.invalidInput("Unsupported GGUF version: \(version)")
        }
        
        let tensorCount = readInt(UInt64.self, from: fileData, offset: &offset)
        let metadataCount = readInt(UInt64.self, from: fileData, offset: &offset)
        
        func readString() throws -> String {
            guard offset + 8 <= fileData.count else {
                throw SwiftMLError.invalidInput("Unexpected EOF reading GGUF string length")
            }
            let len = readInt(UInt64.self, from: fileData, offset: &offset)
            
            guard len <= UInt64(fileData.count - offset) else {
                throw SwiftMLError.invalidInput("Unexpected EOF reading GGUF string content")
            }
            let end = offset + Int(len)
            let strData = fileData.subdata(in: offset..<end)
            offset = end
            guard let str = String(data: strData, encoding: .utf8) else {
                throw SwiftMLError.invalidInput("Invalid UTF-8 in GGUF string")
            }
            return str
        }
        
        func skipFixed(_ size: Int) throws {
            guard size <= fileData.count - offset else {
                throw SwiftMLError.invalidInput("Unexpected EOF skipping GGUF metadata value")
            }
            offset += size
        }
        
        func skipValue(type: UInt32) throws {
            switch type {
            case 0, 1, 7: // UInt8, Int8, Bool (one byte each in GGUF)
                try skipFixed(1)
            case 2, 3: // UInt16, Int16
                try skipFixed(2)
            case 4, 5, 6: // UInt32, Int32, Float32
                try skipFixed(4)
            case 8: // String
                _ = try readString()
            case 9: // Array
                guard offset + 12 <= fileData.count else {
                    throw SwiftMLError.invalidInput("Unexpected EOF reading GGUF array metadata")
                }
                let itemType = readInt(UInt32.self, from: fileData, offset: &offset)
                let len = readInt(UInt64.self, from: fileData, offset: &offset)
                // Every element occupies at least one byte, so a longer count cannot be valid
                // (and would otherwise spin for up to 2^64 iterations).
                guard len <= UInt64(fileData.count - offset) else {
                    throw SwiftMLError.invalidInput("GGUF array length exceeds file bounds")
                }
                for _ in 0..<len {
                    try skipValue(type: itemType)
                }
            case 10...12: // UInt64, Int64, Float64
                try skipFixed(8)
            default:
                throw SwiftMLError.invalidInput("Unknown GGUF metadata type: \(type)")
            }
        }
        
        let maxMetadataEntries: UInt64 = 1_000_000
        let maxTensorEntries: UInt64 = 1_000_000
        guard metadataCount <= maxMetadataEntries else {
            throw SwiftMLError.resourceLimitExceeded(
                resource: .modelSize,
                detail: "GGUF metadata entry count \(metadataCount) exceeds limit \(maxMetadataEntries)"
            )
        }
        guard tensorCount <= maxTensorEntries else {
            throw SwiftMLError.resourceLimitExceeded(
                resource: .modelSize,
                detail: "GGUF tensor entry count \(tensorCount) exceeds limit \(maxTensorEntries)"
            )
        }

        // 2. Skip metadata pairs to reach tensor infos
        for _ in 0..<metadataCount {
            _ = try readString()
            guard offset + 4 <= fileData.count else {
                throw SwiftMLError.invalidInput("Unexpected EOF reading GGUF metadata type")
            }
            let valType = readInt(UInt32.self, from: fileData, offset: &offset)
            try skipValue(type: valType)
        }
        
        // 3. Parse tensor infos
        var tensorInfos: [TensorInfo] = []
        var seenNames = Set<String>()
        for _ in 0..<tensorCount {
            let name = try readString()
            guard seenNames.insert(name).inserted else {
                throw SwiftMLError.invalidInput("Duplicate GGUF tensor name: '\(name)'")
            }
            
            guard offset + 4 <= fileData.count else {
                throw SwiftMLError.invalidInput("Unexpected EOF reading GGUF dimensions count")
            }
            let dimsCount = readInt(UInt32.self, from: fileData, offset: &offset)
            guard dimsCount <= 16 else {
                throw SwiftMLError.invalidInput("GGUF tensor '\(name)' has invalid dimensions count \(dimsCount)")
            }
            
            var dims: [Int] = []
            let dimsBytes = Int(dimsCount) * 8
            guard dimsBytes <= fileData.count - offset else {
                throw SwiftMLError.invalidInput("Unexpected EOF reading GGUF dimensions")
            }
            for _ in 0..<dimsCount {
                let dim = readInt(UInt64.self, from: fileData, offset: &offset)
                guard dim <= UInt64(Int32.max) else {
                    throw SwiftMLError.invalidInput("GGUF tensor '\(name)' has an out-of-range dimension")
                }
                dims.append(Int(dim))
            }
            
            guard offset + 12 <= fileData.count else {
                throw SwiftMLError.invalidInput("Unexpected EOF reading GGUF tensor type/offset")
            }
            let tensorType = readInt(UInt32.self, from: fileData, offset: &offset)
            let tensorOffset = readInt(UInt64.self, from: fileData, offset: &offset)
            
            tensorInfos.append(TensorInfo(name: name, shape: dims, type: tensorType, offset: tensorOffset))
        }
        
        // Align binary block start offset to 32 bytes boundary
        let alignment = 32
        let (alignedSum, alignOverflow) = offset.addingReportingOverflow(alignment - 1)
        guard !alignOverflow else {
            throw SwiftMLError.invalidInput("GGUF binary section alignment overflow")
        }
        let binaryStart = alignedSum & ~(alignment - 1)
        
        var tensors: [String: QuantizedTensor] = [:]
        for info in tensorInfos {
            guard info.offset <= UInt64(fileData.count) else {
                throw SwiftMLError.invalidInput("GGUF tensor '\(info.name)' offset out of bounds")
            }
            let (start, startOverflow) = binaryStart.addingReportingOverflow(Int(info.offset))
            guard !startOverflow, start <= fileData.count else {
                throw SwiftMLError.invalidInput("GGUF tensor '\(info.name)' offset out of bounds")
            }
            var elementCount = 1
            for dim in info.shape {
                let (product, overflow) = elementCount.multipliedReportingOverflow(by: dim)
                guard !overflow, product <= Int.max / 8 else {
                    throw SwiftMLError.resourceLimitExceeded(resource: .modelSize, detail: "GGUF tensor '\(info.name)' element count overflows Int")
                }
                elementCount = product
            }
            let scheme: QuantizationScheme?
            let metadata: QuantizedLayoutMetadata
            let totalBytes: Int
            
            switch info.type {
            case 0: // Float32
                scheme = nil
                metadata = .float32
                let (bytes, byteOverflow) = elementCount.multipliedReportingOverflow(by: 4)
                guard !byteOverflow else {
                    throw SwiftMLError.resourceLimitExceeded(resource: .modelSize, detail: "GGUF tensor '\(info.name)' byte size overflows Int")
                }
                totalBytes = bytes
            case 1: // Float16
                scheme = nil
                metadata = .float16
                let (bytes, byteOverflow) = elementCount.multipliedReportingOverflow(by: 2)
                guard !byteOverflow else {
                    throw SwiftMLError.resourceLimitExceeded(resource: .modelSize, detail: "GGUF tensor '\(info.name)' byte size overflows Int")
                }
                totalBytes = bytes
            case 2: // Q4_0 (32 weights per block: 2 bytes fp16 scale + 16 bytes nibbles)
                scheme = .q4_0
                metadata = .q4_0
                let numBlocks = elementCount == 0 ? 0 : (elementCount - 1) / 32 + 1
                let (bytes, byteOverflow) = numBlocks.multipliedReportingOverflow(by: 18)
                guard !byteOverflow else {
                    throw SwiftMLError.resourceLimitExceeded(resource: .modelSize, detail: "GGUF tensor '\(info.name)' byte size overflows Int")
                }
                totalBytes = bytes
            case 3: // Q4_1 (32 weights per block: 2 bytes fp16 scale + 2 bytes fp16 min + 16 bytes nibbles)
                scheme = .q4_1
                metadata = .q4_1
                let numBlocks = elementCount == 0 ? 0 : (elementCount - 1) / 32 + 1
                let (bytes, byteOverflow) = numBlocks.multipliedReportingOverflow(by: 20)
                guard !byteOverflow else {
                    throw SwiftMLError.resourceLimitExceeded(resource: .modelSize, detail: "GGUF tensor '\(info.name)' byte size overflows Int")
                }
                totalBytes = bytes
            case 8: // Q8_0 (32 weights per block: 2 bytes fp16 scale + 32 bytes int8)
                scheme = .q8_0
                metadata = .q8_0
                let numBlocks = elementCount == 0 ? 0 : (elementCount - 1) / 32 + 1
                let (bytes, byteOverflow) = numBlocks.multipliedReportingOverflow(by: 34)
                guard !byteOverflow else {
                    throw SwiftMLError.resourceLimitExceeded(resource: .modelSize, detail: "GGUF tensor '\(info.name)' byte size overflows Int")
                }
                totalBytes = bytes
            default:
                throw SwiftMLError.invalidInput("GGUF tensor '\(info.name)' uses unsupported quantization type \(info.type).")
            }
            
            let (end, endOverflow) = start.addingReportingOverflow(totalBytes)
            guard !endOverflow, end <= fileData.count else {
                throw SwiftMLError.invalidInput("GGUF tensor '\(info.name)' offset out of bounds")
            }
            let tensorData = fileData.subdata(in: start..<end)
            tensors[info.name] = QuantizedTensor(
                name: info.name,
                shape: info.shape,
                scheme: scheme,
                rawData: tensorData,
                layoutMetadata: metadata
            )
        }
        
        return tensors
    }
}
