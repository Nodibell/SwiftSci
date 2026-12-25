// SPDX-License-Identifier: AGPL-3.0-only
// Part of SwiftSci's YOLO implementation: a Swift/MLX port of Ultralytics YOLO
// (https://github.com/ultralytics/ultralytics, Copyright Ultralytics, AGPL-3.0).
// Unlike the rest of SwiftSci (MIT), this file is licensed under the GNU AGPL-3.0.
// See NOTICE and LICENSE-AGPL-3.0.

// SwiftYOLO runs on MLX; without it the module is empty.
#if canImport(MLX)
import Foundation
import MLX
import SwiftVision

/// Inverse Protobuf binary reader for parsing tensor weight initializers from `.onnx` model files.
public struct ONNXWeightReader {
    
    /// Parses an ONNX model file Data payload into a dictionary of `[String: MLXArray]` weights.
    /// - Parameter data: Raw `.onnx` binary Protobuf data.
    /// - Returns: Dictionary of mapped tensor arrays keyed by parameter name.
    public static func parse(data: Data) -> [String: MLXArray] {
        (try? parseValidated(data: data)) ?? [:]
    }

    /// Parses an ONNX model file Data payload into a dictionary of `[String: MLXArray]` weights,
    /// throwing `VisionError.invalidInput` if the Protobuf wire format or tensor dimensions are malformed.
    /// - Parameter data: Raw `.onnx` binary Protobuf data.
    /// - Returns: Dictionary of mapped tensor arrays keyed by parameter name.
    /// - Throws: `VisionError.invalidInput` when the payload contains malformed varints, out-of-bounds lengths,
    ///   unsupported wire types, or overflowing tensor dimensions.
    public static func parseValidated(data rawData: Data) throws -> [String: MLXArray] {
        let data = rawData.startIndex == 0 ? rawData : Data(rawData)
        var results = [String: MLXArray]()
        var index = 0
        
        while index < data.count {
            let (fieldNumber, wireType) = try readTag(data: data, index: &index)
            if fieldNumber == 7 && wireType == 2 { // Field 7: GraphProto
                let graphData = try readBytes(data: data, index: &index)
                try parseGraph(data: graphData, results: &results)
            } else {
                try skipField(wireType: wireType, data: data, index: &index)
            }
        }
        
        return results
    }

    /// Reads the model's `metadata_props` (for example Ultralytics' `names`, `imgsz`, and `task`).
    /// - Parameter data: Raw `.onnx` binary Protobuf data.
    /// - Returns: Metadata key-value pairs; empty when the model has none.
    public static func metadata(data rawData: Data) -> [String: String] {
        let data = rawData.startIndex == 0 ? rawData : Data(rawData)
        var result: [String: String] = [:]
        var index = 0
        while index < data.count {
            guard let (fieldNumber, wireType) = try? readTag(data: data, index: &index) else { break }
            if fieldNumber == 14 && wireType == 2 { // Field 14: metadata_props (StringStringEntryProto)
                guard let entry = try? readBytes(data: data, index: &index) else { break }
                var key = "", value = "", entryIndex = 0
                while entryIndex < entry.count {
                    guard let (entryField, entryWire) = try? readTag(data: entry, index: &entryIndex) else { break }
                    if (entryField == 1 || entryField == 2) && entryWire == 2 {
                        guard let raw = try? readBytes(data: entry, index: &entryIndex) else { break }
                        let text = String(decoding: raw, as: UTF8.self)
                        if entryField == 1 { key = text } else { value = text }
                    } else {
                        if (try? skipField(wireType: entryWire, data: entry, index: &entryIndex)) == nil { break }
                    }
                }
                if !key.isEmpty { result[key] = value }
            } else {
                if (try? skipField(wireType: wireType, data: data, index: &index)) == nil { break }
            }
        }
        return result
    }

    /// Parses an Ultralytics `names` metadata value (a Python dict literal such as `{0: 'person', 1: "potter's"}`).
    /// - Parameter literal: The metadata value.
    /// - Returns: Class names ordered by index, or `nil` when the literal is malformed or indices are not `0..<n`.
    public static func classNames(fromNamesMetadata literal: String) -> [String]? {
        var names: [Int: String] = [:]
        let chars = Array(literal)
        var i = 0
        func skipSpaces() { while i < chars.count, chars[i] == " " || chars[i] == "\n" { i += 1 } }
        skipSpaces()
        guard i < chars.count, chars[i] == "{" else { return nil }
        i += 1
        while true {
            skipSpaces()
            if i < chars.count, chars[i] == "}" { break }
            var digits = ""
            while i < chars.count, chars[i].isNumber { digits.append(chars[i]); i += 1 }
            guard let key = Int(digits) else { return nil }
            skipSpaces()
            guard i < chars.count, chars[i] == ":" else { return nil }
            i += 1
            skipSpaces()
            guard i < chars.count, chars[i] == "'" || chars[i] == "\"" else { return nil }
            let quote = chars[i]
            i += 1
            var value = ""
            while i < chars.count, chars[i] != quote {
                if chars[i] == "\\", i + 1 < chars.count { i += 1 }
                value.append(chars[i])
                i += 1
            }
            guard i < chars.count else { return nil }
            i += 1
            names[key] = value
            skipSpaces()
            if i < chars.count, chars[i] == "," { i += 1; continue }
            skipSpaces()
            guard i < chars.count, chars[i] == "}" else { return nil }
            break
        }
        guard !names.isEmpty, Set(names.keys) == Set(0..<names.count) else { return nil }
        return (0..<names.count).map { names[$0]! }
    }

    private static func parseGraph(data: Data, results: inout [String: MLXArray]) throws {
        var index = 0
        while index < data.count {
            let (fieldNumber, wireType) = try readTag(data: data, index: &index)
            if fieldNumber == 5 && wireType == 2 { // Field 5: initializer (repeated TensorProto)
                let tensorData = try readBytes(data: data, index: &index)
                if let (name, array) = try parseTensor(data: tensorData) {
                    results[name] = array
                }
            } else {
                try skipField(wireType: wireType, data: data, index: &index)
            }
        }
    }

    private static func checkedElementCount(for dims: [Int]) throws -> Int {
        var total = 1
        for dim in dims {
            guard dim >= 0 else {
                throw VisionError.invalidInput("ONNX tensor has negative dimension \(dim).")
            }
            let (prod, overflow) = total.multipliedReportingOverflow(by: dim)
            guard !overflow else {
                throw VisionError.invalidInput("ONNX tensor dimensions overflow Int.")
            }
            total = prod
        }
        return total
    }

    private static func parseTensor(data: Data) throws -> (String, MLXArray)? {
        var index = 0
        var name = ""
        var dims = [Int]()
        var dataType = 1 // 1 = FLOAT, 11 = DOUBLE
        var floatValues = [Float]()
        var doubleValues = [Double]()
        var rawBytes: Data? = nil

        while index < data.count {
            let (fieldNumber, wireType) = try readTag(data: data, index: &index)
            switch (fieldNumber, wireType) {
            case (8, 2): // name
                name = String(data: try readBytes(data: data, index: &index), encoding: .utf8) ?? ""
            case (1, 0): // dims varint
                let rawDim = try readVarint(data: data, index: &index)
                guard let dim = Int(exactly: rawDim) else {
                    throw VisionError.invalidInput("ONNX tensor dimension \(rawDim) overflows Int.")
                }
                dims.append(dim)
            case (1, 2): // dims packed varints
                let packed = try readBytes(data: data, index: &index)
                var pIdx = 0
                while pIdx < packed.count {
                    let rawDim = try readVarint(data: packed, index: &pIdx)
                    guard let dim = Int(exactly: rawDim) else {
                        throw VisionError.invalidInput("ONNX packed tensor dimension \(rawDim) overflows Int.")
                    }
                    dims.append(dim)
                }
            case (2, 0): // data_type
                let rawType = try readVarint(data: data, index: &index)
                guard let t = Int(exactly: rawType) else {
                    throw VisionError.invalidInput("ONNX tensor data_type \(rawType) overflows Int.")
                }
                dataType = t
            case (4, 5): // float_data
                floatValues.append(try readFloat32(data: data, index: &index))
            case (4, 2): // float_data packed
                let packed = try readBytes(data: data, index: &index)
                var pIdx = 0
                while pIdx < packed.count {
                    floatValues.append(try readFloat32(data: packed, index: &pIdx))
                }
            case (10, 1): // double_data
                doubleValues.append(try readFloat64(data: data, index: &index))
            case (10, 2): // double_data packed
                let packed = try readBytes(data: data, index: &index)
                var pIdx = 0
                while pIdx < packed.count {
                    doubleValues.append(try readFloat64(data: packed, index: &pIdx))
                }
            case (9, 2): // raw_data
                rawBytes = try readBytes(data: data, index: &index)
            default:
                try skipField(wireType: wireType, data: data, index: &index)
            }
        }

        guard !name.isEmpty else { return nil }
        let expectedCount = dims.isEmpty ? nil : try checkedElementCount(for: dims)

        if let raw = rawBytes {
            if dataType == 1 { // FLOAT
                let count = raw.count / MemoryLayout<Float>.size
                let floats = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                let shape = (expectedCount == nil || expectedCount != count) ? [count] : dims
                return (name, MLXArray(floats, shape))
            } else if dataType == 11 { // DOUBLE
                let count = raw.count / MemoryLayout<Double>.size
                let doubles = raw.withUnsafeBytes { Array($0.bindMemory(to: Double.self)) }
                let floats = doubles.map { Float($0) }
                let shape = (expectedCount == nil || expectedCount != count) ? [count] : dims
                return (name, MLXArray(floats, shape))
            }
        }

        if !floatValues.isEmpty {
            let shape = (expectedCount == nil || expectedCount != floatValues.count) ? [floatValues.count] : dims
            return (name, MLXArray(floatValues, shape))
        }

        if !doubleValues.isEmpty {
            let floats = doubleValues.map { Float($0) }
            let shape = (expectedCount == nil || expectedCount != doubleValues.count) ? [doubleValues.count] : dims
            return (name, MLXArray(floats, shape))
        }

        return nil
    }

    // MARK: - Low-level Protobuf Wire Helpers

    private static func readTag(data: Data, index: inout Int) throws -> (Int, Int) {
        let tag = try readVarint(data: data, index: &index)
        let fieldNumberRaw = tag >> 3
        guard fieldNumberRaw > 0, let fieldNumber = Int(exactly: fieldNumberRaw) else {
            throw VisionError.invalidInput("ONNX Protobuf tag field number \(fieldNumberRaw) is invalid.")
        }
        let wireType = Int(tag & 0x07)
        return (fieldNumber, wireType)
    }

    private static func readVarint(data: Data, index: inout Int) throws -> UInt64 {
        var result: UInt64 = 0
        var shift: UInt64 = 0
        var bytesRead = 0
        while index < data.count {
            let b = data[index]
            index += 1
            bytesRead += 1
            if bytesRead > 10 || (shift == 63 && b > 1) {
                throw VisionError.invalidInput("ONNX Protobuf varint overflows UInt64 or exceeds 10 bytes.")
            }
            result |= UInt64(b & 0x7F) << shift
            if (b & 0x80) == 0 {
                return result
            }
            shift += 7
        }
        throw VisionError.invalidInput("ONNX Protobuf truncated varint at EOF.")
    }

    private static func readBytes(data: Data, index: inout Int) throws -> Data {
        let rawLen = try readVarint(data: data, index: &index)
        guard let length = Int(exactly: rawLen), length >= 0 else {
            throw VisionError.invalidInput("ONNX Protobuf field length \(rawLen) overflows Int.")
        }
        let (end, overflow) = index.addingReportingOverflow(length)
        guard !overflow, end <= data.count else {
            throw VisionError.invalidInput("ONNX Protobuf length-delimited field exceeds buffer bounds.")
        }
        let sub = data.subdata(in: index..<end)
        index = end
        return sub
    }

    private static func readFloat32(data: Data, index: inout Int) throws -> Float {
        let (end, overflow) = index.addingReportingOverflow(4)
        guard !overflow, end <= data.count else {
            throw VisionError.invalidInput("ONNX Protobuf truncated Float32 value.")
        }
        let sub = data.subdata(in: index..<end)
        index = end
        return sub.withUnsafeBytes { $0.load(as: Float.self) }
    }

    private static func readFloat64(data: Data, index: inout Int) throws -> Double {
        let (end, overflow) = index.addingReportingOverflow(8)
        guard !overflow, end <= data.count else {
            throw VisionError.invalidInput("ONNX Protobuf truncated Float64 value.")
        }
        let sub = data.subdata(in: index..<end)
        index = end
        return sub.withUnsafeBytes { $0.load(as: Double.self) }
    }

    private static func skipField(wireType: Int, data: Data, index: inout Int) throws {
        switch wireType {
        case 0:
            _ = try readVarint(data: data, index: &index)
        case 1:
            let (end, overflow) = index.addingReportingOverflow(8)
            guard !overflow, end <= data.count else {
                throw VisionError.invalidInput("ONNX Protobuf truncated 64-bit field.")
            }
            index = end
        case 2:
            let rawLen = try readVarint(data: data, index: &index)
            guard let len = Int(exactly: rawLen), len >= 0 else {
                throw VisionError.invalidInput("ONNX Protobuf skipped field length \(rawLen) overflows Int.")
            }
            let (end, overflow) = index.addingReportingOverflow(len)
            guard !overflow, end <= data.count else {
                throw VisionError.invalidInput("ONNX Protobuf skipped length-delimited field exceeds buffer bounds.")
            }
            index = end
        case 5:
            let (end, overflow) = index.addingReportingOverflow(4)
            guard !overflow, end <= data.count else {
                throw VisionError.invalidInput("ONNX Protobuf truncated 32-bit field.")
            }
            index = end
        default:
            throw VisionError.invalidInput("ONNX Protobuf unsupported wire type \(wireType).")
        }
    }
}
#endif // canImport(MLX)
