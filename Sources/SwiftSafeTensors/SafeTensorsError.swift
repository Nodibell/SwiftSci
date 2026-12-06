import Foundation

/// An error that reading, decoding or writing a SafeTensors file reports.
public enum SafeTensorsError: Error, Equatable, Sendable, LocalizedError {
    /// The file is shorter than the 8-byte header length prefix.
    case fileTooSmall(byteCount: Int)
    /// The header length is larger than the file or than the 100 MB limit.
    case invalidHeaderLength(UInt64)
    /// The JSON header is malformed or has an unexpected structure.
    case invalidHeader(String)
    /// A tensor uses a dtype that the SafeTensors format does not define.
    case unsupportedDType(tensor: String, dtype: String)
    /// A tensor's shape has a negative dimension or an element count that overflows.
    case invalidShape(tensor: String, shape: [Int])
    /// A tensor's byte range does not hold exactly its shape times its element size.
    case byteCountMismatch(tensor: String, expected: Int, actual: Int)
    /// A tensor's data offsets are reversed or outside the data buffer.
    case offsetsOutOfBounds(tensor: String)
    /// Two tensors' byte ranges overlap.
    case overlappingTensors(String, String)
    /// The operation needs a floating-point tensor.
    case notFloatingPoint(SafeTensorsDType)

    /// A human-readable description of the error.
    public var errorDescription: String? {
        switch self {
        case .fileTooSmall(let count):
            return "SafeTensors: file of \(count) bytes is too small (must be at least 8 bytes)."
        case .invalidHeaderLength(let length):
            return "SafeTensors: header length \(length) exceeds the file or the 100 MB limit."
        case .invalidHeader(let reason):
            return "SafeTensors: invalid JSON header: \(reason)."
        case .unsupportedDType(let tensor, let dtype):
            return "SafeTensors: unsupported dtype '\(dtype)' for tensor '\(tensor)'."
        case .invalidShape(let tensor, let shape):
            return "SafeTensors: invalid shape \(shape) for tensor '\(tensor)'."
        case .byteCountMismatch(let tensor, let expected, let actual):
            return "SafeTensors: byte count mismatch for tensor '\(tensor)': expected \(expected) bytes, got \(actual)."
        case .offsetsOutOfBounds(let tensor):
            return "SafeTensors: tensor '\(tensor)' offset out of bounds."
        case .overlappingTensors(let a, let b):
            return "SafeTensors: tensors '\(a)' and '\(b)' overlap."
        case .notFloatingPoint(let dtype):
            return "SafeTensors: dtype \(dtype.rawValue) is not a floating-point type."
        }
    }
}
