import Foundation

/// One tensor of a SafeTensors file: its element type, shape and raw little-endian bytes.
///
/// Tensors read from a file share the file's memory-mapped storage, so `data` may be a
/// slice whose indices do not start at zero. Read it with `withUnsafeBytes` or
/// ``floats()``.
public struct SafeTensor: Sendable, Equatable {
    /// The element type.
    public let dtype: SafeTensorsDType
    /// The dimensions, outermost first. An empty shape is a scalar.
    public let shape: [Int]
    /// The raw little-endian element bytes, in row-major order.
    public let data: Data

    /// Creates a tensor, checking that `data` holds exactly `shape` elements of `dtype`.
    ///
    /// - Throws: ``SafeTensorsError/invalidShape(tensor:shape:)`` or
    ///   ``SafeTensorsError/byteCountMismatch(tensor:expected:actual:)``.
    public init(dtype: SafeTensorsDType, shape: [Int], data: Data) throws {
        try self.init(name: "", dtype: dtype, shape: shape, data: data)
    }

    init(name: String, dtype: SafeTensorsDType, shape: [Int], data: Data) throws {
        let count = try Self.elementCount(of: shape, tensor: name)
        let (expected, overflow) = count.multipliedReportingOverflow(by: dtype.byteSize)
        guard !overflow else { throw SafeTensorsError.invalidShape(tensor: name, shape: shape) }
        guard expected == data.count else {
            throw SafeTensorsError.byteCountMismatch(tensor: name, expected: expected, actual: data.count)
        }
        self.dtype = dtype
        self.shape = shape
        self.data = data
    }

    /// Creates a 32-bit float tensor from row-major values.
    ///
    /// - Throws: ``SafeTensorsError/byteCountMismatch(tensor:expected:actual:)`` when
    ///   `values.count` is not the product of `shape`.
    public init(float32 values: [Float], shape: [Int]) throws {
        var bytes = Data(capacity: values.count * 4)
        for value in values {
            withUnsafeBytes(of: value.bitPattern.littleEndian) { bytes.append(contentsOf: $0) }
        }
        try self.init(dtype: .float32, shape: shape, data: bytes)
    }

    /// The number of elements: the product of ``shape``.
    public var elementCount: Int {
        shape.reduce(1, *)
    }

    /// Decodes the elements of a floating-point tensor to `Float`.
    ///
    /// Supports `F32`, `F16`, `BF16` and `F64` (rounded to the nearest `Float`).
    /// - Throws: ``SafeTensorsError/notFloatingPoint(_:)`` for other dtypes.
    public func floats() throws -> [Float] {
        let count = elementCount
        return try data.withUnsafeBytes { raw -> [Float] in
            switch dtype {
            case .float32:
                return (0..<count).map {
                    Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self)))
                }
            case .float16:
                return (0..<count).map {
                    Self.halfToFloat(UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self)))
                }
            case .bfloat16:
                return (0..<count).map {
                    let bits = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self))
                    return Float(bitPattern: UInt32(bits) << 16)
                }
            case .float64:
                return (0..<count).map {
                    Float(Double(bitPattern: UInt64(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 8, as: UInt64.self))))
                }
            default:
                throw SafeTensorsError.notFloatingPoint(dtype)
            }
        }
    }

    /// Two tensors are equal when their dtypes, shapes and bytes are equal.
    public static func == (lhs: SafeTensor, rhs: SafeTensor) -> Bool {
        lhs.dtype == rhs.dtype && lhs.shape == rhs.shape && lhs.data.elementsEqual(rhs.data)
    }

    static func elementCount(of shape: [Int], tensor: String) throws -> Int {
        var count = 1
        for dim in shape {
            guard dim >= 0 else { throw SafeTensorsError.invalidShape(tensor: tensor, shape: shape) }
            let (product, overflow) = count.multipliedReportingOverflow(by: dim)
            guard !overflow else { throw SafeTensorsError.invalidShape(tensor: tensor, shape: shape) }
            count = product
        }
        return count
    }

    /// Converts IEEE 754 half-precision bits to `Float`, including subnormals, infinities and NaN.
    /// Written out because `Float16` is unavailable on Intel Macs.
    static func halfToFloat(_ h: UInt16) -> Float {
        let sign = UInt32(h & 0x8000) << 16
        let exponent = UInt32((h >> 10) & 0x1F)
        let mantissa = UInt32(h & 0x03FF)
        if exponent == 0 {
            if mantissa == 0 { return Float(bitPattern: sign) }
            // Subnormal half: value = mantissa * 2^-24.
            let magnitude = Float(mantissa) * 0x1p-24
            return sign == 0 ? magnitude : -magnitude
        }
        if exponent == 0x1F {
            return Float(bitPattern: sign | 0x7F80_0000 | (mantissa << 13))
        }
        return Float(bitPattern: sign | ((exponent + 112) << 23) | (mantissa << 13))
    }
}
