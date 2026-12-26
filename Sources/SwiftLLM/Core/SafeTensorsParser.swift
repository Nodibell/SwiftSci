#if canImport(MLX)
import Foundation
import MLX
import SwiftSafeTensors
#if canImport(SwiftDataFrame)
import SwiftDataFrame
#endif

/// Parser for the SafeTensors file format.
/// Reads the file with `SwiftSafeTensors` and maps each tensor to an `MLXArray`.
public enum SafeTensorsParser {

    /// Parse.
    /// - Parameters:
    ///   - url: The url.
    /// - Throws: An error if the operation fails.
    /// - Returns: A `[String: MLXArray]` result.
    public static func parse(url: URL) throws -> [String: MLXArray] {
        let file: SafeTensorsFile
        do {
            file = try SafeTensorsFile(contentsOf: url)
        } catch let error as SafeTensorsError {
            throw SwiftMLError.invalidInput(error.errorDescription ?? "\(error)")
        }

        var tensors: [String: MLXArray] = [:]
        for (name, tensor) in file.tensors {
            let mlxDType: DType
            switch tensor.dtype {
            case .float32: mlxDType = .float32
            case .float16: mlxDType = .float16
            case .bfloat16: mlxDType = .bfloat16
            case .int8: mlxDType = .int8
            case .int16: mlxDType = .int16
            case .int32: mlxDType = .int32
            case .int64: mlxDType = .int64
            // Unsigned types appear in MLX-quantized checkpoints, where `U32`
            // stores bit-packed weights alongside `scales` / `biases` tensors.
            case .uint8: mlxDType = .uint8
            case .uint16: mlxDType = .uint16
            case .uint32: mlxDType = .uint32
            case .uint64: mlxDType = .uint64
            case .bool: mlxDType = .bool
            case .float64, .float8E4M3, .float8E5M2:
                // Strict validation: unsupported dtypes must NOT be silently coerced
                // to float32 — this would cause silent data corruption.
                throw SwiftMLError.invalidInput(
                    "SafeTensors: unsupported dtype '\(tensor.dtype.rawValue)' for tensor '\(name)'. " +
                    "Supported: F32, F16, BF16, I8, I16, I32, I64, U8, U16, U32, U64, BOOL."
                )
            }
            // MLXArray(data, shape, dtype:) traps in shapePrecondition on dimensions
            // above Int32.max; SafeTensorsFile has already checked sign, overflow and size.
            guard tensor.shape.allSatisfy({ $0 <= Int32.max }) else {
                throw SwiftMLError.invalidInput(
                    "SafeTensors: out-of-range dimension in shape \(tensor.shape) for tensor '\(name)'."
                )
            }
            // `tensor.data` shares the memory-mapped file; `MLXArray` performs the single copy (G-057).
            tensors[name] = MLXArray(tensor.data, tensor.shape, dtype: mlxDType)
        }
        return tensors
    }
}
#endif // canImport(MLX)
