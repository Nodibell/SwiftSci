#if canImport(MLX)
import Foundation
import MLX

/// Key-Value cache storing previous Attention Keys and Values per layer for O(N) generation.
///
/// Four-dimensional attention tensors (`[batch, heads, seq, headDim]`) appended along the sequence axis are
/// stored in a preallocated buffer that grows in blocks of 256 tokens. Each decoding step writes
/// the new keys and values into the buffer instead of concatenating the full history, so total copying is
/// amortized `O(T)` rather than `O(T²)` for `T` generated tokens. Other layouts fall back to concatenation.
/// ``keys``, ``values``, and the tensors returned by ``update(keys:values:axis:)`` always cover exactly the
/// cached steps.
// SAFETY: All mutable cache buffers and counters (keyStorage, valueStorage, bufferedCount, isBuffered) are synchronized by lock (NSLock).
public final class KVCache: @unchecked Sendable {
    /// Number of sequence positions allocated at a time for buffered four-dimensional caches.
    static let growthStep = 256

    private let lock = NSLock()
    private var keyStorage: MLXArray?
    private var valueStorage: MLXArray?
    /// Number of valid sequence positions in the buffers when `isBuffered` is `true`.
    private var bufferedCount = 0
    /// `true` when the storages are step-allocated 4-D buffers along axis 2.
    private var isBuffered = false

    /// Accumulated keys over all cached steps, or `nil` when the cache is empty.
    public var keys: MLXArray? {
        lock.withLock { unlockedKeys() }
    }

    /// Accumulated values over all cached steps, or `nil` when the cache is empty.
    public var values: MLXArray? {
        lock.withLock { unlockedValues() }
    }

    /// Number of cached token steps along the sequence dimension.
    public var count: Int {
        lock.withLock {
            if isBuffered { return bufferedCount }
            guard let k = keyStorage else { return 0 }
            let seqAxis = k.ndim == 4 ? 2 : (k.ndim > 1 ? 1 : 0)
            return k.dim(seqAxis)
        }
    }

    /// Creates an empty key-value attention cache instance for an autoregressive decoder layer.
    public init() {}

    /// Updates the cache with new Keys and Values for the current step.
    /// - Parameters:
    ///   - newKeys: New Key tensor.
    ///   - newValues: New Value tensor.
    ///   - axis: Optional explicit concatenation axis (defaults to 2 for 4D attention tensors, 1 for 2D).
    /// - Returns: Accumulated (Key, Value) tensors over all past steps.
    public func update(
        keys newKeys: MLXArray,
        values newValues: MLXArray,
        axis: Int? = nil
    ) -> (keys: MLXArray, values: MLXArray) {
        lock.withLock {
            let concatAxis = axis ?? (newKeys.ndim == 4 ? 2 : 1)
            if newKeys.ndim == 4 && newValues.ndim == 4 && concatAxis == 2 && (keyStorage == nil || isBuffered) {
                return unlockedBufferedUpdate(keys: newKeys, values: newValues)
            }

            // Concatenation fallback for non-4D layouts or explicit non-sequence axes.
            if isBuffered {
                keyStorage = unlockedKeys()
                valueStorage = unlockedValues()
                isBuffered = false
                bufferedCount = 0
            }
            if let existingK = keyStorage, let existingV = valueStorage {
                let updatedK = concatenated([existingK, newKeys], axis: concatAxis)
                let updatedV = concatenated([existingV, newValues], axis: concatAxis)
                keyStorage = updatedK
                valueStorage = updatedV
                return (updatedK, updatedV)
            } else {
                keyStorage = newKeys
                valueStorage = newValues
                return (newKeys, newValues)
            }
        }
    }

    private func unlockedKeys() -> MLXArray? {
        guard let storage = keyStorage else { return nil }
        return isBuffered ? storage[.ellipsis, ..<bufferedCount, 0...] : storage
    }

    private func unlockedValues() -> MLXArray? {
        guard let storage = valueStorage else { return nil }
        return isBuffered ? storage[.ellipsis, ..<bufferedCount, 0...] : storage
    }

    private func unlockedBufferedUpdate(keys newKeys: MLXArray, values newValues: MLXArray) -> (keys: MLXArray, values: MLXArray) {
        let previous = isBuffered ? bufferedCount : 0
        let incoming = newKeys.dim(2)
        let required = previous + incoming

        if let k = keyStorage, let v = valueStorage, isBuffered, required <= k.dim(2),
           k.dim(0) == newKeys.dim(0), k.dim(1) == newKeys.dim(1), k.dim(3) == newKeys.dim(3),
           v.dim(0) == newValues.dim(0), v.dim(1) == newValues.dim(1), v.dim(3) == newValues.dim(3) {
            k[.ellipsis, previous ..< required, 0...] = newKeys
            v[.ellipsis, previous ..< required, 0...] = newValues
        } else {
            let capacity = ((required + Self.growthStep - 1) / Self.growthStep) * Self.growthStep
            let newK = MLXArray.zeros(
                [newKeys.dim(0), newKeys.dim(1), capacity, newKeys.dim(3)], dtype: newKeys.dtype)
            let newV = MLXArray.zeros(
                [newValues.dim(0), newValues.dim(1), capacity, newValues.dim(3)], dtype: newValues.dtype)
            if previous > 0, let oldK = unlockedKeys(), let oldV = unlockedValues() {
                newK[.ellipsis, 0 ..< previous, 0...] = oldK
                newV[.ellipsis, 0 ..< previous, 0...] = oldV
            }
            newK[.ellipsis, previous ..< required, 0...] = newKeys
            newV[.ellipsis, previous ..< required, 0...] = newValues
            keyStorage = newK
            valueStorage = newV
            isBuffered = true
        }
        bufferedCount = required
        return (unlockedKeys()!, unlockedValues()!)
    }

    /// Resets the cache state for new prompt generation.
    public func reset() {
        lock.withLock {
            keyStorage = nil
            valueStorage = nil
            bufferedCount = 0
            isBuffered = false
        }
    }
}
#endif
