#if canImport(MLX)
#if os(macOS)
import Testing
import Foundation
import MLX
@testable import SwiftLLM

/// G-056: step-allocated `KVCache` buffers must be observationally identical to concatenation.
@Suite("KVCache step-buffer equivalence (G-056)", .serialized)
struct KVCacheBufferTests {

    private static func chunk(_ seed: UInt64, length: Int, heads: Int = 2, headDim: Int = 4) -> MLXArray {
        MLXRandom.normal([1, heads, length, headDim], key: MLXRandom.key(seed))
    }

    @Test("Buffered updates match concatenation across growth boundaries", arguments: [
        [1],
        [3, 1, 1, 1],
        [255, 1, 1, 1],
        [256, 1],
        [100, 200, 1, 300],
        [512, 512, 1],
    ])
    func matchesConcatenation(chunks: [Int]) {
        let cache = KVCache()
        var referenceK: MLXArray?
        var referenceV: MLXArray?
        var total = 0
        for (i, length) in chunks.enumerated() {
            let k = Self.chunk(UInt64(2 * i), length: length)
            let v = Self.chunk(UInt64(2 * i + 1), length: length)
            let (gotK, gotV) = cache.update(keys: k, values: v)
            referenceK = referenceK.map { concatenated([$0, k], axis: 2) } ?? k
            referenceV = referenceV.map { concatenated([$0, v], axis: 2) } ?? v
            total += length

            #expect(gotK.shape == [1, 2, total, 4])
            #expect(gotV.shape == [1, 2, total, 4])
            #expect(cache.count == total)
            #expect(arrayEqual(gotK, referenceK!).item(Bool.self))
            #expect(arrayEqual(gotV, referenceV!).item(Bool.self))
            #expect(arrayEqual(cache.keys!, referenceK!).item(Bool.self))
            #expect(arrayEqual(cache.values!, referenceV!).item(Bool.self))
        }
    }

    @Test("Buffered cache preserves dtype and resets cleanly")
    func dtypeAndReset() {
        let cache = KVCache()
        let k = Self.chunk(1, length: 5).asType(.float16)
        let v = Self.chunk(2, length: 5).asType(.float16)
        _ = cache.update(keys: k, values: v)
        #expect(cache.keys?.dtype == .float16)
        #expect(cache.values?.dtype == .float16)
        cache.reset()
        #expect(cache.keys == nil)
        #expect(cache.values == nil)
        #expect(cache.count == 0)
        let (k2, _) = cache.update(keys: Self.chunk(3, length: 2), values: Self.chunk(4, length: 2))
        #expect(k2.shape == [1, 2, 2, 4])
        #expect(cache.count == 2)
    }

    @Test("Non-4D layouts keep concatenation semantics")
    func twoDimensionalFallback() {
        let cache = KVCache()
        let a = MLXArray([1, 2] as [Float]).reshaped([1, 2])
        let b = MLXArray([3] as [Float]).reshaped([1, 1])
        _ = cache.update(keys: a, values: a)
        let (k, _) = cache.update(keys: b, values: b)
        #expect(k.shape == [1, 3])
        #expect(k.asArray(Float.self) == [1, 2, 3])
        #expect(cache.count == 3)
    }
}
#endif
#endif // canImport(MLX)
