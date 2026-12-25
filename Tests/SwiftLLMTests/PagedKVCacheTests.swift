#if canImport(MLX)
#if os(macOS)
import Testing
import Foundation
import MLX
import SwiftDataFrame
@testable import SwiftLLM

@Suite("Paged KV-Cache Allocator Tests")
struct PagedKVCacheTests {

    @Test("PagedKVCache allocates pages dynamically across token steps and reclaims on reset")
    func testPagedAllocationAndReclamation() throws {
        let pageSize = 4
        let numHeads = 2
        let headDim = 8
        let cache = try PagedKVCache(pageSize: pageSize, numHeads: numHeads, headDim: headDim, numLayers: 1)

        let seqId = 1
        // Append 6 tokens (exceeds pageSize = 4 -> requires 2 pages)
        for i in 1...6 {
            let key = MLXArray([Float](repeating: Float(i), count: numHeads * headDim), [1, 1, numHeads, headDim])
            let val = MLXArray([Float](repeating: Float(i * 10), count: numHeads * headDim), [1, 1, numHeads, headDim])
            try cache.append(sequenceId: seqId, layer: 0, key: key, value: val)
        }

        #expect(cache.totalAllocatedPages == 2)
        #expect(cache.allocatedPageCount == 2)
        #expect(cache.freePageCount == 0)
        #expect(cache.reusedPageCount == 0)
        #expect(cache.activeSequenceCount == 1)

        let (keys, values) = try cache.getKeysAndValues(sequenceId: seqId, layer: 0)
        #expect(keys.shape == [1, 6, numHeads, headDim])
        #expect(values.shape == [1, 6, numHeads, headDim])

        cache.reset(sequenceId: seqId)
        #expect(cache.allocatedPageCount == 2)
        #expect(cache.freePageCount == 2)
        #expect(cache.activeSequenceCount == 0)

        let (resetKeys, _) = try cache.getKeysAndValues(sequenceId: seqId, layer: 0)
        #expect(resetKeys.shape == [1, 0, numHeads, headDim])

        cache.clear()
        #expect(cache.allocatedPageCount == 0)
        #expect(cache.freePageCount == 0)
        #expect(cache.activeSequenceCount == 0)
        #expect(cache.totalAllocatedPages == 0)
    }

    @Test("PagedKVCache reuses reclaimed pages across 1,000+ append-reset cycles without unbounded growth")
    func testPageReclamationStressCycles() throws {
        let pageSize = 4
        let numHeads = 2
        let headDim = 4
        let numLayers = 2
        let cache = try PagedKVCache(pageSize: pageSize, numHeads: numHeads, headDim: headDim, numLayers: numLayers)

        let key = MLXArray([Float](repeating: 1.0, count: numHeads * headDim), [numHeads, headDim])
        let val = MLXArray([Float](repeating: 2.0, count: numHeads * headDim), [numHeads, headDim])

        let cycles = 1_100
        let tokensPerCycle = 6 // 2 physical pages per sequence
        for cycle in 0..<cycles {
            for _ in 0..<tokensPerCycle {
                for layer in 0..<numLayers {
                    try cache.append(sequenceId: cycle, layer: layer, key: key, value: val)
                }
            }
            if cycle % 250 == 0 {
                let (k0, v0) = try cache.getKeysAndValues(sequenceId: cycle, layer: 0)
                let (k1, v1) = try cache.getKeysAndValues(sequenceId: cycle, layer: 1)
                #expect(k0.shape == [1, tokensPerCycle, numHeads, headDim])
                #expect(v0.shape == [1, tokensPerCycle, numHeads, headDim])
                #expect(k1.shape == [1, tokensPerCycle, numHeads, headDim])
                #expect(v1.shape == [1, tokensPerCycle, numHeads, headDim])
            }
            cache.reset(sequenceId: cycle)
        }

        // Physical pool must remain bounded to the 2 pages needed for a single active sequence.
        #expect(cache.allocatedPageCount == 2)
        #expect(cache.freePageCount == 2)
        #expect(cache.activeSequenceCount == 0)
        #expect(cache.reusedPageCount == (cycles - 1) * 2)
        #expect(cache.reusedPageCount > 0)
    }

    @Test("PagedKVCache rejects invalid initializer dimensions")
    func testInvalidInitParameters() {
        #expect(throws: SwiftMLError.self) {
            _ = try PagedKVCache(pageSize: 0, numHeads: 2, headDim: 4, numLayers: 1)
        }
        #expect(throws: SwiftMLError.self) {
            _ = try PagedKVCache(pageSize: -4, numHeads: 2, headDim: 4, numLayers: 1)
        }
        #expect(throws: SwiftMLError.self) {
            _ = try PagedKVCache(pageSize: 4, numHeads: 0, headDim: 4, numLayers: 1)
        }
        #expect(throws: SwiftMLError.self) {
            _ = try PagedKVCache(pageSize: 4, numHeads: 2, headDim: 0, numLayers: 1)
        }
        #expect(throws: SwiftMLError.self) {
            _ = try PagedKVCache(pageSize: 4, numHeads: 2, headDim: 4, numLayers: 0)
        }
        #expect(throws: SwiftMLError.self) {
            _ = try PagedKVCache(pageSize: 4, numHeads: 2, headDim: 4, numLayers: -2)
        }
    }

    @Test("PagedKVCache bounds-checks layer indices in append and getKeysAndValues")
    func testLayerBoundsChecking() throws {
        let cache = try PagedKVCache(pageSize: 4, numHeads: 2, headDim: 4, numLayers: 2)
        let tensor = MLX.zeros([2, 4])

        #expect(throws: SwiftMLError.self) {
            try cache.append(sequenceId: 1, layer: -1, key: tensor, value: tensor)
        }
        #expect(throws: SwiftMLError.self) {
            try cache.append(sequenceId: 1, layer: 2, key: tensor, value: tensor)
        }
        #expect(throws: SwiftMLError.self) {
            _ = try cache.getKeysAndValues(sequenceId: 1, layer: -1)
        }
        #expect(throws: SwiftMLError.self) {
            _ = try cache.getKeysAndValues(sequenceId: 1, layer: 2)
        }
    }

    @Test("PagedKVCache tracks sequence lengths independently per layer and validates tensor sizes")
    func testPerLayerLengthsAndTensorSizeValidation() throws {
        let cache = try PagedKVCache(pageSize: 4, numHeads: 2, headDim: 4, numLayers: 2)
        let valid = MLX.zeros([1, 1, 2, 4])
        let wrongSize = MLX.zeros([1, 1, 2, 3])

        // Appending to layer 0 alone makes layer 0 readable without advancing layer 1.
        try cache.append(sequenceId: 7, layer: 0, key: valid, value: valid)
        let (k0, _) = try cache.getKeysAndValues(sequenceId: 7, layer: 0)
        let (k1, _) = try cache.getKeysAndValues(sequenceId: 7, layer: 1)
        #expect(k0.shape == [1, 1, 2, 4])
        #expect(k1.shape == [1, 0, 2, 4])

        // Appending more steps to layer 1 works independently.
        try cache.append(sequenceId: 7, layer: 1, key: valid, value: valid)
        try cache.append(sequenceId: 7, layer: 1, key: valid, value: valid)
        let (k0After, _) = try cache.getKeysAndValues(sequenceId: 7, layer: 0)
        let (k1After, _) = try cache.getKeysAndValues(sequenceId: 7, layer: 1)
        #expect(k0After.shape == [1, 1, 2, 4])
        #expect(k1After.shape == [1, 2, 2, 4])

        // Mismatched key or value element counts throw instead of trapping in reshape.
        #expect(throws: SwiftMLError.self) {
            try cache.append(sequenceId: 7, layer: 0, key: wrongSize, value: valid)
        }
        #expect(throws: SwiftMLError.self) {
            try cache.append(sequenceId: 7, layer: 0, key: valid, value: wrongSize)
        }
    }
}
#endif
#endif // canImport(MLX)
