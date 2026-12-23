import Testing
import Foundation
@testable import SwiftNLP
@testable import SwiftLLM
#if canImport(MLX)
import MLX
#endif

@Suite("LLM Concurrency Tests", .serialized)
struct LLMConcurrencyTests {

    @Test("JSONGrammarDecoder handles concurrent advance, reset, isValidToken, and maskLogits safely")
    func concurrentJSONGrammarDecoder() async {
        let decoder = JSONGrammarDecoder()
        let vocab: [Int: String] = [0: "{", 1: "\"a\"", 2: ":", 3: "1", 4: "}", 5: "x"]
        let logits: [Float] = [1, 2, 3, 4, 5, 6]

        await withTaskGroup(of: Void.self) { group in
            for worker in 0..<6 {
                group.addTask {
                    for step in 0..<50 {
                        let token = vocab[(worker + step) % vocab.count] ?? "{"
                        _ = decoder.isValidToken(token)
                        let masked = decoder.maskLogits(logits, vocab: vocab)
                        #expect(masked.count == logits.count)
                        #if canImport(MLX)
                        let mlxMasked = decoder.maskLogits(MLXArray(logits), vocab: vocab)
                        #expect(mlxMasked.shape == [logits.count])
                        #endif
                        if step % 15 == 0 {
                            decoder.reset()
                        } else {
                            decoder.advance(with: token)
                        }
                        _ = decoder.state
                        _ = decoder.accumulatedText
                    }
                }
            }
        }

        // Verify coherent state invariants after resetting and stepping normally.
        decoder.reset()
        #expect(decoder.state == .expectRootOpen)
        #expect(decoder.accumulatedText.isEmpty)
        decoder.advance(with: "{\"a\":1}")
        #expect(decoder.state == .completed)
    }

    #if canImport(MLX)
    #if os(macOS)
    @Test("KVCache supports concurrent updates, reads, counts, and resets without data corruption")
    func concurrentKVCache() async {
        let cache = KVCache()
        await withTaskGroup(of: Void.self) { group in
            for worker in 0..<6 {
                group.addTask {
                    for step in 0..<20 {
                        let k = MLXArray([Float(worker), Float(step)]).reshaped([1, 2])
                        let v = MLXArray([Float(step), Float(worker)]).reshaped([1, 2])
                        let (updatedK, updatedV) = cache.update(keys: k, values: v, axis: 1)
                        #expect(updatedK.ndim == 2 && updatedV.ndim == 2)
                        _ = cache.keys
                        _ = cache.values
                        _ = cache.count
                        if step == 9 && worker % 2 == 0 {
                            cache.reset()
                        }
                    }
                }
            }
        }

        cache.reset()
        #expect(cache.keys == nil)
        #expect(cache.values == nil)
        #expect(cache.count == 0)

        // Verify 4D buffered path concurrently too.
        await withTaskGroup(of: Void.self) { group in
            for _ in 0..<4 {
                group.addTask {
                    for _ in 0..<8 {
                        let k = MLXArray.zeros([1, 2, 1, 4])
                        let v = MLXArray.zeros([1, 2, 1, 4])
                        let (resK, resV) = cache.update(keys: k, values: v)
                        #expect(resK.shape[0] == 1 && resK.shape[1] == 2 && resK.shape[3] == 4)
                        #expect(resV.shape == resK.shape)
                    }
                }
            }
        }
        #expect(cache.count == 32)
    }

    @Test("PagedKVCache handles concurrent append, read, page count, and reset across sequences")
    func concurrentPagedKVCache() async throws {
        let cache = try PagedKVCache(pageSize: 4, numHeads: 2, headDim: 4, numLayers: 1)

        try await withThrowingTaskGroup(of: Void.self) { group in
            for seqId in 0..<6 {
                group.addTask {
                    for step in 0..<10 {
                        let k = MLXArray([Float](repeating: Float(seqId + 1), count: 8), [1, 1, 2, 4])
                        let v = MLXArray([Float](repeating: Float(step + 1), count: 8), [1, 1, 2, 4])
                        try cache.append(sequenceId: seqId, layer: 0, key: k, value: v)
                        let (keys, values) = try cache.getKeysAndValues(sequenceId: seqId, layer: 0)
                        #expect(keys.ndim == 4 && values.ndim == 4)
                        _ = cache.totalAllocatedPages
                    }
                }
            }
            try await group.waitForAll()
        }

        #expect(cache.totalAllocatedPages == 18) // 6 sequences * 3 pages of size 4 for 10 tokens
        for seqId in 0..<6 {
            let (keys, values) = try cache.getKeysAndValues(sequenceId: seqId, layer: 0)
            #expect(keys.shape == [1, 10, 2, 4])
            #expect(values.shape == [1, 10, 2, 4])
            cache.reset(sequenceId: seqId)
            #expect(try cache.getKeysAndValues(sequenceId: seqId, layer: 0).keys.shape == [1, 0, 2, 4])
        }
    }

    @Test("TransformerDecoder serializes concurrent forward passes and generationConfiguration updates")
    func concurrentTransformerDecoderForwardAndConfig() async throws {
        struct SimpleTokenizer: Tokenizer {
            func tokenize(text: String) -> [String] { ["a"] }
            func encode(text: String) -> [Int] { [1, 2] }
            func decode(tokens: [Int]) -> String { "a" }
            func tokenToString(token: Int) -> String? { "a" }
            func stringToToken(string: String) -> Int? { 1 }
        }

        let decoder = try TransformerDecoder(
            vocabSize: 16,
            tokenizer: SimpleTokenizer(),
            dimensions: 16,
            numHeads: 2,
            maxSeqLen: 16
        )

        let shapes = await withTaskGroup(of: [Int].self) { group in
            for idx in 0..<6 {
                group.addTask {
                    if idx % 2 == 0 {
                        decoder.setGenerationConfiguration(
                            GenerationConfiguration(eosTokenIDs: [2], temperature: Float(idx) * 0.1)
                        )
                    } else {
                        _ = decoder.generationConfiguration
                    }
                    let logits = decoder.forward(MLXArray([1, 2], [1, 2]))
                    eval(logits)
                    return logits.shape
                }
            }
            var collected: [[Int]] = []
            for await shape in group {
                collected.append(shape)
            }
            return collected
        }

        #expect(shapes.count == 6)
        #expect(shapes.allSatisfy { $0 == [1, 2, 16] })
        #expect(decoder.generationConfiguration?.eosTokenIDs == [2])
    }
    #endif
    #endif
}
