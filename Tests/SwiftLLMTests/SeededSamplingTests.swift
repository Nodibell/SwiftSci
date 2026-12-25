#if canImport(MLX)
#if os(macOS)
import MLX
import MLXNN
import SwiftNLP
import Testing
@testable import SwiftLLM

/// G-061: `SamplingConfiguration.seed` makes `temperature > 0` generation reproducible.
@Suite("Seeded sampling (G-061)", .serialized)
struct SeededSamplingTests {
    private struct LetterTokenizer: Tokenizer {
        func tokenize(text: String) -> [String] { [text] }
        func encode(text: String) -> [Int] { Array(repeating: 0, count: text.count) }
        func decode(tokens: [Int]) -> String { tokens.map { ["P", "A", "B", "C", "D", "E", "F", "G"][$0] }.joined() }
        func makeStreamDecoder() -> TokenStreamDecoder { TokenStreamDecoder(decodeToken: { self.decode(tokens: [$0]) }) }
    }

    /// No layers and a zero output head: every step has the same uniform next-token distribution over 7 letters.
    private func uniformModel() throws -> TransformerDecoder {
        let model = try TransformerDecoder(config: LLMConfig(vocabSize: 8, numLayers: 0, hiddenDim: 8, numHeads: 1,
                                                         maxSeqLen: 32, eosTokenIDs: [0]),
                                       tokenizer: LetterTokenizer())
        var head = [Float](repeating: 0, count: 64)
        for column in 0..<8 { head[column] = -100 }   // token 0 (EOS) is never drawn
        model.update(parameters: NestedDictionary.unflattened([
            ("embedding.weight", MLXArray.eye(8)),
            ("finalNorm.weight", MLXArray.ones([8])),
            ("lmHead.weight", MLXArray(head, [8, 8])),
        ]))
        return model
    }

    private func run(_ model: TransformerDecoder, seed: UInt64?, stops: Bool = false) async throws
        -> (text: String, reason: GenerationStopReason?) {
        let sampling = SamplingConfiguration(temperature: 1, topK: 0, topP: 1, repetitionPenalty: 1, seed: seed)
        var chunks: [String] = []
        var reason: GenerationStopReason?
        for try await event in model.generateDetails(prompt: "P", options: LLMOptions(sampling: sampling, maxTokens: 20)) {
            if let chunk = event.chunk { chunks.append(chunk) }
            if case .info(let info) = event { reason = info.stopReason }
        }
        return (chunks.joined(), reason)
    }

    private func text(_ model: TransformerDecoder, seed: UInt64?) async throws -> String {
        try await run(model, seed: seed).text
    }

    @Test("The same seed reproduces the same tokens regardless of MLX's global random state")
    func reproducible() async throws {
        let model = try uniformModel()
        MLXRandom.seed(1)
        let first = try await text(model, seed: 42)
        MLXRandom.seed(999)
        let second = try await text(model, seed: 42)
        let other = try await text(model, seed: 43)
        #expect(first.count == 20)
        #expect(first == second)
        #expect(first != other)                   // 7^20 outcomes: equal only by a vanishing chance
        #expect(Set(first).count > 1)             // genuinely sampled, not greedy
    }

    @Test("Seeded runs reproduce the stop reason and leave MLX's global random state untouched")
    func stopReasonAndGlobalState() async throws {
        // EOS (token 0) is reachable here, so runs end by `.stop` or `.length` depending on the draws.
        let model = try TransformerDecoder(config: LLMConfig(vocabSize: 8, numLayers: 0, hiddenDim: 8, numHeads: 1,
                                                         maxSeqLen: 32, eosTokenIDs: [0]),
                                       tokenizer: LetterTokenizer())
        model.update(parameters: NestedDictionary.unflattened([
            ("embedding.weight", MLXArray.eye(8)), ("finalNorm.weight", MLXArray.ones([8])),
            ("lmHead.weight", MLXArray.zeros([8, 8])),
        ]))
        var outcomes: Set<String> = []
        for seed in UInt64(0)..<6 {
            let a = try await run(model, seed: seed), b = try await run(model, seed: seed)
            #expect(a.text == b.text && a.reason == b.reason)
            outcomes.insert("\(String(describing: a.reason))")
        }
        #expect(outcomes.count >= 1)

        // A task-local random state stands in for the global one: other suites draw from MLX's global state in
        // parallel, so comparing global draws would race. Unseeded draws resolve to the task-local state first, so a
        // seeded run that consumed default randomness would still shift the second draw.
        let untouched = withRandomState(MLXRandom.RandomState(seed: 5)) {
            MLXRandom.uniform(0 ..< 1, [4]).asArray(Float.self)
        }
        let afterSeededRun = try await withRandomState(MLXRandom.RandomState(seed: 5)) {
            _ = try await run(model, seed: 99)
            return MLXRandom.uniform(0 ..< 1, [4]).asArray(Float.self)
        }
        #expect(untouched == afterSeededRun)
    }

    @Test("An explicit key makes Sampler draws repeatable; the default initializer leaves seed unset")
    func samplerKey() {
        let logits = MLXArray([Float](repeating: 0, count: 50))
        let config = SamplingConfiguration(temperature: 1, topK: 0, topP: 1, repetitionPenalty: 1, seed: 7)
        let a = Sampler.sample(logits: logits, config: config, key: MLXRandom.key(7))
        let b = Sampler.sample(logits: logits, config: config, key: MLXRandom.key(7))
        #expect(a == b)
        #expect(SamplingConfiguration().seed == nil)
        #expect(SamplingConfiguration.greedy.seed == nil)
    }
}
#endif
#endif // canImport(MLX)
