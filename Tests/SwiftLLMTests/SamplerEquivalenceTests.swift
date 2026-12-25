#if canImport(MLX)
#if os(macOS)
import Testing
import Foundation
import MLX
@testable import SwiftLLM

/// G-056: the allocation-reduced `Sampler` must reproduce the `3.14.0` pipeline exactly under a fixed seed.
@Suite("Sampler equivalence with 3.14.0 pipeline (G-056)", .serialized)
struct SamplerEquivalenceTests {

    /// Verbatim `3.14.0` implementation (full sort for top-K, full `-inf` tensors for masks).
    /// Returns the greedy token, or the masked logits the `3.14.0` pipeline passed to `categorical`.
    private static func referenceFiltered(logits: MLXArray, config: SamplingConfiguration, pastTokens: [Int]) -> Sampler.FilterResult {
        var filteredLogits = logits.ndim > 1 ? logits.squeezed() : logits
        if filteredLogits.dtype == .float64 { filteredLogits = filteredLogits.asType(.float32) }
        if config.repetitionPenalty != 1.0 && !pastTokens.isEmpty {
            let vocabSize = filteredLogits.shape[0]
            let uniqueTokens = Array(Set(pastTokens)).filter { $0 >= 0 && $0 < vocabSize }
            if !uniqueTokens.isEmpty {
                let idx = MLXArray(uniqueTokens.map { Int32($0) })
                let pastLogits = filteredLogits[idx]
                let penalty = MLXArray(config.repetitionPenalty)
                filteredLogits[idx] = MLX.where(pastLogits .> 0, pastLogits / penalty, pastLogits * penalty)
            }
        }
        if config.temperature == 0.0 { return .greedy(MLX.argMax(filteredLogits, keepDims: false).item(Int.self)) }
        if config.temperature != 1.0 { filteredLogits = filteredLogits / config.temperature }
        let vocabSize = filteredLogits.shape[0]
        if config.topK > 0 && config.topK < vocabSize {
            let threshold = MLX.sorted(filteredLogits)[vocabSize - config.topK]
            let mask = MLX.greaterEqual(filteredLogits, threshold)
            filteredLogits = MLX.where(mask, filteredLogits, MLX.full(filteredLogits.shape, values: -Float.infinity))
        }
        if config.topP < 1.0 && config.topP > 0.0 && vocabSize > 1 {
            let probs = softmax(filteredLogits, axis: -1)
            let sortedIndices = MLX.argSort(-probs, axis: -1)
            let cumProbs = MLX.cumsum(probs[sortedIndices], axis: -1)
            let maskSorted = cumProbs .> config.topP
            let shiftedMask = MLX.concatenated([MLXArray([false]), maskSorted[0..<(vocabSize - 1)]], axis: 0)
            let maskOriginal = MLX.zeros(filteredLogits.shape, dtype: .bool)
            maskOriginal[sortedIndices] = shiftedMask
            filteredLogits = MLX.where(maskOriginal, MLX.full(filteredLogits.shape, values: -Float.infinity), filteredLogits)
        }
        return .logits(filteredLogits)
    }

    static let configs: [SamplingConfiguration] = [
        SamplingConfiguration(temperature: 1.0, topK: 0, topP: 1.0),
        SamplingConfiguration(temperature: 0.7, topK: 1, topP: 1.0),
        SamplingConfiguration(temperature: 0.7, topK: 40, topP: 1.0),
        SamplingConfiguration(temperature: 1.3, topK: 0, topP: 0.9),
        SamplingConfiguration(temperature: 0.8, topK: 50, topP: 0.95, repetitionPenalty: 1.2),
        SamplingConfiguration(temperature: 0.0, topK: 10, topP: 0.5, repetitionPenalty: 1.5),
    ]

    @Test("Masked logits identical to 3.14.0", arguments: Array(configs.indices))
    func matchesReference(configIndex: Int) {
        let config = Self.configs[configIndex]
        let vocab = 1000
        for trial in 0..<20 {
            let logits = MLXRandom.normal([vocab], key: MLXRandom.key(UInt64(100 + trial))) * 3
            let past = (0..<15).map { ($0 * 37 + trial) % vocab }
            // Independent copies: the 3.14.0 reference writes the repetition penalty into its input in place.
            let expected = Self.referenceFiltered(logits: logits[0...], config: config, pastTokens: past)
            let got = Sampler.filtered(logits: logits[0...], config: config, pastTokens: past)
            switch (expected, got) {
            case (.greedy(let a), .greedy(let b)):
                #expect(a == b, "config \(configIndex), trial \(trial)")
            case (.logits(let a), .logits(let b)):
                #expect(a.dtype == b.dtype)
                let ea = a.asArray(Float.self), eb = b.asArray(Float.self)
                let diffs = zip(ea, eb).enumerated().filter { !($0.element.0 == $0.element.1) }
                #expect(diffs.isEmpty, "config \(configIndex), trial \(trial): \(diffs.prefix(5).map { "i=\($0.offset) ref=\($0.element.0) new=\($0.element.1)" }) finiteRef=\(ea.filter(\.isFinite).count) finiteNew=\(eb.filter(\.isFinite).count)")
            default:
                Issue.record("pipeline branch mismatch for config \(configIndex)")
            }
        }
    }

    @Test("Top-K with tied logits keeps every tied candidate")
    func topKTies() {
        let logits = MLXArray([1, 5, 5, 5, 0, -2] as [Float])
        let config = SamplingConfiguration(temperature: 1.0, topK: 2, topP: 1.0)
        guard case .logits(let masked) = Sampler.filtered(logits: logits, config: config, pastTokens: []) else {
            Issue.record("expected stochastic branch"); return
        }
        let kept = masked.asArray(Float.self).enumerated().filter { $0.element.isFinite }.map(\.offset)
        #expect(kept == [1, 2, 3])
    }

    @Test("Repetition penalty does not modify the caller's logits", arguments: [[8], [2, 4]])
    func inputIsNotMutated(shape: [Int]) {
        let values: [Float] = [3, -2, 1, 0.5, 4, -1, 2, 0]
        let logits = MLXArray(values).reshaped(shape)
        let config = SamplingConfiguration(temperature: 0.0, topK: 0, topP: 1.0, repetitionPenalty: 4.0)
        // `[2, 4]` exercises the squeezed path through a `[1, 4]` row; `[8]` exercises a 1-D argument directly.
        let argument = shape.count == 1 ? logits : logits[0..<1]
        let before = argument.asArray(Float.self)
        _ = Sampler.sample(logits: argument, config: config, pastTokens: [0, 1, 4])
        #expect(argument.asArray(Float.self) == before)
        #expect(logits.asArray(Float.self) == values)
        // The penalty still applies: tokens 0 and 4 drop to 3/4 and 4/4, so token 6 (logit 2) becomes the argmax.
        #expect(Sampler.sample(logits: MLXArray(values), config: config, pastTokens: [0, 1, 4]) == 6)
    }
}
#endif
#endif // canImport(MLX)
