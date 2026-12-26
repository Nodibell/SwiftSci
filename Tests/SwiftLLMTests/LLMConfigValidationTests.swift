#if canImport(MLX)
import Foundation
import Testing
import MLX
import SwiftDataFrame
@testable import SwiftNLP
@testable import SwiftLLM

@Suite("LLMConfig, Llama3RoPEScaling, and RoPEEmbedding validation")
struct LLMConfigValidationTests {
    private func expectInvalidParameter(_ body: () throws -> some Any) {
        do {
            _ = try body()
            Issue.record("Expected SwiftMLError.invalidParameter")
        } catch SwiftMLError.invalidParameter {
            // Expected
        } catch {
            Issue.record("Expected SwiftMLError.invalidParameter, got \(error)")
        }
    }

    private func validGemma4Config() -> Gemma4Config {
        let rope = Gemma4Config.RoPEParameters(
            ropeTheta: 10_000,
            ropeType: "default",
            partialRotaryFactor: 1.0,
            scale: 1.0
        )
        return Gemma4Config(
            layerTypes: ["sliding_attention", "full_attention"],
            globalHeadDim: 8,
            attentionKEqV: false,
            numGlobalKVHeads: nil,
            numKVSharedLayers: 0,
            useDoubleWideMLP: false,
            hiddenSizePerLayerInput: 0,
            vocabSizePerLayerInput: 16,
            enableMoEBlock: false,
            numExperts: 0,
            topKExperts: 0,
            moeIntermediateSize: 16,
            slidingRoPE: rope,
            fullRoPE: rope
        )
    }

    @Test("Llama3RoPEScaling.validate accepts valid parameters and rejects invalid ones")
    func llama3RoPEScalingValidation() throws {
        try Llama3RoPEScaling(factor: 1).validate()
        try Llama3RoPEScaling(factor: 32, lowFrequencyFactor: 1, highFrequencyFactor: 4, originalContextLength: 8192).validate()

        for badFactor: Float in [0.5, 0, -1, .nan, .infinity, -.infinity] {
            expectInvalidParameter { try Llama3RoPEScaling(factor: badFactor).validate() }
        }
        for badLow: Float in [0, -1, .nan, .infinity] {
            expectInvalidParameter {
                try Llama3RoPEScaling(factor: 8, lowFrequencyFactor: badLow, highFrequencyFactor: 4).validate()
            }
        }
        for badHigh: Float in [1, 0.5, 0, -1, .nan, .infinity] {
            expectInvalidParameter {
                try Llama3RoPEScaling(factor: 8, lowFrequencyFactor: 1, highFrequencyFactor: badHigh).validate()
            }
        }
        for badContext in [0, -1, -8192] {
            expectInvalidParameter {
                try Llama3RoPEScaling(factor: 8, originalContextLength: badContext).validate()
            }
        }
    }

    @Test("RoPEEmbedding rejects odd, non-positive dimensions and invalid base, scale, or scaling")
    func ropeEmbeddingValidation() throws {
        _ = try RoPEEmbedding(dimensions: 8)
        for badDim in [-2, 0, 1, 3, 63] {
            expectInvalidParameter { try RoPEEmbedding(dimensions: badDim) }
        }
        for badBase: Float in [0, -10_000, .nan, .infinity, -.infinity] {
            expectInvalidParameter { try RoPEEmbedding(dimensions: 8, base: badBase) }
        }
        for badScale: Float in [0, -1, .nan, .infinity, -.infinity] {
            expectInvalidParameter { try RoPEEmbedding(dimensions: 8, scale: badScale) }
        }
        let invalidScaling = Llama3RoPEScaling(factor: 0.5)
        expectInvalidParameter { try RoPEEmbedding(dimensions: 8, scaling: invalidScaling) }
    }

    @Test("LLMConfig.validate accepts valid presets and rejects invalid sizes, heads, RoPE, and Gemma 3/4 params")
    func llmConfigValidation() throws {
        try LLMConfig.debug.validate()
        try LLMConfig.llama1B.validate()
        try LLMConfig.llama8B.validate()

        // Invalid sizes
        expectInvalidParameter {
            try LLMConfig(vocabSize: 0, numLayers: 1, hiddenDim: 8, numHeads: 2).validate()
        }
        expectInvalidParameter {
            try LLMConfig(vocabSize: 16, numLayers: -1, hiddenDim: 8, numHeads: 2).validate()
        }
        expectInvalidParameter {
            try LLMConfig(vocabSize: 16, numLayers: 1, hiddenDim: 0, numHeads: 2).validate()
        }
        expectInvalidParameter {
            try LLMConfig(vocabSize: 16, numLayers: 1, hiddenDim: 8, numHeads: 0).validate()
        }

        // Non-divisible hiddenDim / numHeads and invalid checkpointHeadDim
        expectInvalidParameter {
            try LLMConfig(vocabSize: 16, numLayers: 1, hiddenDim: 10, numHeads: 4).validate()
        }
        expectInvalidParameter {
            try LLMConfig(
                vocabSize: 16, numLayers: 1, hiddenDim: 8, numHeads: 2, numKVHeads: nil,
                intermediateSize: 16, maxSeqLen: 16, rmsNormEps: 1e-5,
                positionalEncoding: .rope(base: 10_000), tieWordEmbeddings: false,
                eosTokenIDs: [], checkpointHeadDim: 0
            ).validate()
        }

        // Invalid numKVHeads
        expectInvalidParameter {
            try LLMConfig(vocabSize: 16, numLayers: 1, hiddenDim: 8, numHeads: 4, numKVHeads: 0).validate()
        }
        expectInvalidParameter {
            try LLMConfig(vocabSize: 16, numLayers: 1, hiddenDim: 8, numHeads: 4, numKVHeads: 3).validate()
        }

        // Invalid rotary base and scaling
        for badBase: Float in [0, -1, .nan, .infinity] {
            expectInvalidParameter {
                try LLMConfig(vocabSize: 16, numLayers: 1, hiddenDim: 8, numHeads: 2,
                              positionalEncoding: .rope(base: badBase)).validate()
            }
            expectInvalidParameter {
                try LLMConfig(vocabSize: 16, numLayers: 1, hiddenDim: 8, numHeads: 2,
                              positionalEncoding: .llama3RoPE(base: badBase, scaling: Llama3RoPEScaling(factor: 8))).validate()
            }
        }
        expectInvalidParameter {
            try LLMConfig(
                vocabSize: 16, numLayers: 1, hiddenDim: 8, numHeads: 2,
                positionalEncoding: .llama3RoPE(scaling: Llama3RoPEScaling(factor: 0))
            ).validate()
        }

        // Odd rotary head dim fails for RoPE, succeeds for learned Llama
        expectInvalidParameter {
            try LLMConfig(vocabSize: 16, numLayers: 1, hiddenDim: 6, numHeads: 2,
                          positionalEncoding: .rope(base: 10_000)).validate()
        }
        try LLMConfig(vocabSize: 16, numLayers: 1, hiddenDim: 6, numHeads: 2,
                      positionalEncoding: .learned).validate()

        // Gemma 3 parameters
        var gemma3 = LLMConfig(vocabSize: 16, numLayers: 2, hiddenDim: 8, numHeads: 2,
                               positionalEncoding: .learned)
        gemma3.architecture = .gemma3
        try gemma3.validate()

        var gemma3BadLocal = gemma3
        gemma3BadLocal.gemma3LocalRopeTheta = 0
        expectInvalidParameter { try gemma3BadLocal.validate() }

        var gemma3BadGlobal = gemma3
        gemma3BadGlobal.gemma3GlobalRopeTheta = .nan
        expectInvalidParameter { try gemma3BadGlobal.validate() }

        var gemma3OddDim = LLMConfig(vocabSize: 16, numLayers: 1, hiddenDim: 6, numHeads: 2,
                                     positionalEncoding: .learned)
        gemma3OddDim.architecture = .gemma3
        expectInvalidParameter { try gemma3OddDim.validate() }

        // Gemma 4 parameters
        var gemma4 = LLMConfig(vocabSize: 16, numLayers: 2, hiddenDim: 8, numHeads: 2,
                               positionalEncoding: .learned)
        gemma4.architecture = .gemma4
        gemma4.gemma4 = validGemma4Config()
        try gemma4.validate()

        var gemma4BadTheta = gemma4
        gemma4BadTheta.gemma4?.slidingRoPE.ropeTheta = -1
        expectInvalidParameter { try gemma4BadTheta.validate() }

        for badPartial: Float in [0, -0.25, 1.25, .nan, .infinity] {
            var gemma4BadPartial = gemma4
            gemma4BadPartial.gemma4?.fullRoPE.partialRotaryFactor = badPartial
            expectInvalidParameter { try gemma4BadPartial.validate() }
        }

        var gemma4OddGlobalDim = gemma4
        gemma4OddGlobalDim.gemma4?.globalHeadDim = 5
        expectInvalidParameter { try gemma4OddGlobalDim.validate() }
    }

    @Test("TransformerDecoder throws invalidParameter instead of trapping on invalid config")
    func transformerDecoderRejectsInvalidConfig() throws {
        let tokenizer = BPETokenizer(vocab: ["<unk>": 0], merges: [])
        let badConfig = LLMConfig(vocabSize: 16, numLayers: 1, hiddenDim: 6, numHeads: 2,
                                  positionalEncoding: .rope(base: 10_000))
        expectInvalidParameter {
            try TransformerDecoder(config: badConfig, tokenizer: tokenizer)
        }
        expectInvalidParameter {
            try TransformerDecoder(vocabSize: 16, tokenizer: tokenizer, dimensions: 10, numHeads: 4, maxSeqLen: 16)
        }
    }
}
#endif // canImport(MLX)
