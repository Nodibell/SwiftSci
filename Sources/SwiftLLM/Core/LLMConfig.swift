import Foundation
import SwiftDataFrame
import SwiftNLP

// Model configuration needs no MLX: it builds on every platform, so `config.json` parsing does too (audit A-061).

/// Wavelength-dependent frequency scaling used by Llama 3.1 and 3.2 checkpoints.
public struct Llama3RoPEScaling: Sendable, Equatable {
    /// Divisor for the lowest rotary frequencies.
    public let factor: Float
    /// Divisor of the original context length at the low-frequency wavelength boundary.
    public let lowFrequencyFactor: Float
    /// Divisor of the original context length at the high-frequency wavelength boundary.
    public let highFrequencyFactor: Float
    /// Context length before wavelength scaling.
    public let originalContextLength: Int

    /// Creates the three-band scaling configuration from checkpoint metadata.
    public init(
        factor: Float,
        lowFrequencyFactor: Float = 1,
        highFrequencyFactor: Float = 4,
        originalContextLength: Int = 8192
    ) {
        self.factor = factor
        self.lowFrequencyFactor = lowFrequencyFactor
        self.highFrequencyFactor = highFrequencyFactor
        self.originalContextLength = originalContextLength
    }

    /// Checks the values a checkpoint supplied. `RoPEEmbedding` and `TransformerDecoder` call this before use.
    /// - Throws: `SwiftMLError.invalidParameter` when `factor` is below 1 or not finite, the frequency factors are
    ///   not finite, positive and increasing, or `originalContextLength` is not positive.
    public func validate() throws {
        guard factor.isFinite, factor >= 1 else {
            throw SwiftMLError.invalidParameter("Llama 3 RoPE factor must be finite and at least 1, got \(factor)")
        }
        guard lowFrequencyFactor.isFinite, lowFrequencyFactor > 0,
              highFrequencyFactor.isFinite, highFrequencyFactor > lowFrequencyFactor else {
            throw SwiftMLError.invalidParameter(
                "Llama 3 RoPE frequency factors must be finite, positive and increasing, got \(lowFrequencyFactor) and \(highFrequencyFactor)")
        }
        guard originalContextLength > 0 else {
            throw SwiftMLError.invalidParameter(
                "Llama 3 RoPE originalContextLength must be positive, got \(originalContextLength)")
        }
    }
}

// MARK: - LLM Configuration

/// Configuration for the TransformerDecoder model architecture.
///
/// Use predefined presets or supply custom values for research purposes.
///
/// ```swift
/// // Llama-3.2-1B compatible config:
/// let config = LLMConfig(
///     vocabSize: 128256,
///     numLayers: 16,
///     hiddenDim: 2048,
///     numHeads: 32,
///     numKVHeads: 8,
///     intermediateSize: 8192,
///     maxSeqLen: 8192
/// )
/// ```
/// Scheme defining how positional information is encoded into tokens.
public enum PositionalEncodingScheme: Sendable, Equatable {
    /// Rotary Positional Embedding (RoPE) applied to Q and K with configurable base frequency.
    case rope(base: Float = 10_000.0)
    /// Llama 3.1/3.2 rotary encoding with explicit checkpoint scaling parameters.
    case llama3RoPE(base: Float = 500_000.0, scaling: Llama3RoPEScaling)
    /// Classical learned additive positional embeddings.
    case learned
}

/// Affine group quantization parameters of an MLX-format checkpoint.
///
/// These match the `quantization` block of an MLX `config.json`
/// (`{"group_size": 64, "bits": 4}`). Quantized tensors are stored as bit-packed
/// `uint32` weights plus per-group `scales` and `biases`.
public struct AffineQuantizationConfig: Sendable, Equatable {
    struct ModuleOverride: Sendable, Equatable {
        var groupSize: Int
        var bits: Int
    }

    /// Number of consecutive input features sharing one scale and bias.
    public var groupSize: Int
    /// Bits per stored weight (for example 2, 3, 4, 6 or 8).
    public var bits: Int
    var moduleOverrides: [String: ModuleOverride] = [:]
    var allowPerModuleInference: Bool = false

    /// Creates quantization parameters.
    public init(groupSize: Int = 64, bits: Int = 4) {
        self.groupSize = groupSize
        self.bits = bits
    }

    public static func == (lhs: AffineQuantizationConfig, rhs: AffineQuantizationConfig) -> Bool {
        lhs.groupSize == rhs.groupSize && lhs.bits == rhs.bits && lhs.moduleOverrides == rhs.moduleOverrides
    }

    /// Reads `quantization` (or `quantization_config`) from a checkpoint `config.json`.
    /// - Parameter data: Raw `config.json` bytes.
    /// - Returns: The parameters, or `nil` when the checkpoint is not quantized.
    public init?(configJSON data: Data) {
        guard let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let block = (root["quantization"] ?? root["quantization_config"]) as? [String: Any],
              let group = block["group_size"] as? Int, let bits = block["bits"] as? Int,
              group > 0, bits > 0 else { return nil }
        self.init(groupSize: group, bits: bits)
        self.allowPerModuleInference = true
        var overrides: [String: ModuleOverride] = [:]
        for (rawKey, rawValue) in block {
            guard let sub = rawValue as? [String: Any],
                  let subGroup = sub["group_size"] as? Int,
                  let subBits = sub["bits"] as? Int,
                  subGroup > 0, subBits > 0,
                  let normalized = CheckpointKeyNormalizer.normalizeKey(rawKey) else { continue }
            let key = normalized.hasPrefix("layers.") ? "model." + normalized : normalized
            overrides[key] = ModuleOverride(groupSize: subGroup, bits: subBits)
        }
        self.moduleOverrides = overrides
    }
}

/// Checkpoint architectures implemented by the native SwiftSci decoder.
public enum DecoderArchitecture: String, Sendable {
    /// Llama 2/3 style decoder (the legacy default).
    case llama
    /// Dense Mistral decoder; Mixtral and Mistral multimodal models are separate architectures.
    case mistral
    /// Gemma 2 text decoder, including alternating local attention and logit softcaps.
    case gemma2
    /// Gemma 3 text decoder, including QK-normalization, dual RoPE frequencies, and linear long-context scaling.
    case gemma3
    /// Gemma 4 text decoder, including proportional RoPE, KV-sharing, per-layer inputs, and sparse MoE experts.
    case gemma4

    /// Returns the default `ChatTemplate` for this decoder architecture.
    /// - Parameter date: Date text supplied to date-aware templates such as Llama 3.2 Instruct (default `"26 Nov 2026"`).
    /// - Returns: The matching `ChatTemplate` for this architecture.
    public func defaultChatTemplate(date: String = "26 Nov 2026") -> ChatTemplate {
        switch self {
        case .llama:
            return .llama32Instruct(date: date)
        case .mistral:
            return .mistral
        case .gemma2, .gemma3:
            return .gemma
        case .gemma4:
            return .gemma4
        }
    }
}

/// Architectural hyperparameter configuration for a decoder-only Transformer language model.
public struct LLMConfig: Sendable {
    /// Architecture inferred from a Hugging Face config. Existing initializers default to Llama.
    public internal(set) var architecture: DecoderArchitecture = .llama
    var checkpointHeadDim: Int?
    var slidingWindow: Int?
    var slidingWindowPattern: Int = 6
    var attentionSoftcap: Float?
    var finalSoftcap: Float?
    var queryScale: Float?
    var linearRoPEScale: Float?
    var gemma3LocalRopeTheta: Float = 10_000
    var gemma3GlobalRopeTheta: Float = 1_000_000
    var gemma3GlobalRopeScale: Float = 1.0
    var gemma4: Gemma4Config?
    var headDim: Int { checkpointHeadDim ?? hiddenDim / numHeads }

    /// Token vocabulary size.
    public var vocabSize: Int
    /// Number of stacked transformer decoder layers.
    public var numLayers: Int
    /// Hidden (embedding) dimensionality.
    public var hiddenDim: Int
    /// Number of query attention heads.
    public var numHeads: Int
    /// Number of key/value heads. `nil` follows `numHeads`, preserving multi-head attention.
    /// A supplied count must be positive and divide `numHeads` exactly.
    public var numKVHeads: Int?
    /// Feed-forward network intermediate dimension (SwiGLU gate/up projection size).
    public var intermediateSize: Int
    /// Configured sequence capacity. Generation counts prompt and output tokens together.
    /// Generation rejects nonpositive limits with `GenerationError.invalidContextLimit`.
    public var maxSeqLen: Int
    /// RMSNorm epsilon for numerical stability (default `1e-5`).
    public var rmsNormEps: Float
    /// Positional encoding scheme (default `.rope(base: 10_000.0)`).
    public var positionalEncoding: PositionalEncodingScheme
    /// Use the token embedding matrix for output logits instead of a separate head.
    public var tieWordEmbeddings: Bool
    /// Token IDs that end generation without being emitted.
    /// When nonempty, decoded text never acts as a stop signal. An empty set retains
    /// legacy stopping on empty decoded text or the literal `<unk>`.
    public var eosTokenIDs: Set<Int>

    /// Creates an LLM configuration.
    /// - Parameters:
    ///   - vocabSize: Vocabulary size.
    ///   - numLayers: Number of decoder layers (e.g. 16 for 1B, 32 for 7B).
    ///   - hiddenDim: Model hidden dimension (e.g. 2048 for 1B, 4096 for 7B).
    ///   - numHeads: Number of query attention heads.
    ///   - numKVHeads: Key/value head count. `nil` uses the current query-head count.
    ///   - intermediateSize: SwiGLU FFN inner projection size (typically `hiddenDim * 4`).
    ///   - maxSeqLen: Maximum token sequence length (default `2048`).
    ///   - rmsNormEps: RMSNorm epsilon (default `1e-5`).
    ///   - positionalEncoding: Positional encoding scheme (default `.rope(base: 10_000.0)`).
    ///   - tieWordEmbeddings: Share input and output weights. Defaults to `false`.
    ///   - eosTokenIDs: Checkpoint stop-token IDs. Defaults to an empty set.
    public init(
        vocabSize: Int,
        numLayers: Int,
        hiddenDim: Int,
        numHeads: Int,
        numKVHeads: Int? = nil,
        intermediateSize: Int? = nil,
        maxSeqLen: Int = 2048,
        rmsNormEps: Float = 1e-5,
        positionalEncoding: PositionalEncodingScheme = .rope(base: 10_000.0),
        tieWordEmbeddings: Bool = false,
        eosTokenIDs: Set<Int> = []
    ) {
        self.vocabSize          = vocabSize
        self.numLayers          = numLayers
        self.hiddenDim          = hiddenDim
        self.numHeads           = numHeads
        self.numKVHeads         = numKVHeads
        self.intermediateSize   = intermediateSize ?? (hiddenDim * 4)
        self.maxSeqLen          = maxSeqLen
        self.rmsNormEps         = rmsNormEps
        self.positionalEncoding = positionalEncoding
        self.tieWordEmbeddings = tieWordEmbeddings
        self.eosTokenIDs = eosTokenIDs
    }

    init(
        vocabSize: Int,
        numLayers: Int,
        hiddenDim: Int,
        numHeads: Int,
        numKVHeads: Int?,
        intermediateSize: Int,
        maxSeqLen: Int,
        rmsNormEps: Float,
        positionalEncoding: PositionalEncodingScheme,
        tieWordEmbeddings: Bool,
        eosTokenIDs: Set<Int>,
        checkpointHeadDim: Int?
    ) {
        self.vocabSize          = vocabSize
        self.numLayers          = numLayers
        self.hiddenDim          = hiddenDim
        self.numHeads           = numHeads
        self.numKVHeads         = numKVHeads
        self.intermediateSize   = intermediateSize
        self.maxSeqLen          = maxSeqLen
        self.rmsNormEps         = rmsNormEps
        self.positionalEncoding = positionalEncoding
        self.tieWordEmbeddings  = tieWordEmbeddings
        self.eosTokenIDs        = eosTokenIDs
        self.checkpointHeadDim  = checkpointHeadDim
    }

    /// Checks that the configuration describes a model `TransformerDecoder` can build.
    ///
    /// `TransformerDecoder.init(config:tokenizer:)` calls this, so a configuration read from a checkpoint fails with
    /// an error instead of stopping the app.
    /// - Throws: `SwiftMLError.invalidParameter` when a size is not positive, `hiddenDim` is not divisible by
    ///   `numHeads` (without a checkpoint head dimension), `numKVHeads` does not divide `numHeads`, a rotary head
    ///   dimension is odd, or a rotary base or scaling value is invalid.
    public func validate() throws {
        guard vocabSize > 0, numLayers >= 0, hiddenDim > 0, numHeads > 0 else {
            throw SwiftMLError.invalidParameter(
                "LLMConfig sizes must be positive: vocabSize \(vocabSize), numLayers \(numLayers), hiddenDim \(hiddenDim), numHeads \(numHeads)")
        }
        guard checkpointHeadDim != nil || hiddenDim % numHeads == 0 else {
            throw SwiftMLError.invalidParameter("LLMConfig hiddenDim \(hiddenDim) must be divisible by numHeads \(numHeads)")
        }
        if let checkpointHeadDim, checkpointHeadDim <= 0 {
            throw SwiftMLError.invalidParameter("LLMConfig head dimension must be positive, got \(checkpointHeadDim)")
        }
        let kvCount = numKVHeads ?? numHeads
        guard kvCount > 0, numHeads % kvCount == 0 else {
            throw SwiftMLError.invalidParameter("LLMConfig numKVHeads \(kvCount) must be positive and divide numHeads \(numHeads)")
        }
        let usesRoPE: Bool
        switch positionalEncoding {
        case .learned: usesRoPE = architecture == .gemma3 || architecture == .gemma4
        case .rope(let base), .llama3RoPE(let base, _):
            usesRoPE = true
            guard base.isFinite, base > 0 else {
                throw SwiftMLError.invalidParameter("LLMConfig rotary base must be finite and positive, got \(base)")
            }
        }
        if case .llama3RoPE(_, let scaling) = positionalEncoding { try scaling.validate() }
        if architecture == .gemma3 {
            for theta in [gemma3LocalRopeTheta, gemma3GlobalRopeTheta] where !(theta.isFinite && theta > 0) {
                throw SwiftMLError.invalidParameter("Gemma 3 rope_theta must be finite and positive, got \(theta)")
            }
        }
        if architecture == .gemma4, let g4 = gemma4 {
            for params in [g4.slidingRoPE, g4.fullRoPE] {
                guard params.ropeTheta.isFinite, params.ropeTheta > 0 else {
                    throw SwiftMLError.invalidParameter("Gemma 4 rope_theta must be finite and positive, got \(params.ropeTheta)")
                }
                guard params.partialRotaryFactor.isFinite, params.partialRotaryFactor > 0, params.partialRotaryFactor <= 1 else {
                    throw SwiftMLError.invalidParameter(
                        "Gemma 4 partial_rotary_factor must be in (0, 1], got \(params.partialRotaryFactor)")
                }
            }
        }
        if usesRoPE {
            for layer in 0..<numLayers {
                let dims = headDim(forLayer: layer)
                guard dims > 0, dims.isMultiple(of: 2) else {
                    throw SwiftMLError.invalidParameter(
                        "LLMConfig rotary head dimension must be positive and even, got \(dims) in layer \(layer)")
                }
            }
        }
    }

    /// The validated key/value head count. Call ``validate()`` first; this traps on a configuration it rejects.
    func validatedKVHeadCount() -> Int {
        precondition(numHeads > 0 && hiddenDim > 0 && (checkpointHeadDim != nil || hiddenDim % numHeads == 0),
                     "hiddenDim must be positive and divisible by a positive numHeads")
        let count = numKVHeads ?? numHeads
        precondition(count > 0 && numHeads % count == 0,
                     "numKVHeads must be positive and divide numHeads")
        return count
    }

    func isSlidingLayer(at layerIndex: Int) -> Bool {
        switch architecture {
        case .llama:
            return false
        case .mistral:
            return slidingWindow != nil
        case .gemma2:
            return layerIndex % 2 == 0
        case .gemma3:
            guard slidingWindowPattern > 1 else { return false }
            return (layerIndex + 1) % slidingWindowPattern != 0
        case .gemma4:
            guard let types = gemma4?.layerTypes, types.indices.contains(layerIndex) else { return false }
            return types[layerIndex] == "sliding_attention"
        }
    }

    func headDim(forLayer layerIndex: Int) -> Int {
        if architecture == .gemma4, !isSlidingLayer(at: layerIndex), let global = gemma4?.globalHeadDim {
            return global
        }
        return headDim
    }

    func kvHeadCount(forLayer layerIndex: Int) -> Int {
        if architecture == .gemma4,
           !isSlidingLayer(at: layerIndex),
           gemma4?.attentionKEqV == true,
           let globalKV = gemma4?.numGlobalKVHeads {
            return globalKV
        }
        return validatedKVHeadCount()
    }

    func hasKV(forLayer layerIndex: Int) -> Bool {
        guard architecture == .gemma4, let g4 = gemma4, g4.numKVSharedLayers > 0 else { return true }
        return layerIndex < numLayers - g4.numKVSharedLayers
    }

    func usesKEqV(forLayer layerIndex: Int) -> Bool {
        architecture == .gemma4 && !isSlidingLayer(at: layerIndex) && (gemma4?.attentionKEqV == true)
    }

    func intermediateSize(forLayer layerIndex: Int) -> Int {
        guard architecture == .gemma4, let g4 = gemma4 else { return intermediateSize }
        let firstShared = numLayers - g4.numKVSharedLayers
        let isDoubleWide = g4.useDoubleWideMLP && layerIndex >= firstShared && firstShared > 0
        return intermediateSize * (isDoubleWide ? 2 : 1)
    }

    func previousKVLayerIndices() -> [Int] {
        var result = Array(0..<numLayers)
        guard architecture == .gemma4, let g4 = gemma4, g4.numKVSharedLayers > 0 else { return result }
        let firstShared = max(0, numLayers - g4.numKVSharedLayers)
        var lastByType: [String: Int] = [:]
        for i in 0..<firstShared {
            lastByType[g4.layerTypes[i]] = i
        }
        for j in firstShared..<numLayers {
            if let source = lastByType[g4.layerTypes[j]] {
                result[j] = source
            }
        }
        return result
    }

    // MARK: - Presets

    /// Minimal debug configuration (fast, not useful for inference).
    public static var debug: LLMConfig {
        LLMConfig(vocabSize: 1024, numLayers: 2, hiddenDim: 128, numHeads: 4, maxSeqLen: 256, positionalEncoding: .rope(base: 10_000.0))
    }

    /// Llama 3.2-1B configuration with an 8,192-token default context capacity.
    /// The checkpoint declares 131,072 positions. The smaller default limits
    /// context resource demands and is distinct from its factor-32 RoPE scaling.
    /// Set `maxSeqLen` before model construction to opt into a larger capacity.
    /// Validate memory use, latency, and model quality for the intended workload.
    public static var llama1B: LLMConfig {
        LLMConfig(vocabSize: 128_256, numLayers: 16, hiddenDim: 2048, numHeads: 32, numKVHeads: 8,
                  intermediateSize: 8192, maxSeqLen: 8192,
                  positionalEncoding: .llama3RoPE(scaling: Llama3RoPEScaling(factor: 32)),
                  tieWordEmbeddings: true, eosTokenIDs: [128001, 128008, 128009])
    }

    /// Approximate Llama 3-8B compatible configuration.
    public static var llama8B: LLMConfig {
        LLMConfig(vocabSize: 128_256, numLayers: 32, hiddenDim: 4096, numHeads: 32, numKVHeads: 8,
                  intermediateSize: 14336, maxSeqLen: 8192, positionalEncoding: .rope(base: 500_000.0))
    }

    /// Alias for Llama 3-8B compatible configuration.
    public static var llama3_8B: LLMConfig { llama8B }
    /// Alias for Llama 3.2-1B compatible configuration.
    public static var llama3_1B: LLMConfig { llama1B }
}

// MARK: - Gemma 4 Configuration

struct Gemma4Config: Sendable, Equatable {
    struct RoPEParameters: Sendable, Equatable {
        var ropeTheta: Float
        var ropeType: String
        var partialRotaryFactor: Float
        var scale: Float
    }

    var layerTypes: [String]
    var globalHeadDim: Int
    var attentionKEqV: Bool
    var numGlobalKVHeads: Int?
    var numKVSharedLayers: Int
    var useDoubleWideMLP: Bool
    var hiddenSizePerLayerInput: Int
    var vocabSizePerLayerInput: Int
    var enableMoEBlock: Bool
    var numExperts: Int
    var topKExperts: Int
    var moeIntermediateSize: Int
    var slidingRoPE: RoPEParameters
    var fullRoPE: RoPEParameters
}

enum CheckpointKeyNormalizer {
    private static let ignoredPrefixes = [
        "vision_tower.", "multi_modal_projector.", "audio_tower.",
        "embed_audio.", "embed_vision.", "vision_embedder.",
        "model.vision_tower.", "model.multi_modal_projector.", "model.audio_tower.",
        "model.embed_audio.", "model.embed_vision.", "model.vision_embedder."
    ]

    static func normalizeKey(_ raw: String) -> String? {
        for prefix in ignoredPrefixes where raw.hasPrefix(prefix) {
            return nil
        }
        var key = raw
        if key.hasPrefix("model.language_model.model.") {
            key = "model." + key.dropFirst("model.language_model.model.".count)
        } else if key.hasPrefix("model.language_model.") {
            key = "model." + key.dropFirst("model.language_model.".count)
        } else if key.hasPrefix("language_model.model.") {
            key = "model." + key.dropFirst("language_model.model.".count)
        } else if key == "language_model.norm.weight" {
            key = "model.norm.weight"
        } else if key.hasPrefix("language_model.lm_head.") {
            key = String(key.dropFirst("language_model.".count))
        } else if key.hasPrefix("language_model.") {
            key = "model." + key.dropFirst("language_model.".count)
        }
        for prefix in ignoredPrefixes where key.hasPrefix(prefix) {
            return nil
        }
        if key.contains(".rotary_emb") || key.hasSuffix(".input_max") || key.hasSuffix(".input_min")
            || key.hasSuffix(".output_max") || key.hasSuffix(".output_min") {
            return nil
        }
        if key.hasPrefix("model.lm_head.") {
            key = String(key.dropFirst("model.".count))
        }
        return key
    }
}
