import Foundation

/// Fine-grained configuration of the generative token sampling pipeline.
public struct SamplingConfiguration: Sendable, Equatable {
    /// Softmax temperature scaling factor (0.0 for greedy argmax, > 0.0 for probabilistic).
    public var temperature: Float
    /// Truncate sampling to the top-K highest probability logits (0 to disable).
    public var topK: Int
    /// Nucleus sampling cumulative probability threshold (1.0 to disable).
    public var topP: Float
    /// Multiplicative penalty for previously generated tokens in context (1.0 to disable).
    public var repetitionPenalty: Float
    /// Seed for reproducible sampling (`nil`: MLX's global random state). With a seed, generation draws from its own
    /// random key, split once per token, so the same prompt, model and settings produce the same tokens on every run.
    public var seed: UInt64?

    /// Creates a sampling configuration.
    /// - Parameters:
    ///   - temperature: Softmax temperature (default: `0.7`, `0.0` = greedy).
    ///   - topK: Top-K truncation pool size (default: `40`, `0` = disabled).
    ///   - topP: Top-P cumulative probability threshold (default: `0.9`, `1.0` = disabled).
    ///   - repetitionPenalty: Multiplicative repetition penalty (default: `1.0` = disabled).
    public init(
        temperature: Float = 0.7,
        topK: Int = 40,
        topP: Float = 0.9,
        repetitionPenalty: Float = 1.0
    ) {
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.repetitionPenalty = repetitionPenalty
    }

    /// Greedy search configuration (argmax, deterministic).
    /// Creates a seeded sampling configuration for reproducible generation with `temperature > 0`.
    /// - Parameters:
    ///   - temperature: Softmax temperature (`0.0` = greedy).
    ///   - topK: Top-K truncation pool size (`0` = disabled).
    ///   - topP: Top-P cumulative probability threshold (`1.0` = disabled).
    ///   - repetitionPenalty: Multiplicative repetition penalty (`1.0` = disabled).
    ///   - seed: Random seed; the same seed reproduces the same tokens.
    public init(temperature: Float = 0.7, topK: Int = 40, topP: Float = 0.9, repetitionPenalty: Float = 1.0,
                seed: UInt64?) {
        self.init(temperature: temperature, topK: topK, topP: topP, repetitionPenalty: repetitionPenalty)
        self.seed = seed
    }

    public static var greedy: SamplingConfiguration {
        SamplingConfiguration(temperature: 0.0, topK: 0, topP: 1.0, repetitionPenalty: 1.0)
    }
}

/// Options configuring generative text inference.
public struct LLMOptions: Sendable {
    /// Fine-grained sampling configuration (temperature, topK, topP, repetition penalty).
    public var sampling: SamplingConfiguration
    /// Maximum number of tokens to generate. Zero requests no output.
    /// TransformerDecoder may stop earlier at its configured context capacity.
    public var maxTokens: Int
    /// String sequences whose first occurrence stops generation and is excluded from emitted output.
    public var stopSequences: [String]
    /// Additional token IDs that stop generation without being emitted.
    public var stopTokenIDs: Set<Int>

    /// The temperature parameter.
    @available(*, deprecated, message: "Use sampling.temperature instead")
    public var temperature: Double {
        get { Double(sampling.temperature) }
        set { sampling.temperature = Float(newValue) }
    }

    /// The top-p nucleus threshold.
    @available(*, deprecated, message: "Use sampling.topP instead")
    public var topP: Double {
        get { Double(sampling.topP) }
        set { sampling.topP = Float(newValue) }
    }

    /// The top-k pool size.
    @available(*, deprecated, message: "Use sampling.topK instead")
    public var topK: Int {
        get { sampling.topK }
        set { sampling.topK = newValue }
    }

    /// The repetition penalty factor.
    @available(*, deprecated, message: "Use sampling.repetitionPenalty instead")
    public var repetitionPenalty: Float {
        get { sampling.repetitionPenalty }
        set { sampling.repetitionPenalty = newValue }
    }

    /// Creates an LLMOptions instance with a dedicated SamplingConfiguration.
    /// - Parameters:
    ///   - sampling: The sampling pipeline configuration.
    ///   - maxTokens: Maximum number of tokens to generate.
    ///   - stopSequences: String sequences that stop generation when matched in decoded text.
    ///   - stopTokenIDs: Additional token IDs that stop generation without being emitted.
    public init(
        sampling: SamplingConfiguration = SamplingConfiguration(),
        maxTokens: Int = 100,
        stopSequences: [String] = [],
        stopTokenIDs: Set<Int> = []
    ) {
        self.sampling = sampling
        self.maxTokens = maxTokens
        self.stopSequences = stopSequences
        self.stopTokenIDs = stopTokenIDs
    }

    /// Backwards-compatible initializer.
    /// - Parameters:
    ///   - temperature: The temperature.
    ///   - topP: The top p.
    ///   - topK: The top k.
    ///   - repetitionPenalty: Multiplicative repetition penalty (default: `1.0`).
    ///   - maxTokens: The max tokens.
    ///   - stopSequences: String sequences that stop generation when matched in decoded text.
    ///   - stopTokenIDs: Additional token IDs that stop generation without being emitted.
    public init(
        temperature: Double = 0.7,
        topP: Double = 0.9,
        topK: Int = 40,
        repetitionPenalty: Float = 1.0,
        maxTokens: Int = 100,
        stopSequences: [String] = [],
        stopTokenIDs: Set<Int> = []
    ) {
        self.sampling = SamplingConfiguration(
            temperature: Float(temperature),
            topK: topK,
            topP: Float(topP),
            repetitionPenalty: repetitionPenalty
        )
        self.maxTokens = maxTokens
        self.stopSequences = stopSequences
        self.stopTokenIDs = stopTokenIDs
    }
}

/// A protocol representing a local large language model.
public protocol LLMModel: Sendable {
    /// Generates tokens asynchronously in a stream.
    /// - Parameters:
    ///   - prompt: The starting text prompt.
    ///   - options: Configuration options for generation.
    /// - Returns: An AsyncStream of string segments generated by the model.
    func generate(prompt: String, options: LLMOptions) async throws -> AsyncStream<String>
}

/// A local model that reports exact completion metadata and streaming failures.
///
/// Successful iteration yields text chunks followed by exactly one completion record
/// and normal stream termination. Length and cancellation are valid completion reasons.
/// A throwing or consumer-cancelled stream need not deliver a completion record.
public protocol CompletionReportingLLMModel: LLMModel {
    /// Generates text and a final record containing the producer's token counts and stop reason.
    /// - Parameters:
    ///   - prompt: The starting text prompt.
    ///   - options: Configuration options for generation.
    /// - Returns: Text chunks followed by one final completion record on normal termination.
    func generateDetails(prompt: String, options: LLMOptions) -> AsyncThrowingStream<GenerationEvent, any Error>
}
