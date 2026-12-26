#if canImport(MLX)
import Foundation
import MLX
import SwiftDataFrame

/// Generates next token predictions from logits using probabilistic sampling.
public struct Sampler: Sendable {
    /// Samples a token ID from logits using a decoupled SamplingConfiguration.
    ///
    /// Pipeline:
    /// ```
    /// Logits ──► Repetition Penalty ──► Temperature ──► Top-K Mask (-inf) ──► Top-P Mask (-inf) ──► Softmax ──► Sample
    /// ```
    ///
    /// - Parameters:
    ///   - logits: Logits vector for the next token, shape `[vocab_size]` or `[1, vocab_size]`.
    ///   - config: Sampling parameters (temperature, topK, topP, repetitionPenalty).
    ///   - pastTokens: Array of previously generated token IDs to penalize against repetition.
    /// - Returns: A sampled token ID.
    public static func sample(
        logits: MLXArray,
        config: SamplingConfiguration,
        pastTokens: [Int] = []
    ) -> Int {
        sample(logits: logits, config: config, pastTokens: pastTokens, key: nil)
    }

    /// Samples a token ID drawing randomness from an explicit MLX random `key` (`nil` uses MLX's global state).
    ///
    /// Use with ``SamplingConfiguration/seed``: create `MLXRandom.key(seed)` once and split it for each token to make
    /// generation reproducible. `config.seed` itself is not read here.
    /// - Parameters:
    ///   - logits: Logits vector for the next token, shape `[vocab_size]` or `[1, vocab_size]`.
    ///   - config: Sampling parameters.
    ///   - pastTokens: Previously generated token IDs to penalize against repetition.
    ///   - key: MLX random key for this draw.
    /// - Returns: A sampled token ID.
    public static func sample(
        logits: MLXArray,
        config: SamplingConfiguration,
        pastTokens: [Int] = [],
        key: MLXArray?
    ) -> Int {
        switch filtered(logits: logits, config: config, pastTokens: pastTokens) {
        case .greedy(let token):
            return token
        case .logits(let filteredLogits):
            // 5. Sample from the categorical distribution
            if let key {
                return MLXRandom.categorical(filteredLogits, key: key).item(Int.self)
            }
            return MLXRandom.categorical(filteredLogits).item(Int.self)
        }
    }

    /// Result of the deterministic part of the sampling pipeline.
    enum FilterResult {
        /// Greedy decoding (`temperature == 0`) selected this token.
        case greedy(Int)
        /// Temperature-scaled logits with top-K / top-P exclusions set to `-inf`, ready for categorical sampling.
        case logits(MLXArray)
    }

    /// Validates sampling hyperparameters before direct Swift sampling calls.
    ///
    /// - Parameter config: Sampling configuration to check.
    /// - Throws: `SwiftMLError.invalidParameter` if any hyperparameter is non-finite or out of range.
    public static func validate(config: SamplingConfiguration) throws {
        guard config.temperature.isFinite, config.temperature >= 0.0 else {
            throw SwiftMLError.invalidParameter("Sampling temperature must be finite and >= 0, got \(config.temperature)")
        }
        guard config.topP.isFinite, config.topP >= 0.0, config.topP <= 1.0 else {
            throw SwiftMLError.invalidParameter("Sampling topP must be finite and within [0, 1], got \(config.topP)")
        }
        guard config.topK >= 0 else {
            throw SwiftMLError.invalidParameter("Sampling topK must be >= 0, got \(config.topK)")
        }
        guard config.repetitionPenalty.isFinite, config.repetitionPenalty > 0.0 else {
            throw SwiftMLError.invalidParameter("Sampling repetitionPenalty must be finite and > 0, got \(config.repetitionPenalty)")
        }
    }

    /// Validates that a logits vector is non-empty and contains only finite values.
    ///
    /// - Parameter logits: Logits vector of shape `[vocab_size]` or `[1, vocab_size]`.
    /// - Throws: `SwiftMLError.emptyInput` if empty, or `SwiftMLError.invalidInput` if non-finite.
    public static func validateLogits(_ logits: MLXArray) throws {
        guard logits.size > 0 else {
            throw SwiftMLError.emptyInput
        }
        let values = logits.asType(.float32).asArray(Float.self)
        guard values.allSatisfy(\.isFinite) else {
            throw SwiftMLError.invalidInput("Sampling logits must contain only finite values")
        }
    }

    /// Applies repetition penalty, temperature, top-K and top-P without drawing a random sample.
    static func filtered(
        logits: MLXArray,
        config: SamplingConfiguration,
        pastTokens: [Int]
    ) -> FilterResult {
        var filteredLogits = logits.ndim > 1 ? logits.squeezed() : logits
        if filteredLogits.dtype == .float64 {
            filteredLogits = filteredLogits.asType(.float32)
        }

        // Defensively sanitize sampling parameters on the non-throwing path.
        let safeRepetitionPenalty = (config.repetitionPenalty.isFinite && config.repetitionPenalty > 0.0)
            ? config.repetitionPenalty : 1.0
        let safeTemperature = (config.temperature.isFinite && config.temperature >= 0.0)
            ? config.temperature : 1.0
        let safeTopK = max(0, config.topK)
        let safeTopP = (config.topP.isFinite && config.topP >= 0.0 && config.topP <= 1.0)
            ? config.topP : 1.0

        // 1. Repetition Penalty:
        // if logit > 0: logit / penalty; if logit <= 0: logit * penalty
        if safeRepetitionPenalty != 1.0 && !pastTokens.isEmpty {
            let vocabSize = filteredLogits.shape[0]
            let uniqueTokens = Array(Set(pastTokens)).filter { $0 >= 0 && $0 < vocabSize }
            if !uniqueTokens.isEmpty {
                let idx = MLXArray(uniqueTokens.map { Int32($0) })
                let pastLogits = filteredLogits[idx]
                let penalty = MLXArray(safeRepetitionPenalty)
                let penalized = MLX.where(pastLogits .> 0, pastLogits / penalty, pastLogits * penalty)
                // `MLXArray` has reference semantics and subscript assignment rebinds the receiver, so write into
                // a fresh handle: a 1-D `logits` argument would otherwise be modified in the caller.
                filteredLogits = filteredLogits[0...]
                filteredLogits[idx] = penalized
            }
        }

        // 2. Temperature:
        if safeTemperature == 0.0 {
            // Greedy search: return argmax
            return .greedy(MLX.argMax(filteredLogits, keepDims: false).item(Int.self))
        }

        if safeTemperature != 1.0 {
            filteredLogits = filteredLogits / safeTemperature
        }

        let vocabSize = filteredLogits.shape[0]

        // 3. Top-K Masking (on logits before softmax):
        // A broadcast scalar replaces full `[vocab_size]` -inf tensors in the masks below (G-056).
        let negativeInfinity = MLXArray(-Float.infinity)
        if safeTopK > 0 && safeTopK < vocabSize {
            // Partial selection (O(V)) yields the same k-th largest value as a full sort.
            let thresholdIndex = vocabSize - safeTopK
            let threshold = MLX.partitioned(filteredLogits, kth: thresholdIndex)[thresholdIndex]
            let mask = MLX.greaterEqual(filteredLogits, threshold)
            filteredLogits = MLX.where(mask, filteredLogits, negativeInfinity)
        }

        // 4. Top-P (Nucleus) Masking (on logits before softmax):
        if safeTopP < 1.0 && safeTopP > 0.0 && vocabSize > 1 {
            let probs = softmax(filteredLogits, axis: -1)
            let sortedIndices = MLX.argSort(-probs, axis: -1)
            let sortedProbs = probs[sortedIndices]
            let cumProbs = MLX.cumsum(sortedProbs, axis: -1)

            // A token is masked if cumulative sum of all tokens strictly before it already exceeds topP
            let maskSorted = cumProbs .> safeTopP
            let shiftedMask = MLX.concatenated([MLXArray([false]), maskSorted[0..<(vocabSize - 1)]], axis: 0)

            let maskOriginal = MLX.zeros(filteredLogits.shape, dtype: .bool)
            maskOriginal[sortedIndices] = shiftedMask
            filteredLogits = MLX.where(maskOriginal, negativeInfinity, filteredLogits)
        }

        return .logits(filteredLogits)
    }

    /// Samples a token ID from logits using LLMOptions.
    ///
    /// - Parameters:
    ///   - logits: Logits vector for the next token, shape [vocab_size].
    ///   - options: Configuration options containing sampling settings.
    ///   - pastTokens: Array of previously generated token IDs to penalize against repetition.
    /// - Returns: A sampled token ID.
    public static func sample(
        logits: MLXArray,
        options: LLMOptions,
        pastTokens: [Int] = []
    ) -> Int {
        sample(logits: logits, config: options.sampling, pastTokens: pastTokens)
    }
}
#endif // canImport(MLX)
