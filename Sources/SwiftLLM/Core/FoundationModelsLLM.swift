import Foundation
#if canImport(FoundationModels)
import FoundationModels
#endif

// MARK: - Pure-Swift Streaming Helpers

/// Computes incremental text deltas from cumulative streaming snapshots.
internal enum SnapshotDeltaExtractor {
    /// Returns the newly appended suffix between `previous` and `current` snapshots.
    ///
    /// When `current` starts with `previous`, returns the trailing substring directly.
    /// When a stream emits a duplicate snapshot or performs a non-monotonic prefix rewrite,
    /// computes the common `Character` prefix boundary so indices are always valid.
    static func extractDelta(previous: String, current: String) -> String {
        if current == previous {
            return ""
        }
        if current.hasPrefix(previous) {
            return String(current.dropFirst(previous.count))
        }
        var prevIdx = previous.startIndex
        var currIdx = current.startIndex
        while prevIdx < previous.endIndex,
              currIdx < current.endIndex,
              previous[prevIdx] == current[currIdx] {
            prevIdx = previous.index(after: prevIdx)
            currIdx = current.index(after: currIdx)
        }
        return String(current[currIdx...])
    }
}

/// Buffers streamed text deltas so configured stop sequences are detected without emitting partial matches.
internal struct StopSequenceBuffer: Sendable {
    private let activeStopSequences: [String]
    private let maxHoldback: Int
    private var pendingText: String = ""
    private var stopped: Bool = false

    /// Creates a stop-sequence holdback buffer.
    init(stopSequences: [String]) {
        let filtered = stopSequences.filter { !$0.isEmpty }
        self.activeStopSequences = filtered
        if filtered.isEmpty {
            self.maxHoldback = 0
        } else {
            let maxLength = filtered.map(\.count).max() ?? 1
            self.maxHoldback = max(0, maxLength - 1)
        }
    }

    /// Appends a delta chunk and returns any safe text prefix along with whether a stop sequence matched.
    mutating func append(_ chunk: String) -> (emitted: String?, stopped: Bool) {
        guard !stopped else { return (nil, true) }
        guard !chunk.isEmpty else { return (nil, false) }

        if activeStopSequences.isEmpty {
            return (chunk, false)
        }

        pendingText += chunk
        if let matchRange = Self.earliestStopRange(in: pendingText, stopSequences: activeStopSequences) {
            let prefix = String(pendingText[..<matchRange.lowerBound])
            pendingText = ""
            stopped = true
            return (prefix.isEmpty ? nil : prefix, true)
        }

        guard pendingText.count > maxHoldback else {
            return (nil, false)
        }

        let emitCount = pendingText.count - maxHoldback
        let splitIdx = pendingText.index(pendingText.startIndex, offsetBy: emitCount)
        let safePrefix = String(pendingText[..<splitIdx])
        pendingText = String(pendingText[splitIdx...])
        return (safePrefix.isEmpty ? nil : safePrefix, false)
    }

    /// Flushes any remaining buffered text at normal stream termination.
    mutating func finish() -> String? {
        guard !stopped, !pendingText.isEmpty else {
            pendingText = ""
            return nil
        }
        defer { pendingText = "" }
        if let matchRange = Self.earliestStopRange(in: pendingText, stopSequences: activeStopSequences) {
            let prefix = String(pendingText[..<matchRange.lowerBound])
            stopped = true
            return prefix.isEmpty ? nil : prefix
        }
        return pendingText
    }

    private static func earliestStopRange(in text: String, stopSequences: [String]) -> Range<String.Index>? {
        var earliest: Range<String.Index>?
        for sequence in stopSequences {
            if let range = text.range(of: sequence),
               earliest == nil || range.lowerBound < earliest!.lowerBound {
                earliest = range
            }
        }
        return earliest
    }
}

#if canImport(FoundationModels)

// MARK: - Errors

/// Errors thrown by ``FoundationModelsLLM`` when Apple Intelligence is unavailable or generation fails.
public enum FoundationModelsLLMError: Error, LocalizedError, Sendable, Equatable {
    /// The on-device Apple Foundation Models runtime is unavailable.
    case unavailable(reason: String)
    /// On-device generation failed during inference.
    case generationFailed(String)

    /// Human-readable description of the failure.
    public var errorDescription: String? {
        switch self {
        case .unavailable(let reason):
            return "Apple Foundation Models is unavailable: \(reason)"
        case .generationFailed(let message):
            return "Apple Foundation Models generation failed: \(message)"
        }
    }
}

// MARK: - FoundationModelsLLM

/// On-device Apple Foundation Models backend conforming to ``LLMModel`` and ``ContextWindowReportingLLMModel``.
///
/// Uses Apple's `SystemLanguageModel` and `LanguageModelSession` on macOS 26, iOS 26, and visionOS 26
/// without requiring model downloads or MLX GPU memory. Because `LanguageModelSession.streamResponse(to:options:)`
/// yields cumulative text snapshots, this adapter computes incremental text deltas via
/// `SnapshotDeltaExtractor` so callers receive standard token/chunk streams.
///
/// Each call to ``generate(prompt:options:)`` or ``generateStream(prompt:options:)`` creates a fresh
/// `LanguageModelSession` so concurrent or multi-turn stateless callers (such as `ReActAgent`) do not collide
/// or accumulate duplicate transcript entries.
public final class FoundationModelsLLM: ContextWindowReportingLLMModel, Sendable {
    /// Default context window size in tokens measured for Apple Foundation Models (8,192 tokens).
    public static let defaultContextSize: Int = 8_192

    /// Runtime availability status of the on-device Apple Foundation Models backend.
    public enum Availability: Sendable, Equatable {
        /// Apple Intelligence and the on-device language model are available for inference.
        case available
        /// The on-device language model cannot be used right now, with a human-readable reason.
        case unavailable(reason: String)
    }

    /// Whether the default on-device `SystemLanguageModel` is currently available for inference.
    public static var isAvailable: Bool {
        SystemLanguageModel.default.isAvailable
    }

    /// Checks the current runtime availability of the on-device `SystemLanguageModel`.
    /// - Parameter useCase: Target system language model use case (default: `.general`).
    /// - Returns: `.available` when ready, or `.unavailable(reason:)` describing why inference cannot run.
    public static func checkAvailability(
        useCase: SystemLanguageModel.UseCase = .general
    ) -> Availability {
        let model = useCase == .general ? SystemLanguageModel.default : SystemLanguageModel(useCase: useCase)
        return availability(for: model)
    }

    /// Optional system instructions supplied to each `LanguageModelSession`.
    public let instructions: String?

    /// Target system language model specialization.
    public let useCase: SystemLanguageModel.UseCase

    /// Maximum combined prompt and response token capacity reported by `SystemLanguageModel`
    /// (falls back to ``defaultContextSize`` of `8_192` if the runtime reports a non-positive value).
    public let contextSize: Int

    private let systemModel: SystemLanguageModel

    /// Creates an on-device Apple Foundation Models backend wrapper.
    /// - Parameters:
    ///   - instructions: Optional system instructions applied to each `LanguageModelSession`.
    ///   - useCase: System model specialization (default: `.general`).
    ///   - guardrails: Content safety guardrails configuration (default: `.default`).
    public init(
        instructions: String? = nil,
        useCase: SystemLanguageModel.UseCase = .general,
        guardrails: SystemLanguageModel.Guardrails = .default
    ) {
        self.instructions = instructions
        self.useCase = useCase
        let model = SystemLanguageModel(useCase: useCase, guardrails: guardrails)
        self.systemModel = model
        let reportedContext = model.contextSize
        self.contextSize = reportedContext > 0 ? reportedContext : Self.defaultContextSize
    }

    /// Generates incremental text deltas asynchronously for a prompt.
    ///
    /// Pre-flight errors (cancellation, negative `maxTokens`, or unavailable Apple Intelligence) throw
    /// before the stream is returned. Errors encountered mid-stream terminate the stream cleanly; use
    /// ``generateStream(prompt:options:)`` when streaming errors should be thrown to the caller.
    ///
    /// - Parameters:
    ///   - prompt: Input text prompt.
    ///   - options: Sampling, token budget, and stop-sequence options.
    /// - Returns: An `AsyncStream` emitting incremental text deltas.
    /// - Throws: ``GenerationError/invalidMaxTokens(_:)``, ``FoundationModelsLLMError/unavailable(reason:)``,
    ///   or `CancellationError`.
    public func generate(prompt: String, options: LLMOptions = LLMOptions()) async throws -> AsyncStream<String> {
        try Task.checkCancellation()
        guard options.maxTokens >= 0 else {
            throw GenerationError.invalidMaxTokens(options.maxTokens)
        }
        if case .unavailable(let reason) = Self.availability(for: systemModel) {
            throw FoundationModelsLLMError.unavailable(reason: reason)
        }
        if options.maxTokens == 0 {
            return AsyncStream { $0.finish() }
        }

        let session = LanguageModelSession(model: systemModel, instructions: instructions)
        let fmOptions = Self.makeGenerationOptions(from: options)

        return AsyncStream { continuation in
            let task = Task {
                defer { continuation.finish() }
                var previousSnapshot = ""
                var stopBuffer = StopSequenceBuffer(stopSequences: options.stopSequences)
                do {
                    let responseStream = session.streamResponse(to: prompt, options: fmOptions)
                    for try await snapshot in responseStream {
                        if Task.isCancelled { break }
                        let current = snapshot.content
                        let delta = SnapshotDeltaExtractor.extractDelta(previous: previousSnapshot, current: current)
                        previousSnapshot = current
                        guard !delta.isEmpty else { continue }
                        let (emitted, stopped) = stopBuffer.append(delta)
                        if let emitted, !emitted.isEmpty {
                            continuation.yield(emitted)
                        }
                        if stopped { break }
                    }
                    if !Task.isCancelled, let tail = stopBuffer.finish(), !tail.isEmpty {
                        continuation.yield(tail)
                    }
                } catch {
                    // AsyncStream cannot throw; callers requiring stream errors use generateStream(prompt:options:).
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// Generates incremental text deltas in a throwing stream, surfacing availability and runtime failures.
    /// - Parameters:
    ///   - prompt: Input text prompt.
    ///   - options: Sampling, token budget, and stop-sequence options.
    /// - Returns: An `AsyncThrowingStream` emitting incremental text deltas.
    public func generateStream(
        prompt: String,
        options: LLMOptions = LLMOptions()
    ) -> AsyncThrowingStream<String, any Error> {
        let model = systemModel
        let systemInstructions = instructions

        return AsyncThrowingStream { continuation in
            do {
                try Task.checkCancellation()
                guard options.maxTokens >= 0 else {
                    throw GenerationError.invalidMaxTokens(options.maxTokens)
                }
                if case .unavailable(let reason) = Self.availability(for: model) {
                    throw FoundationModelsLLMError.unavailable(reason: reason)
                }
                if options.maxTokens == 0 {
                    continuation.finish()
                    return
                }

                let session = LanguageModelSession(model: model, instructions: systemInstructions)
                let fmOptions = Self.makeGenerationOptions(from: options)

                let task = Task {
                    var previousSnapshot = ""
                    var stopBuffer = StopSequenceBuffer(stopSequences: options.stopSequences)
                    do {
                        let responseStream = session.streamResponse(to: prompt, options: fmOptions)
                        for try await snapshot in responseStream {
                            try Task.checkCancellation()
                            let current = snapshot.content
                            let delta = SnapshotDeltaExtractor.extractDelta(previous: previousSnapshot, current: current)
                            previousSnapshot = current
                            guard !delta.isEmpty else { continue }
                            let (emitted, stopped) = stopBuffer.append(delta)
                            if let emitted, !emitted.isEmpty {
                                continuation.yield(emitted)
                            }
                            if stopped { break }
                        }
                        try Task.checkCancellation()
                        if let tail = stopBuffer.finish(), !tail.isEmpty {
                            continuation.yield(tail)
                        }
                        continuation.finish()
                    } catch {
                        if Task.isCancelled || error is CancellationError {
                            continuation.finish(throwing: CancellationError())
                        } else {
                            continuation.finish(throwing: Self.mapError(error))
                        }
                    }
                }
                continuation.onTermination = { _ in task.cancel() }
            } catch {
                continuation.finish(throwing: error)
            }
        }
    }

    internal static func makeGenerationOptions(from options: LLMOptions) -> FoundationModels.GenerationOptions {
        let temp = Double(options.sampling.temperature)
        let validTemperature: Double? = temp.isFinite ? max(0.0, temp) : nil

        let samplingMode: FoundationModels.GenerationOptions.SamplingMode?
        if let validTemperature, validTemperature == 0.0 {
            samplingMode = .greedy
        } else if options.sampling.topK > 0 {
            samplingMode = .random(top: options.sampling.topK, seed: options.sampling.seed)
        } else if options.sampling.topP > 0.0, options.sampling.topP < 1.0 {
            samplingMode = .random(probabilityThreshold: Double(options.sampling.topP), seed: options.sampling.seed)
        } else if let seed = options.sampling.seed {
            samplingMode = .random(probabilityThreshold: 1.0, seed: seed)
        } else {
            samplingMode = nil
        }

        #if compiler(>=6.4)
        return FoundationModels.GenerationOptions(
            samplingMode: samplingMode,
            temperature: validTemperature,
            maximumResponseTokens: options.maxTokens
        )
        #else
        return FoundationModels.GenerationOptions(
            sampling: samplingMode,
            temperature: validTemperature,
            maximumResponseTokens: options.maxTokens
        )
        #endif
    }

    private static func availability(for model: SystemLanguageModel) -> Availability {
        switch model.availability {
        case .available:
            return .available
        case .unavailable(let reason):
            let message: String
            switch reason {
            case .deviceNotEligible:
                message = "This device does not support Apple Intelligence."
            case .appleIntelligenceNotEnabled:
                message = "Apple Intelligence is not enabled on this device."
            case .modelNotReady:
                message = "The on-device language model assets are not ready yet."
            @unknown default:
                message = "The on-device language model is unavailable."
            }
            return .unavailable(reason: message)
        }
    }

    private static func mapError(_ error: any Error) -> any Error {
        if error is CancellationError || error is FoundationModelsLLMError || error is GenerationError {
            return error
        }
        return FoundationModelsLLMError.generationFailed(error.localizedDescription)
    }
}

#endif // canImport(FoundationModels)
