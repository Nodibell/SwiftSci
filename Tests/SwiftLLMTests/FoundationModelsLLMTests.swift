import Foundation
import Testing
@testable import SwiftLLM

@Suite("FoundationModelsLLM & Cumulative Snapshot Delta Tests")
struct FoundationModelsLLMTests {

    // MARK: - Pure-Swift SnapshotDeltaExtractor Tests

    @Test("Delta extraction handles empty, first, incremental, and duplicate snapshots")
    func testSnapshotDeltaMonotonic() {
        #expect(SnapshotDeltaExtractor.extractDelta(previous: "", current: "") == "")
        #expect(SnapshotDeltaExtractor.extractDelta(previous: "", current: "Hello") == "Hello")
        #expect(SnapshotDeltaExtractor.extractDelta(previous: "Hello", current: "Hello, world!") == ", world!")
        #expect(SnapshotDeltaExtractor.extractDelta(previous: "Hello, world!", current: "Hello, world!") == "")
    }

    @Test("Delta extraction handles multi-scalar Unicode and emoji boundaries safely")
    func testSnapshotDeltaUnicodeAndEmoji() {
        #expect(SnapshotDeltaExtractor.extractDelta(previous: "Café", current: "Café ☕️") == " ☕️")
        #expect(SnapshotDeltaExtractor.extractDelta(previous: "Hello 🌍", current: "Hello 🌍🚀") == "🚀")
        // Combining-character grapheme cluster expansion (👍 -> 👍🏽) stays on valid String.Index boundaries
        let expanded = SnapshotDeltaExtractor.extractDelta(previous: "👍", current: "👍🏽")
        #expect(expanded == "👍🏽")
    }

    @Test("Delta extraction handles non-monotonic prefix rewrites and shorter snapshots without crashing")
    func testSnapshotDeltaNonMonotonicRewrite() {
        #expect(SnapshotDeltaExtractor.extractDelta(previous: "The answer is 5", current: "The answer is 42") == "42")
        #expect(SnapshotDeltaExtractor.extractDelta(previous: "Hello world", current: "Hello") == "")
        #expect(SnapshotDeltaExtractor.extractDelta(previous: "abc", current: "xyz") == "xyz")
    }

    // MARK: - Pure-Swift StopSequenceBuffer Tests

    @Test("StopSequenceBuffer emits text without holding back when no stop sequences are configured")
    func testStopSequenceBufferPassthrough() {
        var buffer = StopSequenceBuffer(stopSequences: ["", ""])
        let first = buffer.append("Hello")
        #expect(first.emitted == "Hello")
        #expect(!first.stopped)
        let second = buffer.append(" world")
        #expect(second.emitted == " world")
        #expect(!second.stopped)
        #expect(buffer.finish() == nil)
    }

    @Test("StopSequenceBuffer detects stop sequences split across delta boundaries")
    func testStopSequenceBufferSplitMatch() {
        var buffer = StopSequenceBuffer(stopSequences: ["\nObservation:"])
        var collected = ""

        for chunk in ["Thought: ok\nOb", "serva", "tion: ignored tail", " more"] {
            let (emitted, stopped) = buffer.append(chunk)
            if let emitted { collected += emitted }
            if stopped { break }
        }
        if let tail = buffer.finish() {
            collected += tail
        }

        #expect(collected == "Thought: ok")
    }

    @Test("StopSequenceBuffer flushes partial non-matching suffix at end of stream")
    func testStopSequenceBufferFlushesTail() {
        var buffer = StopSequenceBuffer(stopSequences: ["STOP"])
        var collected = ""

        for chunk in ["Answer is ", "ST", "AR"] {
            let (emitted, stopped) = buffer.append(chunk)
            if let emitted { collected += emitted }
            #expect(!stopped)
        }
        if let tail = buffer.finish() {
            collected += tail
        }
        #expect(collected == "Answer is STAR")
    }

    // MARK: - FoundationModelsLLM Tests

    #if canImport(FoundationModels)
    @Test("Availability API, contextSize, and protocol existential conformance")
    func testAvailabilityContextAndConformance() async {
        let model = FoundationModelsLLM(instructions: "You are a helpful scientific assistant.")
        let existential: any LLMModel = model
        let bounded: any ContextWindowReportingLLMModel = model

        #expect(model.contextSize == 8_192 || model.contextSize > 0)
        #expect(bounded.contextSize == model.contextSize)
        #expect(model.instructions == "You are a helpful scientific assistant.")
        #expect(type(of: existential) == FoundationModelsLLM.self)

        let availability = FoundationModelsLLM.checkAvailability()
        switch availability {
        case .available:
            #expect(FoundationModelsLLM.isAvailable)
        case .unavailable(let reason):
            #expect(!reason.isEmpty)
            #expect(!FoundationModelsLLM.isAvailable)
        }
    }

    @Test("GenerationOptions mapping maps greedy, topK, topP, and maximumResponseTokens")
    func testGenerationOptionsMapping() {
        let greedyOpts = LLMOptions(sampling: .greedy, maxTokens: 42)
        let mappedGreedy = FoundationModelsLLM.makeGenerationOptions(from: greedyOpts)
        #expect(mappedGreedy.temperature == 0.0)
        #expect(mappedGreedy.maximumResponseTokens == 42)
        #if compiler(>=6.4)
        #expect(mappedGreedy.samplingMode == .greedy)
        #else
        #expect(mappedGreedy.sampling == .greedy)
        #endif

        let topKOpts = LLMOptions(
            sampling: SamplingConfiguration(temperature: 0.5, topK: 25, topP: 0.9, seed: 7),
            maxTokens: 128
        )
        let mappedTopK = FoundationModelsLLM.makeGenerationOptions(from: topKOpts)
        #expect(mappedTopK.maximumResponseTokens == 128)
        #if compiler(>=6.4)
        #expect(mappedTopK.samplingMode == .random(top: 25, seed: 7))
        #else
        #expect(mappedTopK.sampling == .random(top: 25, seed: 7))
        #endif

        let topPOpts = LLMOptions(
            sampling: SamplingConfiguration(temperature: 0.8, topK: 0, topP: 0.85, seed: 11),
            maxTokens: 64
        )
        let mappedTopP = FoundationModelsLLM.makeGenerationOptions(from: topPOpts)
        #expect(mappedTopP.maximumResponseTokens == 64)
        #if compiler(>=6.4)
        #expect(mappedTopP.samplingMode == .random(probabilityThreshold: Double(Float(0.85)), seed: 11))
        #else
        #expect(mappedTopP.sampling == .random(probabilityThreshold: Double(Float(0.85)), seed: 11))
        #endif
    }

    @Test("Invalid maxTokens and pre-cancelled requests fail cleanly before inference")
    func testValidationAndCancellation() async throws {
        let model = FoundationModelsLLM()

        await #expect(throws: GenerationError.invalidMaxTokens(-1)) {
            _ = try await model.generate(prompt: "Hi", options: LLMOptions(maxTokens: -1))
        }

        let cancelledTask = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await model.generate(prompt: "Hi", options: LLMOptions(maxTokens: 8))
        }
        await #expect(throws: CancellationError.self) {
            _ = try await cancelledTask.value
        }

        if FoundationModelsLLM.isAvailable {
            let emptyStream = try await model.generate(prompt: "Hi", options: LLMOptions(maxTokens: 0))
            var chunks: [String] = []
            for await chunk in emptyStream {
                chunks.append(chunk)
            }
            #expect(chunks.isEmpty)
        } else {
            await #expect(throws: FoundationModelsLLMError.self) {
                _ = try await model.generate(prompt: "Hi", options: LLMOptions(maxTokens: 8))
            }
        }
    }

    @Test("Live smoke test generates non-empty output when Apple Intelligence is available")
    func testLiveSmokeGeneration() async throws {
        guard FoundationModelsLLM.isAvailable else {
            return
        }

        let model = FoundationModelsLLM(instructions: "Follow instructions strictly and concisely.")
        let stream = try await model.generate(
            prompt: "Reply with only the number 4.",
            options: LLMOptions(sampling: .greedy, maxTokens: 16)
        )

        var output = ""
        for await delta in stream {
            output += delta
        }
        #expect(!output.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    }
    #endif
}
