# ``SwiftLLM``

@Metadata {
    @Available(macOS, introduced: "26.0")
    @Available(iOS, introduced: "26.0")
    @Available(iPadOS, introduced: "26.0")
    @Available(visionOS, introduced: "26.0")
}

Local Causal Transformer Decoder & Weight Parsers.

## Overview

`SwiftLLM` implements local transformer decoder architectures, MLX GPU integration, and zero-copy model weight parsers.

### Key Capabilities

- **Quantized Metal GPU Execution**: 4-bit / 8-bit quantized linear layers (`QuantizedLinear`) supporting `q4_0`, `q4_1`, `q8_0`, `awq4`, and `awq8` formats with on-the-fly dequantization.
- **Constrained JSON Grammar Decoding**: Token-level state machine (`JSONGrammarDecoder`) that masks logits so the output stays syntactically valid JSON. It does not enforce a schema; decode the finished text with `JSONDecoder` to check fields and types.
- **KV-Caches**: `KVCache`, used by `TransformerDecoder` generation, grows its key/value buffers in 256-token blocks; `PagedKVCache` is a separate page allocator (`pageSize: 16` by default) for multi-sequence experiments.
- **Decoder Architecture**: Causal self-attention, Rotary Position Embeddings (RoPE), and SwiGLU activation functions.
- **Weight Parsers**: Zero-copy `GGUFParser` and `SafeTensorsParser` weight loaders.
- **Token Sampling**: `SamplingConfiguration` provides decoupled temperature, Top-K, Top-P (nucleus), and repetition-penalty controls applied at the logits level before softmax, and an optional `seed` that makes `temperature > 0` generation repeatable.
- **GPU Execution**: UMA unified memory tensor acceleration via MLX integration.
- **Apple Foundation Models Backend (Opt-In)**: `FoundationModelsLLM` wraps Apple's on-device `SystemLanguageModel` (`#if canImport(FoundationModels)`) with `LLMModel` and `ContextWindowReportingLLMModel` conformance (8,192-token context window), runtime availability checking (`FoundationModelsLLM.isAvailable` / `checkAvailability()`), and cumulative-snapshot delta streaming — requiring no model downloads or MLX GPU buffers, and only available on OS 26 Apple Intelligence-capable devices where the feature is enabled.

### Platform Support

- **macOS 26, iOS 26, and iPadOS 26 (with default `MLX` trait)**: `TransformerDecoder`, `QuantizedLinear`, and `SafeTensorsParser` run on the MLX Metal GPU backend on physical Apple Silicon devices (on the iOS simulator, MLX cannot initialize Metal).
- **All platforms (including visionOS 26 and `traits: []`)**: `GGUFParser`, `LLMConfig`, `QuantizedTensor.dequantizedFloats()`, `JSONGrammarDecoder`, and `FoundationModelsLLM` (where Apple Intelligence is available) build without MLX. `MLX` is not linked on visionOS, which builds in CI, runs CPU-only, and has **not been tested on a physical Vision Pro device**.

### Example Usage

```swift
import Foundation
import SwiftLLM

// Load a Hugging Face checkpoint directory (config.json, tokenizer, *.safetensors)
let decoder = try TransformerDecoder.load(directory: URL(fileURLWithPath: "Llama-3.2-1B-Instruct"))

for try await chunk in decoder.generateStream(prompt: "Explain KV caching.", options: LLMOptions(maxTokens: 64)) {
    print(chunk, terminator: "")
}

// Or use Apple's on-device Foundation Models when Apple Intelligence is enabled:
#if canImport(FoundationModels)
if FoundationModelsLLM.isAvailable {
    let fm = FoundationModelsLLM(instructions: "Answer concisely.")
    let stream = try await fm.generate(prompt: "Summarize KV caching in one sentence.")
    for await delta in stream {
        print(delta, terminator: "")
    }
}
#endif
```

## Topics

### Guides & Tutorials
- <doc:TransformerDecoderArchitecture>
- <doc:TransformerDecoderInference>
- <doc:SamplingAndDecodingStrategies>
- <doc:WeightParsingAndSampling>
- <doc:MetalShadersQuantization>
