# ``SwiftLLM``

Local Causal Transformer Decoder & Weight Parsers.

## Overview

`SwiftLLM` implements local transformer decoder architectures, MLX GPU integration, and zero-copy model weight parsers.

### Key Capabilities

- **Quantized Metal GPU Execution**: 4-bit / 8-bit quantized linear layers (`QuantizedLinear`) supporting `q4_0`, `q4_1`, `q8_0`, `awq4`, and `awq8` formats with on-the-fly dequantization.
- **Constrained JSON Grammar Decoding**: Token-level state machine (`JSONGrammarDecoder`) enforcing strict `Codable` JSON schema adherence via logit masking.
- **Dynamic Paged KV-Cache**: Unified memory block allocator (`PagedKVCache`) managing physical pages (`pageSize: 16`) to prevent memory fragmentation.
- **Decoder Architecture**: Causal self-attention, Rotary Position Embeddings (RoPE), and SwiGLU activation functions.
- **Weight Parsers**: Zero-copy `GGUFParser` and `SafeTensorsParser` weight loaders.
- **Token Sampling**: `SamplingConfiguration` provides decoupled temperature, Top-K, Top-P (nucleus), and repetition-penalty controls applied at the logits level before softmax.
- **GPU Execution**: UMA unified memory tensor acceleration via MLX integration.

### Example Usage

```swift
import Foundation
import SwiftLLM

// Load a Hugging Face checkpoint directory (config.json, tokenizer, *.safetensors)
let decoder = try TransformerDecoder.load(directory: URL(fileURLWithPath: "Llama-3.2-1B-Instruct"))

for try await chunk in decoder.generateStream(prompt: "Explain KV caching.", options: LLMOptions(maxTokens: 64)) {
    print(chunk, terminator: "")
}
```

## Topics

### Guides & Tutorials
- <doc:TransformerDecoderArchitecture>
- <doc:TransformerDecoderInference>
- <doc:SamplingAndDecodingStrategies>
- <doc:WeightParsingAndSampling>
- <doc:MetalShadersQuantization>
