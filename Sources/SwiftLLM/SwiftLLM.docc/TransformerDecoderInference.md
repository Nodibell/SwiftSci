# Autoregressive Transformer Decoder Inference

Execute two-stage autoregressive generation with full prompt prefill and incremental single-token decoding using Apple Silicon KV-caching.

## Overview

`SwiftLLM` implements modern decoder-only causal transformer architectures (such as Llama 3, Mistral, and Gemma) leveraging MLX unified memory acceleration on Apple Silicon GPUs. Inference is divided into two distinct computational phases:

1. **Prompt Prefill Phase (`offset: 0`, full prompt)**: Processes all initial prompt tokens in parallel, computing attention matrices and populating the key-value cache across all transformer layers.
2. **Incremental Decoding Phase (`offset: caches[0].count`, one token)**: Processes a single token per step, computing query projections and attending over the accumulated key-value history ($O(N)$ attention over cached history, avoiding repeated full-sequence forward passes).

---

## 1. Two-Stage Generation Loop

The following complete example demonstrates configuring a model, prefilling the KV-cache, and executing an autoregressive generation loop:

```swift
import Foundation
import SwiftLLM
import MLX

let decoder = try TransformerDecoder.load(directory: URL(fileURLWithPath: "Llama-3.2-1B-Instruct"))
let caches = decoder.layers.map { _ in KVCache() }   // one cache per decoder layer
let sampling = SamplingConfiguration(temperature: 0.7, topK: 40, topP: 0.9, repetitionPenalty: 1.1)

let promptTokens = decoder.tokenizer.encode(text: "The capital of France is")
var generatedTokens = promptTokens
let maxNewTokens = 64

// Stage 1: prefill the whole prompt once; logits has shape [1, promptLength, vocabSize]
let promptLogits = decoder.forward(MLXArray(promptTokens, [1, promptTokens.count]), caches: caches, offset: 0)
var nextToken = Sampler.sample(logits: promptLogits[0, promptTokens.count - 1], config: sampling, pastTokens: generatedTokens)

// Stage 2: feed one new token per step; the caches supply all earlier keys and values
for _ in 0..<maxNewTokens {
    if decoder.config.eosTokenIDs.contains(nextToken) { break }
    generatedTokens.append(nextToken)
    let stepLogits = decoder.forward(MLXArray([nextToken], [1, 1]), caches: caches, offset: caches[0].count)
    nextToken = Sampler.sample(logits: stepLogits[0, 0], config: sampling, pastTokens: generatedTokens)
}

print(decoder.tokenizer.decode(tokens: Array(generatedTokens.dropFirst(promptTokens.count))))
```

---

## 2. Rotary Position Embeddings (RoPE) During Incremental Decoding

During single-token decoding, the `offset` passed to `forward(_:caches:offset:)` sets the position, so position frequencies must match the actual sequential position in the generated sequence rather than index `0`. 

`RoPEEmbedding` applies the rotation starting at its `offset` argument:

<!-- docc-snippet-setup
let rope = try RoPEEmbedding(dimensions: 64)
let query = MLXRandom.normal([1, 8, 1, 64])   // [batch, heads, seq, headDim]
let caches = [KVCache()]
-->
```swift
// position = offset + tokenIndex
let rotatedQ = rope(query, offset: caches[0].count)
```

Because `KVCache.count` reports the number of cached positions, passing it as the `offset` makes positions continue from the end of the prefill through every generated token.

---

## 3. High-Level Streaming API

For streaming applications, `LLMModel` wraps the decoder and cache lifecycle into an asynchronous sequence:

```swift
import Foundation
import SwiftLLM

let model = try TransformerDecoder.load(directory: URL(fileURLWithPath: "Llama-3.2-1B-Instruct"))
let options = LLMOptions(
    sampling: SamplingConfiguration(temperature: 0.7, topK: 40, topP: 0.9),
    maxTokens: 128
)

for try await token in model.generateStream(prompt: "Explain rotary embeddings:", options: options) {
    print(token, terminator: "")
}
```

---

## Topics

### Core Inference Components
- ``TransformerDecoder``
- ``KVCache``
- ``PagedKVCache``
- ``LLMConfig``
- ``RoPEEmbedding``

### Sampling & Decoding
- ``Sampler``
- ``SamplingConfiguration``
- ``LLMOptions``
- <doc:TransformerDecoderArchitecture>
- <doc:SamplingAndDecodingStrategies>
