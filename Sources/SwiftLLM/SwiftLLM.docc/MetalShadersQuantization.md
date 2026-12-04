# Native Metal MSL Shaders for Quantized LLMs

Hardware dequantization and matrix-vector (GEMV) kernels for 4-bit and 8-bit quantized weights on the Apple Silicon GPU.

## Overview

Large language models like Llama 3, Mistral, and DeepSeek require massive memory bandwidth. Weight-only quantization (such as GGUF Q4_0 and Q8_0) compresses 16-bit floating-point weights into 4-bit or 8-bit integer blocks with group scaling factors, reducing memory footprint by 50% to 75%.

`SwiftLLM` implements Metal Shading Language (MSL) kernels that dequantize Q4_0 and Q8_0 blocks and compute matrix-vector products (GEMV) directly on the Apple Silicon GPU.

## Architecture

```
Packed Quantized Weights [Q4_0 / Q8_0]   Scale Factors [FP16]   Input Activations [FP32]
                 │                               │                        │
                 └───────────────────────┬───────┴────────────────────────┘
                                         ▼
                   Metal Compute Command Encoder
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 ▼                                               ▼
     MSL Kernel: gemv_q4_0                           MSL Kernel: gemv_q8_0
   - Unpack 4-bit nibbles (w - 8)                  - Load signed 8-bit integers
   - Multiply by group FP16 scale                  - Multiply by group FP16 scale
   - Accumulate with input vector                  - Accumulate with input vector
                 │                                               │
                 └───────────────────────┬───────────────────────┘
                                         ▼
                            Output Activation Vector
                               (Unified Memory)
```

## Shipped Kernels: Quantized GEMV

`QuantizedLinear.forwardMetal` compiles two kernels from inline Metal source at runtime: `gemv_q4_0` and `gemv_q8_0`. Each GPU thread computes one output row, dequantizing the packed blocks with their per-block scale while it accumulates the dot product. These are matrix-vector kernels, sized for single-token decoding.

> Note: `Sources/SwiftLLM/Kernels/QuantizedGEMM.metal` also contains a `gemm_simdgroup_q4_0` sketch that uses `simdgroup_matrix` 8x8 tiles. That file is excluded from the build and kept for reference only; SwiftSci 3.15.1 does not ship a SIMD-group GEMM kernel.

## Swift API Integration: From QuantizedTensor to Metal GEMV

`SwiftLLM` connects parsed weight storage to GPU execution. The file is memory-mapped (`.mappedIfSafe`), and the separated weight and scale buffers are copied once when they are uploaded:

$$\text{GGUF File} \xrightarrow{\text{GGUFParser}} \text{QuantizedTensor} \xrightarrow{\text{extractSeparatedBuffers}} \text{QuantizedLinear.forwardMetal} \xrightarrow{\text{MSL GEMV}} \text{Output Activation}$$

### 1. Extracting Separated Buffers from QuantizedTensor

`QuantizedTensor` preserves the raw binary layout (e.g. 18-byte Q4_0 blocks) with `QuantizedLayoutMetadata`, allowing separation of packed weights and scale factors:

<!-- docc-snippet-setup
let parsedWeights = try GGUFParser.parse(url: URL(fileURLWithPath: "model-q4_0.gguf"))
-->
```swift
import Foundation
import SwiftLLM

// 1. Load tensor from parsed GGUF dictionary
guard let tensor = parsedWeights["blk.0.attn_q.weight"],
      let buffers = tensor.extractSeparatedBuffers() else {
    fatalError("Failed to extract quantized buffers")
}

let packedWeights: Data = buffers.weights
let packedScales: Data = buffers.scales
```

### 2. Direct Metal Kernel Execution via QuantizedLinear

`QuantizedLinear` encapsulates both MLX-accelerated layer evaluations and native Metal MSL shader execution (`gemv_q4_0`, `gemv_q8_0`):

<!-- docc-snippet-setup
let tensor = try GGUFParser.parse(url: URL(fileURLWithPath: "model-q4_0.gguf"))["blk.0.attn_q.weight"]!
let (packedWeights, packedScales) = tensor.extractSeparatedBuffers()!
let inputActivations = [Float](repeating: 0.01, count: 4096)
-->
```swift
// 2. Initialize layer geometry and scheme
let linear = QuantizedLinear(
    inFeatures: 4096,
    outFeatures: 4096,
    scheme: .q4_0,
    weight: tensor.dequantizeToFloat(), // MLXArray fallback/graph evaluation
    scales: MLXArray(0.0)
)

// 3. Direct Metal GEMV execution without CPU round-trips or allocations
let outputActivations: [Float] = try linear.forwardMetal(
    inVector: inputActivations,
    rawWeights: packedWeights,
    rawScalesData: packedScales
)
```

> Note: `forwardMetal` runs packed Q4_0/Q8_0 Metal MSL kernels directly on packed bytes. Invoking `QuantizedLinear` via `callAsFunction` or `TransformerDecoder.loadWeights(_: [String: QuantizedTensor])` executes the Float32 `MLXArray` dequantized fallback; full-model packed 4-bit/8-bit execution in `TransformerDecoder` uses `loadWeights(_: [String: MLXArray])` / `loadQuantizedWeights(_:)` backed by `MLXNN.QuantizedLinear`.

## Topics

### Quantization & Metal Execution
- ``QuantizedTensor``
- ``QuantizedLayoutMetadata``
- ``QuantizedLinear``
- ``QuantizationScheme``
- ``MetalQuantizedEngine``
- ``MetalQuantizedError``
