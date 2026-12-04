# LLM memory harness (G-056 / G-057)

Measures peak memory of `TransformerDecoder.load(directory:maxSeqLen:)` and of cached greedy decoding on synthetic
Llama checkpoints, so two SwiftSci versions can be compared with one harness. No model weights are downloaded.

Build with `xcodebuild` so MLX's Metal library is compiled (a plain `swift build` has no `default.metallib`). The
package identity must be `SwiftSci`, so point `SWIFTSCI_PATH` at a directory named `SwiftSci` (a symlink works):

```bash
cd Benchmarks/LLMMemory
xcodebuild build -scheme LLMMemory -configuration Release -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath .build/xc MTL_FAST_MATH=NO MTL_MATH_MODE=SAFE
BIN=.build/xc/Build/Products/Release/LLMMemory
$BIN make-load /tmp/llm-load      # hidden 4096, 1 layer, RoPE, max_position_embeddings 131072
$BIN make-gen  /tmp/llm-gen       # hidden 1024, 8 layers, 16 heads
$BIN load /tmp/llm-load 131072    # G-057: optional maxSeqLen override
$BIN gen  /tmp/llm-gen 2048       # G-056: cached decode steps
```

Each mode prints MLX peak/active/cache memory, the process `phys_footprint` peak and RSS peak. Run every cell in a
fresh process, on AC power, and repeat it. The 3.16.0 numbers use three runs, and a later check (five runs per
version in rotating order, built from the `v3.14.0`, `v3.15.1` and `v3.16.0` tags) reproduced the MLX figures exactly and the footprints within 0.2%. That check also corrected the
3.14.0 load time, first published as 0.20 s, to 0.22–0.48 s.

3.16.0 measurement (Apple M4 Pro, 24 GiB, AC power, Release, MLX 0.33.0), `v3.14.0` → `3.16.0`:

| Workload | MLX peak | `phys_footprint` peak | Other |
|---|---|---|---|
| Load, `maxSeqLen` 131,072 (G-057) | 2,272 → 224 MB | 2,432 → 230 MB | load 0.22–0.48 → 0.03 s |
| Load, default `maxSeqLen` 8,192 (G-057) | 352 → 224 MB | 510 → 230 MB | |
| 2,048 cached decode steps (G-056) | 513–518 → 470 MB | 17,453–17,476 → 888 MB | MLX buffer cache 17.0 GB → 0.58 GB; 200–239 → 499–502 tok/s |
