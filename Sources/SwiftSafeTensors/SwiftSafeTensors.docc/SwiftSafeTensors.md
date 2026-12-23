# ``SwiftSafeTensors``

@Metadata {
    @Available(macOS, introduced: "26.0")
    @Available(iOS, introduced: "26.0")
    @Available(iPadOS, introduced: "26.0")
    @Available(visionOS, introduced: "26.0")
}

Read and write SafeTensors files in plain Swift, on every Apple platform, without MLX.

## Overview

SafeTensors is the weight format of Hugging Face and of many model zoos: an 8-byte
header length, a JSON header that describes each tensor, then the raw tensor bytes.
It contains no executable code, unlike PyTorch's pickled `.pth` files.

`SwiftSafeTensors` memory-maps a file, validates every header entry (dtype, shape,
byte range, overlaps) and exposes each tensor as a ``SafeTensor`` without copying
its bytes. ``SafeTensor/floats()`` decodes `F32`, `F16`, `BF16` and `F64` tensors.
Writing is deterministic, so the same tensors always produce the same file.

```swift
import Foundation
import SwiftSafeTensors

let weightsURL = URL(fileURLWithPath: "yolox_s.safetensors")
let file = try SafeTensorsFile(contentsOf: weightsURL)
for (name, tensor) in file.tensors.sorted(by: { $0.key < $1.key }) {
    print(name, tensor.dtype.rawValue, tensor.shape)
}
let stem = try file.tensors["backbone.backbone.stem.conv.conv.weight"]?.floats()
```

SwiftLLM's `SafeTensorsParser` reads checkpoints with this module and converts the
tensors to `MLXArray`. SwiftVision's YOLOX detector loads its weights with it.

### YOLOX weights

`scripts/yolox/convert_yolox_weights.py` converts the official YOLOX checkpoints
(Megvii, Apache-2.0) to `.safetensors`, checks that every tensor survives the round
trip, and writes a manifest with each tensor's SHA-256. The files keep the Apache-2.0
license; their `__metadata__` names the source checkpoint and its SHA-256.

## Topics

### Files

- ``SafeTensorsFile``
- ``SafeTensor``
- ``SafeTensorsDType``

### Errors

- ``SafeTensorsError``
