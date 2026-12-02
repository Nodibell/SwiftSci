# Deep Convolutional U-Net Semantic Segmentation

Train and deploy deep convolutional U-Net neural networks for image segmentation directly on Apple Silicon MLX GPU.

## Overview

The U-Net architecture is the gold standard for semantic image segmentation, consisting of a contracting path (encoder) to capture context and a symmetric expanding path (decoder) for precise spatial localization, linked via skip connections.

```
Input Image ──► [ DoubleConv ] ────────────────────── Skip ─────────────────────► [ Up + Conv ] ──► Mask
                     │                                                                ▲
                  [ Down ] ──► [ DoubleConv ] ──────── Skip ───────► [ Up + Conv ] ───┘
                                   │                                     ▲
                                [ Down ] ──► [ Bottleneck Conv ] ────────┘
```

## 1. Initializing and Running U-Net

```swift
import SwiftVision

// Initialize U-Net on Apple Silicon Metal GPU (binary segmentation: background + foreground)
let unet = UNetArchitecture(inChannels: 3, numClasses: 2, baseChannels: 32)

// Forward pass on an NHWC image tensor (Batch x Height x Width x Channels)
let image = try ImageDataset.load(from: URL(fileURLWithPath: "sample.jpg"))
let imageTensor = MLXArray(image.data.map(Float.init), [1, image.height, image.width, image.channels])
let maskOutput = unet(imageTensor)   // [1, H, W, numClasses] logits

print("Output mask dimensions: \(maskOutput.shape)")
```

## Topics

### Vision Network Types
- ``UNetArchitecture``
- ``UNetDoubleConv``
- ``UNetDown``
- ``UNetUp``
- ``UNetOutConv``
