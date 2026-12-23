# Exporting YOLOX to Core ML and ONNX

Run a YOLOX model outside MLX: with Core ML on iPhone, iPad and Mac, or with any ONNX runtime.

## Overview

``YOLOXModel/exportCoreML(to:inputWidth:inputHeight:input:decode:classNames:)`` writes a Core ML
model (`.mlmodel`), and ``YOLOXModel/exportONNX(to:inputWidth:inputHeight:decode:)`` writes an
ONNX model (IR 8, opset 13). ``YOLOXDetector`` has shortcuts that export at the detector's input
size:

```swift
import Foundation
import SwiftVision

let detector = try YOLOXDetector(size: .nano, weightsURL: URL(fileURLWithPath: "yolox_nano.safetensors"))
try detector.exportCoreML(to: URL(fileURLWithPath: "YOLOXNano.mlmodel"))
try detector.writeMLPackage(to: URL(fileURLWithPath: "YOLOXNano.mlpackage"))
let compiledURL = try await detector.exportCompiledCoreML(to: URL(fileURLWithPath: "YOLOXNano.mlmodelc"))
try detector.exportONNX(to: URL(fileURLWithPath: "yolox_nano.onnx"))
```

A model you trained with ``YOLOXTrainer`` exports the same way: call
``YOLOXTrainer/detector(best:confidenceThreshold:iouThreshold:)`` first, or export the ``YOLOXModel`` directly.

The export folds each BatchNorm into its convolution. The file therefore holds inference weights
only and cannot be trained further.

### Input

The network expects what ``YOLOXDetector`` gives it:

- the image letterboxed to the export size (scaled to fit, padded at the right and bottom with
  grey 114; see ``Letterbox``);
- **BGR** channels with values from 0 to 255, not normalised.

Core ML models take an image named `images` by default. Core ML converts a `CVPixelBuffer` or
`CGImage` to BGR itself, but it does not letterbox. Pass `input: .multiArray` to take a `Float32`
array `[1, 3, height, width]` instead. The ONNX model always takes that array.

The width and height must be multiples of 32.

### Output

Both formats return `output`, `[1, anchors, 5 + classes]`, with one row for each anchor of the
three levels (strides 8, 16 and 32). Each row holds:

- the box. With `decode: true` (the default) it is `(cx, cy, w, h)` in input pixels, as
  ``YOLOXModel/callAsFunction(_:)`` returns it. With `decode: false` it is the raw offsets of
  ``YOLOXModel/rawOutputs(_:)``, as YOLOX's own `export_onnx.py` writes them;
- objectness, after a sigmoid;
- one score per class, after a sigmoid.

The model does not threshold or suppress boxes. Do what ``YOLOXDetector`` does:

1. score each anchor as `objectness × class score`;
2. keep the scores above your threshold;
3. apply ``NonMaximumSuppression``;
4. undo the letterbox to get image coordinates.

``YOLOXDetector/exportCoreML(to:input:)`` stores the class names in the model's metadata under
`classes`, one per line.

### Accuracy

The exported models are checked against the MLX network on random inputs:

- Core ML on the CPU, with the official YOLOX-Nano and YOLOX-S weights: within `1e-4`;
- ONNX in onnxruntime: within `1e-6`. `scripts/yolox/check_onnx_export.py` repeats this check.

On the GPU or Neural Engine, Core ML may compute in Float16, which changes the scores slightly.

## Topics

### Export

- ``YOLOXModel/exportCoreML(to:inputWidth:inputHeight:input:decode:classNames:)``
- ``YOLOXModel/exportONNX(to:inputWidth:inputHeight:decode:)``
- ``YOLOXDetector/exportCoreML(to:input:)``
- ``YOLOXDetector/writeMLPackage(to:input:author:description:)``
- ``YOLOXDetector/exportCompiledCoreML(to:input:author:description:)``
- ``YOLOXDetector/exportONNX(to:)``
- ``YOLOXCoreMLInput``
