# ``SwiftYOLO``

YOLOv8 and YOLO11 detection and classification on MLX, licensed under the GNU AGPL-3.0.

## Overview

`SwiftYOLO` is a Swift/MLX port of Ultralytics YOLO and, unlike the rest of SwiftSci, is licensed under the GNU AGPL-3.0 (see `NOTICE` and `LICENSE-AGPL-3.0`). It builds on `SwiftVision` for images, boxes and datasets. For a detector under a permissive license, use ``SwiftVision/YOLOXDetector`` in `SwiftVision`.

### Key Capabilities

- **YOLOv8 and YOLO11 detection and classification**: ``YOLODetector`` and ``YOLOClassifier`` for every Ultralytics size (`n`–`x`, ``YOLOScale``, ``YOLOArchitecture``) reproduce Ultralytics outputs on real weights, train on MLX with the Ultralytics recipe, evaluate mAP and top-k accuracy, save checkpoints, and export ONNX and Core ML. See <doc:TrainingYOLOModels>.
- **YOLOv8-Seg building blocks**: a ``YOLOSegHead`` module (prototype masks at `160x160` for a 640 input) and `YOLOSegHead.decodeMask`. There is no end-to-end segmentation detector or segmentation weight loader.
- **ONNX weight parsing**: ``ONNXWeightReader`` reads model weights from ONNX files into `[String: MLXArray]`.
- **Letterbox preprocessor**: ``YOLOPreprocessor`` resizes with `(114, 114, 114)` grey padding and normalizes.
- **SIMD non-maximum suppression**: `NonMaximumSuppression.filter(boxes:iouThreshold:scoreThreshold:)` for `BoundingBox` and `BoundingBoxSIMD`. See <doc:ObjectDetectionOptimizations>.
- **High-level detection**: `NeuralObjectDetector(yoloDetector:)` wraps a ``YOLODetector`` for detection and dataset evaluation.

### Example Usage

```swift
import SwiftYOLO

let detector = YOLODetector(confidenceThreshold: 0.25, iouThreshold: 0.45)
try await detector.loadWeights(contentsOf: URL(fileURLWithPath: "yolov8n.onnx"))
let detections = try await detector.detect(imageURL: URL(fileURLWithPath: "image.jpg"))
```

## Topics

### Guides & Tutorials
- <doc:YOLOv8ObjectDetection>
- <doc:TrainingYOLOModels>
- <doc:RealTimeYOLOInference>
- <doc:ObjectDetectionOptimizations>
