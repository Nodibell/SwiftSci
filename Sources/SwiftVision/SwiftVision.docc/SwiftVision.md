# ``SwiftVision``

Computer Vision Neural Inference, Object Detection & Image Datasets.

## Overview

`SwiftVision` provides GPU-accelerated computer vision neural architectures: native MLX YOLOv8 detection and classification (inference, training, evaluation and ONNX / Core ML export for every size), native ONNX weight parsing, U-Net semantic segmentation, and dataset preprocessing pipelines.

### Key Capabilities

- **Pure-Swift Non-Maximum Suppression**: Native `NonMaximumSuppression.filter` algorithm with `BoundingBox.area`, `BoundingBox.iou(with:)` and `BoundingBoxSIMD.intersectionOverUnion(with:)` for efficient detection filtering.
- **YOLOv8 and YOLO11 Detection and Classification**: ``YOLODetector`` and ``YOLOClassifier`` (named `YOLOv8Detector` / `YOLOv8Classifier` before 3.17.0) for every Ultralytics size (`n`–`x`, ``YOLOScale``, ``YOLOArchitecture``) reproduce Ultralytics outputs on real weights, train natively on MLX with the Ultralytics recipe, evaluate mAP / top-k accuracy, save checkpoints, and export ONNX and Core ML. See <doc:TrainingYOLOModels>.
- **YOLOv8-Seg Building Blocks**: a `YOLOSegHead` module (prototype masks at `160x160` for a 640 input) and `YOLOSegHead.decodeMask`. There is no end-to-end segmentation detector or segmentation weight loader.
- **CLIP Vision-Language Multimodal Projector**: Dual visual and text linear projection layers (`CLIPProjector`) mapping multi-modal embeddings into a shared latent metric space with temperature-scaled cosine similarity logits and zero-shot softmax classification.
- **ONNX Weight Parsing**: `ONNXWeightReader` native binary Protobuf wire-format parser extracting model weights directly into `[String: MLXArray]` instances.
- **Letterbox Preprocessor**: `YOLOPreprocessor` aspect-ratio preserving resizer with `(114, 114, 114)` gray padding and normalization.
- **Segmentation Models**: `UNetSegmentationModel` neural architecture for semantic image segmentation.
- **Image Datasets**: `ImageDataset` holds one decoded image; `ImageDataset.loadFolder(at:targetSize:classes:)` loads a `<class>/<image>` folder with resizing into an `ImageFolderDataset`, and `YOLOAnnotationParser` reads YOLO-format detection datasets.
- **Evaluation Metrics**: `VisionMetrics.diceCoefficient` and `VisionMetrics.iouScore` for masks, and mAP@50 / mAP@50:95 for detectors.

### Example Usage

```swift
import SwiftVision

// 1. Initialize the YOLOv8n detector and load validated ONNX weights
let detector = YOLODetector(confidenceThreshold: 0.25, iouThreshold: 0.45)
try await detector.loadWeights(contentsOf: URL(fileURLWithPath: "yolov8n.onnx"))

// 2. Run GPU-accelerated object detection (boxes normalized to [0, 1])
let detections = try await detector.detect(imageURL: URL(fileURLWithPath: "image.jpg"))
```

## Topics

### Guides & Tutorials
- <doc:YOLOv8ObjectDetection>
- <doc:TrainingYOLOModels>
- <doc:ImageDatasetsAndSegmentation>
