# ``SwiftVision``

@Metadata {
    @Available(macOS, introduced: "26.0")
    @Available(iOS, introduced: "26.0")
    @Available(iPadOS, introduced: "26.0")
    @Available(visionOS, introduced: "26.0")
}

Object detection with YOLOX, image datasets, segmentation and vision-language projection.

## Overview

`SwiftVision` is MIT-licensed; its YOLOX files are a port of Megvii's YOLOX and keep the Apache-2.0 notice (see `NOTICE`). YOLOv8 and YOLO11, a port of Ultralytics YOLO under the GNU AGPL-3.0, are in the separate `SwiftYOLO` module, so an app that imports only `SwiftVision` does not link AGPL code.

### Key Capabilities

- **YOLOX detection and training**: ``YOLOXDetector`` loads converted official YOLOX weights and detects objects in image pixels or live `CVPixelBuffer` camera frames (`detect(pixelBuffer:orientation:)`); ``YOLOXTrainer`` runs resumable training or fine-tuning (`checkpointDirectory`, `checkpointPeriod`, `resumeFrom`) on a YOLO-format dataset with YOLOX's recipe. Core ML (`CoreMLExportable`, `writeMLPackage`, `exportCompiledCoreML`) is the main deployment path, alongside ONNX export (<doc:ExportingYOLOX>).
- **Detection building blocks**: ``BoundingBox``, ``Letterbox``, ``NonMaximumSuppression`` and ``ObjectDetectionEvaluator`` (mAP@50 and mAP@50:95).
- **High-level detection**: ``NeuralObjectDetector`` runs Apple Vision's built-in detectors or any ``ObjectDetectionModel``, such as ``YOLOXDetector``, supports direct `CVPixelBuffer` ingestion (`detect(pixelBuffer:orientation:)`), and evaluates on datasets.
- **CLIP vision-language projector**: `CLIPProjector` maps image and text embeddings into a shared space for zero-shot classification.
- **Segmentation**: `UNetSegmentationModel` for semantic image segmentation.
- **Image datasets**: `ImageDataset` decodes image files and live `CVPixelBuffer` frames (`ImageDataset(pixelBuffer:orientation:)`); `ImageDataset.loadFolder(at:targetSize:classes:)` loads a `<class>/<image>` folder, and `YOLOAnnotationParser` reads YOLO-format detection datasets.
- **Metrics**: `VisionMetrics.diceCoefficient` and `VisionMetrics.iouScore` for masks.

### Platform Support

- **macOS 26, iOS 26, and iPadOS 26 (with default `MLX` trait)**: MLX GPU execution for `YOLOXDetector`, `YOLOXTrainer`, `UNetSegmentationModel`, and `CLIPProjector` on physical Apple Silicon devices (measured on iPhone 15 Pro and iPad Pro M2; the iOS simulator cannot initialize MLX Metal).
- **visionOS 26 & CPU-only (`traits: []`)**: `SwiftVision` builds in CI without MLX (`MLX` is not linked on visionOS, which runs CPU-only and has **not been tested on a physical Vision Pro device**). MLX-backed types are unavailable without MLX, while `ImageDataset`, `NeuralObjectDetector` (`.systemVision` / custom `ObjectDetectionModel`), `VisionImageClassifier`, and `TrainedVisionClassifier` remain available on CPU and Apple Vision/Core ML.

### Example Usage

```swift
import SwiftVision

let detector = try YOLOXDetector(size: .s, weightsURL: URL(fileURLWithPath: "yolox_s.safetensors"))
let boxes = try detector.detect(imageURL: URL(fileURLWithPath: "street.jpg"))
```

## Topics

### Guides & Tutorials
- <doc:MigratingToYOLOX>
- <doc:ExportingYOLOX>
- <doc:ImageDatasetsAndSegmentation>
- <doc:UNetSegmentationArchitecture>
