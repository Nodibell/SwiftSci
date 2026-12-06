# ``SwiftVision``

Object detection with YOLOX, image datasets, segmentation and vision-language projection.

## Overview

`SwiftVision` is MIT-licensed; its YOLOX files are a port of Megvii's YOLOX and keep the Apache-2.0 notice (see `NOTICE`). YOLOv8 and YOLO11, a port of Ultralytics YOLO under the GNU AGPL-3.0, are in the separate `SwiftYOLO` module, so an app that imports only `SwiftVision` does not link AGPL code.

### Key Capabilities

- **YOLOX detection and training**: ``YOLOXDetector`` loads converted official YOLOX weights and detects objects in image pixels; ``YOLOXTrainer`` trains or fine-tunes a ``YOLOXModel`` on a YOLO-format dataset with YOLOX's recipe. Both export to Core ML and ONNX (<doc:ExportingYOLOX>).
- **Detection building blocks**: ``BoundingBox``, ``Letterbox``, ``NonMaximumSuppression`` and ``ObjectDetectionEvaluator`` (mAP@50 and mAP@50:95).
- **High-level detection**: ``NeuralObjectDetector`` runs Apple Vision's built-in detectors or any ``ObjectDetectionModel``, such as ``YOLOXDetector``, and evaluates it on a dataset.
- **CLIP vision-language projector**: `CLIPProjector` maps image and text embeddings into a shared space for zero-shot classification.
- **Segmentation**: `UNetSegmentationModel` for semantic image segmentation.
- **Image datasets**: `ImageDataset` holds one decoded image; `ImageDataset.loadFolder(at:targetSize:classes:)` loads a `<class>/<image>` folder, and `YOLOAnnotationParser` reads YOLO-format detection datasets.
- **Metrics**: `VisionMetrics.diceCoefficient` and `VisionMetrics.iouScore` for masks.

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
