# Real-Time YOLOv8 Object Detection & Hardware Acceleration

Execute real-time anchor-free object detection on Apple Silicon GPU and Neural Engine using `YOLOv8Detector`, `YOLOPreprocessor`, and `ImageDataset`.

## Overview

`SwiftVision` implements the full **YOLOv8** deep learning architecture in native Swift and MLX. The pipeline combines Apple Accelerate `vImageScale_PlanarF` for bilinear letterbox scaling, deep CSPDarknet backbone evaluation, decoupled PANet feature pyramid routing, and anchorless box decoding with Non-Maximum Suppression (NMS).

```
Input Image (RGB / File / CVPixelBuffer)
               │
               ▼
┌────────────────────────────────────────┐
│ Apple Accelerate vImage Letterbox      │ ───► Resizes to 640x640 with (114, 114, 114) padding
└──────────────────┬─────────────────────┘
                   ▼
┌────────────────────────────────────────┐
│ YOLOBackbone (CSPDarknet + SPPF)       │ ───► P3, P4, P5 multi-scale feature maps
└──────────────────┬─────────────────────┘
                   ▼
┌────────────────────────────────────────┐
│ YOLONeck (PANet Feature Pyramid)       │ ───► Top-down & bottom-up cross-scale fusion
└──────────────────┬─────────────────────┘
                   ▼
┌────────────────────────────────────────┐
│ YOLOHead (Decoupled Class & Box DFL)   │ ───► 8,400 raw candidate anchor predictions
└──────────────────┬─────────────────────┘
                   ▼
┌────────────────────────────────────────┐
│ Vectorized Non-Maximum Suppression     │ ───► Final BoundingBoxes with class IDs & confidences
└────────────────────────────────────────┘
```

---

## 1. Loading Weights and Executing Detection

SwiftSci does not bundle or download pretrained YOLO weights. Export an Ultralytics YOLOv8n checkpoint whose license fits your use to ONNX (`yolo export model=yolov8n.pt format=onnx`) and load it with ``YOLOv8Detector/loadWeights(contentsOf:)``, which throws instead of silently keeping random weights when the file does not cover the backbone, neck, and head with matching shapes:

```swift
import Foundation
import SwiftVision

// 1. Create the detector and load validated ONNX weights
let detector = YOLOv8Detector(confidenceThreshold: 0.4, iouThreshold: 0.45)
try await detector.loadWeights(contentsOf: URL(fileURLWithPath: "yolov8n.onnx"))

// 2. Detect objects; coordinates are normalized to [0, 1] in the original image
let detections = try await detector.detect(imageURL: URL(fileURLWithPath: "street_scene.jpg"))

print("=== YOLOv8 Detection Results ===")
for box in detections {
    print("Class: '\(box.classLabel)' | Confidence: \(String(format: "%.2f%%", box.confidence * 100)) | " +
          "Box: [\(box.xMin), \(box.yMin)] – [\(box.xMax), \(box.yMax)]")
}
```

To keep only the classes a task defines, run the detector through ``NeuralObjectDetector`` and pass `targetClasses`:

<!-- docc-snippet-setup
let detector = YOLOv8Detector(confidenceThreshold: 0.4, iouThreshold: 0.45)
-->
```swift
let neural = NeuralObjectDetector(yoloDetector: detector)
let cars = try await neural.detect(imageURL: URL(fileURLWithPath: "street_scene.jpg"), targetClasses: ["car"])
```

---

## 2. Hardware-Accelerated Letterbox Preprocessing (`vImage`)

`YOLOPreprocessor` uses Apple Accelerate's `vImageScale_PlanarF` with `kvImageHighQualityResampling`, performing aspect-ratio preserving letterboxing with gray (`114/255`) padding:

```swift
import SwiftVision

let image = try ImageDataset.load(from: URL(fileURLWithPath: "input_1920x1080.jpg"))
let preprocessor = YOLOPreprocessor(targetWidth: 640, targetHeight: 640)
let tensor = preprocessor.preprocess(image: image)   // MLXArray [1, 640, 640, 3], NHWC

print("Preprocessed tensor shape: \(tensor.shape)")
```

---

## 3. Training & Batching Image Datasets

Load a labeled `<class>/<image>` folder into resized images with deterministic label IDs:

```swift
let dataset = try ImageDataset.loadFolder(
    at: URL(fileURLWithPath: "flowers/"),
    targetSize: CGSize(width: 256, height: 256)
)

print("Loaded \(dataset.images.count) images across \(dataset.classes.count) classes.")
```

For YOLO detection datasets, ``YOLOAnnotationParser/parseDatasetSamples(imagesDirectory:labelsDirectory:classLabels:maxImages:seed:)`` reports empty-label negatives separately from unannotated images, and ``YOLOAnnotationParser/splitDataset(_:validationFraction:seed:)`` creates a deterministic, stratified train/validation split.

