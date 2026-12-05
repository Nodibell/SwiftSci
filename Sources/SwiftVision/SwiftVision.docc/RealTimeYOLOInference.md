# Real-Time YOLOv8 Object Detection & Hardware Acceleration

Execute real-time anchor-free object detection on the Apple Silicon GPU with `YOLODetector`, `YOLOPreprocessor`, and `ImageDataset`; export to Core ML to run on the Neural Engine.

## Overview

> Important: The YOLO implementation is licensed under the GNU AGPL-3.0, not MIT: it is a port of Ultralytics YOLO. You may use it, commercially too, if your app or service also follows the AGPL-3.0 and publishes its source code. For closed-source apps, don't use these types. See `NOTICE` in the repository.

`SwiftVision` implements the full **YOLOv8** deep learning architecture in native Swift and MLX. The pipeline combines OpenCV-equivalent bilinear (`INTER_LINEAR`) letterbox scaling, deep CSPDarknet backbone evaluation, decoupled PANet feature pyramid routing, and anchorless box decoding with Non-Maximum Suppression (NMS).

```
Input Image (ImageDataset / file URL)    
               │
               ▼
┌────────────────────────────────────────┐
│ YOLOPreprocessor Letterbox             │ ───► Resizes to imageSize (640 default), (114, 114, 114) padding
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
│ YOLOHead (Decoupled Class & Box DFL)   │ ───► Raw candidate predictions (8,400 at 640)
└──────────────────┬─────────────────────┘
                   ▼
┌────────────────────────────────────────┐
│ Vectorized Non-Maximum Suppression     │ ───► Final BoundingBoxes with class IDs & confidences
└────────────────────────────────────────┘
```

---

## 1. Loading Weights and Executing Detection

SwiftSci does not bundle or download pretrained YOLO weights. Export an Ultralytics YOLOv8 checkpoint whose license fits your use to ONNX (`yolo export model=yolov8n.pt format=onnx`) and load it with ``YOLODetector/loadWeights(contentsOf:)``, which throws instead of silently keeping random weights when the file does not cover the backbone, neck, and head with matching shapes:

```swift
import Foundation
import SwiftVision

// 1. Create the detector and load validated ONNX weights
let detector = YOLODetector(confidenceThreshold: 0.4, iouThreshold: 0.45)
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
let detector = YOLODetector(confidenceThreshold: 0.4, iouThreshold: 0.45)
-->
```swift
let neural = NeuralObjectDetector(yoloDetector: detector)
let cars = try await neural.detect(imageURL: URL(fileURLWithPath: "street_scene.jpg"), targetClasses: ["car"])
```

---

## Model sizes and image classification

`YOLODetector` and `YOLOClassifier` support every Ultralytics size (`n`, `s`, `m`, `l`, `x`) through ``YOLOScale``. Pass the scale that matches the exported weights; loading weights of another size throws a shape-mismatch `VisionError`. Classifiers read class names from the ONNX export's metadata.

```swift
import Foundation
import SwiftVision

// Detection with a larger model
let detector = YOLODetector(scale: .detection(.s), confidenceThreshold: 0.25)
try await detector.loadWeights(contentsOf: URL(fileURLWithPath: "yolov8s.onnx"))

// Image classification (`yolo export model=yolov8n-cls.pt format=onnx imgsz=224`)
let classifier = YOLOClassifier(scale: .classification(.n))
try await classifier.loadWeights(contentsOf: URL(fileURLWithPath: "yolov8n-cls.onnx"))
let prediction = try await classifier.classify(imageURL: URL(fileURLWithPath: "photo.jpg"), topK: 5)
print("\(prediction.label): \(prediction.confidence)")
```

## YOLO11

The same types run Ultralytics **YOLO11** (`yolo11{n,s,m,l,x}` and `-cls`): pass a YOLO11 scale. YOLO11 replaces
`C2f` with `C3k2` blocks, adds `C2PSA` spatial attention after SPPF, and uses depthwise convolutions in the detection
head's class branch; every size has exactly the Ultralytics parameter count. Before 3.17.0 the types were named
`YOLOv8Detector`, `YOLOv8Classifier` and `YOLOv8Scale`; those names are deprecated aliases until 4.0.

```swift
import Foundation
import SwiftVision

let detector = YOLODetector(scale: .detection(.n, architecture: .yolo11))
try await detector.loadWeights(contentsOf: URL(fileURLWithPath: "yolo11n.onnx"))

// Or let the file decide: architecture, size, class names and input size are read from it.
let classifier = try await YOLOClassifier.load(contentsOf: URL(fileURLWithPath: "yolo11n-cls.onnx"))
print(classifier.scale.architecture)   // yolo11
```

Training, ``YOLODetector/loadPretrainedWeights(contentsOf:)``, `saveWeights(to:)`, ONNX export and Core ML export
work the same way for both families; exported YOLO11 files express attention with `MatMul`, `Softmax` and grouped
convolutions.

Preprocessing reproduces the reference pipelines to within one 8-bit level: detection letterboxing samples like OpenCV `INTER_LINEAR`, and classification resizes the shorter side with Pillow's antialiased bilinear filter before a center crop.

---

## 2. Hardware-Accelerated Letterbox Preprocessing 

`YOLOPreprocessor` performs aspect-ratio preserving letterboxing with gray (`114/255`) padding, sampling like OpenCV `INTER_LINEAR` as Ultralytics does:

```swift
import SwiftVision

let image = try ImageDataset.load(from: URL(fileURLWithPath: "input_1920x1080.jpg"))
let preprocessor = YOLOPreprocessor(targetWidth: 640, targetHeight: 640)
let tensor = preprocessor.preprocess(image: image)   // MLXArray [1, 640, 640, 3], NHWC

print("Preprocessed tensor shape: \(tensor.shape)")
```

---

## 3. Loading Image Datasets

Load a labeled `<class>/<image>` folder into resized images with deterministic label IDs:

```swift
let dataset = try ImageDataset.loadFolder(
    at: URL(fileURLWithPath: "flowers/"),
    targetSize: CGSize(width: 256, height: 256)
)

print("Loaded \(dataset.images.count) images across \(dataset.classes.count) classes.")
```

For YOLO detection datasets, ``YOLOAnnotationParser/parseDatasetSamples(imagesDirectory:labelsDirectory:classLabels:maxImages:seed:)`` reports empty-label negatives separately from unannotated images, and ``YOLOAnnotationParser/splitDataset(_:validationFraction:seed:)`` creates a deterministic, stratified train/validation split.

