# YOLOv8 Object Detection & ONNX Weight Parsing

GPU-accelerated real-time object detection inference using YOLOv8 architectures and native binary ONNX weight parsing in SwiftVision.

## Overview

> Important: The YOLO implementation is licensed under the GNU AGPL-3.0, not MIT: it is a port of Ultralytics YOLO. You may use it, commercially too, if your app or service also follows the AGPL-3.0 and publishes its source code. For closed-source apps, don't use these types. See `NOTICE` in the repository.

`SwiftVision` provides a complete GPU-accelerated forward-pass inference engine for YOLOv8 object detection models (`YOLOv8n`, `YOLOv8s`, `YOLOv8m`, `YOLOv8l`, `YOLOv8x`) running natively on Apple Silicon UMA via MLX / MLXNN.

### 1. Preprocessing Images with Letterbox

`YOLOPreprocessor` resizes input images to the model's input resolution (`640 × 640` by default; a detector uses its ``YOLODetector/imageSize``) while strictly preserving original aspect ratios using symmetric `(114, 114, 114)` gray padding:

```swift
import SwiftVision
import MLX

let image = try ImageDataset.load(from: URL(fileURLWithPath: "sample.jpg"))
let preprocessor = YOLOPreprocessor(targetWidth: 640, targetHeight: 640)
let inputTensor = preprocessor.preprocess(image: image)   // [1, 640, 640, 3], letterboxed NHWC
```

### 2. Loading ONNX Weights

Parse binary `.onnx` model files directly into MLX weight dictionaries:

```swift
let detector = YOLODetector()
// Converts ONNX kernels to MLX layout and throws if any component is missing or mis-shaped
try await detector.loadWeights(contentsOf: URL(fileURLWithPath: "yolov8n.onnx"))
```

### 3. Running Object Detection

Execute GPU-accelerated forward pass inference, Distribution Focal Loss (DFL) decoding, and Non-Maximum Suppression (NMS):

<!-- docc-snippet-setup
let detector = YOLODetector(confidenceThreshold: 0.25, iouThreshold: 0.45)
-->
```swift
let detections = try await detector.detect(imageURL: URL(fileURLWithPath: "sample.jpg"))

for box in detections {
    print("\(box.classLabel) (\(box.confidence)): [\(box.xMin), \(box.yMin)] – [\(box.xMax), \(box.yMax)]")
}
```

### 4. Neural Network Architecture Components

- ``YOLOBackbone``: CSPDarknet with `ConvBlock`, `BottleneckBlock`, `C2fBlock`, and `SPPFBlock` producing multi-scale feature pyramids (`P3`, `P4`, `P5`).
- ``YOLONeck``: PANet feature pyramid network with top-down upsampling and bottom-up strided convolutions.
- ``YOLOHead``: Decoupled anchor-free detection head with DFL regression and classification branches evaluating one prediction per grid cell across the three strides (8,400 at `640 × 640`).
