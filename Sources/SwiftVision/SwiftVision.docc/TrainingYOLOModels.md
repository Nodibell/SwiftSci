# Training YOLO Models

Fine-tune or train YOLOv8 classifiers and detectors natively on MLX, with the Ultralytics training recipe.

## Overview

> Important: The YOLO implementation is licensed under the GNU AGPL-3.0, not MIT: it is a port of Ultralytics YOLO. You may use it, commercially too, if your app or service also follows the AGPL-3.0 and publishes its source code. For closed-source apps, don't use these types. See `NOTICE` in the repository.

``YOLOClassifier/train(on:validation:configuration:progress:batchProgress:)`` and
``YOLODetector/train(on:validation:configuration:progress:batchProgress:)`` run the whole training loop in Swift on the GPU:
no Python, PyTorch or Ultralytics installation is needed. Both follow the Ultralytics 8.4 recipe, so the same
settings give comparable results:

- **Optimizer**: ``YOLOOptimizerKind/auto`` picks AdamW with a learning rate fitted to the class count for short runs
  and SGD with Nesterov momentum for long ones. Biases and BatchNorm weights are not weight-decayed.
- **Schedule**: gradient accumulation up to a nominal batch of 64 images, warmup of learning rate, momentum and
  accumulation, linear (or cosine) decay, gradient clipping, and an exponential moving average (EMA) of the weights
  that is validated every epoch. The classifier or detector keeps the best epoch's EMA weights.
- **Detection loss**: task-aligned assignment (top-10, α 0.5, β 6) with CIoU box, distribution focal and BCE
  classification losses — equal to Ultralytics `v8DetectionLoss` within `1e-4`.
- **Augmentation**: random resized crop, flips, color jitter and random erasing for classification
  (``YOLOClassificationAugmentation``); 4-image mosaic, random affine, HSV jitter and flips for detection
  (``YOLODetectionAugmentation``), with mosaic switched off for the final epochs.

Training is deterministic for a given ``YOLOClassificationTrainingConfiguration/seed`` and runs cancellable inside a
`Task`.

## Pretrained weights

SwiftSci does not bundle or download YOLO weights; bring a checkpoint whose license fits your use. Training starts
best from an unfused Ultralytics state dict converted to SafeTensors:

```bash
python Benchmarks/Python/yolo_checkpoint_to_safetensors.py yolov8n.pt yolov8n.safetensors
```

ONNX exports work as well. They fold BatchNorm into the convolutions; SwiftSci re-estimates the BatchNorm statistics
on the first training batches so that training starts from exactly the same function, but fine-tuning from the
unfused checkpoint tracks Ultralytics more closely.

`loadPretrainedWeights(contentsOf:)` copies every tensor whose name and shape match and re-initializes the rest —
typically the class layers when your dataset has a different number of classes — and returns a
``YOLOWeightTransfer`` summary.

## Fine-tuning a classifier

Classification datasets use the image-folder layout `root/train/<class>/<image>` and `root/val/<class>/<image>`.
Every class folder must contain at least one image. A YOLO detection split (`images/` and `labels/`) is not a
classification dataset: ``YOLOClassificationDataset/init(directory:)`` rejects it rather than training on the
classes `images` and `labels`. To classify objects annotated for detection (faces labeled by expression, for
example), crop the boxes into class folders:

```swift
import Foundation
import SwiftVision

let faces = URL(fileURLWithPath: "faces")
let boxes = try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: faces.appendingPathComponent("images/train"),
                                                         labelsDirectory: faces.appendingPathComponent("labels/train"))
let crops = try YOLOClassificationDataset(croppingDetectionSamples: boxes,
                                          into: URL(fileURLWithPath: "faces-crops/train"), padding: 0.1)
```

Fine-tuning on an image folder:

```swift
import Foundation
import SwiftVision

let root = URL(fileURLWithPath: "flowers")
let train = try YOLOClassificationDataset(directory: root.appendingPathComponent("train"))
let val = try YOLOClassificationDataset(directory: root.appendingPathComponent("val"))

let classifier = YOLOClassifier(scale: .classification(.n), classLabels: train.classNames)
try await classifier.loadPretrainedWeights(contentsOf: URL(fileURLWithPath: "yolov8n-cls.safetensors"))

let report = try await classifier.train(on: train, validation: val,
                                        configuration: YOLOClassificationTrainingConfiguration(epochs: 10)) { epoch in
    print("epoch \(epoch.epoch): loss \(epoch.trainingLoss), top-1 \(epoch.validation?.top1Accuracy ?? 0)")
}
print("kept epoch \(report.selectedEpoch)")
try await classifier.saveWeights(to: URL(fileURLWithPath: "flowers-cls.safetensors"))
```

## Fine-tuning a detector

Detection datasets use the Ultralytics YOLO layout (`images/<split>` and `labels/<split>` with one
`class cx cy w h` line per object, normalized).

```swift
import Foundation
import SwiftVision

let root = URL(fileURLWithPath: "cars")
func samples(_ split: String) throws -> [YOLODatasetSample] {
    try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: root.appendingPathComponent("images/\(split)"),
                                                 labelsDirectory: root.appendingPathComponent("labels/\(split)"),
                                                 classLabels: ["car"])
}

let detector = YOLODetector(scale: .detection(.n), classLabels: ["car"])
try await detector.loadPretrainedWeights(contentsOf: URL(fileURLWithPath: "yolov8n.safetensors"))

var configuration = YOLODetectionTrainingConfiguration(epochs: 50, batchSize: 16, imageSize: 640)
configuration.augmentation.closeMosaicEpochs = 10
let report = try await detector.train(on: try samples("train"), validation: try samples("val"),
                                      configuration: configuration) { epoch in
    print("epoch \(epoch.epoch): mAP@50:95 \(epoch.validation?.map50_95 ?? 0)")
}
try await detector.saveWeights(to: URL(fileURLWithPath: "cars.safetensors"))

// Later: reopen from the file alone (size, class names and input size are read from it) and detect.
let trained = try await YOLODetector.load(contentsOf: URL(fileURLWithPath: "cars.safetensors"))
let boxes = try await trained.detect(imageURL: URL(fileURLWithPath: "street.jpg"))
```

YOLO11 trains the same way: create the detector with `.detection(.n, architecture: .yolo11)` and start from a YOLO11
checkpoint (`yolo11n.onnx`, or `yolo11n.pt` converted with `Benchmarks/Python/yolo_checkpoint_to_safetensors.py`).

After training, the detector detects at the training ``YOLODetector/imageSize`` and `saveWeights(to:)` records it.
``YOLOCheckpointInfo/read(contentsOf:)`` reports a checkpoint's task, architecture, size, class names and input size without
building a model, for ONNX exports, SwiftSci SafeTensors and converted Ultralytics state dicts alike;
``YOLOClassifier/load(contentsOf:)`` reopens classifiers the same way.

``YOLODetector/evaluate(on:imageSize:batchSize:confidenceThreshold:iouThreshold:maxDetections:workers:mlxCacheLimit:)`` reports
mAP@50, mAP@50:95, precision and recall with the Ultralytics validation settings, and
``YOLOClassifier/evaluate(on:batchSize:workers:mlxCacheLimit:)`` reports loss and top-1/top-5 accuracy.

## Progress and memory

`progress` is called after every epoch with losses and validation metrics; pass `batchProgress` to follow an epoch
while it runs. ``YOLOTrainingBatchProgress`` reports the batch position, running losses, throughput, learning rate,
MLX memory, and ``YOLOTrainingBatchProgress/fractionComplete`` for a progress bar.

MLX keeps freed GPU buffers in a cache that may otherwise grow to the device memory limit. Training and evaluation
bound it with ``YOLODetectionTrainingConfiguration/mlxCacheLimit`` (1 GiB by default; `nil` keeps MLX's limit), then
restore the previous limit and clear the cache when they return.

<!-- docc-snippet-setup
let detector = YOLODetector(classLabels: ["car"])
let train: [YOLODatasetSample] = []
-->
```swift
var configuration = YOLODetectionTrainingConfiguration(epochs: 30)
configuration.mlxCacheLimit = 512 << 20   // 512 MiB
let report = try await detector.train(on: train, configuration: configuration, progress: { epoch in
    print("epoch \(epoch.epoch) done in \(Int(epoch.seconds)) s")
}, batchProgress: { batch in
    print(String(format: "%.1f%%  box %.3f  %.0f img/s", 100 * batch.fractionComplete,
                 batch.runningLosses["box"] ?? 0, batch.imagesPerSecond))
})
```

## Checkpoints and cancellation

Set `checkpointDirectory` to keep the run on disk, as Ultralytics does: `last.safetensors` after every epoch,
`best.safetensors` whenever validation improves, and `epoch_<N>.safetensors` every `checkpointPeriod` epochs. Each holds
the evaluated (EMA) weights and reopens with ``YOLODetector/load(contentsOf:confidenceThreshold:iouThreshold:)``, so any
saved epoch can be compared or deployed. If the training task is cancelled, the detector or classifier keeps the best
epoch completed so far (its starting weights if none finished) and `train` throws `CancellationError`.

<!-- docc-snippet-setup
let train: [YOLODatasetSample] = []
let val: [YOLODatasetSample] = []
-->
```swift
let detector = YOLODetector(scale: .detection(.n), classLabels: ["car"])
var configuration = YOLODetectionTrainingConfiguration(epochs: 50)
configuration.checkpointDirectory = URL(fileURLWithPath: "runs/cars")
configuration.checkpointPeriod = 10                  // also epoch_10, epoch_20, …
let training = Task { try await detector.train(on: train, validation: val, configuration: configuration) }
// training.cancel() stops early; `detector` then holds the best epoch so far.
let report = try await training.value
let epoch20 = try await YOLODetector.load(contentsOf: URL(fileURLWithPath: "runs/cars/epoch_20.safetensors"))
print(report.bestCheckpoint?.path ?? "-", epoch20.scale)
```

## Training through NeuralObjectDetector

``NeuralObjectDetector/trainYOLO(scale:classLabels:pretrainedWeights:training:validation:configuration:confidenceThreshold:iouThreshold:progress:batchProgress:)``
does the same in one call and returns a detector ready for ``NeuralObjectDetector/detect(imageURL:)`` and
``NeuralObjectDetector/evaluate(samples:targetClasses:)``.

<!-- docc-snippet-setup
let train: [YOLODatasetSample] = []
let val: [YOLODatasetSample] = []
-->
```swift
let (detector, report) = try await NeuralObjectDetector.trainYOLO(
    classLabels: ["car"], pretrainedWeights: URL(fileURLWithPath: "yolov8n.safetensors"),
    training: train, validation: val, configuration: YOLODetectionTrainingConfiguration(epochs: 30))
print("best epoch \(report.selectedEpoch)")
let metrics = try await detector.evaluate(samples: val, targetClasses: ["car"])
```

## Exporting to ONNX and Core ML

Trained (or loaded) models export without Python. BatchNorm is fused into the convolutions and class names are
stored as metadata.

- ``YOLODetector/exportONNX(to:imageSize:)`` and ``YOLOClassifier/exportONNX(to:)`` write ONNX (opset 13) in
  the Ultralytics layout — input `images` `[1, 3, S, S]`, output `output0` — that runs in onnxruntime, loads in
  Ultralytics, and reloads with `loadWeights(contentsOf:)`. Exporting Ultralytics' own `yolov8n` and `yolov8n-cls`
  reproduces their ONNX exports exactly under onnxruntime.
- ``YOLODetector/exportCoreML(to:imageSize:)`` and ``YOLOClassifier/exportCoreML(to:)`` write a Core ML model
  (iOS 13 / macOS 10.15 and later) with an RGB `image` input and the same `output0` tensor, for `MLModel` or a Vision
  `VNCoreMLRequest`. Detector outputs are `[1, 4 + classes, anchors]` (pixel `xywh` and class scores) and need NMS.

<!-- docc-snippet-setup
let detector = YOLODetector(classLabels: ["car"])
let classifier = YOLOClassifier(classLabels: ["cat", "dog"])
-->
```swift
try await detector.exportONNX(to: URL(fileURLWithPath: "cars.onnx"))
try await detector.exportCoreML(to: URL(fileURLWithPath: "cars.mlmodel"))
try await classifier.exportCoreML(to: URL(fileURLWithPath: "pets.mlmodel"))
```

## Topics

### Classification
- ``YOLOClassificationDataset``
- ``YOLOClassificationDataset/init(croppingDetectionSamples:into:classNames:padding:minimumSize:)``
- ``YOLOClassificationTrainingConfiguration``
- ``YOLOClassificationAugmentation``
- ``YOLOClassificationTrainingReport``
- ``YOLOClassificationEpochReport``
- ``YOLOClassificationEvaluation``

### Detection
- ``YOLODetectionTrainingConfiguration``
- ``YOLODetectionAugmentation``
- ``YOLODetectionLossGains``
- ``YOLODetectionTrainingReport``
- ``YOLODetectionEpochReport``

### Shared
- ``YOLOCheckpointInfo``
- ``YOLOTrainingBatchProgress``
- ``YOLOOptimizationSettings``
- ``YOLOOptimizerKind``
- ``YOLOWeightTransfer``
