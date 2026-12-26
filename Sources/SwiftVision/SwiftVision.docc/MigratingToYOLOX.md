# Moving from YOLODetector to YOLOXDetector

Replace the AGPL YOLOv8/YOLO11 detector with YOLOX, which is Apache-2.0 and lives in `SwiftVision`.

## Overview

In 4.0, `YOLODetector` and the rest of the Ultralytics port move to the `SwiftYOLO` module, because
they are licensed under the GNU AGPL-3.0. Apps that can meet the AGPL's terms can keep them: add
the `SwiftYOLO` product and `import SwiftYOLO`. Apps that cannot, for example closed-source apps
without an Ultralytics licence, can switch to ``YOLOXDetector``. YOLOX is Megvii's detector under
the Apache License 2.0, which allows commercial use in closed-source apps (see `NOTICE`).

The two detectors return the same ``BoundingBox`` values, read the same YOLO-format datasets and
report the same ``DetectionMetrics``, so most code around the detector stays as it is.

### Side by side

| Task | `YOLODetector` (`SwiftYOLO`, AGPL-3.0) | ``YOLOXDetector`` (`SwiftVision`, Apache-2.0) |
| --- | --- | --- |
| Model sizes | YOLOv8 / YOLO11 `n`, `s`, `m`, `l`, `x` | ``YOLOXModelSize``: `nano`, `tiny`, `s`, `m`, `l`, `x` |
| Weights | Ultralytics `.pt` converted to ONNX or SafeTensors | Official YOLOX `.pth` converted with `scripts/yolox/convert_yolox_weights.py` |
| Create | `YOLODetector(scale:confidenceThreshold:iouThreshold:classLabels:imageSize:)`, then `loadWeights(contentsOf:)` | ``YOLOXDetector/init(size:weightsURL:classNames:inputSize:confidenceThreshold:iouThreshold:)`` |
| Detect | `try await detect(image:)` (an actor) | `try detect(image:)`, `detect(imageURL:)`, batched `detect(images:)` |
| Evaluate | Through ``NeuralObjectDetector`` | ``YOLOXDetector/evaluate(samples:targetClasses:confidenceThreshold:iouThreshold:batchSize:)`` or ``NeuralObjectDetector`` |
| Train | `train(on:validation:configuration:...)` on the detector | ``YOLOXTrainer`` with ``YOLOXTrainingConfiguration`` |
| Export | `exportCoreML(to:)`, `exportONNX(to:)` | ``YOLOXDetector/exportCoreML(to:input:)``, ``YOLOXDetector/exportONNX(to:)`` (<doc:ExportingYOLOX>) |
| Default input | 640 px | 416 px for Nano and Tiny, 640 px for the others |

### Get the weights

SwiftSci does not download or bundle weights. Download the official checkpoints from the
[YOLOX releases](https://github.com/Megvii-BaseDetection/YOLOX/releases) and convert them once:

```bash
python3 scripts/yolox/convert_yolox_weights.py --output-dir weights yolox_nano.pth yolox_s.pth
```

The converted `.safetensors` files keep the Apache-2.0 licence and record their source in their
metadata. They are trained on the 80 COCO classes (``yoloxCOCOClassNames``).

### Detect

Before:

```swift
import Foundation
import SwiftVision
import SwiftYOLO

let yolo = YOLODetector(scale: .detection(.s))
try await yolo.loadWeights(contentsOf: URL(fileURLWithPath: "yolov8s.safetensors"))
let image = try ImageDataset.load(from: URL(fileURLWithPath: "street.jpg"))
let before = try await yolo.detect(image: image)
```

After:

```swift
import Foundation
import SwiftVision

let detector = try YOLOXDetector(size: .s, weightsURL: URL(fileURLWithPath: "weights/yolox_s.safetensors"))
let boxes = try detector.detect(imageURL: URL(fileURLWithPath: "street.jpg"))
for box in boxes { print(box.classLabel, box.confidence) }
```

`detect` is synchronous and runs one call at a time; call it from a background task in an app.
Pass several images to `detect(images:)` to run them in one batch.

### Use it through NeuralObjectDetector

``NeuralObjectDetector`` takes any ``ObjectDetectionModel``. ``YOLOXDetector`` conforms, so code
that uses the high-level detector only changes how it is created:

```swift
import Foundation
import SwiftVision

let yolox = try YOLOXDetector(size: .nano, weightsURL: URL(fileURLWithPath: "weights/yolox_nano.safetensors"))
let neural = NeuralObjectDetector(yoloxDetector: yolox)
```

### Fine-tune on your own classes

`YOLODetector.train(...)` becomes a ``YOLOXTrainer``. Start from the COCO weights:
``YOLOXModel/loadPretrainedWeights(_:)`` loads every parameter that fits and leaves the class
predictions, which have another size, at their initial values.

```swift
import Foundation
import SwiftSafeTensors
import SwiftVision

let root = URL(fileURLWithPath: "cars")
let classes = ["car", "truck"]
let train = try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: root.appendingPathComponent("images/train"),
                                                         labelsDirectory: root.appendingPathComponent("labels/train"),
                                                         classLabels: classes)
let validation = try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: root.appendingPathComponent("images/val"),
                                                              labelsDirectory: root.appendingPathComponent("labels/val"),
                                                              classLabels: classes)

let model = YOLOXModel(configuration: YOLOXConfiguration(size: .nano, numClasses: classes.count))
try model.loadPretrainedWeights(SafeTensorsFile(contentsOf: URL(fileURLWithPath: "weights/yolox_nano.safetensors")))

var configuration = YOLOXTrainingConfiguration(size: .nano)
configuration.epochs = 30
let trainer = try YOLOXTrainer(model: model, classNames: classes, configuration: configuration)
let result = try trainer.train(on: train, validation: validation) { progress in
    if progress.iteration == progress.iterationsPerEpoch { print("epoch \(progress.epoch)") }
}
print(result.best?.metrics.map50 ?? 0)

let tuned = try trainer.detector()
try trainer.trainedModel().saveWeights(to: URL(fileURLWithPath: "cars-yolox-nano.safetensors"))
```

``YOLOXTrainingConfiguration/init(size:)`` takes YOLOX's settings for the model size. Training
follows YOLOX's recipe rather than Ultralytics', so expect different numbers of epochs and learning
rates to work best. On a car dataset and a facial-expression dataset, the Swift trainer reaches the
same mAP as PyTorch YOLOX with the same recipe.

### What does not carry over

- **Classification.** YOLOX only detects. `YOLOClassifier` stays in `SwiftYOLO` under the AGPL;
  for classification without it, use `TrainedVisionClassifier`, which uses Apple Vision features.
- **Segmentation heads** (`YOLOSegHead`) stay in `SwiftYOLO`.
- **Ultralytics checkpoints.** YOLOX cannot load YOLOv8 or YOLO11 weights; the architectures differ.
  Retrain on your data with ``YOLOXTrainer``.
- **Accuracy and speed differ.** Compare both detectors on your own validation set with
  ``YOLOXDetector/evaluate(samples:targetClasses:confidenceThreshold:iouThreshold:batchSize:)``
  before you switch.
