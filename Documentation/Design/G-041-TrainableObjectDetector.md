# G-041: Trainable Custom-Class Object Detector — R&D and Proposed Design

**Status:** Implemented in `3.15.0` with native MLX training (the Ultralytics recipe ported to Swift), not Create ML:
`YOLOv8Detector.train(on:validation:configuration:progress:batchProgress:)`, `evaluate(on:)`, `loadPretrainedWeights(contentsOf:)`,
`saveWeights(to:)`, `exportONNX(to:imageSize:)`, `exportCoreML(to:imageSize:)` and
`NeuralObjectDetector.trainYOLO(...)`; see the DocC article *Training YOLO Models* and `CHANGELOG.md`. Fine-tuning
`yolov8n` on 2,000 coco_car images reaches mAP@50 `0.679` / mAP@50:95 `0.452` under Ultralytics `val` (Ultralytics
itself: `0.686` / `0.450`). The sections below are the original proposal and are kept for the design record.
**Gap:** `G-041` in Saura `SWIFTSCI_GAPS.md` (fit, mAP@50 / mAP@50:95 validation, checkpoints, Core ML export).

## 1. Current state (`release/3.15.0`)

| Capability | State |
| :--- | :--- |
| YOLOv8n forward pass (`YOLOBackbone`, `YOLONeck`, `YOLOHead`, `regMax = 16`) | Implemented in MLX, inference only |
| Weight loading | `loadWeights(_:)` (silent) and, new in 3.15.0, validated `loadWeights(contentsOf:)` / `loadWeights(validating:)` with ONNX layout conversion |
| Dataset I/O | `YOLOAnnotationParser.parseDatasetSamples` (negatives, `maxImages`), `splitDataset` (stratified), `YOLODatasetMetadata` |
| Metrics | `ObjectDetectionEvaluator` already computes mAP@50, mAP@50:95, mean IoU, precision/recall |
| Training | None: no loss, no optimizer, no augmentation, no checkpointing |
| Core ML export | Not available for detectors |
| Pretrained weights | None bundled. Ultralytics YOLOv8 weights are **AGPL-3.0** and must not be bundled or required |

## 2. Options

### (A) Frozen backbone + trainable head (MLX)
Train only `YOLOHead` (and optionally the neck) on frozen backbone features.
- **Blocker:** needs a pretrained backbone under Apache-2.0 / MIT. The only checkpoints that fit the existing `YOLOBackbone` graph are Ultralytics (AGPL-3.0). A different permissive backbone (e.g. a ResNet/MobileNet from torchvision, BSD-3) would need a new backbone module and new neck channel sizes — effectively option B's scope plus a new architecture.
- With a randomly initialized frozen backbone, mAP on small datasets is near zero, so (A) is not viable without such weights.

### (B) End-to-end YOLOv8 fine-tuning / training in MLX
Implement the Ultralytics training recipe natively: task-aligned assigner (TAL), CIoU box loss, DFL loss, BCE class loss, mosaic / HSV / flip / letterbox augmentation, SGD/AdamW with warmup and EMA, checkpointing via SafeTensors, and a Core ML exporter for the graph plus NMS.
- **Pros:** fully native, portable to iOS inference, no license issues when trained from scratch or from user-supplied weights.
- **Cons:** largest scope (weeks). Training from scratch needs thousands of images and long GPU time to reach useful mAP; convergence and parity with Ultralytics must be validated, which needs AC power and long runs. `MLXOptimizers` must be added as a product dependency (same `mlx-swift` package, no new package).

### (C) Apple Create ML `MLObjectDetector` backend (recommended first step)
Wrap `CreateML.MLObjectDetector` (macOS 11+, in the SDK; iOS unavailable for training) behind a SwiftSci API:
- `algorithm: .transferLearning(.objectPrint(revision: 1))` uses Apple's built-in feature extractor (no third-party weights, no license risk); `.darknetYolo` trains a full YOLO-style model.
- Trains from YOLO data converted to Create ML JSON annotations (pixel `x, y` centre, `width`, `height`, `label`) — a pure conversion from `YOLODatasetSample`.
- Produces an `MLModel` directly (Core ML export solved), with `MLObjectDetectorMetrics` (mAP@50 and varied-IoU mAP). SwiftSci would still report `ObjectDetectionEvaluator` metrics on its own validation split for consistency with the rest of the library.
- **Cons:** macOS-only training, closed implementation, fewer knobs (no custom loss/augmentation), results not bit-reproducible across OS versions.

## 3. Recommendation

1. **3.15.0 (or 3.16.0): option C** — closes the Saura use case (custom classes, real mAP, Core ML) with modest scope and no licensing risk.
2. **Later: option B** as a research track, gated on an approved training-engine design and a long-run convergence study on AC power.
3. **Do not pursue option A** unless a permissively licensed backbone compatible with a SwiftSci module is chosen.

## 4. Proposed public API (option C) — for approval

```swift
#if os(macOS) && canImport(CreateML)
public struct TrainedObjectDetector: Sendable {
    public enum Algorithm: Sendable, Equatable {
        case transferLearning   // Apple ObjectPrint feature extractor
        case darknetYolo
    }
    public struct Configuration: Sendable, Equatable {
        public var algorithm: Algorithm = .transferLearning
        public var maxIterations: Int? = nil   // Create ML default when nil
        public var batchSize: Int? = nil
        public var gridSize: (columns: Int, rows: Int)? = nil  // darknetYolo only
        public init()
    }

    /// Trains on YOLO samples; negative images are kept with empty annotations.
    public static func fit(
        train: [YOLODatasetSample],
        validation: [YOLODatasetSample],
        configuration: Configuration = .init()
    ) async throws -> TrainedObjectDetector

    public var classLabels: [String] { get }
    public func detect(imageURL: URL, confidenceThreshold: Double = 0.25) async throws -> [BoundingBox]
    public func evaluate(samples: [YOLODatasetSample], targetClasses: Set<String>? = nil) async throws -> DetectionMetrics
    public func export(to url: URL) throws            // .mlmodel
    public static func load(contentsOf url: URL) throws -> TrainedObjectDetector
}
#endif
```

Integration: `NeuralObjectDetector.Engine` is a public enum; adding a `.trained(...)` case would be **source-breaking** for exhaustive `switch` statements in client code. Keep `TrainedObjectDetector` standalone in 3.x and revisit the enum in 4.0.

## 5. Verification plan

- `SwiftVisionDetectionTrainingTests`: synthetic dataset (coloured rectangles on noise, 2 classes, ~60 images, negatives included) — loss/metrics improve, overfit sanity `mAP@50 > 0.5` on the training split, save → load parity of detections, exported `.mlmodel` loads with `MLModel(contentsOf:)` and reproduces detections.
- Saura datasets `coco_car_min16_yolo` and `drone_dataset`: report mAP@50, mAP@50:95, mean IoU on the stratified validation split (`splitDataset`, fixed seed).
- Memory/throughput profile on AC power: peak RSS and images/s for both algorithms at 2–3 dataset sizes.
- Tests gated with `.enabled(if:)` on macOS with Create ML available; training tests marked long-running.

## 6. Decisions needed

1. Approve option C as the G-041 deliverable (and target release).
2. Approve the public API surface in §4 (names, `Configuration` fields, macOS-only availability).
3. Confirm that `NeuralObjectDetector.Engine` stays unchanged in 3.x.
