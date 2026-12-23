// SPDX-License-Identifier: AGPL-3.0-only
// Part of SwiftSci's YOLO implementation: a Swift/MLX port of Ultralytics YOLO
// (https://github.com/ultralytics/ultralytics, Copyright Ultralytics, AGPL-3.0).
// Unlike the rest of SwiftSci (MIT), this file is licensed under the GNU AGPL-3.0.
// See NOTICE and LICENSE-AGPL-3.0.

// SwiftYOLO runs on MLX; without it the module is empty.
#if canImport(MLX)
import Foundation
import SwiftVision
#if canImport(CoreVideo)
import CoreVideo
#endif
#if canImport(ImageIO)
import ImageIO
#endif

// MARK: - YOLODetector File Loading Extensions

extension YOLODetector {
    /// Detects object bounding boxes from an image file at a local filesystem URL.
    public func detect(imageURL: URL) async throws -> [BoundingBox] {
        let dataset = try ImageDataset.load(from: imageURL)
        return try await detect(image: dataset)
    }

    /// Detects object bounding boxes from raw encoded image byte data.
    public func detect(imageData: Data) async throws -> [BoundingBox] {
        let dataset = try ImageDataset.load(from: imageData)
        return try await detect(image: dataset)
    }

    #if canImport(CoreVideo) && canImport(ImageIO)
    /// Detects object bounding boxes in a Core Video pixel buffer (`CVPixelBuffer`) without disk I/O.
    ///
    /// Converts the buffer into an `ImageDataset` via `ImageDataset(pixelBuffer:orientation:)` and
    /// forwards it to ``detect(image:)``.
    ///
    /// - Parameters:
    ///   - pixelBuffer: Source `CVPixelBuffer` (for example, from an `AVCaptureSession` camera frame).
    ///   - orientation: Image orientation describing how the pixel buffer contents should be oriented
    ///     (default: `.up`).
    /// - Returns: Detected bounding boxes in normalized `[0.0, 1.0]` oriented image coordinates, filtered by NMS.
    /// - Throws: `VisionError.invalidInput` if the pixel buffer has invalid dimensions or cannot be decoded.
    public nonisolated func detect(
        pixelBuffer: CVPixelBuffer,
        orientation: CGImagePropertyOrientation = .up
    ) async throws -> [BoundingBox] {
        let dataset = try ImageDataset(pixelBuffer: pixelBuffer, orientation: orientation)
        return try await detect(image: dataset)
    }
    #endif
}

// MARK: - Training

extension NeuralObjectDetector {
    /// Trains a YOLOv8 detector natively on MLX and wraps it in a `NeuralObjectDetector`.
    ///
    /// Creates a ``YOLODetector`` for `classLabels`, optionally transfers `pretrainedWeights` (`.onnx` or
    /// `.safetensors`; class layers are re-initialized when the class count differs), runs
    /// ``YOLODetector/train(on:validation:configuration:progress:batchProgress:)``, and returns the trained detector with
    /// `confidenceThreshold` and `iouThreshold` for inference. Use ``YOLODetector/saveWeights(to:)``,
    /// ``YOLODetector/exportONNX(to:imageSize:)`` or ``YOLODetector/exportCoreML(to:imageSize:)`` on
    /// `detector.engine` to keep the result.
    /// - Parameters:
    ///   - scale: Model size, e.g. `.detection(.n)`; must match `pretrainedWeights`.
    ///   - classLabels: Class names in label-index order (YOLO label files store indices into this list).
    ///   - pretrainedWeights: Optional starting checkpoint.
    ///   - training: Training samples, e.g. from `YOLOAnnotationParser.parseDatasetSamples(...)`.
    ///   - validation: Optional validation samples evaluated after every epoch.
    ///   - configuration: Training settings.
    ///   - confidenceThreshold: Inference confidence threshold of the returned detector.
    ///   - iouThreshold: Inference NMS threshold of the returned detector.
    ///   - progress: Called after every epoch (an unlabeled trailing closure binds here).
    ///   - batchProgress: Called after every training batch.
    ///     It runs synchronously on the training task, so keep it fast (for example, hand the value to the main
    ///     actor) — a slow callback slows training.
    /// - Returns: The trained detector and the training report.
    /// - Throws: `VisionError.invalidInput` for invalid weights or settings, `CancellationError`, and decoding errors.
    public static func trainYOLO(
        scale: YOLOScale = .detection(.n),
        classLabels: [String],
        pretrainedWeights: URL? = nil,
        training: [YOLODatasetSample],
        validation: [YOLODatasetSample]? = nil,
        configuration: YOLODetectionTrainingConfiguration = .init(),
        confidenceThreshold: Double = 0.25,
        iouThreshold: Double = 0.45,
        progress: (@Sendable (YOLODetectionEpochReport) -> Void)? = nil,
        batchProgress: (@Sendable (YOLOTrainingBatchProgress) -> Void)? = nil
    ) async throws -> (detector: NeuralObjectDetector, report: YOLODetectionTrainingReport) {
        guard !classLabels.isEmpty, Set(classLabels).count == classLabels.count else {
            throw VisionError.invalidInput("classLabels must be non-empty and unique")
        }
        let yolo = YOLODetector(scale: scale, confidenceThreshold: confidenceThreshold, iouThreshold: iouThreshold,
                                  classLabels: classLabels)
        if let pretrainedWeights {
            try await yolo.loadPretrainedWeights(contentsOf: pretrainedWeights)
        }
        let report = try await yolo.train(on: training, validation: validation, configuration: configuration,
                                          progress: progress, batchProgress: batchProgress)
        return (NeuralObjectDetector(yoloDetector: yolo), report)
    }
}

// MARK: - NeuralObjectDetector

extension YOLODetector: ObjectDetectionModel {}

extension NeuralObjectDetector {
    /// Creates a NeuralObjectDetector that runs a YOLOv8 or YOLO11 detector with its own thresholds.
    /// - Parameter yoloDetector: The configured YOLO detector.
    public init(yoloDetector: YOLODetector) {
        self.init(engine: .model(yoloDetector),
                  confidenceThreshold: yoloDetector.confidenceThreshold,
                  iouThreshold: yoloDetector.iouThreshold)
    }
}
#endif // canImport(MLX)
