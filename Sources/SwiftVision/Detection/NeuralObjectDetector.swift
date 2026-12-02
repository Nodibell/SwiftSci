import Foundation
#if canImport(Vision)
import Vision
#endif
#if canImport(CoreGraphics)
import CoreGraphics
#endif

/// High-level neural object detection engine supporting YOLOv8 deep networks and Apple Vision neural detectors.
///
/// Enables out-of-the-box live bounding box prediction and empirical mAP@50 / IoU benchmarking
/// across annotated image datasets without requiring synthetic metrics or manual boilerplate.
public struct NeuralObjectDetector: Sendable {

    /// Underlying detection model engine.
    public enum Engine: Sendable {
        /// Utilizes built-in system neural detectors (Apple Vision framework) requiring no external weights.
        case systemVision
        /// Utilizes YOLOv8 deep convolutional forward pass on Apple Silicon (MLX).
        case yolo(YOLOv8Detector)
    }

    /// The active model engine.
    public let engine: Engine
    /// Confidence threshold filtering out low-probability candidate detections.
    public let confidenceThreshold: Double
    /// Non-Maximum Suppression (NMS) IoU threshold.
    public let iouThreshold: Double

    /// Creates a new NeuralObjectDetector instance.
    /// - Parameters:
    ///   - engine: Desired detection engine (defaults to `.systemVision`).
    ///   - confidenceThreshold: Detection confidence cutoff (default: 0.25).
    ///   - iouThreshold: NMS suppression threshold (default: 0.45).
    public init(
        engine: Engine = .systemVision,
        confidenceThreshold: Double = 0.25,
        iouThreshold: Double = 0.45
    ) {
        self.engine = engine
        self.confidenceThreshold = confidenceThreshold
        self.iouThreshold = iouThreshold
    }

    /// Creates a NeuralObjectDetector backed by a custom configured YOLOv8 instance.
    /// - Parameter yoloDetector: The YOLOv8 detector instance.
    public init(yoloDetector: YOLOv8Detector) {
        self.engine = .yolo(yoloDetector)
        self.confidenceThreshold = yoloDetector.confidenceThreshold
        self.iouThreshold = yoloDetector.iouThreshold
    }

    // MARK: - Live Detection

    /// Detects object bounding boxes from an image file at a local filesystem URL.
    ///
    /// - Parameter imageURL: Local file URL to the target image.
    /// - Throws: `VisionError.invalidInput` if image cannot be read or processed.
    /// - Returns: List of detected `BoundingBox` instances filtered by confidence and NMS.
    public func detect(imageURL: URL) async throws -> [BoundingBox] {
        switch engine {
        case .systemVision:
            #if canImport(Vision)
            return try await detectWithSystemVision(imageURL: imageURL)
            #else
            let dataset = try ImageDataset.load(from: imageURL)
            return try await detect(image: dataset)
            #endif
        case .yolo(let detector):
            let dataset = try ImageDataset.load(from: imageURL)
            return try await detector.detect(image: dataset)
        }
    }

    /// Detects object bounding boxes from an in-memory `ImageDataset` pixel buffer.
    ///
    /// - Parameter image: Source image dataset.
    /// - Throws: `VisionError.invalidInput` if image dimensions are non-positive.
    /// - Returns: List of detected `BoundingBox` instances.
    public func detect(image: ImageDataset) async throws -> [BoundingBox] {
        switch engine {
        case .yolo(let detector):
            return try await detector.detect(image: image)
        case .systemVision:
            #if canImport(Vision) && canImport(CoreGraphics)
            guard let cgImage = image.toCGImage() else {
                throw VisionError.invalidInput("Failed to render ImageDataset to CGImage")
            }
            return try await detectWithSystemVision(cgImage: cgImage)
            #else
            // Fallback lightweight detector
            let detector = YOLOv8Detector(confidenceThreshold: confidenceThreshold, iouThreshold: iouThreshold)
            return try await detector.detect(image: image)
            #endif
        }
    }

    // MARK: - Class-Filtered Detection

    /// Detects objects in an image file and keeps only boxes whose `classLabel` is in `targetClasses`.
    ///
    /// Use this when the task defines its own label set, for example to drop `person` boxes from
    /// ``Engine/systemVision`` on a `car`-only dataset. Matching is exact and case-sensitive.
    /// - Parameters:
    ///   - imageURL: Local file URL to the target image.
    ///   - targetClasses: Labels to keep; `nil` keeps every box and an empty set keeps none.
    /// - Throws: `VisionError.invalidInput` if the image cannot be read or processed.
    /// - Returns: Detected boxes restricted to `targetClasses`.
    public func detect(imageURL: URL, targetClasses: Set<String>?) async throws -> [BoundingBox] {
        Self.filter(try await detect(imageURL: imageURL), to: targetClasses)
    }

    /// Detects objects in an in-memory image and keeps only boxes whose `classLabel` is in `targetClasses`.
    /// - Parameters:
    ///   - image: Source image dataset.
    ///   - targetClasses: Labels to keep; `nil` keeps every box and an empty set keeps none.
    /// - Throws: `VisionError.invalidInput` if image dimensions are non-positive.
    /// - Returns: Detected boxes restricted to `targetClasses`.
    public func detect(image: ImageDataset, targetClasses: Set<String>?) async throws -> [BoundingBox] {
        Self.filter(try await detect(image: image), to: targetClasses)
    }

    /// Evaluates detection on an annotated dataset after restricting predictions to `targetClasses`.
    ///
    /// Predictions outside `targetClasses` are removed before matching, so they no longer count as false positives.
    /// Ground truth is not filtered. Pass the dataset's own class names, for example
    /// `Set(dataset.flatMap { $0.groundTruth.map(\.classLabel) })` or the names from `data.yaml`.
    /// - Parameters:
    ///   - dataset: Array of paired image URLs and ground-truth bounding boxes.
    ///   - targetClasses: Labels to keep; `nil` keeps every prediction.
    /// - Throws: An error if inference fails on any image.
    /// - Returns: `DetectionMetrics` including mAP@50, mAP@50:95, and mean IoU.
    public func evaluate(
        dataset: [(imageURL: URL, groundTruth: [BoundingBox])],
        targetClasses: Set<String>?
    ) async throws -> DetectionMetrics {
        var allPredictions: [[BoundingBox]] = []
        var allGroundTruths: [[BoundingBox]] = []
        allPredictions.reserveCapacity(dataset.count)
        allGroundTruths.reserveCapacity(dataset.count)
        for pair in dataset {
            allPredictions.append(try await detect(imageURL: pair.imageURL, targetClasses: targetClasses))
            allGroundTruths.append(pair.groundTruth)
        }
        return try ObjectDetectionEvaluator.evaluate(
            predictions: allPredictions,
            groundTruths: allGroundTruths,
            iouThreshold: 0.50
        )
    }

    /// Evaluates detection on YOLO dataset samples (including negative images) after restricting predictions.
    /// - Parameters:
    ///   - samples: Samples from ``YOLOAnnotationParser/parseDatasetSamples(imagesDirectory:labelsDirectory:classLabels:maxImages:seed:)``.
    ///   - targetClasses: Labels to keep; `nil` keeps every prediction.
    /// - Throws: An error if inference fails on any image.
    /// - Returns: `DetectionMetrics` including mAP@50, mAP@50:95, and mean IoU.
    public func evaluate(samples: [YOLODatasetSample], targetClasses: Set<String>?) async throws -> DetectionMetrics {
        try await evaluate(
            dataset: samples.map { (imageURL: $0.imageURL, groundTruth: $0.groundTruth) },
            targetClasses: targetClasses
        )
    }

    static func filter(_ boxes: [BoundingBox], to targetClasses: Set<String>?) -> [BoundingBox] {
        guard let targetClasses else { return boxes }
        return boxes.filter { targetClasses.contains($0.classLabel) }
    }

    // MARK: - Empirical Dataset Evaluation (mAP@50)

    /// Evaluates object detection performance across an annotated dataset, returning empirical mAP@50.
    ///
    /// - Parameter dataset: Array of paired image URLs and ground-truth bounding boxes.
    /// - Throws: An error if inference fails on any image.
    /// - Returns: Comprehensive `DetectionMetrics` including mAP@50, mAP@50:95, and mean IoU.
    public func evaluate(
        dataset: [(imageURL: URL, groundTruth: [BoundingBox])]
    ) async throws -> DetectionMetrics {
        guard !dataset.isEmpty else {
            return try ObjectDetectionEvaluator.evaluate(predictions: [], groundTruths: [])
        }

        var allPredictions: [[BoundingBox]] = []
        var allGroundTruths: [[BoundingBox]] = []

        for pair in dataset {
            let preds = try await detect(imageURL: pair.imageURL)
            allPredictions.append(preds)
            allGroundTruths.append(pair.groundTruth)
        }

        return try ObjectDetectionEvaluator.evaluate(
            predictions: allPredictions,
            groundTruths: allGroundTruths,
            iouThreshold: 0.50
        )
    }

    /// Evaluates an entire annotated dataset directory in standard YOLO format.
    ///
    /// - Parameters:
    ///   - imagesDirectory: Folder containing dataset images.
    ///   - labelsDirectory: Optional custom folder containing `.txt` annotations.
    ///   - classLabels: Mapping of integer class IDs to class name strings.
    /// - Throws: An error if the directory is missing or evaluation fails.
    /// - Returns: Comprehensive `DetectionMetrics` report.
    public func evaluate(
        imagesDirectory: URL,
        labelsDirectory: URL? = nil,
        classLabels: [String] = []
    ) async throws -> DetectionMetrics {
        let pairedDataset = try YOLOAnnotationParser.parseDataset(
            imagesDirectory: imagesDirectory,
            labelsDirectory: labelsDirectory,
            classLabels: classLabels
        )
        return try await evaluate(dataset: pairedDataset)
    }

    // MARK: - Private Helpers

    #if canImport(Vision)
    private func detectWithSystemVision(imageURL: URL) async throws -> [BoundingBox] {
        let animalReq = VNRecognizeAnimalsRequest()
        let humanReq = VNDetectHumanRectanglesRequest()
        let handler = VNImageRequestHandler(url: imageURL, options: [:])

        do {
            try handler.perform([animalReq, humanReq])
        } catch {
            throw VisionError.invalidInput("System Vision request failed: \(error.localizedDescription)")
        }

        return extractBoundingBoxes(from: animalReq, humanReq: humanReq)
    }

    #if canImport(CoreGraphics)
    private func detectWithSystemVision(cgImage: CGImage) async throws -> [BoundingBox] {
        let animalReq = VNRecognizeAnimalsRequest()
        let humanReq = VNDetectHumanRectanglesRequest()
        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])

        do {
            try handler.perform([animalReq, humanReq])
        } catch {
            throw VisionError.invalidInput("System Vision request failed: \(error.localizedDescription)")
        }

        return extractBoundingBoxes(from: animalReq, humanReq: humanReq)
    }
    #endif

    private func extractBoundingBoxes(
        from animalReq: VNRecognizeAnimalsRequest,
        humanReq: VNDetectHumanRectanglesRequest
    ) -> [BoundingBox] {
        var candidates: [BoundingBox] = []

        if let animalResults = animalReq.results {
            for obs in animalResults {
                let conf = Double(obs.labels.first?.confidence ?? obs.confidence)
                guard conf >= confidenceThreshold else { continue }

                let label = obs.labels.first?.identifier ?? "animal"
                // Apple Vision normalized coordinates have origin at bottom-left:
                // Convert to top-left image origin:
                let xMin = Double(obs.boundingBox.minX)
                let yMin = max(0.0, 1.0 - Double(obs.boundingBox.maxY))
                let xMax = Double(obs.boundingBox.maxX)
                let yMax = min(1.0, 1.0 - Double(obs.boundingBox.minY))

                candidates.append(BoundingBox(
                    xMin: xMin, yMin: yMin,
                    xMax: xMax, yMax: yMax,
                    confidence: conf,
                    classLabel: label
                ))
            }
        }

        if let humanResults = humanReq.results {
            for obs in humanResults {
                let conf = Double(obs.confidence)
                guard conf >= confidenceThreshold else { continue }

                let xMin = Double(obs.boundingBox.minX)
                let yMin = max(0.0, 1.0 - Double(obs.boundingBox.maxY))
                let xMax = Double(obs.boundingBox.maxX)
                let yMax = min(1.0, 1.0 - Double(obs.boundingBox.minY))

                candidates.append(BoundingBox(
                    xMin: xMin, yMin: yMin,
                    xMax: xMax, yMax: yMax,
                    confidence: conf,
                    classLabel: "person"
                ))
            }
        }

        // Apply Non-Maximum Suppression
        return nonMaximumSuppression(boxes: candidates, iouThreshold: iouThreshold)
    }

    private func nonMaximumSuppression(boxes: [BoundingBox], iouThreshold: Double) -> [BoundingBox] {
        let sorted = boxes.sorted { $0.confidence > $1.confidence }
        var selected: [BoundingBox] = []

        for box in sorted {
            var keep = true
            for prev in selected where prev.classLabel == box.classLabel {
                if box.iou(with: prev) > iouThreshold {
                    keep = false
                    break
                }
            }
            if keep {
                selected.append(box)
            }
        }
        return selected
    }
    #endif
}

// MARK: - YOLOv8Detector File Loading Extensions

extension YOLOv8Detector {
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
}

// MARK: - Training

extension NeuralObjectDetector {
    /// Trains a YOLOv8 detector natively on MLX and wraps it in a `NeuralObjectDetector`.
    ///
    /// Creates a ``YOLOv8Detector`` for `classLabels`, optionally transfers `pretrainedWeights` (`.onnx` or
    /// `.safetensors`; class layers are re-initialized when the class count differs), runs
    /// ``YOLOv8Detector/train(on:validation:configuration:progress:batchProgress:)``, and returns the trained detector with
    /// `confidenceThreshold` and `iouThreshold` for inference. Use ``YOLOv8Detector/saveWeights(to:)``,
    /// ``YOLOv8Detector/exportONNX(to:imageSize:)`` or ``YOLOv8Detector/exportCoreML(to:imageSize:)`` on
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
        scale: YOLOv8Scale = .detection(.n),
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
        let yolo = YOLOv8Detector(scale: scale, confidenceThreshold: confidenceThreshold, iouThreshold: iouThreshold,
                                  classLabels: classLabels)
        if let pretrainedWeights {
            try await yolo.loadPretrainedWeights(contentsOf: pretrainedWeights)
        }
        let report = try await yolo.train(on: training, validation: validation, configuration: configuration,
                                          progress: progress, batchProgress: batchProgress)
        return (NeuralObjectDetector(yoloDetector: yolo), report)
    }
}
