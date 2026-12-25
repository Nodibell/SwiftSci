import Foundation
import SwiftDataFrame
#if canImport(Vision)
import Vision
#endif
#if canImport(CoreGraphics)
import CoreGraphics
#endif
#if canImport(CoreVideo)
import CoreVideo
#endif
#if canImport(ImageIO)
import ImageIO
#endif

/// A detector that `NeuralObjectDetector` can run: YOLOX, or a model from another module such as SwiftYOLO.
public protocol ObjectDetectionModel: Sendable {
    /// Detects objects in an in-memory image.
    /// - Parameter image: Source image.
    /// - Returns: Detected boxes in image pixels.
    func detect(image: ImageDataset) async throws -> [BoundingBox]
}

#if canImport(MLX)
extension YOLOXDetector: ObjectDetectionModel {}
#endif

/// High-level object detection with Apple Vision's built-in detectors or a trained ``ObjectDetectionModel``.
///
/// Enables out-of-the-box live bounding box prediction and empirical mAP@50 / IoU benchmarking
/// across annotated image datasets without requiring synthetic metrics or manual boilerplate.
public struct NeuralObjectDetector: Sendable {

    /// Underlying detection model engine.
    public enum Engine: Sendable {
        /// Utilizes built-in system neural detectors (Apple Vision framework) requiring no external weights.
        case systemVision
        /// Runs a trained detector, such as ``YOLOXDetector``.
        case model(any ObjectDetectionModel)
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

    #if canImport(MLX)
    /// Creates a NeuralObjectDetector that runs a YOLOX detector with its own thresholds.
    /// - Parameter yoloxDetector: The configured YOLOX detector.
    public init(yoloxDetector: YOLOXDetector) {
        self.init(engine: .model(yoloxDetector),
                  confidenceThreshold: yoloxDetector.confidenceThreshold,
                  iouThreshold: yoloxDetector.iouThreshold)
    }
    #endif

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
        case .model(let detector):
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
        case .model(let detector):
            return try await detector.detect(image: image)
        case .systemVision:
            #if canImport(Vision) && canImport(CoreGraphics)
            guard let cgImage = image.toCGImage() else {
                throw VisionError.invalidInput("Failed to render ImageDataset to CGImage")
            }
            return try await detectWithSystemVision(cgImage: cgImage)
            #else
            throw VisionError.notImplemented("Apple Vision detection is not available on this platform")
            #endif
        }
    }

    #if canImport(CoreVideo) && canImport(ImageIO)
    /// Detects object bounding boxes directly from a Core Video `CVPixelBuffer` without disk I/O.
    ///
    /// - For ``Engine/systemVision``, dispatches directly to `VNImageRequestHandler(cvPixelBuffer:orientation:)`.
    /// - For ``Engine/model(_:)`` wrapping a ``YOLOXDetector``, calls ``YOLOXDetector/detect(pixelBuffer:orientation:)``.
    /// - For any other ``ObjectDetectionModel``, converts the buffer via ``ImageDataset/init(pixelBuffer:orientation:)``
    ///   and calls ``ObjectDetectionModel/detect(image:)``.
    ///
    /// - Parameters:
    ///   - pixelBuffer: Source `CVPixelBuffer` (for example, from an `AVCaptureVideoDataOutput` camera frame).
    ///   - orientation: Image orientation describing how the pixel buffer contents should be oriented
    ///     (default: `.up`).
    /// - Throws: ``VisionError/invalidInput(_:)`` if the buffer is invalid or inference fails, or
    ///   ``VisionError/notImplemented(_:)`` if Apple Vision is unavailable.
    /// - Returns: List of detected `BoundingBox` instances.
    public func detect(
        pixelBuffer: CVPixelBuffer,
        orientation: CGImagePropertyOrientation = .up
    ) async throws -> [BoundingBox] {
        switch engine {
        case .systemVision:
            #if canImport(Vision)
            return try detectWithSystemVision(pixelBuffer: pixelBuffer, orientation: orientation)
            #else
            throw VisionError.notImplemented("Apple Vision detection is not available on this platform")
            #endif
        case .model(let detector):
            #if canImport(MLX)
            if let yoloxDetector = detector as? YOLOXDetector {
                return try yoloxDetector.detect(pixelBuffer: pixelBuffer, orientation: orientation)
            }
            #endif
            let dataset = try ImageDataset(pixelBuffer: pixelBuffer, orientation: orientation)
            return try await detector.detect(image: dataset)
        }
    }
    #endif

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

    #if canImport(CoreVideo) && canImport(ImageIO)
    /// Detects objects in a `CVPixelBuffer` and keeps only boxes whose `classLabel` is in `targetClasses`.
    /// - Parameters:
    ///   - pixelBuffer: Source `CVPixelBuffer`.
    ///   - orientation: Image orientation describing how the pixel buffer contents should be oriented
    ///     (default: `.up`).
    ///   - targetClasses: Labels to keep; `nil` keeps every box and an empty set keeps none.
    /// - Throws: ``VisionError/invalidInput(_:)`` if the buffer is invalid or inference fails.
    /// - Returns: Detected boxes restricted to `targetClasses`.
    public func detect(
        pixelBuffer: CVPixelBuffer,
        orientation: CGImagePropertyOrientation = .up,
        targetClasses: Set<String>?
    ) async throws -> [BoundingBox] {
        Self.filter(try await detect(pixelBuffer: pixelBuffer, orientation: orientation), to: targetClasses)
    }
    #endif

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
    ///   - samples: Samples from `YOLOAnnotationParser/parseDatasetSamples(imagesDirectory:labelsDirectory:classLabels:maxImages:seed:)`.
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
        try await SecurityScopedFileAccess.withAccess(to: imagesDirectory) {
            try await SecurityScopedFileAccess.withOptionalAccess(to: labelsDirectory) {
                let pairedDataset = try YOLOAnnotationParser.parseDataset(
                    imagesDirectory: imagesDirectory,
                    labelsDirectory: labelsDirectory,
                    classLabels: classLabels
                )
                return try await evaluate(dataset: pairedDataset)
            }
        }
    }

    // MARK: - Private Helpers

    #if canImport(Vision)
    private func performSystemVision(with handler: VNImageRequestHandler) throws -> [BoundingBox] {
        let animalReq = VNRecognizeAnimalsRequest()
        let humanReq = VNDetectHumanRectanglesRequest()

        do {
            try handler.perform([animalReq, humanReq])
        } catch {
            throw VisionError.invalidInput("System Vision request failed: \(error.localizedDescription)")
        }

        return extractBoundingBoxes(from: animalReq, humanReq: humanReq)
    }

    private func detectWithSystemVision(imageURL: URL) async throws -> [BoundingBox] {
        try SecurityScopedFileAccess.withAccess(to: imageURL) {
            let handler = VNImageRequestHandler(url: imageURL, options: [:])
            return try performSystemVision(with: handler)
        }
    }

    #if canImport(CoreGraphics)
    private func detectWithSystemVision(cgImage: CGImage) async throws -> [BoundingBox] {
        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        return try performSystemVision(with: handler)
    }
    #endif

    #if canImport(CoreVideo) && canImport(ImageIO)
    private func detectWithSystemVision(
        pixelBuffer: CVPixelBuffer,
        orientation: CGImagePropertyOrientation
    ) throws -> [BoundingBox] {
        guard CVPixelBufferGetWidth(pixelBuffer) > 0, CVPixelBufferGetHeight(pixelBuffer) > 0 else {
            throw VisionError.invalidInput("CVPixelBuffer dimensions must be non-zero")
        }
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: orientation, options: [:])
        return try performSystemVision(with: handler)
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
