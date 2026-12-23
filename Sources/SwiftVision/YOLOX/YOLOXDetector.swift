// SPDX-License-Identifier: Apache-2.0
// Ported from YOLOX (Megvii), Apache-2.0: preproc in yolox/data/data_augment.py,
// postprocess in yolox/utils/boxes.py and COCO_CLASSES in yolox/data/datasets/coco_classes.py
// https://github.com/Megvii-BaseDetection/YOLOX/tree/6ddff4824372906469a7fae2dc3206c7aa4bbaee
// Copyright (c) Megvii Inc. All rights reserved.
// Changed for SwiftSci: translated from Python to Swift; uses SwiftSci's Letterbox and
// NonMaximumSuppression; returns BoundingBox values clipped to the image.
// See NOTICE and LICENSE-APACHE-2.0.

import Foundation
#if canImport(CoreVideo)
import CoreVideo
#endif
#if canImport(ImageIO)
import ImageIO
#endif

/// One detection before it is mapped to a ``BoundingBox``: corners in network-input pixels.
struct YOLOXCandidate: Equatable, Sendable {
    var box: SIMD4<Float>
    var objectness: Float
    var classScore: Float
    var classID: Int
    var score: Float { objectness * classScore }
}

enum YOLOXPostprocess {
    /// `postprocess` for one image: rows of `(cx, cy, w, h, objectness, scores…)`.
    /// Keeps rows whose `objectness × best class score` is at least `confidenceThreshold`,
    /// then applies NMS, per class unless `classAgnostic`.
    static func run(predictions: [Float], rowLength: Int, confidenceThreshold: Float,
                    iouThreshold: Float, classAgnostic: Bool) -> [YOLOXCandidate] {
        let rows = predictions.count / rowLength
        var candidates: [YOLOXCandidate] = []
        predictions.withUnsafeBufferPointer { p in
            for r in 0..<rows {
                let base = r * rowLength
                var best = 0
                var bestScore = p[base + 5]
                for c in 1..<(rowLength - 5) where p[base + 5 + c] > bestScore {
                    best = c
                    bestScore = p[base + 5 + c]
                }
                let objectness = p[base + 4]
                guard objectness * bestScore >= confidenceThreshold else { continue }
                let (cx, cy, w, h) = (p[base], p[base + 1], p[base + 2], p[base + 3])
                candidates.append(YOLOXCandidate(
                    box: SIMD4(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2),
                    objectness: objectness, classScore: bestScore, classID: best))
            }
        }
        let kept = NonMaximumSuppression.select(
            boxes: candidates.map(\.box), scores: candidates.map(\.score), iouThreshold: iouThreshold,
            classIDs: classAgnostic ? nil : candidates.map(\.classID))
        return kept.map { candidates[$0] }
    }
}

/// The 80 COCO class names, in the order of the official YOLOX weights.
public let yoloxCOCOClassNames: [String] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

#if canImport(MLX)
import MLX
import SwiftDataFrame
import SwiftSafeTensors

/// Object detection with YOLOX: letterboxing, the network, thresholds and NMS.
///
/// YOLOX is licensed under Apache-2.0, so this detector can be used in closed-source apps
/// (keep the YOLOX notice; see `NOTICE`). It does not use the AGPL-3.0 YOLOv8/11 code.
///
/// ```swift
/// let detector = try YOLOXDetector(size: .s, weightsURL: URL(fileURLWithPath: "yolox_s.safetensors"))
/// let boxes = try detector.detect(imageURL: URL(fileURLWithPath: "street.jpg"))
/// for box in boxes { print(box.classLabel, box.confidence) }
/// ```
///
/// Inference runs one call at a time; concurrent calls wait for each other.
// SAFETY: Mutable model inference is serialized by lock (NSLock); all other stored properties are immutable.
public final class YOLOXDetector: Persistable, @unchecked Sendable {
    /// The network.
    public let model: YOLOXModel
    /// Class names, indexed like the network's class outputs.
    public let classNames: [String]
    /// Network input width; a multiple of 32.
    public let inputWidth: Int
    /// Network input height; a multiple of 32.
    public let inputHeight: Int
    /// Minimum `objectness × class score` for a detection (default 0.25).
    public let confidenceThreshold: Double
    /// NMS overlap threshold (default 0.45).
    public let iouThreshold: Double
    /// `true` suppresses overlapping boxes across classes; `false` only within a class.
    public let classAgnosticNMS: Bool

    private let lock = NSLock()

    /// Wraps a loaded network.
    /// - Throws: `VisionError.invalidInput` when the class names do not match the network
    ///   or the input size is not a positive multiple of 32.
    public init(model: YOLOXModel, classNames: [String], inputWidth: Int, inputHeight: Int,
                confidenceThreshold: Double = 0.25, iouThreshold: Double = 0.45,
                classAgnosticNMS: Bool = false) throws {
        guard classNames.count == model.configuration.numClasses else {
            throw VisionError.invalidInput(
                "YOLOXDetector: \(classNames.count) class names for a network with \(model.configuration.numClasses) classes.")
        }
        guard inputWidth > 0, inputHeight > 0, inputWidth % 32 == 0, inputHeight % 32 == 0 else {
            throw VisionError.invalidInput(
                "YOLOXDetector: input size must be a positive multiple of 32, got \(inputWidth)x\(inputHeight).")
        }
        self.model = model
        self.classNames = classNames
        self.inputWidth = inputWidth
        self.inputHeight = inputHeight
        self.confidenceThreshold = confidenceThreshold
        self.iouThreshold = iouThreshold
        self.classAgnosticNMS = classAgnosticNMS
    }

    /// Loads an official-layout YOLOX model from a SafeTensors file.
    /// - Parameters:
    ///   - size: The model size the weights belong to.
    ///   - weightsURL: The `.safetensors` file.
    ///   - classNames: Class names (default: the 80 COCO classes of the official weights).
    ///   - inputSize: Square input size (default: the size's evaluation size, 416 or 640).
    ///   - confidenceThreshold: Minimum score (default 0.25).
    ///   - iouThreshold: NMS threshold (default 0.45).
    public convenience init(size: YOLOXModelSize, weightsURL: URL, classNames: [String] = yoloxCOCOClassNames,
                            inputSize: Int? = nil, confidenceThreshold: Double = 0.25,
                            iouThreshold: Double = 0.45) throws {
        let model = try YOLOXModel(configuration: .init(size: size, numClasses: classNames.count),
                                   weightsURL: weightsURL)
        let side = inputSize ?? size.inputSize
        try self.init(model: model, classNames: classNames, inputWidth: side, inputHeight: side,
                      confidenceThreshold: confidenceThreshold, iouThreshold: iouThreshold)
    }

    /// Detects objects in an image file. Boxes are in the image's pixels.
    public func detect(imageURL: URL) throws -> [BoundingBox] {
        try detect(image: ImageDataset.load(from: imageURL))
    }

    /// Detects objects in an image (planar RGB, values in `[0, 1]`). Boxes are in its pixels.
    public func detect(image: ImageDataset) throws -> [BoundingBox] {
        try detect(images: [image])[0]
    }

    #if canImport(CoreVideo) && canImport(ImageIO)
    /// Detects objects in a Core Video pixel buffer (`CVPixelBuffer`) without disk I/O.
    ///
    /// Converts the pixel buffer to an ``ImageDataset`` via ``ImageDataset/init(pixelBuffer:orientation:)``
    /// and runs the same letterbox, forward pass, and NMS pipeline as ``detect(image:)``.
    ///
    /// - Parameters:
    ///   - pixelBuffer: Source `CVPixelBuffer` (for example, from an `AVCaptureSession` camera output).
    ///   - orientation: Image orientation describing how the pixel buffer contents should be oriented
    ///     (default: `.up`).
    /// - Returns: Detected bounding boxes in oriented image pixel coordinates.
    /// - Throws: ``VisionError/invalidInput(_:)`` if the pixel buffer is invalid or cannot be decoded.
    public func detect(
        pixelBuffer: CVPixelBuffer,
        orientation: CGImagePropertyOrientation = .up
    ) throws -> [BoundingBox] {
        let image = try ImageDataset(pixelBuffer: pixelBuffer, orientation: orientation)
        return try detect(image: image)
    }
    #endif

    /// Detects objects in several images with one batched forward pass.
    public func detect(images: [ImageDataset]) throws -> [[BoundingBox]] {
        try detect(images: images, confidenceThreshold: confidenceThreshold, iouThreshold: iouThreshold,
                   classAgnostic: classAgnosticNMS)
    }

    func detect(images: [ImageDataset], confidenceThreshold: Double, iouThreshold: Double,
                classAgnostic: Bool) throws -> [[BoundingBox]] {
        guard !images.isEmpty else { return [] }
        var pixels: [Float] = []
        pixels.reserveCapacity(images.count * inputWidth * inputHeight * 3)
        var geometries: [LetterboxGeometry] = []
        for image in images {
            let (letterboxed, geometry) = try Self.letterbox(image, width: inputWidth, height: inputHeight)
            pixels += letterboxed
            geometries.append(geometry)
        }
        let rowLength = 5 + classNames.count
        let predictions: [Float] = lock.withLock {
            let input = MLXArray(pixels, [images.count, inputHeight, inputWidth, 3])
            let output = model(input)
            eval(output)
            return output.asArray(Float.self)
        }
        let perImage = predictions.count / images.count
        return geometries.enumerated().map { index, geometry in
            let rows = Array(predictions[(index * perImage)..<((index + 1) * perImage)])
            return YOLOXPostprocess.run(
                predictions: rows, rowLength: rowLength, confidenceThreshold: Float(confidenceThreshold),
                iouThreshold: Float(iouThreshold), classAgnostic: classAgnostic
            ).map { candidate in
                geometry.toOriginal(BoundingBox(
                    xMin: Double(candidate.box[0]), yMin: Double(candidate.box[1]),
                    xMax: Double(candidate.box[2]), yMax: Double(candidate.box[3]),
                    confidence: Double(candidate.score), classLabel: classNames[candidate.classID]))
            }
        }
    }

    /// `preproc`: top-left letterbox with grey 114, then NHWC **BGR** values from 0 to 255.
    static func letterbox(_ image: ImageDataset, width: Int, height: Int) throws -> ([Float], LetterboxGeometry) {
        var rgb = image
        if image.channels == 1 {
            rgb = ImageDataset(width: image.width, height: image.height, channels: 3,
                               data: image.data + image.data + image.data)
        } else if image.channels == 4 {
            rgb = ImageDataset(width: image.width, height: image.height, channels: 3,
                               data: Array(image.data[0..<(3 * image.width * image.height)]))
        }
        guard rgb.channels == 3 else {
            throw VisionError.invalidInput("YOLOXDetector: expected 1, 3 or 4 channels, got \(image.channels).")
        }
        let (boxed, geometry) = try Letterbox.apply(to: rgb, width: width, height: height,
                                                    fill: 114.0 / 255.0, alignment: .topLeft)
        let plane = width * height
        var hwc = [Float](repeating: 0, count: plane * 3)
        boxed.data.withUnsafeBufferPointer { src in
            for p in 0..<plane {
                hwc[p * 3 + 0] = Float((src[2 * plane + p] * 255).rounded())  // B
                hwc[p * 3 + 1] = Float((src[plane + p] * 255).rounded())      // G
                hwc[p * 3 + 2] = Float((src[p] * 255).rounded())              // R
            }
        }
        return (hwc, geometry)
    }

    // MARK: - Evaluation

    /// Evaluates the detector on annotated samples (YOLO-format labels, normalized boxes).
    ///
    /// Uses YOLOX's evaluation settings by default: confidence 0.01 and per-class NMS at 0.65.
    /// - Parameters:
    ///   - samples: Samples from `YOLODatasetSplit.parseDatasetSamples`.
    ///   - targetClasses: Keep only predictions with these labels; `nil` keeps all.
    ///   - confidenceThreshold: Minimum score for a prediction to be scored.
    ///   - iouThreshold: NMS threshold.
    ///   - batchSize: Images per forward pass.
    /// - Returns: mAP@50, mAP@50:95, precision, recall and per-class AP.
    public func evaluate(samples: [YOLODatasetSample], targetClasses: Set<String>? = nil,
                         confidenceThreshold: Double = 0.01, iouThreshold: Double = 0.65,
                         batchSize: Int = 8) throws -> DetectionMetrics {
        let predictions = try predictNormalized(samples: samples, targetClasses: targetClasses,
                                                confidenceThreshold: confidenceThreshold,
                                                iouThreshold: iouThreshold, batchSize: batchSize)
        return try ObjectDetectionEvaluator.evaluate(predictions: predictions,
                                                     groundTruths: samples.map(\.groundTruth))
    }

    /// Predictions per sample with boxes normalized to `[0, 1]`, like the labels.
    func predictNormalized(samples: [YOLODatasetSample], targetClasses: Set<String>?,
                           confidenceThreshold: Double, iouThreshold: Double,
                           batchSize: Int) throws -> [[BoundingBox]] {
        var result: [[BoundingBox]] = []
        result.reserveCapacity(samples.count)
        for start in stride(from: 0, to: samples.count, by: max(1, batchSize)) {
            let batch = samples[start..<min(start + max(1, batchSize), samples.count)]
            let images = try batch.map { try ImageDataset.load(from: $0.imageURL) }
            let boxes = try detect(images: images, confidenceThreshold: confidenceThreshold,
                                   iouThreshold: iouThreshold, classAgnostic: false)
            for (image, imageBoxes) in zip(images, boxes) {
                let (w, h) = (Double(image.width), Double(image.height))
                result.append(imageBoxes.compactMap { box in
                    if let targetClasses, !targetClasses.contains(box.classLabel) { return nil }
                    return BoundingBox(xMin: box.xMin / w, yMin: box.yMin / h, xMax: box.xMax / w,
                                       yMax: box.yMax / h, confidence: box.confidence, classLabel: box.classLabel)
                })
            }
        }
        return result
    }

    // MARK: - Persistence

    private struct DetectorMetadata: Codable {
        let depth: Double
        let width: Double
        let depthwise: Bool
        let numClasses: Int
        let classNames: [String]
        let inputWidth: Int
        let inputHeight: Int
        let confidenceThreshold: Double
        let iouThreshold: Double
        let classAgnosticNMS: Bool
    }

    private static let metadataKey = "swiftsci_yolox_detector"

    /// Saves the detector weights and configuration (architecture multipliers, class names, input dimensions, and thresholds)
    /// as a SafeTensors file using security-scoped file access.
    ///
    /// - Parameter url: Destination `.safetensors` file URL.
    /// - Throws: Encoding or I/O errors if writing fails.
    public func save(to url: URL) async throws {
        let payload = DetectorMetadata(
            depth: model.configuration.depth,
            width: model.configuration.width,
            depthwise: model.configuration.depthwise,
            numClasses: model.configuration.numClasses,
            classNames: classNames,
            inputWidth: inputWidth,
            inputHeight: inputHeight,
            confidenceThreshold: confidenceThreshold,
            iouThreshold: iouThreshold,
            classAgnosticNMS: classAgnosticNMS
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let json = String(decoding: try encoder.encode(payload), as: UTF8.self)
        let file = try lock.withLock {
            try model.makeWeightsFile(metadata: [
                "format": "pt",
                "producer": "SwiftSci YOLOXDetector",
                Self.metadataKey: json,
            ])
        }
        try file.write(to: url)
    }

    /// Loads a detector saved by ``save(to:)`` from a SafeTensors file.
    ///
    /// For raw official YOLOX weight files that do not embed detector configuration metadata, use
    /// ``init(size:weightsURL:classNames:inputSize:confidenceThreshold:iouThreshold:)``.
    ///
    /// - Parameter url: Source `.safetensors` file URL.
    /// - Returns: A restored ``YOLOXDetector`` reproducing identical detections.
    /// - Throws: `VisionError.invalidInput` if detector metadata is missing or invalid, ``YOLOXError`` if weights fail
    ///   validation, or file I/O errors.
    public static func load(from url: URL) async throws -> YOLOXDetector {
        let file = try SafeTensorsFile(contentsOf: url)
        guard let json = file.metadata[metadataKey], let data = json.data(using: .utf8) else {
            throw VisionError.invalidInput(
                "YOLOXDetector.load(from:) requires detector metadata; use YOLOXDetector(size:weightsURL:) for raw weights.")
        }
        let meta: DetectorMetadata
        do {
            meta = try JSONDecoder().decode(DetectorMetadata.self, from: data)
        } catch {
            throw VisionError.invalidInput("YOLOXDetector: invalid detector metadata (\(error.localizedDescription)).")
        }
        let model = YOLOXModel(configuration: YOLOXConfiguration(
            depth: meta.depth, width: meta.width, depthwise: meta.depthwise, numClasses: meta.numClasses))
        try model.loadWeights(file)
        return try YOLOXDetector(
            model: model,
            classNames: meta.classNames,
            inputWidth: meta.inputWidth,
            inputHeight: meta.inputHeight,
            confidenceThreshold: meta.confidenceThreshold,
            iouThreshold: meta.iouThreshold,
            classAgnosticNMS: meta.classAgnosticNMS
        )
    }
}
#endif
