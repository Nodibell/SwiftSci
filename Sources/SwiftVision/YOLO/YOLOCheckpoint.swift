import Foundation
import MLX

/// What a YOLOv8 checkpoint describes: task, model size, class names and input size.
///
/// Read it with ``read(contentsOf:)`` before creating a model, or let ``YOLOv8Detector/load(contentsOf:confidenceThreshold:iouThreshold:)``
/// and ``YOLOv8Classifier/load(contentsOf:)`` do it. Supported files: Ultralytics ONNX exports, SafeTensors written by
/// `saveWeights(to:)`, and Ultralytics state dicts converted with `Benchmarks/Python/yolo_checkpoint_to_safetensors.py`.
public struct YOLOCheckpointInfo: Sendable, Equatable {
    /// Model task.
    public enum Task: String, Sendable, Equatable {
        /// Object detection (`YOLOv8Detector`).
        case detect
        /// Image classification (`YOLOv8Classifier`).
        case classify
    }

    /// Model task.
    public let task: Task
    /// Model size, inferred from the width of the first convolution.
    public let size: YOLOv8Size
    /// Class names in output order: from the file's metadata when present, otherwise `class_<i>` placeholders.
    public let classLabels: [String]
    /// Square input size recorded in the file's metadata (`imgsz`), or `nil` when the file does not record one.
    public let imageSize: Int?

    /// Creates a description.
    public init(task: Task, size: YOLOv8Size, classLabels: [String], imageSize: Int?) {
        self.task = task
        self.size = size
        self.classLabels = classLabels
        self.imageSize = imageSize
    }

    /// Reads the description from an `.onnx` or `.safetensors` checkpoint without building a model.
    /// - Throws: `VisionError.invalidInput` if the file cannot be read or is not a recognizable YOLOv8 checkpoint.
    public static func read(contentsOf url: URL) throws -> YOLOCheckpointInfo {
        let shapes: [String: [Int]]
        let metadata: [String: String]
        switch url.pathExtension.lowercased() {
        case "onnx":
            guard let data = try? Data(contentsOf: url, options: .mappedIfSafe) else {
                throw VisionError.invalidInput("Failed to read YOLOv8 checkpoint at \(url.path)")
            }
            shapes = ONNXWeightReader.parse(data: data).mapValues(\.shape)
            metadata = ONNXWeightReader.metadata(data: data)
        case "safetensors":
            do {
                let (arrays, meta) = try MLX.loadArraysAndMetadata(url: url)
                shapes = arrays.mapValues(\.shape)
                metadata = meta
            } catch {
                throw VisionError.invalidInput("Failed to read YOLOv8 checkpoint at \(url.path): \(error.localizedDescription)")
            }
        default:
            throw VisionError.invalidInput("Unsupported YOLOv8 checkpoint '.\(url.pathExtension)': use .onnx or .safetensors.")
        }
        return try describe(shapes: shapes, metadata: metadata)
    }

    /// Infers the description from tensor names, shapes and metadata (ONNX / PyTorch `[out, …]` kernels and MLX
    /// `[out, …]` kernels both store output channels first).
    static func describe(shapes: [String: [Int]], metadata: [String: String]) throws -> YOLOCheckpointInfo {
        let task: Task
        switch metadata["format"] ?? metadata["task"] {
        case YOLOv8Detector.checkpointFormat, "detect": task = .detect
        case YOLOv8Classifier.checkpointFormat, "classify": task = .classify
        default:
            if shapes.keys.contains(where: { $0.hasPrefix("model.22.") || $0.hasPrefix("head.cv3_") }) {
                task = .detect
            } else if shapes.keys.contains(where: { $0.hasPrefix("model.9.linear") || $0.hasPrefix("head.linear") }) {
                task = .classify
            } else {
                throw VisionError.invalidInput("Not a YOLOv8 detection or classification checkpoint")
            }
        }
        guard let width = ["model.0.conv.weight", "backbone.b0.conv.weight", "b0.conv.weight"].lazy
            .compactMap({ shapes[$0]?.first }).first,
              let size = YOLOv8Size.allCases.first(where: { YOLOv8Scale.detection($0).channels(64) == width }) else {
            throw VisionError.invalidInput("Cannot infer the YOLOv8 size: the first convolution is missing or has an unknown width")
        }
        let countKeys = task == .detect
            ? ["model.22.cv3.0.2.bias", "head.cv3_0_2.bias"]
            : ["model.9.linear.bias", "head.linear.bias"]
        guard let classCount = countKeys.lazy.compactMap({ shapes[$0]?.first }).first, classCount > 0 else {
            throw VisionError.invalidInput("Cannot infer the class count from the checkpoint's output layer")
        }
        var labels = (0..<classCount).map { "class_\($0)" }
        if let names = metadata["names"] {
            let parsed = (try? JSONDecoder().decode([String].self, from: Data(names.utf8)))
                ?? ONNXWeightReader.classNames(fromNamesMetadata: names)
            if let parsed, parsed.count == classCount { labels = parsed }
        }
        let imageSize = metadata["imgsz"].flatMap { text in
            text.split(whereSeparator: { !$0.isNumber }).first.flatMap { Int($0) }
        }
        return YOLOCheckpointInfo(task: task, size: size, classLabels: labels, imageSize: imageSize)
    }
}

extension YOLOv8Detector {
    /// Creates a detector configured from a checkpoint (model size, class names, inference size) and loads its
    /// weights, so the file is all you need to reopen a trained or exported model.
    /// - Parameters:
    ///   - url: `.onnx` or `.safetensors` checkpoint.
    ///   - confidenceThreshold: Detection confidence threshold.
    ///   - iouThreshold: NMS IoU threshold.
    /// - Returns: The ready detector; ``imageSize`` is the checkpoint's recorded size, or 640.
    /// - Throws: `VisionError.invalidInput` if the file is not a YOLOv8 detection checkpoint or fails validation.
    public static func load(contentsOf url: URL, confidenceThreshold: Double = 0.25,
                            iouThreshold: Double = 0.45) async throws -> YOLOv8Detector {
        let info = try YOLOCheckpointInfo.read(contentsOf: url)
        guard info.task == .detect else {
            throw VisionError.invalidInput("\(url.lastPathComponent) is a classification checkpoint; use YOLOv8Classifier.load(contentsOf:)")
        }
        let detector = YOLOv8Detector(scale: .detection(info.size), confidenceThreshold: confidenceThreshold,
                                      iouThreshold: iouThreshold, classLabels: info.classLabels,
                                      imageSize: info.imageSize ?? 640)
        try await detector.loadWeights(contentsOf: url)
        return detector
    }
}

extension YOLOv8Classifier {
    /// Creates a classifier configured from a checkpoint (model size, class names, input size) and loads its weights.
    /// - Parameter url: `.onnx` or `.safetensors` checkpoint.
    /// - Returns: The ready classifier; its input size is the checkpoint's recorded size, or 224.
    /// - Throws: `VisionError.invalidInput` if the file is not a YOLOv8 classification checkpoint or fails validation.
    public static func load(contentsOf url: URL) async throws -> YOLOv8Classifier {
        let info = try YOLOCheckpointInfo.read(contentsOf: url)
        guard info.task == .classify else {
            throw VisionError.invalidInput("\(url.lastPathComponent) is a detection checkpoint; use YOLOv8Detector.load(contentsOf:)")
        }
        let classifier = YOLOv8Classifier(scale: .classification(info.size), classLabels: info.classLabels,
                                          imageSize: info.imageSize ?? 224)
        try await classifier.loadWeights(contentsOf: url)
        return classifier
    }
}
