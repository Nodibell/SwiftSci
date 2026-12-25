// SPDX-License-Identifier: AGPL-3.0-only
// Part of SwiftSci's YOLO implementation: a Swift/MLX port of Ultralytics YOLO
// (https://github.com/ultralytics/ultralytics, Copyright Ultralytics, AGPL-3.0).
// Unlike the rest of SwiftSci (MIT), this file is licensed under the GNU AGPL-3.0.
// See NOTICE and LICENSE-AGPL-3.0.

// SwiftYOLO runs on MLX; without it the module is empty.
#if canImport(MLX)
import Foundation
import MLX
import SwiftML
import SwiftVision

/// What a YOLOv8 or YOLO11 checkpoint describes: task, architecture, model size, class names and input size.
///
/// Read it with ``read(contentsOf:)`` before creating a model, or let ``YOLODetector/load(contentsOf:confidenceThreshold:iouThreshold:)``
/// and ``YOLOClassifier/load(contentsOf:)`` do it. Supported files: Ultralytics ONNX exports, SafeTensors written by
/// `saveWeights(to:)`, and Ultralytics state dicts converted with `Benchmarks/Python/yolo_checkpoint_to_safetensors.py`.
public struct YOLOCheckpointInfo: Sendable, Equatable {
    /// Model task.
    public enum Task: String, Sendable, Equatable {
        /// Object detection (`YOLODetector`).
        case detect
        /// Image classification (`YOLOClassifier`).
        case classify
    }

    /// Model task.
    public let task: Task
    /// Model size, inferred from the width of the first convolution.
    public let size: YOLOSize
    /// Class names in output order: from the file's metadata when present, otherwise `class_<i>` placeholders.
    public let classLabels: [String]
    /// Square input size recorded in the file's metadata (`imgsz`), or `nil` when the file does not record one.
    public let imageSize: Int?
    /// Architecture family: from the file's metadata, or inferred from YOLO11-only layers (`C2PSA` attention).
    public let architecture: YOLOArchitecture

    /// Creates a YOLOv8 description.
    public init(task: Task, size: YOLOSize, classLabels: [String], imageSize: Int?) {
        self.init(task: task, size: size, classLabels: classLabels, imageSize: imageSize, architecture: .yolov8)
    }

    /// Creates a description.
    public init(task: Task, size: YOLOSize, classLabels: [String], imageSize: Int?, architecture: YOLOArchitecture) {
        self.task = task
        self.size = size
        self.classLabels = classLabels
        self.imageSize = imageSize
        self.architecture = architecture
    }

    /// Scale to build the model with: ``YOLOScale/detection(_:architecture:)`` or
    /// ``YOLOScale/classification(_:architecture:)``.
    public var scale: YOLOScale {
        task == .detect ? .detection(size, architecture: architecture) : .classification(size, architecture: architecture)
    }

    /// Model name in Ultralytics style, e.g. `YOLO11n` for detection or `YOLOv8s-cls` for classification.
    public var modelName: String { scale.displayName + (task == .classify ? "-cls" : "") }

    /// Reads the description from an `.onnx` or `.safetensors` checkpoint without building a model.
    /// - Throws: `VisionError.invalidInput` if the file cannot be read or is not a recognizable YOLOv8 checkpoint.
    public static func read(contentsOf url: URL) throws -> YOLOCheckpointInfo {
        let shapes: [String: [Int]]
        let metadata: [String: String]
        switch url.pathExtension.lowercased() {
        case "onnx":
            guard let data = try? SecurityScopedFileAccess.readData(from: url, options: .mappedIfSafe) else {
                throw VisionError.invalidInput("Failed to read YOLOv8 checkpoint at \(url.path)")
            }
            shapes = ONNXWeightReader.parse(data: data).mapValues(\.shape)
            metadata = ONNXWeightReader.metadata(data: data)
        case "safetensors":
            do {
                let (arrays, meta) = try SecurityScopedFileAccess.withAccess(to: url) {
                    try MLX.loadArraysAndMetadata(url: url)
                }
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
        // YOLO11 is the only family with C2PSA attention (`…attn.qkv…`) or depthwise class-branch layers.
        let architecture = metadata["architecture"].flatMap(YOLOArchitecture.init(rawValue:))
            ?? (shapes.keys.contains { $0.contains(".attn.qkv.") || $0.hasPrefix("head.cv3_0_0_dw.") } ? .yolo11 : .yolov8)
        let headIndex = architecture == .yolo11 ? 23 : 22, classifyIndex = architecture == .yolo11 ? 10 : 9
        let task: Task
        switch metadata["format"] ?? metadata["task"] {
        case YOLODetector.checkpointFormat, "detect": task = .detect
        case YOLOClassifier.checkpointFormat, "classify": task = .classify
        default:
            if shapes.keys.contains(where: { $0.hasPrefix("model.\(headIndex).") || $0.hasPrefix("head.cv3_") }) {
                task = .detect
            } else if shapes.keys.contains(where: { $0.hasPrefix("model.\(classifyIndex).linear") || $0.hasPrefix("head.linear") }) {
                task = .classify
            } else {
                throw VisionError.invalidInput("Not a YOLOv8 or YOLO11 detection or classification checkpoint")
            }
        }
        let size: YOLOSize
        if let recorded = metadata["size"].flatMap(YOLOSize.init(rawValue:)) {
            size = recorded
        } else {
            guard let width = ["model.0.conv.weight", "backbone.b0.conv.weight", "b0.conv.weight"].lazy
                .compactMap({ shapes[$0]?.first }).first else {
                throw VisionError.invalidInput("Cannot infer the YOLO size: the first convolution is missing")
            }
            let candidates = YOLOSize.allCases.filter {
                YOLOScale.detection($0, architecture: architecture).channels(64) == width
            }
            // YOLO11m and YOLO11l share widths; l repeats every C3k2 twice (`model.2.m.1`).
            let deeper = shapes.keys.contains { $0.hasPrefix("model.2.m.1.") || $0.contains("b2.bottleneckList.1.") }
            guard let match = candidates.count > 1 ? candidates.last(where: { _ in deeper }) ?? candidates.first
                                                   : candidates.first else {
                throw VisionError.invalidInput("Cannot infer the YOLO size: the first convolution has an unknown width \(width)")
            }
            size = match
        }
        let countKeys = task == .detect
            ? ["model.\(headIndex).cv3.0.2.bias", "head.cv3_0_2.bias"]
            : ["model.\(classifyIndex).linear.bias", "head.linear.bias"]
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
        return YOLOCheckpointInfo(task: task, size: size, classLabels: labels, imageSize: imageSize,
                                  architecture: architecture)
    }
}

extension YOLODetector: Persistable {
    /// Creates a detector configured from a checkpoint (model size, class names, inference size) and loads its
    /// weights, so the file is all you need to reopen a trained or exported model.
    /// - Parameters:
    ///   - url: `.onnx` or `.safetensors` checkpoint.
    ///   - confidenceThreshold: Detection confidence threshold.
    ///   - iouThreshold: NMS IoU threshold.
    /// - Returns: The ready detector; ``imageSize`` is the checkpoint's recorded size, or 640.
    /// - Throws: `VisionError.invalidInput` if the file is not a YOLOv8 detection checkpoint or fails validation.
    public static func load(contentsOf url: URL, confidenceThreshold: Double = 0.25,
                            iouThreshold: Double = 0.45) async throws -> YOLODetector {
        let info = try YOLOCheckpointInfo.read(contentsOf: url)
        guard info.task == .detect else {
            throw VisionError.invalidInput("\(url.lastPathComponent) is a classification checkpoint; use YOLOClassifier.load(contentsOf:)")
        }
        let detector = YOLODetector(scale: info.scale, confidenceThreshold: confidenceThreshold,
                                      iouThreshold: iouThreshold, classLabels: info.classLabels,
                                      imageSize: info.imageSize ?? 640)
        try await detector.loadWeights(contentsOf: url)
        return detector
    }

    /// Saves all weights, model scale, class names, and inference image size as SafeTensors.
    /// - Parameter url: Destination `.safetensors` file URL.
    /// - Throws: An error if writing the checkpoint fails.
    public func save(to url: URL) async throws {
        try saveWeights(to: url)
    }

    /// Loads a detector from a saved `.onnx` or `.safetensors` checkpoint using default thresholds.
    /// - Parameter url: Source checkpoint file URL.
    /// - Returns: A restored ``YOLODetector``.
    /// - Throws: `VisionError.invalidInput` if the file is invalid or not a detection checkpoint.
    public static func load(from url: URL) async throws -> YOLODetector {
        try await load(contentsOf: url)
    }
}

extension YOLOClassifier: Persistable {
    /// Creates a classifier configured from a checkpoint (model size, class names, input size) and loads its weights.
    /// - Parameter url: `.onnx` or `.safetensors` checkpoint.
    /// - Returns: The ready classifier; its input size is the checkpoint's recorded size, or 224.
    /// - Throws: `VisionError.invalidInput` if the file is not a YOLOv8 classification checkpoint or fails validation.
    public static func load(contentsOf url: URL) async throws -> YOLOClassifier {
        let info = try YOLOCheckpointInfo.read(contentsOf: url)
        guard info.task == .classify else {
            throw VisionError.invalidInput("\(url.lastPathComponent) is a detection checkpoint; use YOLODetector.load(contentsOf:)")
        }
        let classifier = YOLOClassifier(scale: info.scale, classLabels: info.classLabels,
                                          imageSize: info.imageSize ?? 224)
        try await classifier.loadWeights(contentsOf: url)
        return classifier
    }

    /// Saves all weights, model scale, class names, and input size as SafeTensors.
    /// - Parameter url: Destination `.safetensors` file URL.
    /// - Throws: An error if writing the checkpoint fails.
    public func save(to url: URL) async throws {
        try saveWeights(to: url)
    }

    /// Loads a classifier from a saved `.onnx` or `.safetensors` checkpoint.
    /// - Parameter url: Source checkpoint file URL.
    /// - Returns: A restored ``YOLOClassifier``.
    /// - Throws: `VisionError.invalidInput` if the file is invalid or not a classification checkpoint.
    public static func load(from url: URL) async throws -> YOLOClassifier {
        try await load(contentsOf: url)
    }
}
#endif // canImport(MLX)
