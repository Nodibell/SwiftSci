import Foundation
import MLX
import MLXNN
import Accelerate
import SwiftML


/// Bounding box representation for object detection.
public struct BoundingBox: Sendable, Codable, Equatable {
    /// The x min.
    public let xMin: Double
    /// The y min.
    public let yMin: Double
    /// The x max.
    public let xMax: Double
    /// The y max.
    public let yMax: Double
    /// The confidence.
    public let confidence: Double
    /// The class label.
    public let classLabel: String

    /// Creates a new instance.
    /// - Parameters:
    ///   - xMin: The x min.
    ///   - yMin: The y min.
    ///   - xMax: The x max.
    ///   - yMax: The y max.
    ///   - confidence: The confidence.
    ///   - classLabel: The class label.
    public init(xMin: Double, yMin: Double, xMax: Double, yMax: Double, confidence: Double, classLabel: String) {
        self.xMin = xMin
        self.yMin = yMin
        self.xMax = xMax
        self.yMax = yMax
        self.confidence = confidence
        self.classLabel = classLabel
    }

    /// Computes Intersection over Union (IoU) with another bounding box.
    /// - Parameters:
    ///   - other: The candidate bounding box to compare against.
    /// - Returns: The intersection-over-union metric in range [0.0, 1.0].
    public func iou(with other: BoundingBox) -> Double {
        let interXMin = max(self.xMin, other.xMin)
        let interYMin = max(self.yMin, other.yMin)
        let interXMax = min(self.xMax, other.xMax)
        let interYMax = min(self.yMax, other.yMax)

        let interWidth = max(0.0, interXMax - interXMin)
        let interHeight = max(0.0, interYMax - interYMin)
        let interArea = interWidth * interHeight

        let areaA = max(0.0, self.xMax - self.xMin) * max(0.0, self.yMax - self.yMin)
        let areaB = max(0.0, other.xMax - other.xMin) * max(0.0, other.yMax - other.yMin)
        let unionArea = areaA + areaB - interArea

        guard unionArea > 0 else { return 0.0 }
        return interArea / unionArea
    }
}

/// Memory-efficient bounding box representation using hardware SIMD registers.
///
/// ## Zero-Heap Overhead
/// Replaces heap-allocated String class labels with integer `classId` and flat `SIMD4<Float>` coordinates,
/// eliminating ARC retain/release overhead across thousands of candidate detections during NMS.
///
/// ## Thread Safety
/// Conforms to `Sendable` as an immutable value type.
public struct BoundingBoxSIMD: Sendable, Equatable {
    /// Coordinates packed as (xMin, yMin, xMax, yMax).
    public var coords: SIMD4<Float>
    /// Confidence score in [0, 1].
    public var confidence: Float
    /// Integer class identifier.
    public var classId: Int32

    /// Minimum X coordinate.
    @inlinable public var xMin: Float { coords[0] }
    /// Minimum Y coordinate.
    @inlinable public var yMin: Float { coords[1] }
    /// Maximum X coordinate.
    @inlinable public var xMax: Float { coords[2] }
    /// Maximum Y coordinate.
    @inlinable public var yMax: Float { coords[3] }

    /// Area of the bounding box.
    @inlinable
    public var area: Float {
        max(0.0, coords[2] - coords[0]) * max(0.0, coords[3] - coords[1])
    }

    /// Creates a new bounding box using packed SIMD coordinates.
    /// - Parameters:
    ///   - coords: Packed vector of (xMin, yMin, xMax, yMax).
    ///   - confidence: Detection confidence score.
    ///   - classId: Class ID.
    public init(coords: SIMD4<Float>, confidence: Float, classId: Int32) {
        self.coords = coords
        self.confidence = confidence
        self.classId = classId
    }

    /// Creates a new bounding box using individual scalar coordinates.
    /// - Parameters:
    ///   - xMin: Minimum X coordinate.
    ///   - yMin: Minimum Y coordinate.
    ///   - xMax: Maximum X coordinate.
    ///   - yMax: Maximum Y coordinate.
    ///   - confidence: Detection confidence score.
    ///   - classId: Class ID.
    public init(xMin: Float, yMin: Float, xMax: Float, yMax: Float, confidence: Float, classId: Int32) {
        self.coords = SIMD4<Float>(xMin, yMin, xMax, yMax)
        self.confidence = confidence
        self.classId = classId
    }

    /// Computes Intersection-over-Union (IoU) with another SIMD bounding box.
    /// - Parameter other: The target bounding box to compare against.
    /// - Returns: The IoU ratio in [0, 1].
    @inlinable
    public func intersectionOverUnion(with other: BoundingBoxSIMD) -> Float {
        let interXMin = max(self.coords[0], other.coords[0])
        let interYMin = max(self.coords[1], other.coords[1])
        let interXMax = min(self.coords[2], other.coords[2])
        let interYMax = min(self.coords[3], other.coords[3])

        let interWidth = max(0.0, interXMax - interXMin)
        let interHeight = max(0.0, interYMax - interYMin)
        let interArea = interWidth * interHeight

        if interArea <= 0.0 { return 0.0 }

        let unionArea = self.area + other.area - interArea
        return unionArea > 0.0 ? interArea / unionArea : 0.0
    }
}

/// Evaluation metrics for computer vision tasks.
public enum VisionMetrics {
    /// Calculates the Dice Coefficient between binary masks.
    /// - Parameters:
    ///   - predicted: Array of model predictions.
    ///   - groundTruth: Array of true ground-truth targets.
    /// - Returns: Computed numerical scalar value.
    public static func diceCoefficient(predicted: [[Double]], groundTruth: [[Double]]) -> Double {
        guard !predicted.isEmpty, predicted.count == groundTruth.count else { return 0.0 }
        var intersection = 0.0
        var totalPred = 0.0
        var totalTrue = 0.0

        for r in 0..<predicted.count {
            for c in 0..<predicted[r].count {
                let p = predicted[r][c] > 0.5 ? 1.0 : 0.0
                let t = groundTruth[r][c] > 0.5 ? 1.0 : 0.0
                intersection += p * t
                totalPred += p
                totalTrue += t
            }
        }

        let denominator = totalPred + totalTrue
        guard denominator > 0 else { return 1.0 }
        return (2.0 * intersection) / denominator
    }

    /// Calculates Intersection over Union (IoU) score.
    /// - Parameters:
    ///   - predicted: Array of model predictions.
    ///   - groundTruth: Array of true ground-truth targets.
    /// - Returns: Computed numerical scalar value.
    public static func iouScore(predicted: [[Double]], groundTruth: [[Double]]) -> Double {
        guard !predicted.isEmpty, predicted.count == groundTruth.count else { return 0.0 }
        var intersection = 0.0
        var union = 0.0

        for r in 0..<predicted.count {
            for c in 0..<predicted[r].count {
                let p = predicted[r][c] > 0.5 ? 1.0 : 0.0
                let t = groundTruth[r][c] > 0.5 ? 1.0 : 0.0
                if p == 1.0 || t == 1.0 {
                    union += 1.0
                    if p == 1.0 && t == 1.0 {
                        intersection += 1.0
                    }
                }
            }
        }

        guard union > 0 else { return 1.0 }
        return intersection / union
    }
}

/// Simple image dataset container supporting array representation.
public struct ImageDataset: Sendable {
    /// The width.
    public let width: Int
    /// The height.
    public let height: Int
    /// The channels.
    public let channels: Int
    /// The data.
    public let data: [Double]

    /// Creates a new instance.
    /// - Parameters:
    ///   - width: The width.
    ///   - height: The height.
    ///   - channels: The channels.
    ///   - data: The data.
    public init(width: Int, height: Int, channels: Int, data: [Double]) {
        self.width = width
        self.height = height
        self.channels = channels
        self.data = data
    }
}

/// Lightweight CNN Feature Extractor.
public struct CNNFeatureExtractor: Sendable {
    /// Creates a new instance.
    public init() {}

    /// Extracts global average pooling features from flattened image array.
    /// - Parameters:
    ///   - image: Input raw image pixel data buffer.
    /// - Returns: Array of computed numeric values.
    public func extractFeatures(image: ImageDataset) -> [Double] {
        let pixelCount = image.width * image.height
        guard pixelCount > 0 else { return [] }
        var channelMeans = [Double](repeating: 0.0, count: image.channels)

        for c in 0..<image.channels {
            var sum = 0.0
            for p in 0..<pixelCount {
                let idx = c * pixelCount + p
                if idx < image.data.count {
                    sum += image.data[idx]
                }
            }
            channelMeans[c] = sum / Double(pixelCount)
        }
        return channelMeans
    }
}

/// Errors specific to Computer Vision tasks.
public enum VisionError: Error, LocalizedError, Equatable, Sendable {
    case notImplemented(String)
    case invalidInput(String)
    case dimensionMismatch(String)

    /// The error description.
    public var errorDescription: String? {
        switch self {
        case .notImplemented(let msg):
            return "Vision feature not implemented: \(msg)"
        case .invalidInput(let msg):
            return "Invalid vision input: \(msg)"
        case .dimensionMismatch(let msg):
            return "Vision dimension mismatch: \(msg)"
        }
    }
}

/// Deep Convolutional U-Net semantic segmentation model executing real neural network forward passes.
public actor UNetSegmentationModel {
    /// The input channels.
    public let inputChannels: Int
    /// The number of output segmentation classes.
    public let numClasses: Int
    /// The deep U-Net convolutional neural network.
    private let unet: UNetArchitecture

    /// Creates a new UNetSegmentationModel instance.
    /// - Parameters:
    ///   - inputChannels: Number of image channels (default 3).
    ///   - numClasses: Number of output segmentation classes (default 2).
    ///   - baseChannels: Number of base convolutional filter channels (default 16).
    public init(inputChannels: Int = 3, numClasses: Int = 2, baseChannels: Int = 16) {
        self.inputChannels = inputChannels
        self.numClasses = numClasses
        self.unet = UNetArchitecture(inChannels: inputChannels, numClasses: numClasses, baseChannels: baseChannels)
    }

    /// Predicts 2D class segmentation probability mask from image dataset using U-Net neural network forward pass.
    /// - Parameter image: The input image dataset.
    /// - Throws: `VisionError.invalidInput` if image dimensions are non-positive.
    /// - Returns: A 2D array of class segmentation probability masks [Height, Width].
    public func predict(image: ImageDataset) async throws -> [[Double]] {
        guard image.width > 0, image.height > 0 else {
            throw VisionError.invalidInput("Image dimensions must be positive")
        }
        let h = image.height
        let w = image.width
        let c = min(image.channels, inputChannels)

        // Convert [H * W * C] flat image data into NHWC MLXArray
        var floatData = [Float](repeating: 0.0, count: h * w * inputChannels)
        let pixelCount = h * w
        for p in 0..<pixelCount {
            for ch in 0..<c {
                let srcIdx = ch * pixelCount + p
                let dstIdx = p * inputChannels + ch
                if srcIdx < image.data.count {
                    floatData[dstIdx] = Float(image.data[srcIdx])
                }
            }
        }

        let inputTensor = MLXArray(floatData).reshaped([1, h, w, inputChannels])
        let logits = unet(inputTensor)
        eval(logits)

        // Extract class 1 (foreground) or binary sigmoid probabilities
        let flatLogits = logits[0].asArray(Float.self)
        var mask = [[Double]](repeating: [Double](repeating: 0.0, count: w), count: h)

        for r in 0..<h {
            for col in 0..<w {
                let pixelIdx = (r * w + col) * numClasses
                let logitVal = numClasses > 1 ? flatLogits[pixelIdx + 1] : flatLogits[pixelIdx]
                let prob = Double(1.0 / (1.0 + exp(-logitVal)))
                mask[r][col] = prob
            }
        }

        return mask
    }
}

// MARK: - YOLODetector (GNU AGPL-3.0)
//
// From here to the end of the file: part of SwiftSci's YOLO implementation, a Swift/MLX port of
// Ultralytics YOLO (https://github.com/ultralytics/ultralytics, Copyright Ultralytics, AGPL-3.0).
// Unlike the rest of SwiftSci (MIT), this part is licensed under the GNU AGPL-3.0.
// See NOTICE and LICENSE-AGPL-3.0.

/// YOLOv8 or YOLO11 object detector (any Ultralytics size) running on MLX.
///
/// The architecture follows ``scale``: `.detection(.n)` builds YOLOv8n and `.detection(.n, architecture: .yolo11)`
/// builds YOLO11n. Named `YOLOv8Detector` before 3.17.0; that name is a deprecated alias until 4.0.
public actor YOLODetector {
    /// The confidence threshold.
    public let confidenceThreshold: Double
    /// The iou threshold.
    public let iouThreshold: Double

    let backbone: YOLOBackbone
    let neck: YOLONeck
    let head: YOLOHead
    private(set) var preprocessor: YOLOPreprocessor
    /// Square input size in pixels used by ``detect(image:)`` (letterbox target). Set at creation, adopted from the
    /// training configuration by ``train(on:validation:configuration:progress:batchProgress:)``, and read from
    /// checkpoints by ``load(contentsOf:confidenceThreshold:iouThreshold:)``.
    public private(set) var imageSize: Int
    /// True while ``train(on:validation:configuration:progress:batchProgress:)`` runs: validation then uses the
    /// training run's MLX cache limit instead of its own.
    var isTraining = false
    /// ConvBlocks (paths under `backbone.`, `neck.`, `head.`) whose BatchNorm was folded from a fused export.
    var fusedBatchNormBlocks: Set<String> = []
    /// Category class label names for predictions.
    public let classLabels: [String]
    /// Architecture scale (`n`, `s`, `m`, `l`, `x`).
    public nonisolated let scale: YOLOScale
    /// Model name in Ultralytics style, e.g. `YOLOv8n` or `YOLO11s`.
    public nonisolated var modelName: String { scale.displayName }

    /// Creates a new YOLOv8 Detector instance.
    /// - Parameters:
    ///   - confidenceThreshold: Confidence threshold filter.
    ///   - iouThreshold: Non-Maximum Suppression IoU threshold.
    ///   - classLabels: Optional custom class names (defaults to 80 COCO classes).
    public init(
        confidenceThreshold: Double = 0.25,
        iouThreshold: Double = 0.45,
        classLabels: [String]? = nil
    ) {
        self.init(scale: .detection(.n), confidenceThreshold: confidenceThreshold, iouThreshold: iouThreshold,
                  classLabels: classLabels)
    }

    /// Creates a YOLOv8 detector of any Ultralytics size.
    /// - Parameters:
    ///   - scale: Architecture scale, e.g. `.detection(.s)`; it must match the weights you load.
    ///   - confidenceThreshold: Confidence threshold filter.
    ///   - iouThreshold: Non-Maximum Suppression IoU threshold.
    ///   - classLabels: Optional custom class names (defaults to 80 COCO classes).
    ///   - imageSize: Square inference size in pixels (default 640); rounded up to a multiple of 32. Use the size the
    ///     model was trained at.
    public init(
        scale: YOLOScale,
        confidenceThreshold: Double = 0.25,
        iouThreshold: Double = 0.45,
        classLabels: [String]? = nil,
        imageSize: Int = 640
    ) {
        let size = Self.validImageSize(imageSize)
        self.imageSize = size
        self.scale = scale
        self.confidenceThreshold = confidenceThreshold
        self.iouThreshold = iouThreshold
        self.backbone = YOLOBackbone(scale: scale)
        self.neck = YOLONeck(scale: scale)
        self.head = YOLOHead(numClasses: classLabels?.count ?? 80, regMax: 16,
                             inputChannels: [scale.channels(256), scale.channels(512), scale.channels(1024)],
                             architecture: scale.architecture)
        self.preprocessor = YOLOPreprocessor(targetWidth: size, targetHeight: size)
        // Inference only: BatchNorm must use running statistics and must not update them while detecting.
        backbone.train(false)
        neck.train(false)
        head.train(false)
        head.initializeBiases()
        self.classLabels = classLabels ?? [
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
            "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
            "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
            "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
            "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
            "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
            "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
            "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
            "hair drier", "toothbrush"
        ]
    }

    /// Ultralytics key prefix of the detection head (`model.22` for YOLOv8, `model.23` for YOLO11).
    nonisolated var headPrefix: String { "model.\(scale.detectionHeadIndex)" }

    /// Rounds a requested input size up to a positive multiple of the network stride (32), as Ultralytics does.
    static func validImageSize(_ size: Int) -> Int { max(32, (size + 31) / 32 * 32) }

    /// Changes the inference size used by ``detect(image:)``.
    func setImageSize(_ size: Int) {
        imageSize = Self.validImageSize(size)
        preprocessor = YOLOPreprocessor(targetWidth: imageSize, targetHeight: imageSize)
    }

    /// Binds pre-trained model weights into the neural network layers.
    /// - Parameter loader: Mapped tensor weight loader.
    public func loadWeights(_ loader: YOLOWeightLoader) {
        // Lenient by contract: missing tensors keep their current values. Fused exports are unfolded into BatchNorm
        // and parameters this architecture does not have are skipped instead of trapping inside MLXNN.
        let components: [(module: Module, params: [String: MLXArray])] = [
            (backbone, backbone.weightParameters(from: loader, prefix: "model")),
            (neck, neck.weightParameters(from: loader, prefix: "model")),
            (head, head.weightParameters(from: loader, prefix: headPrefix)),
        ]
        var fused: Set<String> = []
        for (name, component) in zip(["backbone", "neck", "head"], components) {
            let current = Dictionary(uniqueKeysWithValues: component.module.parameters().flattened())
            fused.formUnion(YOLOClassifier.fusedBlocks(component.params, current: current).map { "\(name).\($0)" })
            let known = Self.foldingFusedConvBias(component.params, into: current).filter { current[$0.key] != nil }
            if !known.isEmpty {
                component.module.update(parameters: NestedDictionary.unflattened(known))
            }
        }
        fusedBatchNormBlocks = fused
    }

    /// Loads and validates pretrained weights from an Ultralytics YOLOv8 ONNX export (`yolo export format=onnx`), or
    /// SafeTensors weights (see ``loadSafeTensorsWeights(contentsOf:)``).
    ///
    /// Unlike ``loadWeights(_:)``, which silently skips missing tensors, this method fails instead of leaving any
    /// network component with its random initialization. Four-dimensional convolution kernels are converted from
    /// ONNX `[out, in, kH, kW]` to MLX `[out, kH, kW, in]` layout before validation. See ``loadWeights(validating:)``
    /// for the checks.
    /// SwiftSci does not bundle or download pretrained YOLO weights; supply a checkpoint whose license fits your use.
    /// - Parameter url: Local `.onnx` file.
    /// - Throws: `VisionError.invalidInput` if the file is not `.onnx` or `.safetensors`, cannot be read, or fails
    ///   validation.
    public func loadWeights(contentsOf url: URL) throws {
        let ext = url.pathExtension.lowercased()
        if ext == "safetensors" {
            try loadSafeTensorsWeights(contentsOf: url)
            return
        }
        guard ext == "onnx" else {
            throw VisionError.invalidInput(
                "Unsupported YOLOv8 weight file '.\(ext)': export the model to ONNX (`yolo export format=onnx`) " +
                "or build a YOLOWeightLoader from a tensor dictionary and call loadWeights(validating:).")
        }
        let data: Data
        do {
            data = try Data(contentsOf: url, options: .mappedIfSafe)
        } catch {
            throw VisionError.invalidInput("Failed to read YOLOv8 weights at \(url.path): \(error.localizedDescription)")
        }
        // ONNX stores convolution kernels as [out, in, kH, kW]; MLX `Conv2d` expects [out, kH, kW, in].
        let onnx = YOLOWeightLoader.loadFromONNX(data: data)
        let converted = onnx.weights.mapValues { $0.ndim == 4 ? $0.transposed(0, 2, 3, 1) : $0 }
        try loadWeights(validating: YOLOWeightLoader(weights: converted))
    }

    /// Binds pretrained weights after checking that they cover every component with matching shapes.
    ///
    /// The backbone (`model.0`–`model.9`, plus `model.10` for YOLO11), neck, and detection head (`model.22`, or
    /// `model.23` for YOLO11) must each receive at least one
    /// tensor, and every mapped tensor must match the shape of the parameter it replaces (for example, a head
    /// exported for 80 classes does not fit a detector created with 3 `classLabels`). Nothing is applied unless
    /// all checks pass. Tensors must already use MLX layout (convolution kernels `[out, kH, kW, in]`).
    /// - Parameter loader: Mapped tensor weight loader.
    /// - Throws: `VisionError.invalidInput` describing missing components or shape mismatches.
    public func loadWeights(validating loader: YOLOWeightLoader) throws {
        if let width = YOLOHead.classBranchWidth(in: head.weightParameters(from: loader, prefix: headPrefix)),
           width != head.classBranchWidth {
            head.rebuildClassBranch(hiddenWidth: width)
        }
        let components: [(name: String, module: Module, params: [String: MLXArray])] = [
            ("backbone", backbone, backbone.weightParameters(from: loader, prefix: "model")),
            ("neck", neck, neck.weightParameters(from: loader, prefix: "model")),
            ("head (\(headPrefix))", head, head.weightParameters(from: loader, prefix: headPrefix)),
        ]
        let missing = components.filter { $0.params.isEmpty }.map(\.name)
        guard missing.isEmpty else {
            throw VisionError.invalidInput(
                "\(scale.displayName) weights contain no tensors for: \(missing.joined(separator: ", ")) " +
                "(\(loader.weights.count) tensors in checkpoint).")
        }
        var mismatches: [String] = []
        var unknown: [String] = []
        var resolved: [(module: Module, params: [String: MLXArray])] = []
        var fused: Set<String> = []
        for (prefix, component) in zip(["backbone", "neck", "head"], components) {
            let current = Dictionary(uniqueKeysWithValues: component.module.parameters().flattened())
            fused.formUnion(YOLOClassifier.fusedBlocks(component.params, current: current).map { "\(prefix).\($0)" })
            let params = Self.foldingFusedConvBias(component.params, into: current)
            for (key, value) in params.sorted(by: { $0.key < $1.key }) {
                guard let existing = current[key] else {
                    unknown.append("\(component.name) \(key)")
                    continue
                }
                if existing.shape != value.shape {
                    mismatches.append("\(component.name) \(key): expected \(existing.shape), got \(value.shape)")
                }
            }
            resolved.append((component.module, params))
        }
        guard unknown.isEmpty else {
            throw VisionError.invalidInput(
                "\(scale.displayName) weights contain parameters this architecture does not have (\(unknown.count)): " +
                unknown.prefix(5).joined(separator: "; "))
        }
        guard mismatches.isEmpty else {
            throw VisionError.invalidInput(
                "\(scale.displayName) weight shape mismatch (\(mismatches.count)): " + mismatches.prefix(5).joined(separator: "; "))
        }
        for component in resolved {
            component.module.update(parameters: NestedDictionary.unflattened(component.params))
        }
        fusedBatchNormBlocks = fused
    }

    /// Exported checkpoints (Ultralytics ONNX) fuse BatchNorm into the convolution, shipping `X.conv.bias` without
    /// `X.bn.*`. A `ConvBlock` has a bias-free convolution followed by BatchNorm, so the fused bias is expressed as an
    /// identity BatchNorm: `weight = 1`, `bias = conv.bias`, `running_mean = 0`, `running_var = 1 − eps`, which yields
    /// `conv(x) + bias` up to Float32 rounding.
    static func foldingFusedConvBias(_ params: [String: MLXArray], into current: [String: MLXArray]) -> [String: MLXArray] {
        var result = params
        for (key, bias) in params where key.hasSuffix(".conv.bias") && current[key] == nil {
            let block = String(key.dropLast(".conv.bias".count))
            let bn = block + ".bn."
            guard current[bn + "weight"] != nil, current[bn + "running_var"] != nil,
                  params[bn + "weight"] == nil, params[bn + "bias"] == nil else { continue }
            let eps: Float = 1e-3   // ConvBlock's BatchNorm epsilon
            result[key] = nil
            result[bn + "weight"] = MLXArray.ones(bias.shape, dtype: .float32)
            result[bn + "bias"] = bias.asType(.float32)
            result[bn + "running_mean"] = MLXArray.zeros(bias.shape, dtype: .float32)
            result[bn + "running_var"] = MLXArray.full(bias.shape, values: MLXArray(1 - eps))
        }
        return result
    }

    /// Detects object bounding boxes in an input image dataset using real neural network forward pass.
    /// - Parameters:
    ///   - image: The input image dataset.
    /// - Throws: An error if image dimensions are invalid.
    /// - Returns: A list of detected bounding boxes in normalized `[0.0, 1.0]` original image coordinates, filtered by NMS.
    public func detect(image: ImageDataset) async throws -> [BoundingBox] {
        guard image.width > 0, image.height > 0 else {
            throw VisionError.invalidInput("Image dimensions must be positive")
        }

        let targetW = preprocessor.targetWidth
        let targetH = preprocessor.targetHeight
        let w = Double(image.width)
        let h = Double(image.height)
        let scale = min(Double(targetW) / max(1.0, w), Double(targetH) / max(1.0, h))
        let newW = min(targetW, max(1, Int(round(w * scale))))
        let newH = min(targetH, max(1, Int(round(h * scale))))
        let padX = Double((targetW - newW) / 2)
        let padY = Double((targetH - newH) / 2)

        let inputTensor = preprocessor.preprocess(image: image)
        let backboneOut = backbone(inputTensor)
        let neckOut = neck(backboneOut)
        let headOut = head(neckOut)

        eval(headOut.boxes, headOut.scores)

        let rawBoxes = headOut.boxes[0].asArray(Float.self)
        let rawScores = headOut.scores[0].asArray(Float.self)
        let numAnchors = headOut.boxes.dim(1)
        let numCls = head.numClasses

        var candidateBoxes: [BoundingBox] = []

        for a in 0..<numAnchors {
            let scoreOffset = a * numCls
            var maxScore: Float = 0.0
            var maxClass = 0
            for c in 0..<numCls {
                let s = rawScores[scoreOffset + c]
                if s > maxScore {
                    maxScore = s
                    maxClass = c
                }
            }

            if Double(maxScore) >= confidenceThreshold {
                let boxOffset = a * 4
                let xMin = min(1.0, max(0.0, (Double(rawBoxes[boxOffset + 0]) - padX) / Double(newW)))
                let yMin = min(1.0, max(0.0, (Double(rawBoxes[boxOffset + 1]) - padY) / Double(newH)))
                let xMax = min(1.0, max(0.0, (Double(rawBoxes[boxOffset + 2]) - padX) / Double(newW)))
                let yMax = min(1.0, max(0.0, (Double(rawBoxes[boxOffset + 3]) - padY) / Double(newH)))
                guard xMax > xMin && yMax > yMin else { continue }

                let label = maxClass < classLabels.count ? classLabels[maxClass] : "object_\(maxClass)"

                candidateBoxes.append(BoundingBox(
                    xMin: xMin, yMin: yMin,
                    xMax: xMax, yMax: yMax,
                    confidence: Double(maxScore),
                    classLabel: label
                ))
            }
        }

        return nonMaximumSuppression(boxes: candidateBoxes)
    }

    /// Non maximum suppression using class-aware filtering.
    /// - Parameters:
    ///   - boxes: The candidate bounding boxes.
    /// - Returns: A `[BoundingBox]` result filtered by per-class IoU threshold.
    public func nonMaximumSuppression(boxes: [BoundingBox]) -> [BoundingBox] {
        NonMaximumSuppression.filter(
            boxes: boxes,
            iouThreshold: iouThreshold,
            scoreThreshold: 0.0
        )
    }
}
