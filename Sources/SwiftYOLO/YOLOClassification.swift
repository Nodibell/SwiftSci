// SPDX-License-Identifier: AGPL-3.0-only
// Part of SwiftSci's YOLO implementation: a Swift/MLX port of Ultralytics YOLO
// (https://github.com/ultralytics/ultralytics, Copyright Ultralytics, AGPL-3.0).
// Unlike the rest of SwiftSci (MIT), this file is licensed under the GNU AGPL-3.0.
// See NOTICE and LICENSE-AGPL-3.0.

// SwiftYOLO runs on MLX; without it the module is empty.
#if canImport(MLX)
import Foundation
import MLX
import MLXNN
import SwiftVision

/// Ultralytics `Classify` head: 1×1 ConvBlock to 1280 channels, global average pooling, and a linear layer.
public final class YOLOClassificationHead: Module, UnaryLayer {
    @ModuleInfo public var conv: ConvBlock
    @ModuleInfo public var linear: Linear

    /// Creates a classification head.
    /// - Parameters:
    ///   - inputChannels: Channels of the last backbone feature map.
    ///   - numClasses: Number of output classes.
    public init(inputChannels: Int, numClasses: Int) {
        self.conv = ConvBlock(cIn: inputChannels, cOut: 1280, k: 1, s: 1)
        self.linear = Linear(1280, numClasses)
        super.init()
    }

    /// Returns class logits `[batch, numClasses]` for an NHWC feature map.
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        linear(conv(x).mean(axes: [1, 2]))
    }
}

/// YOLOv8 or YOLO11 classification network (`yolov8{n,s,m,l,x}-cls`, `yolo11{n,s,m,l,x}-cls`): the detection
/// backbone stages 0–8 (YOLO11 adds `C2PSA` attention as ``b9``) and a `Classify` head.
public final class YOLOClassificationModel: Module, UnaryLayer {
    @ModuleInfo public var b0: ConvBlock
    @ModuleInfo public var b1: ConvBlock
    @ModuleInfo public var b2: C2fBlock
    @ModuleInfo public var b3: ConvBlock
    @ModuleInfo public var b4: C2fBlock
    @ModuleInfo public var b5: ConvBlock
    @ModuleInfo public var b6: C2fBlock
    @ModuleInfo public var b7: ConvBlock
    @ModuleInfo public var b8: C2fBlock
    /// YOLO11 `C2PSA` attention (`model.9`); `nil` for YOLOv8.
    @ModuleInfo public var b9: C2PSABlock?
    @ModuleInfo public var head: YOLOClassificationHead
    /// Number of output classes.
    public let numClasses: Int
    /// Ultralytics layer index of the `Classify` head (`9` for YOLOv8, `10` for YOLO11).
    let headIndex: Int

    /// Creates a classification network.
    /// - Parameters:
    ///   - scale: Architecture scale, e.g. `.classification(.n)` or `.classification(.n, architecture: .yolo11)`.
    ///   - numClasses: Number of output classes.
    public init(scale: YOLOScale, numClasses: Int) {
        let c = scale.channels, r = scale.repeats
        self.numClasses = numClasses
        self.headIndex = scale.classificationHeadIndex
        self.head = YOLOClassificationHead(inputChannels: c(1024), numClasses: numClasses)
        if scale.architecture == .yolo11 {
            let st = YOLO11Stages(scale: scale).stages
            self.b0 = st.0; self.b1 = st.1; self.b2 = st.2; self.b3 = st.3; self.b4 = st.4
            self.b5 = st.5; self.b6 = st.6; self.b7 = st.7; self.b8 = st.8
            self.b9 = C2PSABlock(c: c(1024), n: r(2))
            super.init()
            return
        }
        self.b9 = nil
        self.b0 = ConvBlock(cIn: 3, cOut: c(64), k: 3, s: 2)
        self.b1 = ConvBlock(cIn: c(64), cOut: c(128), k: 3, s: 2)
        self.b2 = C2fBlock(cIn: c(128), cOut: c(128), n: r(3))
        self.b3 = ConvBlock(cIn: c(128), cOut: c(256), k: 3, s: 2)
        self.b4 = C2fBlock(cIn: c(256), cOut: c(256), n: r(6))
        self.b5 = ConvBlock(cIn: c(256), cOut: c(512), k: 3, s: 2)
        self.b6 = C2fBlock(cIn: c(512), cOut: c(512), n: r(6))
        self.b7 = ConvBlock(cIn: c(512), cOut: c(1024), k: 3, s: 2)
        self.b8 = C2fBlock(cIn: c(1024), cOut: c(1024), n: r(3))
        super.init()
    }

    /// Returns class logits `[batch, numClasses]` for NHWC images in `[0, 1]`.
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let x8 = b8(b7(b6(b5(b4(b3(b2(b1(b0(x)))))))))
        return head(b9.map { $0(x8) } ?? x8)
    }

    /// Maps checkpoint tensors (`model.0` … `model.9`, or `model.10` for YOLO11) to this module's parameter paths
    /// without applying them.
    func weightParameters(from loader: YOLOWeightLoader, prefix: String = "model") -> [String: MLXArray] {
        var params: [String: MLXArray] = [:]
        for index in [0, 1, 3, 5, 7] {
            loader.mapConvBlock("\(prefix).\(index)", to: "b\(index)", into: &params)
        }
        for index in [2, 4, 6, 8] {
            loader.mapC2f("\(prefix).\(index)", to: "b\(index)", into: &params)
        }
        if let b9 {
            loader.mapC2PSA("\(prefix).9", to: "b9", blocks: b9.m.count, into: &params)
        }
        let h = "\(prefix).\(headIndex)"
        loader.mapConvBlock("\(h).conv", to: "head.conv", into: &params)
        if let w = loader.get("\(h).linear.weight") { params["head.linear.weight"] = w }
        if let b = loader.get("\(h).linear.bias") { params["head.linear.bias"] = b }
        return params
    }
}

/// Ultralytics classification preprocessing: resize the shorter side to `size` with Pillow's antialiased bilinear
/// filter, center-crop `size × size`, and keep RGB values in `[0, 1]` (no mean/std normalization).
public struct YOLOClassificationPreprocessor: Sendable {
    /// Output side length in pixels (default 224).
    public let size: Int

    /// Creates a preprocessor.
    /// - Parameter size: Output side length in pixels.
    public init(size: Int = 224) {
        self.size = size
    }

    /// Returns an NHWC tensor `[1, size, size, 3]`.
    public func preprocess(image: ImageDataset) -> MLXArray {
        MLXArray(planes(image: image), [1, 3, size, size]).transposed(0, 2, 3, 1)
    }

    /// Planar RGB output `[3 · size · size]`.
    func planes(image: ImageDataset) -> [Float] {
        let w = image.width, h = image.height
        guard w > 0, h > 0 else { return [Float](repeating: 0, count: 3 * size * size) }
        // torchvision Resize(int): shorter side becomes `size`, the longer side is truncated.
        let (newW, newH) = w <= h ? (size, Int(Double(size) * Double(h) / Double(w))) : (Int(Double(size) * Double(w) / Double(h)), size)
        let top = Int((Double(newH - size) / 2).rounded()), left = Int((Double(newW - size) / 2).rounded())
        var output = [Float](repeating: 0, count: 3 * size * size)
        for (channel, src) in Self.rgbPlanes(image).enumerated() {
            let dst = ImageResampling.resizeAntialiasedBilinear(src, width: w, height: h, toWidth: newW, toHeight: newH)
            for y in 0..<size {
                for x in 0..<size {
                    output[channel * size * size + y * size + x] = dst[(top + y) * newW + (left + x)]
                }
            }
        }
        return output
    }

    /// Three planar `Float` channels; grayscale images are replicated.
    static func rgbPlanes(_ image: ImageDataset) -> [[Float]] {
        let pixels = image.width * image.height
        let channels = image.channels >= 3 && image.data.count >= pixels * 3 ? 3 : 1
        let planes = (0..<channels).map { c in (0..<pixels).map { Float(image.data[c * pixels + $0]) } }
        return channels == 3 ? planes : [planes[0], planes[0], planes[0]]
    }
}

/// Outcome of ``YOLOClassifier/loadPretrainedWeights(contentsOf:)``.
public struct YOLOWeightTransfer: Sendable, Equatable {
    /// Number of tensors copied from the checkpoint.
    public let transferred: Int
    /// Parameters that kept their initialization (e.g. `head.linear.weight` for a new class count).
    public let reinitialized: [String]
}

/// YOLOv8 or YOLO11 image classifier (`yolov8{n,s,m,l,x}-cls`, `yolo11{n,s,m,l,x}-cls`) running on MLX.
///
/// The architecture follows ``scale``. Named `YOLOv8Classifier` before 3.17.0; that name is a deprecated alias until 4.0.
public actor YOLOClassifier {
    /// Architecture scale.
    public nonisolated let scale: YOLOScale
    /// Model name in Ultralytics style with the classification suffix, e.g. `YOLOv8n-cls` or `YOLO11s-cls`.
    public nonisolated var modelName: String { scale.displayName + "-cls" }
    /// Class names in output order. Updated from ONNX metadata when the loaded model provides them.
    public private(set) var classLabels: [String]
    /// Preprocessing applied by ``classify(image:topK:)``.
    public nonisolated let preprocessor: YOLOClassificationPreprocessor
    let model: YOLOClassificationModel

    /// Creates a classifier.
    /// - Parameters:
    ///   - scale: Architecture scale; it must match the weights you load (default `.classification(.n)`).
    ///   - classLabels: Class names; when `nil`, `numClasses` placeholder names (`class_<i>`) are used until weights
    ///     with `names` metadata are loaded.
    ///   - numClasses: Output size when `classLabels` is `nil` (default 1000, the ImageNet head).
    ///   - imageSize: Input side length (default 224).
    public init(scale: YOLOScale = .classification(.n), classLabels: [String]? = nil, numClasses: Int = 1000,
                imageSize: Int = 224) {
        let labels = classLabels ?? (0..<numClasses).map { "class_\($0)" }
        self.scale = scale
        self.classLabels = labels
        self.preprocessor = YOLOClassificationPreprocessor(size: imageSize)
        self.model = YOLOClassificationModel(scale: scale, numClasses: labels.count)
        model.train(false)
    }

    /// True while ``train(on:validation:configuration:progress:batchProgress:)`` runs: validation then uses the
    /// training run's MLX cache limit instead of its own.
    var isTraining = false
    /// ConvBlocks whose BatchNorm was folded from a fused export and has identity statistics.
    private(set) var fusedBatchNormBlocks: Set<String> = []

    /// Loads classifier weights, replacing every parameter.
    ///
    /// Supported files:
    /// - Ultralytics `-cls` ONNX exports (`[out, in, kH, kW]` kernels are converted to MLX layout);
    /// - SafeTensors written by ``saveWeights(to:)``;
    /// - SafeTensors of an Ultralytics PyTorch state dict (`model.0.conv.weight`, …, PyTorch layout).
    ///
    /// When the file carries class names (Ultralytics `names` metadata or names saved by ``saveWeights(to:)``) with as
    /// many classes as the model, ``classLabels`` are replaced by those names.
    /// - Throws: `VisionError.invalidInput` if the file type is unsupported, cannot be read, or fails validation.
    public func loadWeights(contentsOf url: URL) throws {
        let checkpoint = try readCheckpoint(url)
        try apply(checkpoint.parameters, strict: true)
        fusedBatchNormBlocks = checkpoint.fused
        if let names = checkpoint.names, names.count == model.numClasses { classLabels = names }
    }

    /// Loads pretrained weights for transfer learning: every tensor whose name and shape match is copied, everything
    /// else keeps its initialization — typically the final linear layer when the class count differs (Ultralytics
    /// `intersect_dicts`).
    /// - Returns: The transfer summary.
    /// - Throws: `VisionError.invalidInput` if the file cannot be read or no tensor matches (wrong model size).
    @discardableResult
    public func loadPretrainedWeights(contentsOf url: URL) throws -> YOLOWeightTransfer {
        let checkpoint = try readCheckpoint(url)
        let current = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let matching = checkpoint.parameters.filter { current[$0.key]?.shape == $0.value.shape }
        let backbone = current.keys.filter { !$0.hasPrefix("head.linear") }
        guard backbone.allSatisfy({ matching[$0] != nil }) else {
            let missing = backbone.filter { matching[$0] == nil }.sorted()
            throw VisionError.invalidInput("Pretrained weights do not fit \(scale.displayName)-cls: \(missing.count) backbone "
                                           + "tensors missing or mis-shaped (e.g. \(missing.prefix(3).joined(separator: ", ")))")
        }
        model.update(parameters: NestedDictionary.unflattened(matching))
        MLX.eval(model.parameters().flattened().map(\.1))
        fusedBatchNormBlocks = checkpoint.fused
        let reinitialized = current.keys.filter { matching[$0] == nil }.sorted()
        if reinitialized.isEmpty, let names = checkpoint.names, names.count == model.numClasses { classLabels = names }
        return YOLOWeightTransfer(transferred: matching.count, reinitialized: reinitialized)
    }

    /// Saves all weights, the model size and the class names as SafeTensors, readable by ``loadWeights(contentsOf:)``.
    /// - Throws: Errors from writing the file.
    public func saveWeights(to url: URL) throws {
        try writeCheckpoint(Dictionary(uniqueKeysWithValues: model.parameters().flattened()), epoch: nil, to: url)
    }

    /// Writes `weights` (model parameter paths) with the model description as SafeTensors.
    func writeCheckpoint(_ weights: [String: MLXArray], epoch: Int?, to url: URL) throws {
        var metadata = [
            "format": Self.checkpointFormat,
            "size": scale.size.rawValue,
            "imgsz": String(preprocessor.size),
            "architecture": scale.architecture.rawValue,
        ]
        if let data = try? JSONEncoder().encode(classLabels), let json = String(data: data, encoding: .utf8) {
            metadata["names"] = json
        }
        if let epoch { metadata["epoch"] = String(epoch) }
        if !fusedBatchNormBlocks.isEmpty { metadata["fused_batchnorm"] = fusedBatchNormBlocks.sorted().joined(separator: ",") }
        try SecurityScopedFileAccess.withWriteAccess(to: url) {
            try MLX.save(arrays: weights, metadata: metadata, url: url)
        }
    }

    /// Binds weights in MLX layout after checking that every network parameter is covered with a matching shape.
    /// - Throws: `VisionError.invalidInput` describing missing, unknown, or mis-shaped parameters. Nothing is
    ///   applied unless all checks pass.
    public func loadWeights(validating loader: YOLOWeightLoader) throws {
        let current = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let raw = model.weightParameters(from: loader)
        try apply(YOLODetector.foldingFusedConvBias(raw, into: current), strict: true)
        fusedBatchNormBlocks = Self.fusedBlocks(raw, current: current)
    }

    static let checkpointFormat = "swiftsci-yolov8-cls"

    /// Parameters in module paths, fused BatchNorm blocks, and class names read from a weight file.
    private func readCheckpoint(_ url: URL) throws -> (parameters: [String: MLXArray], fused: Set<String>, names: [String]?) {
        let ext = url.pathExtension.lowercased()
        let current = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        func mapped(_ weights: [String: MLXArray]) -> ([String: MLXArray], Set<String>) {
            let raw = model.weightParameters(from: YOLOWeightLoader(weights: weights))
            return (YOLODetector.foldingFusedConvBias(raw, into: current), Self.fusedBlocks(raw, current: current))
        }
        switch ext {
        case "onnx":
            let data: Data
            do {
                data = try SecurityScopedFileAccess.readData(from: url, options: .mappedIfSafe)
            } catch {
                throw VisionError.invalidInput("Failed to read YOLOv8 weights at \(url.path): \(error.localizedDescription)")
            }
            let (params, fused) = mapped(ONNXWeightReader.parse(data: data).mapValues { $0.ndim == 4 ? $0.transposed(0, 2, 3, 1) : $0 })
            let names = ONNXWeightReader.metadata(data: data)["names"].flatMap(ONNXWeightReader.classNames(fromNamesMetadata:))
            return (params, fused, names)
        case "safetensors":
            let arrays: [String: MLXArray], metadata: [String: String]
            do {
                (arrays, metadata) = try SecurityScopedFileAccess.withAccess(to: url) {
                    try MLX.loadArraysAndMetadata(url: url)
                }
            } catch {
                throw VisionError.invalidInput("Failed to read YOLOv8 weights at \(url.path): \(error.localizedDescription)")
            }
            if metadata["format"] == Self.checkpointFormat {
                let names = metadata["names"].flatMap { try? JSONDecoder().decode([String].self, from: Data($0.utf8)) }
                let fused = Set((metadata["fused_batchnorm"] ?? "").split(separator: ",").map(String.init))
                return (arrays, fused, names)
            }
            // Ultralytics state dict saved with `safetensors.torch.save_file`: PyTorch kernel layout. Ultralytics
            // classification models keep PyTorch's BatchNorm epsilon (1e-5) unless the converter recorded another.
            let (params, fused) = mapped(arrays.mapValues { $0.ndim == 4 ? $0.transposed(0, 2, 3, 1) : $0 })
            let epsilon = metadata["bn_eps"].flatMap(Float.init) ?? 1e-5
            return (YOLOWeightLoader.adjustingBatchNormEpsilon(params, from: epsilon), fused,
                    metadata["names"].flatMap(ONNXWeightReader.classNames(fromNamesMetadata:)))
        default:
            throw VisionError.invalidInput("Unsupported YOLOv8 classifier weight file '.\(url.pathExtension)': use .onnx or .safetensors.")
        }
    }

    private func apply(_ params: [String: MLXArray], strict: Bool) throws {
        let current = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let unknown = params.keys.filter { current[$0] == nil }.sorted()
        let missing = current.keys.filter { params[$0] == nil }.sorted()
        let mismatched = params.keys.sorted().compactMap { key -> String? in
            guard let existing = current[key], let value = params[key], existing.shape != value.shape else { return nil }
            return "\(key): expected \(existing.shape), got \(value.shape)"
        }
        guard unknown.isEmpty, missing.isEmpty, mismatched.isEmpty else {
            var problems: [String] = []
            if !missing.isEmpty { problems.append("missing \(missing.count) (e.g. \(missing.prefix(3).joined(separator: ", ")))") }
            if !unknown.isEmpty { problems.append("unknown \(unknown.count) (e.g. \(unknown.prefix(3).joined(separator: ", ")))") }
            if !mismatched.isEmpty { problems.append("shape mismatch: \(mismatched.prefix(3).joined(separator: "; "))") }
            throw VisionError.invalidInput("\(scale.displayName)-cls weights do not fit with \(model.numClasses) classes: "
                                           + problems.joined(separator: "; "))
        }
        model.update(parameters: NestedDictionary.unflattened(params))
    }

    /// Module paths of ConvBlocks whose checkpoint had a fused convolution bias instead of BatchNorm tensors.
    static func fusedBlocks(_ raw: [String: MLXArray], current: [String: MLXArray]) -> Set<String> {
        Set(raw.keys.filter { $0.hasSuffix(".conv.bias") && current[$0] == nil }.map { String($0.dropLast(".conv.bias".count)) })
    }

    func adoptClassLabels(_ labels: [String]) { classLabels = labels }
    func clearFusedBatchNorm() { fusedBatchNormBlocks = [] }

    /// Class probabilities for an image, in ``classLabels`` order.
    public func probabilities(image: ImageDataset) throws -> [Double] {
        guard image.width > 0, image.height > 0 else { throw VisionError.invalidInput("Image dimensions must be positive") }
        let logits = model(preprocessor.preprocess(image: image))
        return softmax(logits, axis: -1)[0].asArray(Float.self).map(Double.init)
    }

    /// Classifies an image and returns the most likely class with the top-`topK` probabilities.
    /// - Parameters:
    ///   - image: Image to classify.
    ///   - topK: Number of classes reported in `probabilities` (default 5).
    /// - Throws: `VisionError.invalidInput` for empty images.
    public func classify(image: ImageDataset, topK: Int = 5) throws -> VisionClassificationPrediction {
        let probs = try probabilities(image: image)
        let ranked = probs.indices.sorted { probs[$0] > probs[$1] }
        let top = ranked.prefix(max(1, topK))
        return VisionClassificationPrediction(
            label: classLabels[ranked[0]],
            confidence: probs[ranked[0]],
            probabilities: Dictionary(uniqueKeysWithValues: top.map { (classLabels[$0], probs[$0]) })
        )
    }

    /// Loads an image file and classifies it.
    public func classify(imageURL: URL, topK: Int = 5) throws -> VisionClassificationPrediction {
        try classify(image: try ImageDataset.load(from: imageURL), topK: topK)
    }
}
#endif // canImport(MLX)
