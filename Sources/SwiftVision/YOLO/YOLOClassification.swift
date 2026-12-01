import Foundation
import MLX
import MLXNN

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

/// YOLOv8 classification network (`yolov8{n,s,m,l,x}-cls`): the detection backbone stages 0–8 and a `Classify` head.
public final class YOLOv8ClassificationModel: Module, UnaryLayer {
    @ModuleInfo public var b0: ConvBlock
    @ModuleInfo public var b1: ConvBlock
    @ModuleInfo public var b2: C2fBlock
    @ModuleInfo public var b3: ConvBlock
    @ModuleInfo public var b4: C2fBlock
    @ModuleInfo public var b5: ConvBlock
    @ModuleInfo public var b6: C2fBlock
    @ModuleInfo public var b7: ConvBlock
    @ModuleInfo public var b8: C2fBlock
    @ModuleInfo public var head: YOLOClassificationHead
    /// Number of output classes.
    public let numClasses: Int

    /// Creates a classification network.
    /// - Parameters:
    ///   - scale: Architecture scale, e.g. `.classification(.n)`.
    ///   - numClasses: Number of output classes.
    public init(scale: YOLOv8Scale, numClasses: Int) {
        let c = scale.channels, r = scale.repeats
        self.numClasses = numClasses
        self.b0 = ConvBlock(cIn: 3, cOut: c(64), k: 3, s: 2)
        self.b1 = ConvBlock(cIn: c(64), cOut: c(128), k: 3, s: 2)
        self.b2 = C2fBlock(cIn: c(128), cOut: c(128), n: r(3))
        self.b3 = ConvBlock(cIn: c(128), cOut: c(256), k: 3, s: 2)
        self.b4 = C2fBlock(cIn: c(256), cOut: c(256), n: r(6))
        self.b5 = ConvBlock(cIn: c(256), cOut: c(512), k: 3, s: 2)
        self.b6 = C2fBlock(cIn: c(512), cOut: c(512), n: r(6))
        self.b7 = ConvBlock(cIn: c(512), cOut: c(1024), k: 3, s: 2)
        self.b8 = C2fBlock(cIn: c(1024), cOut: c(1024), n: r(3))
        self.head = YOLOClassificationHead(inputChannels: c(1024), numClasses: numClasses)
        super.init()
    }

    /// Returns class logits `[batch, numClasses]` for NHWC images in `[0, 1]`.
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let features = b8(b7(b6(b5(b4(b3(b2(b1(b0(x)))))))))
        return head(features)
    }

    /// Maps checkpoint tensors (`model.0` … `model.9`) to this module's parameter paths without applying them.
    func weightParameters(from loader: YOLOWeightLoader, prefix: String = "model") -> [String: MLXArray] {
        var params: [String: MLXArray] = [:]
        for index in [0, 1, 3, 5, 7] {
            loader.mapConvBlock("\(prefix).\(index)", to: "b\(index)", into: &params)
        }
        for index in [2, 4, 6, 8] {
            loader.mapC2f("\(prefix).\(index)", to: "b\(index)", into: &params)
        }
        loader.mapConvBlock("\(prefix).9.conv", to: "head.conv", into: &params)
        if let w = loader.get("\(prefix).9.linear.weight") { params["head.linear.weight"] = w }
        if let b = loader.get("\(prefix).9.linear.bias") { params["head.linear.bias"] = b }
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
        let w = image.width, h = image.height
        guard w > 0, h > 0 else { return MLXArray.zeros([1, size, size, 3]) }
        // torchvision Resize(int): shorter side becomes `size`, the longer side is truncated.
        let (newW, newH) = w <= h ? (size, Int(Double(size) * Double(h) / Double(w))) : (Int(Double(size) * Double(w) / Double(h)), size)
        let top = Int((Double(newH - size) / 2).rounded()), left = Int((Double(newW - size) / 2).rounded())
        let pixels = w * h
        let channels = image.channels >= 3 && image.data.count >= pixels * 3 ? 3 : 1
        var output = [Float](repeating: 0, count: size * size * 3)
        for channel in 0..<channels {
            let src = (0..<pixels).map { Float(image.data[channel * pixels + $0]) }
            let dst = ImageResampling.resizeAntialiasedBilinear(src, width: w, height: h, toWidth: newW, toHeight: newH)
            for y in 0..<size {
                for x in 0..<size {
                    let value = dst[(top + y) * newW + (left + x)]
                    for c in (channels == 3 ? [channel] : [0, 1, 2]) {
                        output[(y * size + x) * 3 + c] = value
                    }
                }
            }
        }
        return MLXArray(output, [1, size, size, 3])
    }
}

/// YOLOv8 image classifier (`yolov8{n,s,m,l,x}-cls`) running on MLX.
public actor YOLOv8Classifier {
    /// Architecture scale.
    public nonisolated let scale: YOLOv8Scale
    /// Class names in output order. Updated from ONNX metadata when the loaded model provides them.
    public private(set) var classLabels: [String]
    /// Preprocessing applied by ``classify(image:topK:)``.
    public nonisolated let preprocessor: YOLOClassificationPreprocessor
    let model: YOLOv8ClassificationModel

    /// Creates a classifier.
    /// - Parameters:
    ///   - scale: Architecture scale; it must match the weights you load (default `.classification(.n)`).
    ///   - classLabels: Class names; when `nil`, `numClasses` placeholder names (`class_<i>`) are used until weights
    ///     with `names` metadata are loaded.
    ///   - numClasses: Output size when `classLabels` is `nil` (default 1000, the ImageNet head).
    ///   - imageSize: Input side length (default 224).
    public init(scale: YOLOv8Scale = .classification(.n), classLabels: [String]? = nil, numClasses: Int = 1000,
                imageSize: Int = 224) {
        let labels = classLabels ?? (0..<numClasses).map { "class_\($0)" }
        self.scale = scale
        self.classLabels = labels
        self.preprocessor = YOLOClassificationPreprocessor(size: imageSize)
        self.model = YOLOv8ClassificationModel(scale: scale, numClasses: labels.count)
        model.train(false)
    }

    /// Loads an Ultralytics `-cls` ONNX export, converting `[out, in, kH, kW]` kernels to MLX layout.
    ///
    /// When the file carries Ultralytics `names` metadata with as many classes as the model, ``classLabels`` are
    /// replaced by those names.
    /// - Throws: `VisionError.invalidInput` if the file is not `.onnx`, cannot be read, or fails validation.
    public func loadWeights(contentsOf url: URL) throws {
        guard url.pathExtension.lowercased() == "onnx" else {
            throw VisionError.invalidInput("Unsupported YOLOv8 classifier weight file '.\(url.pathExtension)': export to ONNX.")
        }
        let data: Data
        do {
            data = try Data(contentsOf: url, options: .mappedIfSafe)
        } catch {
            throw VisionError.invalidInput("Failed to read YOLOv8 weights at \(url.path): \(error.localizedDescription)")
        }
        let weights = ONNXWeightReader.parse(data: data).mapValues { $0.ndim == 4 ? $0.transposed(0, 2, 3, 1) : $0 }
        try loadWeights(validating: YOLOWeightLoader(weights: weights))
        if let literal = ONNXWeightReader.metadata(data: data)["names"],
           let names = ONNXWeightReader.classNames(fromNamesMetadata: literal), names.count == model.numClasses {
            classLabels = names
        }
    }

    /// Binds weights in MLX layout after checking that every network parameter is covered with a matching shape.
    /// - Throws: `VisionError.invalidInput` describing missing, unknown, or mis-shaped parameters. Nothing is
    ///   applied unless all checks pass.
    public func loadWeights(validating loader: YOLOWeightLoader) throws {
        let current = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let params = YOLOv8Detector.foldingFusedConvBias(model.weightParameters(from: loader), into: current)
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
            throw VisionError.invalidInput("YOLOv8 classifier weights do not fit \(scale.size)-cls with \(model.numClasses) classes: "
                                           + problems.joined(separator: "; "))
        }
        model.update(parameters: NestedDictionary.unflattened(params))
    }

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
