import Foundation
import MLX
import MLXNN

/// Graph operations needed to express YOLOv8 inference; implemented by the ONNX and Core ML writers.
///
/// Tensors are NCHW; values are referenced by name.
protocol YOLOGraphBuilder: AnyObject {
    /// Convolution with bias. `weight` is `[out, in/groups, kH, kW]` row-major.
    func conv(_ input: String, weight: [Float], bias: [Float], outChannels: Int, inChannels: Int, kernel: Int,
              stride: Int, padding: Int, name: String) -> String
    func sigmoid(_ input: String) -> String
    func mul(_ a: String, _ b: String) -> String
    func add(_ a: String, _ b: String) -> String
    func concat(_ inputs: [String], axis: Int) -> String
    /// Splits the channel axis into consecutive parts.
    func splitChannels(_ input: String, sizes: [Int]) -> [String]
    func maxPool(_ input: String, kernel: Int, padding: Int) -> String
    func upsampleNearest2x(_ input: String) -> String
    func reshape(_ input: String, _ shape: [Int]) -> String
    func transpose(_ input: String, _ permutation: [Int]) -> String
    func softmax(_ input: String, axis: Int) -> String
    /// `input[..., start..<end]` along `axis`.
    func slice(_ input: String, axis: Int, start: Int, end: Int) -> String
    func sub(_ a: String, _ b: String) -> String
    func constant(_ values: [Float], shape: [Int]) -> String
    /// `[N, C, H, W]` → `[N, C, 1, 1]`.
    func globalAveragePool(_ input: String) -> String
    /// Fully connected layer on `[N, inFeatures]`; `weight` is `[out, in]` row-major.
    func linear(_ input: String, weight: [Float], bias: [Float], outFeatures: Int, inFeatures: Int, name: String) -> String
}

/// Emits a YOLOv8 network into a graph builder, fusing every BatchNorm into its convolution.
struct YOLOGraphEmitter {
    let builder: any YOLOGraphBuilder
    /// Prefix used for weight names, e.g. `model` (Ultralytics naming).
    var prefix = "model"

    /// `conv(x)` with BatchNorm folded in (`w·γ/σ`, `β − μ·γ/σ`), followed by SiLU.
    func convBlock(_ block: ConvBlock, _ x: String, name: String) -> String {
        let w = block.conv.weight   // [out, kH, kW, in]
        let out = w.dim(0), k = w.dim(1), cin = w.dim(3)
        let bn = block.bn
        let scale = (bn.weight ?? MLXArray.ones([out])) / sqrt(bn.runningVarValue + bn.eps)
        let fusedW = (w * scale.reshaped(out, 1, 1, 1)).transposed(0, 3, 1, 2)
        let fusedB = (bn.bias ?? MLXArray.zeros([out])) - bn.runningMeanValue * scale
        let stride = block.conv.stride.0, padding = block.conv.padding.0
        let y = builder.conv(x, weight: fusedW.asType(.float32).asArray(Float.self), bias: fusedB.asType(.float32).asArray(Float.self),
                             outChannels: out, inChannels: cin, kernel: k, stride: stride, padding: padding,
                             name: "\(prefix).\(name).conv")
        return builder.mul(y, builder.sigmoid(y))
    }

    func c2f(_ block: C2fBlock, _ x: String, name: String) -> String {
        let y = convBlock(block.cv1, x, name: "\(name).cv1")
        let parts = builder.splitChannels(y, sizes: [block.cHidden, block.cHidden])
        var outputs = parts
        var current = parts[1]
        for (i, b) in block.bottleneckList.enumerated() {
            let h = convBlock(b.cv2, convBlock(b.cv1, current, name: "\(name).m.\(i).cv1"), name: "\(name).m.\(i).cv2")
            current = b.shortcut ? builder.add(current, h) : h
            outputs.append(current)
        }
        return convBlock(block.cv2, builder.concat(outputs, axis: 1), name: "\(name).cv2")
    }

    func sppf(_ block: SPPFBlock, _ x: String, name: String) -> String {
        let x1 = convBlock(block.cv1, x, name: "\(name).cv1")
        let y1 = builder.maxPool(x1, kernel: block.k, padding: block.k / 2)
        let y2 = builder.maxPool(y1, kernel: block.k, padding: block.k / 2)
        let y3 = builder.maxPool(y2, kernel: block.k, padding: block.k / 2)
        return convBlock(block.cv2, builder.concat([x1, y1, y2, y3], axis: 1), name: "\(name).cv2")
    }

    /// Backbone stages 0–8 (and SPPF 9 when `sppf` is true) returning P3, P4 and the last map.
    func backbone(_ b: (ConvBlock, ConvBlock, C2fBlock, ConvBlock, C2fBlock, ConvBlock, C2fBlock, ConvBlock, C2fBlock),
                  _ x: String) -> (String, String, String) {
        var y = convBlock(b.0, x, name: "0")
        y = convBlock(b.1, y, name: "1")
        y = c2f(b.2, y, name: "2")
        y = convBlock(b.3, y, name: "3")
        let p3 = c2f(b.4, y, name: "4")
        y = convBlock(b.5, p3, name: "5")
        let p4 = c2f(b.6, y, name: "6")
        y = convBlock(b.7, p4, name: "7")
        return (p3, p4, c2f(b.8, y, name: "8"))
    }

    /// Full detector graph: output `[1, 4 + nc, A]` with pixel `xywh` boxes and sigmoid class scores
    /// (Ultralytics `output0`).
    func detector(backbone bb: YOLOBackbone, neck: YOLONeck, head: YOLOHead, input: String, imageSize: Int) -> String {
        let (p3, p4, x8) = backbone((bb.b0, bb.b1, bb.b2, bb.b3, bb.b4, bb.b5, bb.b6, bb.b7, bb.b8), input)
        let p5 = sppf(bb.b9, x8, name: "9")
        let up5 = builder.upsampleNearest2x(p5)
        let n4 = c2f(neck.c2f_p4, builder.concat([up5, p4], axis: 1), name: "12")
        let up4 = builder.upsampleNearest2x(n4)
        let h3 = c2f(neck.c2f_p3, builder.concat([up4, p3], axis: 1), name: "15")
        let d3 = convBlock(neck.conv_p4, h3, name: "16")
        let h4 = c2f(neck.c2f_n4, builder.concat([d3, n4], axis: 1), name: "18")
        let d4 = convBlock(neck.conv_p5, h4, name: "19")
        let h5 = c2f(neck.c2f_n5, builder.concat([d4, p5], axis: 1), name: "21")

        let r = head.regMax, nc = head.numClasses
        let branches: [(String, ConvBlock, ConvBlock, Conv2d, ConvBlock, ConvBlock, Conv2d)] = [
            (h3, head.cv2_0_0, head.cv2_0_1, head.cv2_0_2, head.cv3_0_0, head.cv3_0_1, head.cv3_0_2),
            (h4, head.cv2_1_0, head.cv2_1_1, head.cv2_1_2, head.cv3_1_0, head.cv3_1_1, head.cv3_1_2),
            (h5, head.cv2_2_0, head.cv2_2_1, head.cv2_2_2, head.cv3_2_0, head.cv3_2_1, head.cv3_2_2),
        ]
        var levels: [String] = []
        for (i, (x, a0, a1, a2, c0, c1, c2)) in branches.enumerated() {
            let box = plainConv(a2, convBlock(a1, convBlock(a0, x, name: "22.cv2.\(i).0"), name: "22.cv2.\(i).1"),
                                name: "22.cv2.\(i).2")
            let cls = plainConv(c2, convBlock(c1, convBlock(c0, x, name: "22.cv3.\(i).0"), name: "22.cv3.\(i).1"),
                                name: "22.cv3.\(i).2")
            let side = imageSize / [8, 16, 32][i]
            levels.append(builder.reshape(builder.concat([box, cls], axis: 1), [1, 4 * r + nc, side * side]))
        }
        let all = builder.concat(levels, axis: 2)
        let anchorsCount = [8, 16, 32].reduce(0) { $0 + (imageSize / $1) * (imageSize / $1) }
        let parts = builder.splitChannels(all, sizes: [4 * r, nc])
        // DFL: softmax over the 16 bins and expectation via a fixed 1×1 convolution, as Ultralytics exports it.
        let bins = builder.softmax(builder.transpose(builder.reshape(parts[0], [1, 4, r, anchorsCount]), [0, 2, 1, 3]), axis: 1)
        let expected = builder.conv(bins, weight: (0..<r).map(Float.init), bias: [0], outChannels: 1, inChannels: r,
                                    kernel: 1, stride: 1, padding: 0, name: "\(prefix).22.dfl.conv")
        let distances = builder.reshape(expected, [1, 4, anchorsCount])
        let (anchors, strides) = yoloAnchors(imageSize: imageSize)
        let anchorConst = builder.constant(anchors.transposed(1, 0).asArray(Float.self), shape: [1, 2, anchorsCount])
        let strideConst = builder.constant(strides.reshaped(1, 1, anchorsCount).asArray(Float.self), shape: [1, 1, anchorsCount])
        let lt = builder.slice(distances, axis: 1, start: 0, end: 2)
        let rb = builder.slice(distances, axis: 1, start: 2, end: 4)
        let x1y1 = builder.sub(anchorConst, lt)
        let x2y2 = builder.add(anchorConst, rb)
        let half = builder.constant([0.5], shape: [1, 1, 1])
        let center = builder.mul(builder.add(x1y1, x2y2), half)
        let size = builder.sub(x2y2, x1y1)
        let boxes = builder.mul(builder.concat([center, size], axis: 1), strideConst)
        return builder.concat([boxes, builder.sigmoid(parts[1])], axis: 1)
    }

    /// Classifier graph: output `[1, nc]` softmax probabilities.
    func classifier(_ model: YOLOv8ClassificationModel, input: String) -> String {
        let (_, _, x8) = backbone((model.b0, model.b1, model.b2, model.b3, model.b4, model.b5, model.b6, model.b7, model.b8), input)
        let features = convBlock(model.head.conv, x8, name: "9.conv")
        let pooled = builder.globalAveragePool(features)
        let flat = builder.reshape(pooled, [1, 1280])
        let w = model.head.linear.weight, b = model.head.linear.bias ?? MLXArray.zeros([model.numClasses])
        let logits = builder.linear(flat, weight: w.asType(.float32).asArray(Float.self), bias: b.asType(.float32).asArray(Float.self),
                                    outFeatures: model.numClasses, inFeatures: 1280, name: "\(prefix).9.linear")
        return builder.softmax(logits, axis: 1)
    }

    private func plainConv(_ conv: Conv2d, _ x: String, name: String) -> String {
        let w = conv.weight, out = w.dim(0), k = w.dim(1), cin = w.dim(3)
        return builder.conv(x, weight: w.transposed(0, 3, 1, 2).asType(.float32).asArray(Float.self),
                            bias: (conv.bias ?? MLXArray.zeros([out])).asType(.float32).asArray(Float.self),
                            outChannels: out, inChannels: cin, kernel: k, stride: conv.stride.0,
                            padding: conv.padding.0, name: "\(prefix).\(name)")
    }
}

extension BatchNorm {
    var runningMeanValue: MLXArray {
        Dictionary(uniqueKeysWithValues: parameters().flattened())["running_mean"] ?? MLXArray.zeros([featureCount])
    }
    var runningVarValue: MLXArray {
        Dictionary(uniqueKeysWithValues: parameters().flattened())["running_var"] ?? MLXArray.ones([featureCount])
    }
}

/// Ultralytics-style metadata so exported models carry class names and input size.
func yoloExportMetadata(names: [String], imageSize: Int, task: String) -> [String: String] {
    let literal = "{" + names.enumerated().map { "\($0.offset): '\($0.element.replacingOccurrences(of: "'", with: "\\'"))'" }
        .joined(separator: ", ") + "}"
    return ["names": literal, "imgsz": "[\(imageSize), \(imageSize)]", "stride": "32", "task": task, "batch": "1",
            "author": "SwiftSci", "description": "YOLOv8 \(task) model exported by SwiftSci"]
}

extension YOLOv8Detector {
    /// Exports the detector as ONNX (opset 13) in the Ultralytics layout: input `images` `[1, 3, S, S]` (RGB in
    /// `[0, 1]`, letterboxed), output `output0` `[1, 4 + classes, anchors]` with pixel `xywh` boxes and class scores.
    /// BatchNorm is fused into the convolutions, and class names are stored as `names` metadata, so the file loads in
    /// onnxruntime, Ultralytics and ``loadWeights(contentsOf:)``.
    /// - Parameters:
    ///   - url: Destination `.onnx` file.
    ///   - imageSize: Square input size (multiple of 32); `nil` uses the detector's ``imageSize``.
    /// - Throws: `VisionError.invalidInput` for an invalid size, or file-writing errors.
    public func exportONNX(to url: URL, imageSize: Int? = nil) throws {
        let imageSize = imageSize ?? self.imageSize
        guard imageSize > 0, imageSize % 32 == 0 else { throw VisionError.invalidInput("imageSize must be a multiple of 32") }
        setTraining(false)
        let writer = ONNXGraphWriter()
        let output = YOLOGraphEmitter(builder: writer).detector(backbone: backbone, neck: neck, head: head, input: "images",
                                                                imageSize: imageSize)
        let anchors = [8, 16, 32].reduce(0) { $0 + (imageSize / $1) * (imageSize / $1) }
        try writer.model(input: "images", inputShape: [1, 3, imageSize, imageSize], output: output, outputName: "output0",
                         outputShape: [1, 4 + head.numClasses, anchors],
                         metadata: yoloExportMetadata(names: classLabels, imageSize: imageSize, task: "detect"))
            .write(to: url)
    }
}

extension YOLOv8Classifier {
    /// Exports the classifier as ONNX (opset 13) in the Ultralytics layout: input `images` `[1, 3, S, S]` (RGB in
    /// `[0, 1]`, resized and center-cropped), output `output0` `[1, classes]` softmax probabilities, with `names`
    /// metadata. The file loads in onnxruntime, Ultralytics and ``loadWeights(contentsOf:)``.
    /// - Throws: File-writing errors.
    public func exportONNX(to url: URL) throws {
        model.train(false)
        let writer = ONNXGraphWriter()
        let output = YOLOGraphEmitter(builder: writer).classifier(model, input: "images")
        let size = preprocessor.size
        try writer.model(input: "images", inputShape: [1, 3, size, size], output: output, outputName: "output0",
                         outputShape: [1, model.numClasses],
                         metadata: yoloExportMetadata(names: classLabels, imageSize: size, task: "classify"))
            .write(to: url)
    }
}
