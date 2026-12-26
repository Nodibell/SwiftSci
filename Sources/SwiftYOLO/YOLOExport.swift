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

/// Graph operations needed to express YOLOv8 and YOLO11 inference; implemented by the ONNX and Core ML writers.
///
/// Tensors are NCHW; values are referenced by name.
protocol YOLOGraphBuilder: AnyObject {
    /// Convolution with bias. `weight` is `[out, in/groups, kH, kW]` row-major; `inChannels` counts all input
    /// channels.
    func conv(_ input: String, weight: [Float], bias: [Float], outChannels: Int, inChannels: Int, kernel: Int,
              stride: Int, padding: Int, groups: Int, name: String) -> String
    func sigmoid(_ input: String) -> String
    func mul(_ a: String, _ b: String) -> String
    func add(_ a: String, _ b: String) -> String
    func concat(_ inputs: [String], axis: Int) -> String
    /// Splits `axis` into consecutive parts.
    func split(_ input: String, axis: Int, sizes: [Int]) -> [String]
    /// Batched matrix product over the last two axes.
    func matmul(_ a: String, _ b: String) -> String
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

extension YOLOGraphBuilder {
    /// Splits the channel axis into consecutive parts.
    func splitChannels(_ input: String, sizes: [Int]) -> [String] { split(input, axis: 1, sizes: sizes) }
}

/// Emits a YOLOv8 or YOLO11 network into a graph builder, fusing every BatchNorm into its convolution.
struct YOLOGraphEmitter {
    let builder: any YOLOGraphBuilder
    /// Prefix used for weight names, e.g. `model` (Ultralytics naming).
    var prefix = "model"

    /// `conv(x)` with BatchNorm folded in (`w·γ/σ`, `β − μ·γ/σ`), followed by SiLU when the block activates.
    func convBlock(_ block: ConvBlock, _ x: String, name: String) -> String {
        let w = block.conv.weight   // [out, kH, kW, in/groups]
        let groups = block.conv.groups
        let out = w.dim(0), k = w.dim(1), cin = w.dim(3) * groups
        let bn = block.bn
        let scale = (bn.weight ?? MLXArray.ones([out])) / sqrt(bn.runningVarValue + bn.eps)
        let fusedW = (w * scale.reshaped(out, 1, 1, 1)).transposed(0, 3, 1, 2)
        let fusedB = (bn.bias ?? MLXArray.zeros([out])) - bn.runningMeanValue * scale
        let stride = block.conv.stride.0, padding = block.conv.padding.0
        let y = builder.conv(x, weight: fusedW.asType(.float32).asArray(Float.self), bias: fusedB.asType(.float32).asArray(Float.self),
                             outChannels: out, inChannels: cin, kernel: k, stride: stride, padding: padding,
                             groups: groups, name: "\(prefix).\(name).conv")
        return block.activates ? builder.mul(y, builder.sigmoid(y)) : y
    }

    func bottleneck(_ b: BottleneckBlock, _ x: String, name: String) -> String {
        let h = convBlock(b.cv2, convBlock(b.cv1, x, name: "\(name).cv1"), name: "\(name).cv2")
        return b.shortcut ? builder.add(x, h) : h
    }

    func c3k(_ block: C3kBlock, _ x: String, name: String) -> String {
        var y = convBlock(block.cv1, x, name: "\(name).cv1")
        for (i, b) in block.m.enumerated() { y = bottleneck(b, y, name: "\(name).m.\(i)") }
        return convBlock(block.cv3, builder.concat([y, convBlock(block.cv2, x, name: "\(name).cv2")], axis: 1),
                         name: "\(name).cv3")
    }

    /// Ultralytics `Attention` on `[1, C, H, W]`: per-head `softmax(qᵀk · scale)` applied to `v`, plus a depthwise
    /// positional encoding of `v`, then a 1×1 projection.
    func attention(_ a: YOLOAttention, _ x: String, channels c: Int, height h: Int, width w: Int, name: String) -> String {
        let n = h * w, heads = a.numHeads, kd = a.keyDim, hd = a.headDim
        let qkv = builder.reshape(convBlock(a.qkv, x, name: "\(name).qkv"), [1, heads, 2 * kd + hd, n])
        let parts = builder.split(qkv, axis: 2, sizes: [kd, kd, hd])
        let scale = builder.constant([Float(pow(Double(kd), -0.5))], shape: [1, 1, 1, 1])
        let scores = builder.mul(builder.matmul(builder.transpose(parts[0], [0, 1, 3, 2]), parts[1]), scale)
        let weights = builder.softmax(scores, axis: 3)
        let attended = builder.reshape(builder.matmul(parts[2], builder.transpose(weights, [0, 1, 3, 2])), [1, c, h, w])
        let positional = convBlock(a.pe, builder.reshape(parts[2], [1, c, h, w]), name: "\(name).pe")
        return convBlock(a.proj, builder.add(attended, positional), name: "\(name).proj")
    }

    func c2psa(_ block: C2PSABlock, _ x: String, height h: Int, width w: Int, name: String) -> String {
        let parts = builder.splitChannels(convBlock(block.cv1, x, name: "\(name).cv1"), sizes: [block.cHidden, block.cHidden])
        var y = parts[1]
        for (i, psa) in block.m.enumerated() {
            let base = "\(name).m.\(i)"
            y = builder.add(y, attention(psa.attn, y, channels: block.cHidden, height: h, width: w, name: "\(base).attn"))
            let ffn = convBlock(psa.ffn[1], convBlock(psa.ffn[0], y, name: "\(base).ffn.0"), name: "\(base).ffn.1")
            y = builder.add(y, ffn)
        }
        return convBlock(block.cv2, builder.concat([parts[0], y], axis: 1), name: "\(name).cv2")
    }

    func c2f(_ block: C2fBlock, _ x: String, name: String) -> String {
        let y = convBlock(block.cv1, x, name: "\(name).cv1")
        let parts = builder.splitChannels(y, sizes: [block.cHidden, block.cHidden])
        var outputs = parts
        var current = parts[1]
        for (i, inner) in block.bottleneckList.enumerated() {
            if let b = inner as? BottleneckBlock {
                current = bottleneck(b, current, name: "\(name).m.\(i)")
            } else if let b = inner as? C3kBlock {
                current = c3k(b, current, name: "\(name).m.\(i)")
            } else {
                preconditionFailure("Unsupported C2f inner block \(type(of: inner))")
            }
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
        var p5 = sppf(bb.b9, x8, name: "9")
        if let b10 = bb.b10 { p5 = c2psa(b10, p5, height: imageSize / 32, width: imageSize / 32, name: "10") }
        let f = neck.firstLayer, hi = f + 10
        let up5 = builder.upsampleNearest2x(p5)
        let n4 = c2f(neck.c2f_p4, builder.concat([up5, p4], axis: 1), name: "\(f)")
        let up4 = builder.upsampleNearest2x(n4)
        let h3 = c2f(neck.c2f_p3, builder.concat([up4, p3], axis: 1), name: "\(f + 3)")
        let d3 = convBlock(neck.conv_p4, h3, name: "\(f + 4)")
        let h4 = c2f(neck.c2f_n4, builder.concat([d3, n4], axis: 1), name: "\(f + 6)")
        let d4 = convBlock(neck.conv_p5, h4, name: "\(f + 7)")
        let h5 = c2f(neck.c2f_n5, builder.concat([d4, p5], axis: 1), name: "\(f + 9)")

        let r = head.regMax, nc = head.numClasses
        let branches: [(String, ConvBlock, ConvBlock, Conv2d)] = [
            (h3, head.cv2_0_0, head.cv2_0_1, head.cv2_0_2),
            (h4, head.cv2_1_0, head.cv2_1_1, head.cv2_1_2),
            (h5, head.cv2_2_0, head.cv2_2_1, head.cv2_2_2),
        ]
        // Ultralytics names: YOLOv8 `cv3.i.0`, `cv3.i.1`; YOLO11 `cv3.i.0.0` (depthwise), `cv3.i.0.1`, `cv3.i.1.0`, `cv3.i.1.1`.
        let classNames = head.architecture == .yolo11 ? ["0.0", "0.1", "1.0", "1.1"] : ["0", "1"]
        var levels: [String] = []
        for (i, (x, a0, a1, a2)) in branches.enumerated() {
            let box = plainConv(a2, convBlock(a1, convBlock(a0, x, name: "\(hi).cv2.\(i).0"), name: "\(hi).cv2.\(i).1"),
                                name: "\(hi).cv2.\(i).2")
            let (hidden, final) = head.classBranchModules(level: i)
            var y = x
            for (block, suffix) in zip(hidden, classNames) { y = convBlock(block, y, name: "\(hi).cv3.\(i).\(suffix)") }
            let cls = plainConv(final, y, name: "\(hi).cv3.\(i).2")
            let side = imageSize / [8, 16, 32][i]
            levels.append(builder.reshape(builder.concat([box, cls], axis: 1), [1, 4 * r + nc, side * side]))
        }
        let all = builder.concat(levels, axis: 2)
        let anchorsCount = [8, 16, 32].reduce(0) { $0 + (imageSize / $1) * (imageSize / $1) }
        let parts = builder.splitChannels(all, sizes: [4 * r, nc])
        // DFL: softmax over the 16 bins and expectation via a fixed 1×1 convolution, as Ultralytics exports it.
        let bins = builder.softmax(builder.transpose(builder.reshape(parts[0], [1, 4, r, anchorsCount]), [0, 2, 1, 3]), axis: 1)
        let expected = builder.conv(bins, weight: (0..<r).map(Float.init), bias: [0], outChannels: 1, inChannels: r,
                                    kernel: 1, stride: 1, padding: 0, groups: 1, name: "\(prefix).\(hi).dfl.conv")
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
    func classifier(_ model: YOLOClassificationModel, input: String, imageSize: Int) -> String {
        var (_, _, x8) = backbone((model.b0, model.b1, model.b2, model.b3, model.b4, model.b5, model.b6, model.b7, model.b8), input)
        if let b9 = model.b9 { x8 = c2psa(b9, x8, height: imageSize / 32, width: imageSize / 32, name: "9") }
        let h = model.headIndex
        let features = convBlock(model.head.conv, x8, name: "\(h).conv")
        let pooled = builder.globalAveragePool(features)
        let flat = builder.reshape(pooled, [1, 1280])
        let w = model.head.linear.weight, b = model.head.linear.bias ?? MLXArray.zeros([model.numClasses])
        let logits = builder.linear(flat, weight: w.asType(.float32).asArray(Float.self), bias: b.asType(.float32).asArray(Float.self),
                                    outFeatures: model.numClasses, inFeatures: 1280, name: "\(prefix).\(h).linear")
        return builder.softmax(logits, axis: 1)
    }

    private func plainConv(_ conv: Conv2d, _ x: String, name: String) -> String {
        let w = conv.weight, out = w.dim(0), k = w.dim(1), cin = w.dim(3)
        return builder.conv(x, weight: w.transposed(0, 3, 1, 2).asType(.float32).asArray(Float.self),
                            bias: (conv.bias ?? MLXArray.zeros([out])).asType(.float32).asArray(Float.self),
                            outChannels: out, inChannels: cin, kernel: k, stride: conv.stride.0,
                            padding: conv.padding.0, groups: 1, name: "\(prefix).\(name)")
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
func yoloExportMetadata(names: [String], imageSize: Int, task: String, scale: YOLOScale) -> [String: String] {
    let literal = "{" + names.enumerated().map { "\($0.offset): '\($0.element.replacingOccurrences(of: "'", with: "\\'"))'" }
        .joined(separator: ", ") + "}"
    return ["names": literal, "imgsz": "[\(imageSize), \(imageSize)]", "stride": "32", "task": task, "batch": "1",
            "author": "SwiftSci", "description": "\(scale.displayName) \(task) model exported by SwiftSci",
            "architecture": scale.architecture.rawValue, "size": scale.size.rawValue]
}

extension YOLODetector {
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
        let onnxData = writer.model(
            input: "images", inputShape: [1, 3, imageSize, imageSize], output: output, outputName: "output0",
            outputShape: [1, 4 + head.numClasses, anchors],
            metadata: yoloExportMetadata(names: classLabels, imageSize: imageSize, task: "detect", scale: scale))
        try SecurityScopedFileAccess.writeData(onnxData, to: url)
    }
}

extension YOLOClassifier {
    /// Exports the classifier as ONNX (opset 13) in the Ultralytics layout: input `images` `[1, 3, S, S]` (RGB in
    /// `[0, 1]`, resized and center-cropped), output `output0` `[1, classes]` softmax probabilities, with `names`
    /// metadata. The file loads in onnxruntime, Ultralytics and ``loadWeights(contentsOf:)``.
    /// - Throws: File-writing errors.
    public func exportONNX(to url: URL) throws {
        model.train(false)
        let writer = ONNXGraphWriter()
        let output = YOLOGraphEmitter(builder: writer).classifier(model, input: "images", imageSize: preprocessor.size)
        let size = preprocessor.size
        let onnxData = writer.model(
            input: "images", inputShape: [1, 3, size, size], output: output, outputName: "output0",
            outputShape: [1, model.numClasses],
            metadata: yoloExportMetadata(names: classLabels, imageSize: size, task: "classify", scale: scale))
        try SecurityScopedFileAccess.writeData(onnxData, to: url)
    }
}
#endif // canImport(MLX)
