// SPDX-License-Identifier: Apache-2.0
// Follows the YOLOX network (Megvii), Apache-2.0: yolox/models/{network_blocks,darknet,yolo_pafpn,yolo_head}.py
// and the inference box decoding in yolo_head.py (decode_outputs).
// https://github.com/Megvii-BaseDetection/YOLOX/tree/6ddff4824372906469a7fae2dc3206c7aa4bbaee
// Copyright (c) Megvii Inc. All rights reserved.
// Changed for SwiftSci: written in Swift as a Core ML (NeuralNetwork) and ONNX writer for YOLOXModel;
// BatchNorm is folded into the convolutions. See NOTICE and LICENSE-APACHE-2.0.

#if canImport(MLX)
import Foundation
import SwiftDataFrame
import MLX
import MLXNN
import SwiftML
#if canImport(CoreML)
import CoreML
#endif

/// How an exported Core ML model takes its input.
public enum YOLOXCoreMLInput: Sendable, Equatable {
    /// A BGR image (`CVPixelBuffer` or `CGImage` through Vision) of the export size, with pixel
    /// values 0–255 as YOLOX expects. Letterbox the image to that size first.
    case image
    /// A `Float32` multi-array `[1, 3, height, width]`: BGR channels, values 0–255.
    case multiArray
}

extension YOLOXModel {

    /// Exports the network to an ONNX model (IR 8, opset 13).
    ///
    /// The model takes `images`, `Float32 [1, 3, height, width]` with BGR values 0–255 (letterbox
    /// with ``Letterbox`` first, as ``YOLOXDetector`` does), and returns `output`,
    /// `[1, anchors, 5 + classes]`. With `decode`, boxes are `(cx, cy, w, h)` in input pixels, as
    /// ``callAsFunction(_:)`` returns them; without it, the rows hold the offsets of
    /// ``rawOutputs(_:)``, as YOLOX's own `export_onnx.py` writes by default. Objectness and class
    /// scores are after the sigmoid either way. Non-maximum suppression is not part of the model.
    ///
    /// BatchNorm is folded into the convolutions, so the file holds inference weights only.
    /// - Parameters:
    ///   - url: Destination `.onnx` file.
    ///   - inputWidth: Input width in pixels, a multiple of 32.
    ///   - inputHeight: Input height in pixels, a multiple of 32.
    ///   - decode: Whether the model decodes boxes to input pixels (default `true`).
    /// - Throws: `VisionError.invalidInput` for a size that is not a positive multiple of 32, or a
    ///   file-system error.
    public func exportONNX(to url: URL, inputWidth: Int, inputHeight: Int, decode: Bool = true) throws {
        let graph = try YOLOXExportGraph(model: self, width: inputWidth, height: inputHeight, decode: decode)
        try SecurityScopedFileAccess.writeData(YOLOXONNXWriter.write(graph), to: url, options: .atomic)
    }

    /// Exports the network to a Core ML model (`.mlmodel`, NeuralNetwork, specification version 4).
    ///
    /// The model returns `output`, `[1, anchors, 5 + classes]`, laid out as in
    /// ``exportONNX(to:inputWidth:inputHeight:decode:)``; non-maximum suppression is not part of the
    /// model. Compile it with `MLModel.compileModel(at:)` or add it to an Xcode project.
    /// - Parameters:
    ///   - url: Destination `.mlmodel` file.
    ///   - inputWidth: Input width in pixels, a multiple of 32.
    ///   - inputHeight: Input height in pixels, a multiple of 32.
    ///   - input: An image (default) or a multi-array input named `images`.
    ///   - decode: Whether the model decodes boxes to input pixels (default `true`).
    ///   - classNames: Class names stored in the model's metadata under `classes`, one per line.
    /// - Throws: `VisionError.invalidInput` for a size that is not a positive multiple of 32, or a
    ///   file-system error.
    public func exportCoreML(to url: URL, inputWidth: Int, inputHeight: Int,
                             input: YOLOXCoreMLInput = .image, decode: Bool = true,
                             classNames: [String]? = nil) throws {
        let graph = try YOLOXExportGraph(model: self, width: inputWidth, height: inputHeight, decode: decode)
        let data = try YOLOXCoreMLWriter.write(graph, input: input, classNames: classNames)
        try SecurityScopedFileAccess.writeData(data, to: url, options: .atomic)
    }
}

extension YOLOXDetector {

    /// Exports the detector's network to ONNX at the detector's input size, with decoded boxes.
    ///
    /// See ``YOLOXModel/exportONNX(to:inputWidth:inputHeight:decode:)``. Apply the detector's
    /// thresholds and NMS to the output yourself.
    /// - Parameter url: Destination `.onnx` file.
    /// - Throws: A file-system error.
    public func exportONNX(to url: URL) throws {
        try model.exportONNX(to: url, inputWidth: inputWidth, inputHeight: inputHeight)
    }

    /// Exports the detector's network to Core ML at the detector's input size, with decoded boxes
    /// and the detector's class names in the metadata.
    ///
    /// See ``YOLOXModel/exportCoreML(to:inputWidth:inputHeight:input:decode:classNames:)``.
    /// For `.mlpackage` or one-step compiled `.mlmodelc` deployment, use
    /// ``writeMLPackage(to:input:author:description:)`` or
    /// ``exportCompiledCoreML(to:input:author:description:)``.
    /// - Parameters:
    ///   - url: Destination `.mlmodel` file.
    ///   - input: An image (default) or a multi-array input.
    /// - Throws: A file-system error.
    public func exportCoreML(to url: URL, input: YOLOXCoreMLInput = .image) throws {
        try model.exportCoreML(to: url, inputWidth: inputWidth, inputHeight: inputHeight,
                               input: input, classNames: classNames)
    }

    /// Exports the detector's network into a Core ML `.mlpackage` bundle at the detector's input size.
    ///
    /// - Parameters:
    ///   - url: Destination `.mlpackage` directory URL.
    ///   - input: An image (default) or a multi-array input.
    ///   - author: Model author metadata string. Defaults to `"SwiftSci"`.
    ///   - description: Model summary description string. Defaults to `"YOLOX object detector exported by SwiftSci"`.
    /// - Throws: ``VisionError/invalidInput(_:)`` if input dimensions are invalid, or
    ///   ``SwiftMLError/exportFailed(_:)`` on packaging failure.
    public func writeMLPackage(
        to url: URL,
        input: YOLOXCoreMLInput = .image,
        author: String = "SwiftSci",
        description: String = "YOLOX object detector exported by SwiftSci"
    ) throws {
        let graph = try YOLOXExportGraph(model: model, width: inputWidth, height: inputHeight, decode: true)
        let data = YOLOXCoreMLWriter.write(graph, input: input, classNames: classNames)
        try CoreMLExporter.writeMLPackage(modelData: data, to: url, author: author, description: description)
    }

    #if canImport(CoreML)
    /// Exports and compiles the detector's network on-device into a Core ML `.mlmodelc` bundle.
    ///
    /// Packages the `.mlmodel` into a temporary `.mlpackage`, compiles it via `MLModel.compileModel(at:)`,
    /// and writes the compiled `.mlmodelc` bundle to `destinationURL` using security-scoped write access.
    ///
    /// - Parameters:
    ///   - destinationURL: Destination `.mlmodelc` directory URL.
    ///   - input: An image (default) or a multi-array input.
    ///   - author: Model author metadata string. Defaults to `"SwiftSci"`.
    ///   - description: Model summary description string. Defaults to `"YOLOX object detector exported by SwiftSci"`.
    /// - Throws: ``VisionError/invalidInput(_:)`` if input dimensions are invalid, or
    ///   ``SwiftMLError/exportFailed(_:)`` on compilation or I/O failure.
    /// - Returns: `destinationURL` pointing to the compiled `.mlmodelc` bundle.
    @discardableResult
    public func exportCompiledCoreML(
        to destinationURL: URL,
        input: YOLOXCoreMLInput = .image,
        author: String = "SwiftSci",
        description: String = "YOLOX object detector exported by SwiftSci"
    ) async throws -> URL {
        let graph = try YOLOXExportGraph(model: model, width: inputWidth, height: inputHeight, decode: true)
        let data = YOLOXCoreMLWriter.write(graph, input: input, classNames: classNames)
        return try await CoreMLExporter.exportCompiledCoreML(
            modelData: data,
            to: destinationURL,
            author: author,
            description: description
        )
    }
    #endif
}

// MARK: - Graph

/// The YOLOX network as a list of inference operations in NCHW layout, shared by both writers.
struct YOLOXExportGraph {
    enum Op {
        /// Convolution with symmetric padding `kernel / 2`; `weight` is `[out, in / groups, k, k]`.
        case conv(input: String, output: String, weight: [Float], bias: [Float], outChannels: Int,
                  kernelChannels: Int, kernel: Int, stride: Int, groups: Int)
        case sigmoid(input: String, output: String)
        case relu(input: String, output: String)
        case leakyRelu(input: String, output: String, alpha: Float)
        case multiply(String, String, output: String)
        case add(String, String, output: String)
        /// Stride-1 max pooling that keeps the size (padding `kernel / 2`, padded values ignored).
        case maxPool(input: String, output: String, kernel: Int)
        case concatChannels([String], output: String)
        case upsample2x(input: String, output: String)
        /// `x[:, :, offset::2]` on height (`axis` 2) or width (`axis` 3), whose size is `length`.
        case everyOther(input: String, output: String, axis: Int, offset: Int, length: Int)
        /// `[1, channels, h, w]` → `[1, channels, h · w]`.
        case flattenSpatial(input: String, output: String, channels: Int, count: Int)
        /// Concatenates `[1, channels, n]` tensors along the anchors.
        case concatAnchors([String], output: String)
        /// YOLOX's `decode_outputs` on `[1, channels, anchors]`: `xy = (xy + grid) · stride`,
        /// `wh = exp(wh) · stride`; `grid` is `[2, anchors]`, `strides` is `[anchors]`.
        case decode(input: String, output: String, grid: [Float], strides: [Float], channels: Int, anchors: Int)
        /// `[1, channels, anchors]` → `[1, anchors, channels]`.
        case anchorsFirst(input: String, output: String)
    }

    static let inputName = "images"
    static let outputName = "output"

    let width: Int
    let height: Int
    let numClasses: Int
    private(set) var ops: [Op] = []
    private var counter = 0

    var anchors: Int { YOLOXConfiguration.strides.reduce(0) { $0 + (width / $1) * (height / $1) } }
    var channels: Int { 5 + numClasses }

    init(model: YOLOXModel, width: Int, height: Int, decode: Bool) throws {
        guard width > 0, height > 0, width % 32 == 0, height % 32 == 0 else {
            throw VisionError.invalidInput("YOLOX export needs a width and height that are positive multiples of 32, got \(width)x\(height)")
        }
        self.width = width
        self.height = height
        numClasses = model.configuration.numClasses
        build(model, decode: decode)
    }

    private mutating func name(_ prefix: String) -> String {
        counter += 1
        return "\(prefix)_\(counter)"
    }

    private mutating func build(_ model: YOLOXModel, decode: Bool) {
        let fpn = model.backbone
        let dark = fpn.backbone
        func run(_ layers: [YOLOXLayer], _ x: String) -> String {
            layers.reduce(x) { layer($1, $0) }
        }
        let d2 = run(dark.dark2, layer(dark.stem, Self.inputName))
        let x2 = run(dark.dark3, d2)
        let x1 = run(dark.dark4, x2)
        let x0 = run(dark.dark5, x1)

        let fpnOut0 = layer(fpn.lateralConv0, x0)
        let fOut0 = layer(fpn.c3P4, concat([upsample(fpnOut0), x1]))
        let fpnOut1 = layer(fpn.reduceConv1, fOut0)
        let panOut2 = layer(fpn.c3P3, concat([upsample(fpnOut1), x2]))
        let panOut1 = layer(fpn.c3N3, concat([layer(fpn.buConv2, panOut2), fpnOut1]))
        let panOut0 = layer(fpn.c3N4, concat([layer(fpn.buConv1, panOut1), fpnOut0]))

        let head = model.head
        var levels: [String] = []
        var grid: [Float] = []
        var strides: [Float] = []
        var gridY: [Float] = []
        for (k, feature) in [panOut2, panOut1, panOut0].enumerated() {
            let stride = head.strides[k]
            let (h, w) = (height / stride, width / stride)
            let x = layer(head.stems[k], feature)
            let clsFeature = head.clsConvs[k].reduce(x) { layer($1, $0) }
            let regFeature = head.regConvs[k].reduce(x) { layer($1, $0) }
            let reg = plainConv(head.regPreds[k], regFeature)
            let obj = sigmoid(plainConv(head.objPreds[k], regFeature))
            let cls = sigmoid(plainConv(head.clsPreds[k], clsFeature))
            let level = name("level")
            ops.append(.flattenSpatial(input: concat([reg, obj, cls]), output: level,
                                       channels: channels, count: h * w))
            levels.append(level)
            for row in 0..<h {
                for column in 0..<w {
                    grid.append(Float(column))
                    gridY.append(Float(row))
                    strides.append(Float(stride))
                }
            }
        }
        var output = name("anchors")
        ops.append(.concatAnchors(levels, output: output))
        if decode {
            let decoded = name("decoded")
            ops.append(.decode(input: output, output: decoded, grid: grid + gridY, strides: strides,
                               channels: channels, anchors: anchors))
            output = decoded
        }
        ops.append(.anchorsFirst(input: output, output: Self.outputName))
    }

    // MARK: Layers

    private mutating func layer(_ layer: YOLOXLayer, _ x: String) -> String {
        switch layer {
        case let l as BaseConv:
            return baseConv(l, x)
        case let l as DWConv:
            return baseConv(l.pconv, baseConv(l.dconv, x))
        case let l as Bottleneck:
            let y = self.layer(l.conv2, baseConv(l.conv1, x))
            guard l.useAdd else { return y }
            let sum = name("add")
            ops.append(.add(y, x, output: sum))
            return sum
        case let l as CSPLayer:
            var x1 = baseConv(l.conv1, x)
            let x2 = baseConv(l.conv2, x)
            for bottleneck in l.m { x1 = self.layer(bottleneck, x1) }
            return baseConv(l.conv3, concat([x1, x2]))
        case let l as SPPBottleneck:
            let y = baseConv(l.conv1, x)
            let pooled = l.kernelSizes.map { kernel -> String in
                let out = name("pool")
                ops.append(.maxPool(input: y, output: out, kernel: kernel))
                return out
            }
            return baseConv(l.conv2, concat([y] + pooled))
        case let l as Focus:
            // The order matches YOLOX: top-left, bottom-left, top-right, bottom-right.
            func pick(_ row: Int, _ column: Int) -> String {
                let rows = name("rows")
                ops.append(.everyOther(input: x, output: rows, axis: 2, offset: row, length: height))
                let picked = name("focus")
                ops.append(.everyOther(input: rows, output: picked, axis: 3, offset: column, length: width))
                return picked
            }
            return baseConv(l.conv, concat([pick(0, 0), pick(1, 0), pick(0, 1), pick(1, 1)]))
        default:
            preconditionFailure("YOLOX export: unexpected layer \(type(of: layer))")
        }
    }

    /// `BaseConv` with its BatchNorm folded into the convolution, then the activation.
    private mutating func baseConv(_ l: BaseConv, _ x: String) -> String {
        let (weight, outChannels, kernelChannels) = Self.ochw(l.conv.weight)
        let gamma = l.bn.weight.asArray(Float.self)
        let beta = l.bn.bias.asArray(Float.self)
        let mean = l.bn.runningMean.asArray(Float.self)
        let variance = l.bn.runningVar.asArray(Float.self)
        let convBias = l.conv.bias?.asArray(Float.self) ?? [Float](repeating: 0, count: outChannels)
        let perChannel = weight.count / outChannels
        var folded = weight
        var bias = [Float](repeating: 0, count: outChannels)
        for o in 0..<outChannels {
            let scale = gamma[o] / (variance[o] + l.bn.eps).squareRoot()
            for i in 0..<perChannel { folded[o * perChannel + i] *= scale }
            bias[o] = beta[o] + (convBias[o] - mean[o]) * scale
        }
        let conv = name("conv")
        ops.append(.conv(input: x, output: conv, weight: folded, bias: bias, outChannels: outChannels,
                         kernelChannels: kernelChannels, kernel: l.kernelSize, stride: l.stride, groups: l.groups))
        switch l.activation {
        case .silu:
            let gate = sigmoid(conv)
            let out = name("silu")
            ops.append(.multiply(conv, gate, output: out))
            return out
        case .relu:
            let out = name("relu")
            ops.append(.relu(input: conv, output: out))
            return out
        case .leakyRelu:
            let out = name("leaky")
            ops.append(.leakyRelu(input: conv, output: out, alpha: 0.1))
            return out
        }
    }

    /// A 1x1 prediction convolution with its own bias and no BatchNorm.
    private mutating func plainConv(_ conv: Conv2d, _ x: String) -> String {
        let (weight, outChannels, kernelChannels) = Self.ochw(conv.weight)
        let bias = conv.bias?.asArray(Float.self) ?? [Float](repeating: 0, count: outChannels)
        let out = name("pred")
        ops.append(.conv(input: x, output: out, weight: weight, bias: bias, outChannels: outChannels,
                         kernelChannels: kernelChannels, kernel: conv.weight.dim(1), stride: 1, groups: 1))
        return out
    }

    private mutating func sigmoid(_ x: String) -> String {
        let out = name("sigmoid")
        ops.append(.sigmoid(input: x, output: out))
        return out
    }

    private mutating func concat(_ inputs: [String]) -> String {
        let out = name("concat")
        ops.append(.concatChannels(inputs, output: out))
        return out
    }

    private mutating func upsample(_ x: String) -> String {
        let out = name("upsample")
        ops.append(.upsample2x(input: x, output: out))
        return out
    }

    /// MLX kernels are `[out, kh, kw, in / groups]`; Core ML and ONNX use `[out, in / groups, kh, kw]`.
    private static func ochw(_ weight: MLXArray) -> (values: [Float], outChannels: Int, kernelChannels: Int) {
        let values = weight.transposed(0, 3, 1, 2).asType(.float32).asArray(Float.self)
        return (values, weight.dim(0), weight.dim(3))
    }
}

// MARK: - ONNX

/// Writes a ``YOLOXExportGraph`` as an ONNX `ModelProto` (IR version 8, opset 13).
enum YOLOXONNXWriter {
    private enum DataType: UInt64 { case float = 1, int64 = 7 }

    static func write(_ graph: YOLOXExportGraph) -> Data {
        var nodes: [Data] = []
        var initializers: [Data] = []
        var constantCount = 0
        func constant(_ prefix: String, floats: [Float], dims: [Int]) -> String {
            constantCount += 1
            let name = "\(prefix)_c\(constantCount)"
            initializers.append(tensor(name: name, dims: dims, floats: floats))
            return name
        }
        func constant(_ prefix: String, ints: [Int], dims: [Int]) -> String {
            constantCount += 1
            let name = "\(prefix)_c\(constantCount)"
            initializers.append(tensor(name: name, dims: dims, ints: ints))
            return name
        }
        func node(_ op: String, _ inputs: [String], _ outputs: [String], _ attributes: [Data] = []) {
            var w = ProtobufWriter()
            for i in inputs { w.writeStringField(fieldNumber: 1, value: i) }
            for o in outputs { w.writeStringField(fieldNumber: 2, value: o) }
            w.writeStringField(fieldNumber: 3, value: outputs[0])
            w.writeStringField(fieldNumber: 4, value: op)
            for a in attributes { w.writeBytesField(fieldNumber: 5, bytes: a) }
            nodes.append(w.data)
        }

        for op in graph.ops {
            switch op {
            case let .conv(input, output, weight, bias, outChannels, kernelChannels, kernel, stride, groups):
                let w = constant(output + "_w", floats: weight, dims: [outChannels, kernelChannels, kernel, kernel])
                let b = constant(output + "_b", floats: bias, dims: [outChannels])
                let pad = kernel / 2
                node("Conv", [input, w, b], [output], [
                    ints("kernel_shape", [kernel, kernel]), ints("strides", [stride, stride]),
                    ints("pads", [pad, pad, pad, pad]), int("group", groups),
                ])
            case let .sigmoid(input, output):
                node("Sigmoid", [input], [output])
            case let .relu(input, output):
                node("Relu", [input], [output])
            case let .leakyRelu(input, output, alpha):
                node("LeakyRelu", [input], [output], [float("alpha", alpha)])
            case let .multiply(a, b, output):
                node("Mul", [a, b], [output])
            case let .add(a, b, output):
                node("Add", [a, b], [output])
            case let .maxPool(input, output, kernel):
                let pad = kernel / 2
                node("MaxPool", [input], [output], [
                    ints("kernel_shape", [kernel, kernel]), ints("strides", [1, 1]),
                    ints("pads", [pad, pad, pad, pad]),
                ])
            case let .concatChannels(inputs, output):
                node("Concat", inputs, [output], [int("axis", 1)])
            case let .upsample2x(input, output):
                let scales = constant(output + "_scales", floats: [1, 1, 2, 2], dims: [4])
                node("Resize", [input, "", scales], [output], [
                    string("mode", "nearest"), string("coordinate_transformation_mode", "asymmetric"),
                    string("nearest_mode", "floor"),
                ])
            case let .everyOther(input, output, axis, offset, length):
                node("Slice", [
                    input,
                    constant(output + "_starts", ints: [offset], dims: [1]),
                    constant(output + "_ends", ints: [length], dims: [1]),
                    constant(output + "_axes", ints: [axis], dims: [1]),
                    constant(output + "_steps", ints: [2], dims: [1]),
                ], [output])
            case let .flattenSpatial(input, output, channels, count):
                node("Reshape", [input, constant(output + "_shape", ints: [1, channels, count], dims: [3])], [output])
            case let .concatAnchors(inputs, output):
                node("Concat", inputs, [output], [int("axis", 2)])
            case let .decode(input, output, grid, strides, channels, anchors):
                func slice(_ from: Int, _ to: Int) -> String {
                    let out = "\(output)_\(from)_\(to)"
                    node("Slice", [
                        input,
                        constant(out + "_starts", ints: [from], dims: [1]),
                        constant(out + "_ends", ints: [to], dims: [1]),
                        constant(out + "_axes", ints: [1], dims: [1]),
                    ], [out])
                    return out
                }
                let gridName = constant(output + "_grid", floats: grid, dims: [1, 2, anchors])
                let strideName = constant(output + "_stride", floats: strides, dims: [1, 1, anchors])
                let xy = slice(0, 2), wh = slice(2, 4), rest = slice(4, channels)
                node("Add", [xy, gridName], [output + "_xyg"])
                node("Mul", [output + "_xyg", strideName], [output + "_xy"])
                node("Exp", [wh], [output + "_whe"])
                node("Mul", [output + "_whe", strideName], [output + "_wh"])
                node("Concat", [output + "_xy", output + "_wh", rest], [output], [int("axis", 1)])
            case let .anchorsFirst(input, output):
                node("Transpose", [input], [output], [ints("perm", [0, 2, 1])])
            }
        }

        var g = ProtobufWriter()
        for n in nodes { g.writeBytesField(fieldNumber: 1, bytes: n) }
        g.writeStringField(fieldNumber: 2, value: "yolox")
        for t in initializers { g.writeBytesField(fieldNumber: 5, bytes: t) }
        g.writeBytesField(fieldNumber: 11, bytes: valueInfo(YOLOXExportGraph.inputName,
                                                            [1, 3, graph.height, graph.width]))
        g.writeBytesField(fieldNumber: 12, bytes: valueInfo(YOLOXExportGraph.outputName,
                                                            [1, graph.anchors, graph.channels]))

        var opset = ProtobufWriter()
        opset.writeStringField(fieldNumber: 1, value: "")
        opset.writeVarintField(fieldNumber: 2, value: 13)

        var model = ProtobufWriter()
        model.writeVarintField(fieldNumber: 1, value: 8)                 // ir_version
        model.writeStringField(fieldNumber: 2, value: "SwiftSci")        // producer_name
        model.writeBytesField(fieldNumber: 7, bytes: g.data)             // graph
        model.writeBytesField(fieldNumber: 8, bytes: opset.data)         // opset_import
        return model.data
    }

    private static func tensor(name: String, dims: [Int], floats: [Float]) -> Data {
        var w = ProtobufWriter()
        w.writePackedVarintsField(fieldNumber: 1, values: dims.map { UInt64($0) })
        w.writeVarintField(fieldNumber: 2, value: DataType.float.rawValue)
        w.writeStringField(fieldNumber: 8, value: name)
        w.writeBytesField(fieldNumber: 9, bytes: floats.withUnsafeBytes { Data($0) })   // raw_data, little-endian
        return w.data
    }

    private static func tensor(name: String, dims: [Int], ints: [Int]) -> Data {
        var w = ProtobufWriter()
        w.writePackedVarintsField(fieldNumber: 1, values: dims.map { UInt64($0) })
        w.writeVarintField(fieldNumber: 2, value: DataType.int64.rawValue)
        w.writeStringField(fieldNumber: 8, value: name)
        let values = ints.map { Int64($0) }
        w.writeBytesField(fieldNumber: 9, bytes: values.withUnsafeBytes { Data($0) })
        return w.data
    }

    private static func valueInfo(_ name: String, _ shape: [Int]) -> Data {
        var shapeProto = ProtobufWriter()
        for d in shape {
            var dim = ProtobufWriter()
            dim.writeVarintField(fieldNumber: 1, value: UInt64(d))
            shapeProto.writeBytesField(fieldNumber: 1, bytes: dim.data)
        }
        var tensorType = ProtobufWriter()
        tensorType.writeVarintField(fieldNumber: 1, value: DataType.float.rawValue)
        tensorType.writeBytesField(fieldNumber: 2, bytes: shapeProto.data)
        var type = ProtobufWriter()
        type.writeBytesField(fieldNumber: 1, bytes: tensorType.data)
        var info = ProtobufWriter()
        info.writeStringField(fieldNumber: 1, value: name)
        info.writeBytesField(fieldNumber: 2, bytes: type.data)
        return info.data
    }

    // AttributeProto: name 1, f 2, i 3, s 4, ints 8, type 20 (FLOAT 1, INT 2, STRING 3, INTS 7).
    private static func int(_ name: String, _ value: Int) -> Data {
        var w = ProtobufWriter()
        w.writeStringField(fieldNumber: 1, value: name)
        w.writeVarintField(fieldNumber: 3, value: UInt64(bitPattern: Int64(value)))
        w.writeVarintField(fieldNumber: 20, value: 2)
        return w.data
    }

    private static func ints(_ name: String, _ values: [Int]) -> Data {
        var w = ProtobufWriter()
        w.writeStringField(fieldNumber: 1, value: name)
        w.writePackedVarintsField(fieldNumber: 8, values: values.map { UInt64(bitPattern: Int64($0)) })
        w.writeVarintField(fieldNumber: 20, value: 7)
        return w.data
    }

    private static func float(_ name: String, _ value: Float) -> Data {
        var w = ProtobufWriter()
        w.writeStringField(fieldNumber: 1, value: name)
        w.writeFloatField(fieldNumber: 2, value: value)
        w.writeVarintField(fieldNumber: 20, value: 1)
        return w.data
    }

    private static func string(_ name: String, _ value: String) -> Data {
        var w = ProtobufWriter()
        w.writeStringField(fieldNumber: 1, value: name)
        w.writeStringField(fieldNumber: 4, value: value)
        w.writeVarintField(fieldNumber: 20, value: 3)
        return w.data
    }
}

// MARK: - Core ML

/// Writes a ``YOLOXExportGraph`` as a Core ML `Model` with a `NeuralNetwork` (specification version 4).
enum YOLOXCoreMLWriter {
    static func write(_ graph: YOLOXExportGraph, input: YOLOXCoreMLInput, classNames: [String]?) -> Data {
        var layers: [Data] = []
        func layer(_ name: String, _ inputs: [String], _ outputs: [String], field: Int, params: Data) {
            var w = ProtobufWriter()
            w.writeStringField(fieldNumber: 1, value: name)
            for i in inputs { w.writeStringField(fieldNumber: 2, value: i) }
            for o in outputs { w.writeStringField(fieldNumber: 3, value: o) }
            w.writeBytesField(fieldNumber: field, bytes: params)
            layers.append(w.data)
        }
        func activation(_ field: Int, _ inner: Data = Data()) -> Data {
            var w = ProtobufWriter()
            w.writeBytesField(fieldNumber: field, bytes: inner)
            return w.data
        }

        for op in graph.ops {
            switch op {
            case let .conv(input, output, weight, bias, outChannels, kernelChannels, kernel, stride, groups):
                let pad = kernel / 2
                var edge = ProtobufWriter()
                edge.writeVarintField(fieldNumber: 1, value: UInt64(pad))
                edge.writeVarintField(fieldNumber: 2, value: UInt64(pad))
                var border = ProtobufWriter()
                border.writeBytesField(fieldNumber: 10, bytes: edge.data)   // height
                border.writeBytesField(fieldNumber: 10, bytes: edge.data)   // width
                var valid = ProtobufWriter()
                valid.writeBytesField(fieldNumber: 1, bytes: border.data)
                var p = ProtobufWriter()
                p.writeVarintField(fieldNumber: 1, value: UInt64(outChannels))
                p.writeVarintField(fieldNumber: 2, value: UInt64(kernelChannels))
                p.writeVarintField(fieldNumber: 10, value: UInt64(groups))
                p.writePackedVarintsField(fieldNumber: 20, values: [UInt64(kernel), UInt64(kernel)])
                p.writePackedVarintsField(fieldNumber: 30, values: [UInt64(stride), UInt64(stride)])
                p.writePackedVarintsField(fieldNumber: 40, values: [1, 1])
                p.writeBytesField(fieldNumber: 50, bytes: valid.data)
                p.writeVarintField(fieldNumber: 70, value: 1)               // hasBias
                p.writeBytesField(fieldNumber: 90, bytes: floats(weight))
                p.writeBytesField(fieldNumber: 91, bytes: floats(bias))
                layer(output, [input], [output], field: 100, params: p.data)
            case let .sigmoid(input, output):
                layer(output, [input], [output], field: 130, params: activation(40))
            case let .relu(input, output):
                layer(output, [input], [output], field: 130, params: activation(10))
            case let .leakyRelu(input, output, alpha):
                var a = ProtobufWriter()
                a.writeFloatField(fieldNumber: 1, value: alpha)
                layer(output, [input], [output], field: 130, params: activation(15, a.data))
            case let .multiply(a, b, output):
                layer(output, [a, b], [output], field: 231, params: Data())
            case let .add(a, b, output):
                layer(output, [a, b], [output], field: 230, params: Data())
            case let .maxPool(input, output, kernel):
                var p = ProtobufWriter()
                p.writeVarintField(fieldNumber: 1, value: 0)                // MAX
                p.writePackedVarintsField(fieldNumber: 10, values: [UInt64(kernel), UInt64(kernel)])
                p.writePackedVarintsField(fieldNumber: 20, values: [1, 1])
                p.writeBytesField(fieldNumber: 31, bytes: Data())           // same padding
                layer(output, [input], [output], field: 120, params: p.data)
            case let .concatChannels(inputs, output):
                layer(output, inputs, [output], field: 320, params: Data())
            case let .upsample2x(input, output):
                var p = ProtobufWriter()
                p.writePackedVarintsField(fieldNumber: 1, values: [2, 2])
                p.writeVarintField(fieldNumber: 5, value: 0)                // nearest neighbour
                layer(output, [input], [output], field: 210, params: p.data)
            case let .everyOther(input, output, axis, offset, length):
                var p = ProtobufWriter()
                p.writeVarintField(fieldNumber: 1, value: UInt64(offset))
                p.writeVarintField(fieldNumber: 2, value: UInt64(length))
                p.writeVarintField(fieldNumber: 3, value: 2)
                p.writeVarintField(fieldNumber: 4, value: axis == 2 ? 1 : 2) // HEIGHT_AXIS / WIDTH_AXIS
                layer(output, [input], [output], field: 350, params: p.data)
            case let .flattenSpatial(input, output, channels, count):
                var p = ProtobufWriter()
                p.writePackedVarintsField(fieldNumber: 1, values: [1, UInt64(channels), UInt64(count)])
                layer(output, [input], [output], field: 1140, params: p.data)
            case let .concatAnchors(inputs, output):
                var p = ProtobufWriter()
                p.writeVarintField(fieldNumber: 1, value: 2)
                layer(output, inputs, [output], field: 980, params: p.data)
            case let .decode(input, output, grid, strides, channels, anchors):
                func slice(_ from: Int, _ to: Int) -> String {
                    let out = "\(output)_\(from)_\(to)"
                    var p = ProtobufWriter()
                    p.writePackedVarintsField(fieldNumber: 1, values: [0, UInt64(from), 0])
                    p.writePackedVarintsField(fieldNumber: 2, values: [0, 0, 0])
                    p.writePackedVarintsField(fieldNumber: 3, values: [1, UInt64(to), UInt64(anchors)])
                    p.writePackedVarintsField(fieldNumber: 4, values: [0, 0, 0])
                    p.writePackedVarintsField(fieldNumber: 5, values: [1, 1, 1])
                    layer(out, [input], [out], field: 995, params: p.data)
                    return out
                }
                func constant(_ name: String, _ values: [Float], _ shape: [Int]) -> String {
                    var p = ProtobufWriter()
                    p.writePackedVarintsField(fieldNumber: 1, values: shape.map { UInt64($0) })
                    p.writeBytesField(fieldNumber: 2, bytes: floats(values))
                    layer(name, [], [name], field: 1070, params: p.data)
                    return name
                }
                let gridName = constant(output + "_grid", grid, [1, 2, anchors])
                let strideName = constant(output + "_stride", strides, [1, 1, anchors])
                let xy = slice(0, 2), wh = slice(2, 4), rest = slice(4, channels)
                layer(output + "_xyg", [xy, gridName], [output + "_xyg"], field: 880, params: Data())
                layer(output + "_xy", [output + "_xyg", strideName], [output + "_xy"], field: 900, params: Data())
                var exp = ProtobufWriter()
                exp.writeVarintField(fieldNumber: 1, value: 4)              // EXP
                layer(output + "_whe", [wh], [output + "_whe"], field: 220, params: exp.data)
                layer(output + "_wh", [output + "_whe", strideName], [output + "_wh"], field: 900, params: Data())
                var p = ProtobufWriter()
                p.writeVarintField(fieldNumber: 1, value: 1)
                layer(output, [output + "_xy", output + "_wh", rest], [output], field: 980, params: p.data)
            case let .anchorsFirst(input, output):
                var p = ProtobufWriter()
                p.writePackedVarintsField(fieldNumber: 1, values: [0, 2, 1])
                layer(output, [input], [output], field: 985, params: p.data)
            }
        }

        var network = ProtobufWriter()
        for l in layers { network.writeBytesField(fieldNumber: 1, bytes: l) }
        network.writeVarintField(fieldNumber: 5, value: 1)                  // EXACT_ARRAY_MAPPING
        network.writeVarintField(fieldNumber: 6, value: 1)                  // RANK4_IMAGE_MAPPING

        var description = ProtobufWriter()
        description.writeBytesField(fieldNumber: 1, bytes: inputFeature(graph, input))
        description.writeBytesField(fieldNumber: 10, bytes: arrayFeature(
            YOLOXExportGraph.outputName, [1, graph.anchors, graph.channels],
            note: "[1, anchors, 5 + classes]: box, objectness, class scores"))
        description.writeBytesField(fieldNumber: 100, bytes: metadata(classNames))

        var model = ProtobufWriter()
        model.writeVarintField(fieldNumber: 1, value: 4)                    // specificationVersion
        model.writeBytesField(fieldNumber: 2, bytes: description.data)
        model.writeBytesField(fieldNumber: 500, bytes: network.data)        // neuralNetwork
        return model.data
    }

    private static func floats(_ values: [Float]) -> Data {
        var w = ProtobufWriter()
        w.writePackedFloatsField(fieldNumber: 1, values: values)            // WeightParams.floatValue
        return w.data
    }

    private static func inputFeature(_ graph: YOLOXExportGraph, _ input: YOLOXCoreMLInput) -> Data {
        switch input {
        case .multiArray:
            return arrayFeature(YOLOXExportGraph.inputName, [1, 3, graph.height, graph.width],
                                note: "BGR, 0–255, letterboxed to the export size")
        case .image:
            var image = ProtobufWriter()
            image.writeVarintField(fieldNumber: 1, value: UInt64(graph.width))
            image.writeVarintField(fieldNumber: 2, value: UInt64(graph.height))
            image.writeVarintField(fieldNumber: 3, value: 30)               // BGR
            var type = ProtobufWriter()
            type.writeBytesField(fieldNumber: 4, bytes: image.data)
            return feature(YOLOXExportGraph.inputName, note: "Letterboxed image of the export size",
                           type: type.data)
        }
    }

    private static func arrayFeature(_ name: String, _ shape: [Int], note: String) -> Data {
        var array = ProtobufWriter()
        array.writePackedVarintsField(fieldNumber: 1, values: shape.map { UInt64($0) })
        array.writeVarintField(fieldNumber: 2, value: 65568)               // FLOAT32
        var type = ProtobufWriter()
        type.writeBytesField(fieldNumber: 5, bytes: array.data)
        return feature(name, note: note, type: type.data)
    }

    private static func feature(_ name: String, note: String, type: Data) -> Data {
        var w = ProtobufWriter()
        w.writeStringField(fieldNumber: 1, value: name)
        w.writeStringField(fieldNumber: 2, value: note)
        w.writeBytesField(fieldNumber: 3, bytes: type)
        return w.data
    }

    private static func metadata(_ classNames: [String]?) -> Data {
        var w = ProtobufWriter()
        w.writeStringField(fieldNumber: 1, value: "YOLOX object detector exported by SwiftSci")
        w.writeStringField(fieldNumber: 3, value: "SwiftSci; YOLOX by Megvii")
        w.writeStringField(fieldNumber: 4, value: "Apache-2.0 (YOLOX, Megvii)")
        if let classNames {
            var entry = ProtobufWriter()
            entry.writeStringField(fieldNumber: 1, value: "classes")
            entry.writeStringField(fieldNumber: 2, value: classNames.joined(separator: "\n"))
            w.writeBytesField(fieldNumber: 100, bytes: entry.data)
        }
        return w.data
    }
}
#endif
