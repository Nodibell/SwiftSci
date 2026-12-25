// SPDX-License-Identifier: AGPL-3.0-only
// Part of SwiftSci's YOLO implementation: a Swift/MLX port of Ultralytics YOLO
// (https://github.com/ultralytics/ultralytics, Copyright Ultralytics, AGPL-3.0).
// Unlike the rest of SwiftSci (MIT), this file is licensed under the GNU AGPL-3.0.
// See NOTICE and LICENSE-AGPL-3.0.

// SwiftYOLO runs on MLX; without it the module is empty.
#if canImport(MLX)
import Foundation
import SwiftVision

/// Builds a Core ML `NeuralNetwork` model (specification version 4, iOS 13 / macOS 10.15 and later) for YOLO export.
///
/// Tensors use the rank-4 `[1, C, H, W]` image mapping; the input is an RGB image scaled to `[0, 1]`.
final class CoreMLGraphWriter: YOLOGraphBuilder {
    private var layers: [ProtobufWriter] = []
    private var counter = 0

    private func fresh(_ kind: String) -> String {
        counter += 1
        return "\(kind)_\(counter)"
    }

    /// Appends a layer whose parameters are message `field` built by `params`.
    @discardableResult
    private func layer(_ kind: String, _ inputs: [String], outputs: Int = 1, field: Int,
                       _ params: (inout ProtobufWriter) -> Void = { _ in }) -> [String] {
        let names = (0..<outputs).map { _ in fresh(kind) }
        var w = ProtobufWriter()
        w.string(1, names[0] + "_layer")
        for input in inputs { w.string(2, input) }
        for output in names { w.string(3, output) }
        w.message(field, params)
        layers.append(w)
        return names
    }

    private static func weights(_ w: inout ProtobufWriter, _ field: Int, _ values: [Float]) {
        w.message(field) { p in
            p.bytes(1, values.withUnsafeBufferPointer { Data(buffer: $0) })   // packed repeated float
        }
    }

    private static func padding(_ w: inout ProtobufWriter, field: Int, amountsField: Int, _ pad: Int) {
        w.message(field) { valid in
            valid.message(amountsField) { border in
                for _ in 0..<2 { border.message(10) { e in e.int(1, pad); e.int(2, pad) } }
            }
        }
    }

    func conv(_ input: String, weight: [Float], bias: [Float], outChannels: Int, inChannels: Int, kernel: Int,
              stride: Int, padding pad: Int, groups: Int, name: String) -> String {
        layer("conv", [input], field: 100) { c in
            c.int(1, outChannels)
            c.int(2, inChannels / groups)
            c.int(10, groups)
            c.int(20, kernel); c.int(20, kernel)
            c.int(30, stride); c.int(30, stride)
            c.int(40, 1); c.int(40, 1)
            Self.padding(&c, field: 50, amountsField: 1, pad)
            c.int(70, 1)
            Self.weights(&c, 90, weight)
            Self.weights(&c, 91, bias)
        }[0]
    }
    func sigmoid(_ input: String) -> String { layer("sigmoid", [input], field: 130) { a in a.message(40) { _ in } }[0] }
    func mul(_ a: String, _ b: String) -> String { layer("mul", [a, b], field: 900)[0] }
    func add(_ a: String, _ b: String) -> String { layer("add", [a, b], field: 880)[0] }
    func sub(_ a: String, _ b: String) -> String { layer("sub", [a, b], field: 905)[0] }
    func concat(_ inputs: [String], axis: Int) -> String { layer("concat", inputs, field: 980) { $0.int(1, axis) }[0] }
    func matmul(_ a: String, _ b: String) -> String { layer("matmul", [a, b], field: 1045)[0] }
    func split(_ input: String, axis: Int, sizes: [Int]) -> [String] {
        layer("split", [input], outputs: sizes.count, field: 975) { s in
            s.int(1, axis)
            s.int(2, sizes.count)
            for size in sizes { s.int(3, size) }
        }
    }
    func maxPool(_ input: String, kernel: Int, padding pad: Int) -> String {
        layer("maxpool", [input], field: 120) { p in
            p.int(1, 0)
            p.int(10, kernel); p.int(10, kernel)
            p.int(20, 1); p.int(20, 1)
            Self.padding(&p, field: 30, amountsField: 1, pad)
        }[0]
    }
    func upsampleNearest2x(_ input: String) -> String {
        layer("upsample", [input], field: 210) { u in u.int(1, 2); u.int(1, 2); u.int(5, 0) }[0]
    }
    func reshape(_ input: String, _ shape: [Int]) -> String {
        layer("reshape", [input], field: 1140) { r in for d in shape { r.int(1, d) } }[0]
    }
    func transpose(_ input: String, _ permutation: [Int]) -> String {
        layer("transpose", [input], field: 985) { t in for a in permutation { t.int(1, a) } }[0]
    }
    func softmax(_ input: String, axis: Int) -> String { layer("softmax", [input], field: 950) { $0.int(1, axis) }[0] }
    func slice(_ input: String, axis: Int, start: Int, end: Int) -> String {
        // The emitter only slices rank-3 tensors.
        layer("slice", [input], field: 995) { s in
            for i in 0..<3 { s.int(1, i == axis ? start : 0) }
            for i in 0..<3 { s.int(2, i == axis ? 0 : 1) }
            for i in 0..<3 { s.int(3, i == axis ? end : 0) }
            for i in 0..<3 { s.int(4, i == axis ? 0 : 1) }
            for _ in 0..<3 { s.int(5, 1) }
        }[0]
    }
    func constant(_ values: [Float], shape: [Int]) -> String {
        layer("const", [], field: 1070) { c in
            for d in shape { c.int(1, d) }
            Self.weights(&c, 2, values)
        }[0]
    }
    func globalAveragePool(_ input: String) -> String {
        layer("gap", [input], field: 120) { p in
            p.int(1, 1)
            p.int(10, 1); p.int(10, 1)
            p.int(20, 1); p.int(20, 1)
            Self.padding(&p, field: 30, amountsField: 1, 0)
            p.int(60, 1)
        }[0]
    }
    func linear(_ input: String, weight: [Float], bias: [Float], outFeatures: Int, inFeatures: Int, name: String) -> String {
        let spatial = reshape(input, [1, inFeatures, 1, 1])
        let y = conv(spatial, weight: weight, bias: bias, outChannels: outFeatures, inChannels: inFeatures, kernel: 1,
                     stride: 1, padding: 0, groups: 1, name: name)
        return reshape(y, [1, outFeatures])
    }

    /// Serializes an `.mlmodel` with an RGB image input and one Float32 multi-array output.
    func model(input: String, imageSize: Int, output: String, outputName: String, outputShape: [Int],
               metadata: [String: String], description: String) -> Data {
        // Rename the final tensor with a linear activation so the output has a stable name.
        var identity = ProtobufWriter()
        identity.string(1, "output_identity")
        identity.string(2, output)
        identity.string(3, outputName)
        identity.message(130) { a in a.message(5) { l in l.float(1, 1) } }

        var m = ProtobufWriter()
        m.int(1, 4)
        m.message(2) { d in
            d.message(1) { f in
                f.string(1, input)
                f.string(2, "RGB image, \(imageSize)×\(imageSize)")
                f.message(3) { t in t.message(4) { i in i.int(1, imageSize); i.int(2, imageSize); i.int(3, 20) } }
            }
            d.message(10) { f in
                f.string(1, outputName)
                f.message(3) { t in t.message(5) { a in for s in outputShape { a.int(1, s) }; a.int(2, 65568) } }
            }
            d.message(100) { meta in
                meta.string(1, description)
                meta.string(3, metadata["author"] ?? "SwiftSci")
                for (key, value) in metadata.sorted(by: { $0.key < $1.key }) {
                    meta.message(100) { e in e.string(1, key); e.string(2, value) }
                }
            }
        }
        m.message(500) { nn in
            for l in layers { nn.bytes(1, l.data) }
            nn.bytes(1, identity.data)
            nn.message(2) { p in p.string(1, input); p.message(10) { s in s.float(10, 1 / 255) } }
            nn.int(5, 1)   // EXACT_ARRAY_MAPPING
            nn.int(6, 1)   // RANK4_IMAGE_MAPPING
        }
        return m.data
    }
}

extension YOLODetector {
    /// Exports the detector as a Core ML model (`.mlmodel`, iOS 13 / macOS 10.15 and later) with an RGB image input
    /// `image` (`S × S`, letterboxed) and output `output0` `[1, 4 + classes, anchors]`: pixel `xywh` boxes and class
    /// scores, the same layout as ONNX and Ultralytics exports. Apply NMS to the output (for example with
    /// `NonMaximumSuppression`). Class names are stored in the model's user-defined metadata (`names`).
    /// - Throws: `VisionError.invalidInput` for an invalid size, or file-writing errors.
    public func exportCoreML(to url: URL, imageSize: Int? = nil) throws {
        let imageSize = imageSize ?? self.imageSize
        guard imageSize > 0, imageSize % 32 == 0 else { throw VisionError.invalidInput("imageSize must be a multiple of 32") }
        setTraining(false)
        let writer = CoreMLGraphWriter()
        let output = YOLOGraphEmitter(builder: writer).detector(backbone: backbone, neck: neck, head: head, input: "image",
                                                                imageSize: imageSize)
        let anchors = [8, 16, 32].reduce(0) { $0 + (imageSize / $1) * (imageSize / $1) }
        let mlmodelData = writer.model(
            input: "image", imageSize: imageSize, output: output, outputName: "output0",
            outputShape: [1, 4 + head.numClasses, anchors],
            metadata: yoloExportMetadata(names: classLabels, imageSize: imageSize, task: "detect", scale: scale),
            description: "\(scale.displayName) object detector exported by SwiftSci")
        try SecurityScopedFileAccess.writeData(mlmodelData, to: url)
    }
}

extension YOLOClassifier {
    /// Exports the classifier as a Core ML model (`.mlmodel`, iOS 13 / macOS 10.15 and later) with an RGB image input
    /// `image` (resized and center-cropped to the classifier's size) and output `output0` `[1, classes]` softmax
    /// probabilities. Class names are stored in the user-defined metadata (`names`).
    /// - Throws: File-writing errors.
    public func exportCoreML(to url: URL) throws {
        model.train(false)
        let writer = CoreMLGraphWriter()
        let output = YOLOGraphEmitter(builder: writer).classifier(model, input: "image", imageSize: preprocessor.size)
        let size = preprocessor.size
        let mlmodelData = writer.model(
            input: "image", imageSize: size, output: output, outputName: "output0",
            outputShape: [1, model.numClasses],
            metadata: yoloExportMetadata(names: classLabels, imageSize: size, task: "classify", scale: scale),
            description: "\(scale.displayName)-cls image classifier exported by SwiftSci")
        try SecurityScopedFileAccess.writeData(mlmodelData, to: url)
    }
}
#endif // canImport(MLX)
