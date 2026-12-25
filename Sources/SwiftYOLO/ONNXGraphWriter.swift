// SPDX-License-Identifier: AGPL-3.0-only
// Part of SwiftSci's YOLO implementation: a Swift/MLX port of Ultralytics YOLO
// (https://github.com/ultralytics/ultralytics, Copyright Ultralytics, AGPL-3.0).
// Unlike the rest of SwiftSci (MIT), this file is licensed under the GNU AGPL-3.0.
// See NOTICE and LICENSE-AGPL-3.0.

// SwiftYOLO runs on MLX; without it the module is empty.
#if canImport(MLX)
import Foundation
import SwiftVision

/// Minimal protobuf encoder for the ONNX messages used by YOLO export.
struct ProtobufWriter {
    private(set) var data = Data()

    mutating func varint(_ value: UInt64) {
        var v = value
        while v >= 0x80 { data.append(UInt8(v & 0x7F) | 0x80); v >>= 7 }
        data.append(UInt8(v))
    }
    mutating func key(_ field: Int, _ wire: Int) { varint(UInt64(field << 3 | wire)) }
    mutating func int(_ field: Int, _ value: Int) { key(field, 0); varint(UInt64(bitPattern: Int64(value))) }
    mutating func float(_ field: Int, _ value: Float) {
        key(field, 5)
        withUnsafeBytes(of: value.bitPattern.littleEndian) { data.append(contentsOf: $0) }
    }
    mutating func bytes(_ field: Int, _ value: Data) { key(field, 2); varint(UInt64(value.count)); data.append(value) }
    mutating func string(_ field: Int, _ value: String) { bytes(field, Data(value.utf8)) }
    mutating func message(_ field: Int, _ build: (inout ProtobufWriter) -> Void) {
        var inner = ProtobufWriter()
        build(&inner)
        bytes(field, inner.data)
    }
}

/// Builds an ONNX (opset 13) graph for YOLO export.
final class ONNXGraphWriter: YOLOGraphBuilder {
    private var nodes: [ProtobufWriter] = []
    private var initializers: [ProtobufWriter] = []
    private var counter = 0

    private func fresh(_ op: String) -> String {
        counter += 1
        return "/\(op)_\(counter)"
    }

    private enum Attribute {
        case int(String, Int), ints(String, [Int]), string(String, String), float(String, Float)
    }

    @discardableResult
    private func node(_ op: String, _ inputs: [String], outputs: Int = 1, attributes: [Attribute] = []) -> [String] {
        let names = (0..<outputs).map { _ in fresh(op) }
        var w = ProtobufWriter()
        for input in inputs { w.string(1, input) }
        for output in names { w.string(2, output) }
        w.string(3, names[0] + "_node")
        w.string(4, op)
        for attribute in attributes {
            w.message(5) { a in
                switch attribute {
                case .int(let name, let value): a.string(1, name); a.int(3, value); a.int(20, 2)
                case .float(let name, let value): a.string(1, name); a.float(2, value); a.int(20, 1)
                case .string(let name, let value): a.string(1, name); a.bytes(4, Data(value.utf8)); a.int(20, 3)
                case .ints(let name, let values): a.string(1, name); for v in values { a.int(8, v) }; a.int(20, 7)
                }
            }
        }
        nodes.append(w)
        return names
    }

    @discardableResult
    func initializer(_ name: String, floats: [Float], shape: [Int]) -> String {
        var w = ProtobufWriter()
        for d in shape { w.int(1, d) }
        w.int(2, 1)
        w.string(8, name)
        w.bytes(9, floats.withUnsafeBufferPointer { Data(buffer: $0) })
        initializers.append(w)
        return name
    }

    private func int64Initializer(_ values: [Int]) -> String {
        counter += 1
        let name = "/const_i64_\(counter)"
        var w = ProtobufWriter()
        w.int(1, values.count)
        w.int(2, 7)
        w.string(8, name)
        let raw = values.map { Int64($0).littleEndian }
        w.bytes(9, raw.withUnsafeBufferPointer { Data(buffer: $0) })
        initializers.append(w)
        return name
    }

    func conv(_ input: String, weight: [Float], bias: [Float], outChannels: Int, inChannels: Int, kernel: Int,
              stride: Int, padding: Int, groups: Int, name: String) -> String {
        let w = initializer("\(name).weight", floats: weight, shape: [outChannels, inChannels / groups, kernel, kernel])
        let b = initializer("\(name).bias", floats: bias, shape: [outChannels])
        return node("Conv", [input, w, b], attributes: [
            .ints("kernel_shape", [kernel, kernel]), .ints("strides", [stride, stride]),
            .ints("pads", [padding, padding, padding, padding]), .ints("dilations", [1, 1]), .int("group", groups),
        ])[0]
    }
    func sigmoid(_ input: String) -> String { node("Sigmoid", [input])[0] }
    func mul(_ a: String, _ b: String) -> String { node("Mul", [a, b])[0] }
    func add(_ a: String, _ b: String) -> String { node("Add", [a, b])[0] }
    func sub(_ a: String, _ b: String) -> String { node("Sub", [a, b])[0] }
    func concat(_ inputs: [String], axis: Int) -> String { node("Concat", inputs, attributes: [.int("axis", axis)])[0] }
    func split(_ input: String, axis: Int, sizes: [Int]) -> [String] {
        node("Split", [input, int64Initializer(sizes)], outputs: sizes.count, attributes: [.int("axis", axis)])
    }
    func matmul(_ a: String, _ b: String) -> String { node("MatMul", [a, b])[0] }
    func maxPool(_ input: String, kernel: Int, padding: Int) -> String {
        node("MaxPool", [input], attributes: [.ints("kernel_shape", [kernel, kernel]), .ints("strides", [1, 1]),
                                             .ints("pads", [padding, padding, padding, padding])])[0]
    }
    func upsampleNearest2x(_ input: String) -> String {
        let scales = constant([1, 1, 2, 2], shape: [4])
        return node("Resize", [input, "", scales], attributes: [
            .string("mode", "nearest"), .string("coordinate_transformation_mode", "asymmetric"),
            .string("nearest_mode", "floor"),
        ])[0]
    }
    func reshape(_ input: String, _ shape: [Int]) -> String { node("Reshape", [input, int64Initializer(shape)])[0] }
    func transpose(_ input: String, _ permutation: [Int]) -> String {
        node("Transpose", [input], attributes: [.ints("perm", permutation)])[0]
    }
    func softmax(_ input: String, axis: Int) -> String { node("Softmax", [input], attributes: [.int("axis", axis)])[0] }
    func slice(_ input: String, axis: Int, start: Int, end: Int) -> String {
        node("Slice", [input, int64Initializer([start]), int64Initializer([end]), int64Initializer([axis])])[0]
    }
    func constant(_ values: [Float], shape: [Int]) -> String {
        counter += 1
        return initializer("/const_\(counter)", floats: values, shape: shape)
    }
    func globalAveragePool(_ input: String) -> String { node("GlobalAveragePool", [input])[0] }
    func linear(_ input: String, weight: [Float], bias: [Float], outFeatures: Int, inFeatures: Int, name: String) -> String {
        let w = initializer("\(name).weight", floats: weight, shape: [outFeatures, inFeatures])
        let b = initializer("\(name).bias", floats: bias, shape: [outFeatures])
        return node("Gemm", [input, w, b], attributes: [.int("transB", 1)])[0]
    }

    /// Serializes the model with one float input and one float output.
    func model(input: String, inputShape: [Int], output: String, outputName: String, outputShape: [Int],
               metadata: [String: String]) -> Data {
        // Rename the final tensor by an Identity node so the graph output carries a stable name.
        var identity = ProtobufWriter()
        identity.string(1, output); identity.string(2, outputName); identity.string(3, "output_identity"); identity.string(4, "Identity")
        func valueInfo(_ w: inout ProtobufWriter, _ name: String, _ shape: [Int]) {
            w.string(1, name)
            w.message(2) { t in
                t.message(1) { tensor in
                    tensor.int(1, 1)
                    tensor.message(2) { s in for d in shape { s.message(1) { dim in dim.int(1, d) } } }
                }
            }
        }
        var m = ProtobufWriter()
        m.int(1, 8)                       // ir_version
        m.string(2, "SwiftSci")           // producer_name
        m.message(7) { g in
            for n in nodes { g.bytes(1, n.data) }
            g.bytes(1, identity.data)
            g.string(2, "main_graph")
            for i in initializers { g.bytes(5, i.data) }
            g.message(11) { valueInfo(&$0, input, inputShape) }
            g.message(12) { valueInfo(&$0, outputName, outputShape) }
        }
        m.message(8) { o in o.string(1, ""); o.int(2, 13) }
        for (key, value) in metadata.sorted(by: { $0.key < $1.key }) {
            m.message(14) { e in e.string(1, key); e.string(2, value) }
        }
        return m.data
    }
}
#endif // canImport(MLX)
