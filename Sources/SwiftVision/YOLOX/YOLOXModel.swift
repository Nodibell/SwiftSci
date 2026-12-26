// SPDX-License-Identifier: Apache-2.0
// Ported from YOLOX (Megvii), Apache-2.0: yolox/models/yolox.py (YOLOX, inference) and the
// model sizes in exps/default/yolox_{nano,tiny,s,m,l,x}.py
// https://github.com/Megvii-BaseDetection/YOLOX/tree/6ddff4824372906469a7fae2dc3206c7aa4bbaee
// Copyright (c) Megvii Inc. All rights reserved.
// Changed for SwiftSci: translated from PyTorch to Swift/MLX; weight loading from SafeTensors.
// See NOTICE and LICENSE-APACHE-2.0.

import Foundation

/// The official YOLOX model sizes and their scaling factors.
public enum YOLOXModelSize: String, Sendable, CaseIterable, Hashable {
    /// YOLOX-Nano: depthwise convolutions, 0.91M parameters, 416 px input.
    case nano
    /// YOLOX-Tiny: 5.06M parameters, 416 px input.
    case tiny
    /// YOLOX-S: 9.0M parameters, 640 px input.
    case s
    /// YOLOX-M: 25.3M parameters, 640 px input.
    case m
    /// YOLOX-L: 54.2M parameters, 640 px input.
    case l
    /// YOLOX-X: 99.1M parameters, 640 px input.
    case x

    /// The depth multiplier: how many bottlenecks each CSP layer has.
    public var depth: Double {
        switch self {
        case .nano, .tiny, .s: return 0.33
        case .m: return 0.67
        case .l: return 1.0
        case .x: return 1.33
        }
    }

    /// The width multiplier: how many channels each layer has.
    public var width: Double {
        switch self {
        case .nano: return 0.25
        case .tiny: return 0.375
        case .s: return 0.50
        case .m: return 0.75
        case .l: return 1.0
        case .x: return 1.25
        }
    }

    /// Whether the model uses depthwise-separable convolutions (only Nano).
    public var depthwise: Bool { self == .nano }

    /// The square input size the official weights were evaluated at.
    public var inputSize: Int {
        switch self {
        case .nano, .tiny: return 416
        default: return 640
        }
    }
}

/// The architecture of a YOLOX network.
public struct YOLOXConfiguration: Sendable, Equatable {
    /// The depth multiplier.
    public var depth: Double
    /// The width multiplier.
    public var width: Double
    /// Whether to use depthwise-separable convolutions.
    public var depthwise: Bool
    /// The number of object classes (80 for the COCO weights).
    public var numClasses: Int

    /// The feature strides of the three detection levels.
    public static let strides = [8, 16, 32]

    /// Creates a configuration from explicit multipliers.
    public init(depth: Double, width: Double, depthwise: Bool = false, numClasses: Int = 80) {
        self.depth = depth
        self.width = width
        self.depthwise = depthwise
        self.numClasses = numClasses
    }

    /// Creates the configuration of an official model size.
    public init(size: YOLOXModelSize, numClasses: Int = 80) {
        self.init(depth: size.depth, width: size.width, depthwise: size.depthwise, numClasses: numClasses)
    }
}

/// An error that loading YOLOX weights or running the network reports.
public enum YOLOXError: Error, Equatable, Sendable, LocalizedError {
    /// The weights lack parameters the network needs.
    case missingWeights([String])
    /// The weights contain parameters the network does not have.
    case unexpectedWeights([String])
    /// A parameter has a different shape than the network expects (shapes in PyTorch layout).
    case shapeMismatch(name: String, expected: [Int], actual: [Int])
    /// A parameter is stored with a dtype that is not floating point.
    case unsupportedWeightType(name: String, dtype: String)

    /// A human-readable description of the error.
    public var errorDescription: String? {
        switch self {
        case .missingWeights(let names):
            return "YOLOX: \(names.count) weights are missing, for example \(names.prefix(3).joined(separator: ", "))."
        case .unexpectedWeights(let names):
            return "YOLOX: \(names.count) weights do not belong to this architecture, for example "
                + "\(names.prefix(3).joined(separator: ", ")). Check the model size and number of classes."
        case .shapeMismatch(let name, let expected, let actual):
            return "YOLOX: weight '\(name)' has shape \(actual), expected \(expected). "
                + "Check the model size and number of classes."
        case .unsupportedWeightType(let name, let dtype):
            return "YOLOX: weight '\(name)' has dtype \(dtype), expected a floating-point type."
        }
    }
}

#if canImport(MLX)
import MLX
import MLXNN
import SwiftSafeTensors

/// The YOLOX network: CSPDarknet backbone, PAFPN neck and decoupled head.
///
/// Input is a batch of NHWC images in **BGR** channel order with values from 0 to 255,
/// as the official weights were trained (no mean or scale normalisation). Height and
/// width must be multiples of 32. This is the network only; letterboxing, thresholds
/// and non-maximum suppression belong to the detector.
///
/// ```swift
/// let model = try YOLOXModel(configuration: .init(size: .s),
///                            weightsURL: URL(fileURLWithPath: "yolox_s.safetensors"))
/// let predictions = model(images)   // [batch, anchors, 85]: cx, cy, w, h, objectness, 80 scores
/// ```
public final class YOLOXModel: Module {
    /// The architecture.
    public let configuration: YOLOXConfiguration

    let backbone: YOLOPAFPN
    let head: YOLOXHead

    /// Creates a network with untrained weights. Call ``loadWeights(_:)`` before use.
    public init(configuration: YOLOXConfiguration) {
        self.configuration = configuration
        backbone = YOLOPAFPN(depth: configuration.depth, width: configuration.width,
                             depthwise: configuration.depthwise)
        head = YOLOXHead(numClasses: configuration.numClasses, width: configuration.width,
                         strides: YOLOXConfiguration.strides, depthwise: configuration.depthwise)
        super.init()
        train(false)
    }

    /// Creates a network and loads its weights from a SafeTensors file in the official
    /// YOLOX state-dict layout (as `scripts/yolox/convert_yolox_weights.py` writes it).
    public convenience init(configuration: YOLOXConfiguration, weightsURL: URL) throws {
        self.init(configuration: configuration)
        try loadWeights(SafeTensorsFile(contentsOf: weightsURL))
    }

    /// Decoded predictions: `[batch, anchors, 5 + classes]` with boxes `(cx, cy, w, h)` in
    /// input pixels, then objectness and per-class scores, all after a sigmoid.
    public func callAsFunction(_ images: MLXArray) -> MLXArray {
        let features = pyramid(images)
        return head.decode(head.rawOutputs(features), sizes: features.map { ($0.dim(1), $0.dim(2)) })
    }

    /// Predictions before box decoding: offsets `(x, y, log w, log h)` in grid units, then
    /// objectness and class scores after a sigmoid.
    public func rawOutputs(_ images: MLXArray) -> MLXArray {
        head.rawOutputs(pyramid(images))
    }

    /// The three PAFPN feature maps at strides 8, 16 and 32.
    func pyramid(_ images: MLXArray) -> [MLXArray] {
        precondition(images.ndim == 4 && images.dim(3) == 3,
                     "YOLOX expects NHWC images with 3 channels, got shape \(images.shape)")
        precondition(images.dim(1) % 32 == 0 && images.dim(2) % 32 == 0,
                     "YOLOX expects a height and width that are multiples of 32, got \(images.shape)")
        return backbone(images)
    }

    /// Loads weights in the official YOLOX state-dict layout: PyTorch names, NCHW
    /// convolution kernels (`[out, in, kh, kw]`), any floating-point dtype.
    ///
    /// Every parameter must be present with the right shape and no extra parameter is
    /// allowed; `num_batches_tracked` counters are ignored.
    /// - Throws: ``YOLOXError`` when the weights do not match this architecture.
    public func loadWeights(_ file: SafeTensorsFile) throws {
        let expected = Dictionary(uniqueKeysWithValues: parameters().flattened())
        var loaded: [String: MLXArray] = [:]
        var unexpected: [String] = []
        for (name, tensor) in file.tensors {
            if name.hasSuffix("num_batches_tracked") { continue }
            guard let target = expected[name] else {
                unexpected.append(name)
                continue
            }
            let values: [Float]
            do {
                values = try tensor.floats()
            } catch {
                throw YOLOXError.unsupportedWeightType(name: name, dtype: tensor.dtype.rawValue)
            }
            var array = MLXArray(values, tensor.shape)
            if tensor.shape.count == 4 {
                array = array.transposed(0, 2, 3, 1)  // PyTorch OIHW -> MLX OHWI
            }
            guard array.shape == target.shape else {
                let pytorchShape = target.ndim == 4
                    ? [target.dim(0), target.dim(3), target.dim(1), target.dim(2)] : target.shape
                throw YOLOXError.shapeMismatch(name: name, expected: pytorchShape, actual: tensor.shape)
            }
            loaded[name] = array
        }
        guard unexpected.isEmpty else { throw YOLOXError.unexpectedWeights(unexpected.sorted()) }
        let missing = expected.keys.filter { loaded[$0] == nil }
        guard missing.isEmpty else { throw YOLOXError.missingWeights(missing.sorted()) }

        try update(parameters: ModuleParameters.unflattened(loaded), verify: .all)
        eval(self)
    }

    /// Serializes weights in the official YOLOX state-dict layout with custom SafeTensors metadata.
    func makeWeightsFile(metadata: [String: String]) throws -> SafeTensorsFile {
        try Self.makeWeightsFile(parameters: Array(parameters().flattened()), metadata: metadata)
    }

    /// Serializes flattened model parameters in the official YOLOX state-dict layout with custom SafeTensors metadata.
    static func makeWeightsFile(parameters: [(String, MLXArray)], metadata: [String: String]) throws -> SafeTensorsFile {
        var tensors: [String: SafeTensor] = [:]
        let evaluated = parameters.map { name, value -> (String, MLXArray) in
            var array = value.asType(.float32)
            if array.ndim == 4 { array = array.transposed(0, 3, 1, 2) }
            return (name, array)
        }
        eval(evaluated.map(\.1))
        for (name, array) in evaluated {
            tensors[name] = try SafeTensor(float32: array.asArray(Float.self), shape: array.shape)
            if name.hasSuffix(".running_mean") {
                let counter = String(name.dropLast("running_mean".count)) + "num_batches_tracked"
                tensors[counter] = try SafeTensor(dtype: .int64, shape: [], data: Data(count: 8))
            }
        }
        return SafeTensorsFile(tensors: tensors, metadata: metadata)
    }
}
#endif
