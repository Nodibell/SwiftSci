// SPDX-License-Identifier: Apache-2.0
// Ported from YOLOX (Megvii), Apache-2.0: yolox/models/network_blocks.py
// https://github.com/Megvii-BaseDetection/YOLOX/blob/6ddff4824372906469a7fae2dc3206c7aa4bbaee/yolox/models/network_blocks.py
// Copyright (c) Megvii Inc. All rights reserved.
// Changed for SwiftSci: translated from PyTorch to Swift/MLX, with NHWC tensors instead of NCHW.
// See NOTICE and LICENSE-APACHE-2.0.

#if canImport(MLX)
import MLX
import MLXNN

/// A layer of the YOLOX network: one input, one output.
///
/// Module property names match the PyTorch attribute names, so the official
/// state-dict keys load without renaming.
class YOLOXLayer: Module, UnaryLayer {
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        fatalError("YOLOXLayer subclasses implement callAsFunction")
    }
}

/// The activations YOLOX supports (`get_activation`).
enum YOLOXActivation: Sendable {
    case silu, relu, leakyRelu

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        switch self {
        case .silu: return MLXNN.silu(x)
        case .relu: return MLXNN.relu(x)
        case .leakyRelu: return MLXNN.leakyRelu(x, negativeSlope: 0.1)
        }
    }
}

/// `nn.BatchNorm2d` with PyTorch's training semantics, for NHWC tensors.
///
/// MLX's `BatchNorm` updates `running_var` with the biased batch variance; PyTorch, and
/// therefore every YOLOX checkpoint, uses the unbiased one (`n / (n − 1)` larger, with
/// `n = batch × height × width`). Normalization itself uses the biased variance in both.
final class YOLOXBatchNorm: Module, UnaryLayer {
    let eps: Float
    let momentum: Float
    let weight: MLXArray
    let bias: MLXArray
    @ParameterInfo(key: "running_mean") var runningMean: MLXArray
    @ParameterInfo(key: "running_var") var runningVar: MLXArray

    init(featureCount: Int, eps: Float, momentum: Float) {
        self.eps = eps
        self.momentum = momentum
        weight = MLXArray.ones([featureCount])
        bias = MLXArray.zeros([featureCount])
        _runningMean.wrappedValue = MLXArray.zeros([featureCount])
        _runningVar.wrappedValue = MLXArray.ones([featureCount])
        super.init()
        freeze(recursive: false, keys: ["running_mean", "running_var"])
    }

    override func unfreeze(recursive: Bool = true, keys: [String]? = nil, strict: Bool = false) throws {
        try super.unfreeze(recursive: recursive, keys: keys, strict: strict)
        freeze(recursive: false, keys: ["running_mean", "running_var"])
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let axes = Array(0..<(x.ndim - 1))
        var mean = runningMean
        var variance = runningVar
        if training {
            mean = x.mean(axes: axes)
            variance = x.variance(axes: axes)
            let n = x.size / x.dim(-1)
            let unbiased = n > 1 ? variance * Float(n) / Float(n - 1) : variance
            let m = momentum
            // In place, as MLXNN's BatchNorm does: the Module caches its arrays.
            runningMean._updateInternal((1 - m) * stopGradient(runningMean) + m * stopGradient(mean))
            runningVar._updateInternal((1 - m) * stopGradient(runningVar) + m * stopGradient(unbiased))
        }
        return (x - mean) * rsqrt(variance + eps) * weight + bias
    }
}

/// `BaseConv`: Conv2d, then BatchNorm, then the activation. Padding keeps the size ("same").
final class BaseConv: YOLOXLayer {
    let conv: Conv2d
    let bn: YOLOXBatchNorm
    let activation: YOLOXActivation
    /// The convolution's geometry, read by the Core ML and ONNX export.
    let kernelSize: Int, stride: Int, groups: Int

    init(_ inChannels: Int, _ outChannels: Int, kernelSize: Int, stride: Int,
         groups: Int = 1, bias: Bool = false, activation: YOLOXActivation = .silu) {
        self.kernelSize = kernelSize
        self.stride = stride
        self.groups = groups
        conv = Conv2d(inputChannels: inChannels, outputChannels: outChannels,
                      kernelSize: IntOrPair(kernelSize), stride: IntOrPair(stride),
                      padding: IntOrPair((kernelSize - 1) / 2), groups: groups, bias: bias)
        // yolox_base.Exp.get_model sets eps 1e-3 and momentum 0.03 on every BatchNorm2d.
        bn = YOLOXBatchNorm(featureCount: outChannels, eps: 1e-3, momentum: 0.03)
        self.activation = activation
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        activation(bn(conv(x)))
    }
}

/// `DWConv`: a depthwise `BaseConv` followed by a pointwise `BaseConv`.
final class DWConv: YOLOXLayer {
    let dconv: BaseConv
    let pconv: BaseConv

    init(_ inChannels: Int, _ outChannels: Int, kernelSize: Int, stride: Int = 1,
         activation: YOLOXActivation = .silu) {
        dconv = BaseConv(inChannels, inChannels, kernelSize: kernelSize, stride: stride,
                         groups: inChannels, activation: activation)
        pconv = BaseConv(inChannels, outChannels, kernelSize: 1, stride: 1, activation: activation)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        pconv(dconv(x))
    }
}

/// `Conv = DWConv if depthwise else BaseConv`.
func makeConv(_ inChannels: Int, _ outChannels: Int, kernelSize: Int, stride: Int,
              depthwise: Bool, activation: YOLOXActivation) -> YOLOXLayer {
    depthwise
        ? DWConv(inChannels, outChannels, kernelSize: kernelSize, stride: stride, activation: activation)
        : BaseConv(inChannels, outChannels, kernelSize: kernelSize, stride: stride, activation: activation)
}

/// `Bottleneck`: a 1x1 conv and a 3x3 conv, with a residual add when the shapes allow it.
final class Bottleneck: YOLOXLayer {
    let conv1: BaseConv
    let conv2: YOLOXLayer
    let useAdd: Bool

    init(_ inChannels: Int, _ outChannels: Int, shortcut: Bool = true, expansion: Double = 0.5,
         depthwise: Bool = false, activation: YOLOXActivation = .silu) {
        let hidden = Int(Double(outChannels) * expansion)
        conv1 = BaseConv(inChannels, hidden, kernelSize: 1, stride: 1, activation: activation)
        conv2 = makeConv(hidden, outChannels, kernelSize: 3, stride: 1, depthwise: depthwise, activation: activation)
        useAdd = shortcut && inChannels == outChannels
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = conv2(conv1(x))
        return useAdd ? y + x : y
    }
}

/// `SPPBottleneck`: spatial pyramid pooling with stride-1 max pools of several sizes.
final class SPPBottleneck: YOLOXLayer {
    let conv1: BaseConv
    let conv2: BaseConv
    private let pools: [MaxPool2d]
    /// The pooling sizes, read by the Core ML and ONNX export.
    let kernelSizes: [Int]

    init(_ inChannels: Int, _ outChannels: Int, kernelSizes: [Int] = [5, 9, 13],
         activation: YOLOXActivation = .silu) {
        self.kernelSizes = kernelSizes
        let hidden = inChannels / 2
        conv1 = BaseConv(inChannels, hidden, kernelSize: 1, stride: 1, activation: activation)
        // MaxPool2d pads with -infinity, as PyTorch's max pooling does.
        pools = kernelSizes.map {
            MaxPool2d(kernelSize: IntOrPair($0), stride: 1, padding: IntOrPair($0 / 2))
        }
        conv2 = BaseConv(hidden * (kernelSizes.count + 1), outChannels, kernelSize: 1, stride: 1,
                         activation: activation)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = conv1(x)
        return conv2(concatenated([y] + pools.map { $0(y) }, axis: -1))
    }
}

/// `CSPLayer` (C3): two 1x1 branches, `n` bottlenecks on the first, concatenated and fused.
final class CSPLayer: YOLOXLayer {
    let conv1: BaseConv
    let conv2: BaseConv
    let conv3: BaseConv
    let m: [Bottleneck]

    init(_ inChannels: Int, _ outChannels: Int, n: Int = 1, shortcut: Bool = true,
         expansion: Double = 0.5, depthwise: Bool = false, activation: YOLOXActivation = .silu) {
        let hidden = Int(Double(outChannels) * expansion)
        conv1 = BaseConv(inChannels, hidden, kernelSize: 1, stride: 1, activation: activation)
        conv2 = BaseConv(inChannels, hidden, kernelSize: 1, stride: 1, activation: activation)
        conv3 = BaseConv(2 * hidden, outChannels, kernelSize: 1, stride: 1, activation: activation)
        m = (0..<n).map { _ in
            Bottleneck(hidden, hidden, shortcut: shortcut, expansion: 1.0, depthwise: depthwise,
                       activation: activation)
        }
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        var x1 = conv1(x)
        let x2 = conv2(x)
        for bottleneck in m { x1 = bottleneck(x1) }
        return conv3(concatenated([x1, x2], axis: -1))
    }
}

/// `Focus`: moves each 2x2 pixel block into channels, then applies a `BaseConv`.
final class Focus: YOLOXLayer {
    let conv: BaseConv

    init(_ inChannels: Int, _ outChannels: Int, kernelSize: Int = 1, stride: Int = 1,
         activation: YOLOXActivation = .silu) {
        conv = BaseConv(inChannels * 4, outChannels, kernelSize: kernelSize, stride: stride,
                        activation: activation)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        // NHWC. The order matches YOLOX: top-left, bottom-left, top-right, bottom-right.
        let even = stride(from: 0, by: 2)
        let odd = stride(from: 1, by: 2)
        let topLeft = x[0..., even, even, 0...]
        let topRight = x[0..., even, odd, 0...]
        let bottomLeft = x[0..., odd, even, 0...]
        let bottomRight = x[0..., odd, odd, 0...]
        return conv(concatenated([topLeft, bottomLeft, topRight, bottomRight], axis: -1))
    }
}
#endif
