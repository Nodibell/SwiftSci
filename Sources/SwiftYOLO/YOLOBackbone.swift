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

/// Conv2d + BatchNorm + SiLU block for YOLOv8.
public class ConvBlock: Module, UnaryLayer {
    @ModuleInfo public var conv: Conv2d
    @ModuleInfo public var bn: BatchNorm
    /// Set only while calibrating BatchNorm statistics before training (see `YOLOBatchNormCalibration`).
    var calibration: YOLOBatchNormCalibration?
    /// Whether SiLU follows BatchNorm (`false` for Ultralytics `Conv(..., act=False)`).
    public let activates: Bool

    /// Creates a Convolutional block.
    /// - Parameters:
    ///   - cIn: Input channel dimension count.
    ///   - cOut: Output channel dimension count.
    ///   - k: Kernel spatial dimension size (default `1`).
    ///   - s: Convolution stride rate (default `1`).
    ///   - p: Explicit spatial padding width.
    ///   - g: Convolution group count (default `1`).
    public init(cIn: Int, cOut: Int, k: Int = 1, s: Int = 1, p: Int? = nil, g: Int = 1) {
        let pad = p ?? (k / 2)
        self.conv = Conv2d(inputChannels: cIn, outputChannels: cOut, kernelSize: IntOrPair(k), stride: IntOrPair(s), padding: IntOrPair(pad), groups: g, bias: false)
        self.bn = BatchNorm(featureCount: cOut, eps: 1e-3, momentum: 0.03)
        self.activates = true
        super.init()
    }

    /// Creates a convolutional block, optionally without the SiLU activation.
    /// - Parameters:
    ///   - cIn: Input channel dimension count.
    ///   - cOut: Output channel dimension count.
    ///   - k: Kernel spatial dimension size.
    ///   - s: Convolution stride rate.
    ///   - p: Explicit spatial padding width (`k / 2` when `nil`).
    ///   - g: Convolution group count; `g == cIn == cOut` is a depthwise convolution.
    ///   - activates: Whether SiLU follows BatchNorm.
    public init(cIn: Int, cOut: Int, k: Int, s: Int, p: Int?, g: Int, activates: Bool) {
        let pad = p ?? (k / 2)
        self.conv = Conv2d(inputChannels: cIn, outputChannels: cOut, kernelSize: IntOrPair(k), stride: IntOrPair(s), padding: IntOrPair(pad), groups: g, bias: false)
        self.bn = BatchNorm(featureCount: cOut, eps: 1e-3, momentum: 0.03)
        self.activates = activates
        super.init()
    }

    /// Evaluates forward pass of Conv2d -> BatchNorm -> SiLU activation (BatchNorm only when ``activates`` is false).
    /// - Parameter x: Input feature tensor.
    /// - Returns: Processed output feature map array.
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = conv(x)
        calibration?.record(self, input: y)
        return activates ? silu(bn(y)) : bn(y)
    }
}

/// Bottleneck block with optional residual connection.
public class BottleneckBlock: Module, UnaryLayer {
    @ModuleInfo public var cv1: ConvBlock
    @ModuleInfo public var cv2: ConvBlock
    /// Flag indicating whether residual identity shortcut is enabled.
    public let shortcut: Bool

    /// Creates a Bottleneck block.
    /// - Parameters:
    ///   - cIn: Input channel dimension count.
    ///   - cOut: Output channel dimension count.
    ///   - shortcut: Enable identity addition shortcut (default `true`).
    ///   - g: Group count for convolution.
    ///   - e: Expansion factor for inner hidden channel depth.
    public init(cIn: Int, cOut: Int, shortcut: Bool = true, g: Int = 1, e: Float = 0.5) {
        let cHidden = Int(Float(cOut) * e)
        self.cv1 = ConvBlock(cIn: cIn, cOut: cHidden, k: 3, s: 1)
        self.cv2 = ConvBlock(cIn: cHidden, cOut: cOut, k: 3, s: 1, g: g)
        self.shortcut = shortcut && (cIn == cOut)
        super.init()
    }

    /// Evaluates forward pass through dual 3x3 convolutions with optional identity shortcut addition.
    /// - Parameter x: Input feature tensor.
    /// - Returns: Processed bottleneck output tensor.
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = cv2(cv1(x))
        return shortcut ? (x + y) : y
    }
}

/// C2f block: split channels + sequential bottlenecks + multi-stage channel concatenation.
public class C2fBlock: Module, UnaryLayer {
    @ModuleInfo public var cv1: ConvBlock
    @ModuleInfo public var cv2: ConvBlock
    /// Inner blocks: ``BottleneckBlock`` for YOLOv8 `C2f` and YOLO11 `C3k2`, or ``C3kBlock`` for `C3k2(c3k=True)`.
    @ModuleInfo var bottleneckList: [any UnaryLayer]
    /// Output channel count for C2f block.
    public let cOut: Int
    /// Hidden inner channel dimension count.
    public let cHidden: Int

    /// Creates a C2f block.
    /// - Parameters:
    ///   - cIn: Input channel count.
    ///   - cOut: Output channel count.
    ///   - n: Number of sequential bottleneck blocks.
    ///   - shortcut: Enable identity shortcut in sub-bottlenecks.
    ///   - g: Group count.
    ///   - e: Expansion ratio.
    public init(cIn: Int, cOut: Int, n: Int = 1, shortcut: Bool = true, g: Int = 1, e: Float = 0.5) {
        self.cOut = cOut
        self.cHidden = Int(Float(cOut) * e)
        self.cv1 = ConvBlock(cIn: cIn, cOut: 2 * self.cHidden, k: 1, s: 1)

        var blocks = [BottleneckBlock]()
        for _ in 0..<n {
            blocks.append(BottleneckBlock(cIn: self.cHidden, cOut: self.cHidden, shortcut: shortcut, g: g, e: 1.0))
        }
        self.bottleneckList = blocks
        self.cv2 = ConvBlock(cIn: (2 + n) * self.cHidden, cOut: cOut, k: 1, s: 1)
        super.init()
    }

    /// Creates a `C2f`-shaped block with the given inner blocks (each mapping `hidden` to `hidden` channels).
    init(cIn: Int, cOut: Int, hidden: Int, blocks: [any UnaryLayer]) {
        self.cOut = cOut
        self.cHidden = hidden
        self.cv1 = ConvBlock(cIn: cIn, cOut: 2 * hidden, k: 1, s: 1)
        self.bottleneckList = blocks
        self.cv2 = ConvBlock(cIn: (2 + blocks.count) * hidden, cOut: cOut, k: 1, s: 1)
        super.init()
    }

    /// Ultralytics YOLO11 `C3k2(c1, c2, n, c3k, e, g=1, shortcut=True)`: a `C2f` whose inner blocks are
    /// `C3k(c, c, 2)` when `c3k` is true and `Bottleneck(c, c, e=0.5)` otherwise, with `c = Int(cOut × e)`.
    static func c3k2(cIn: Int, cOut: Int, n: Int, c3k: Bool, e: Float = 0.5, shortcut: Bool = true) -> C2fBlock {
        let hidden = Int(Float(cOut) * e)
        let blocks: [any UnaryLayer] = (0..<n).map { _ -> any UnaryLayer in
            if c3k { return C3kBlock(cIn: hidden, cOut: hidden, n: 2, shortcut: shortcut) }
            return BottleneckBlock(cIn: hidden, cOut: hidden, shortcut: shortcut, e: 0.5)
        }
        return C2fBlock(cIn: cIn, cOut: cOut, hidden: hidden, blocks: blocks)
    }

    /// Evaluates forward pass over split channels, sequential bottlenecks, and final channel fusion.
    /// - Parameter x: Input feature map tensor.
    /// - Returns: Processed C2f output tensor.
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let x12 = cv1(x)
        let parts = split(x12, parts: 2, axis: 3)
        var y = [parts[0], parts[1]]
        var current = parts[1]
        for b in bottleneckList {
            current = b(current)
            y.append(current)
        }
        return cv2(concatenated(y, axis: 3))
    }
}

/// YOLO11 `C3k` block (Ultralytics `C3` with 3×3 bottlenecks): `cv3(concat(m(cv1(x)), cv2(x)))`.
public final class C3kBlock: Module, UnaryLayer {
    @ModuleInfo public var cv1: ConvBlock
    @ModuleInfo public var cv2: ConvBlock
    @ModuleInfo public var cv3: ConvBlock
    @ModuleInfo public var m: [BottleneckBlock]

    /// Creates a `C3k` block.
    /// - Parameters:
    ///   - cIn: Input channel count.
    ///   - cOut: Output channel count.
    ///   - n: Number of bottlenecks (2 inside YOLO11 `C3k2`).
    ///   - shortcut: Enable identity shortcuts in the bottlenecks.
    ///   - e: Hidden-channel expansion ratio.
    public init(cIn: Int, cOut: Int, n: Int = 2, shortcut: Bool = true, e: Float = 0.5) {
        let hidden = Int(Float(cOut) * e)
        self.cv1 = ConvBlock(cIn: cIn, cOut: hidden, k: 1, s: 1)
        self.cv2 = ConvBlock(cIn: cIn, cOut: hidden, k: 1, s: 1)
        self.cv3 = ConvBlock(cIn: 2 * hidden, cOut: cOut, k: 1, s: 1)
        self.m = (0..<n).map { _ in BottleneckBlock(cIn: hidden, cOut: hidden, shortcut: shortcut, e: 1.0) }
        super.init()
    }

    /// Evaluates the block on an NHWC feature map.
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        var y = cv1(x)
        for block in m { y = block(y) }
        return cv3(concatenated([y, cv2(x)], axis: 3))
    }
}

/// Multi-head self-attention over spatial positions with a depthwise positional encoding (Ultralytics `Attention`).
public final class YOLOAttention: Module, UnaryLayer {
    @ModuleInfo public var qkv: ConvBlock
    @ModuleInfo public var proj: ConvBlock
    @ModuleInfo public var pe: ConvBlock
    /// Number of attention heads.
    public let numHeads: Int
    /// Channels per head for values.
    public let headDim: Int
    /// Channels per head for queries and keys.
    public let keyDim: Int

    /// Creates an attention block.
    /// - Parameters:
    ///   - dim: Input and output channels.
    ///   - numHeads: Number of heads (`dim` must be divisible by it).
    ///   - attnRatio: Query/key width relative to the head width.
    public init(dim: Int, numHeads: Int, attnRatio: Float = 0.5) {
        precondition(numHeads > 0 && dim % numHeads == 0, "dim must be divisible by numHeads")
        self.numHeads = numHeads
        self.headDim = dim / numHeads
        self.keyDim = Int(Float(dim / numHeads) * attnRatio)
        self.qkv = ConvBlock(cIn: dim, cOut: dim + 2 * keyDim * numHeads, k: 1, s: 1, p: nil, g: 1, activates: false)
        self.proj = ConvBlock(cIn: dim, cOut: dim, k: 1, s: 1, p: nil, g: 1, activates: false)
        self.pe = ConvBlock(cIn: dim, cOut: dim, k: 3, s: 1, p: nil, g: dim, activates: false)
        super.init()
    }

    /// Evaluates attention on an NHWC feature map.
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let b = x.dim(0), h = x.dim(1), w = x.dim(2), c = x.dim(3), n = h * w
        // Channels are grouped per head as [q (keyDim), k (keyDim), v (headDim)], as in Ultralytics.
        let heads = qkv(x).reshaped(b, n, numHeads, 2 * keyDim + headDim).transposed(0, 2, 1, 3)
        let q = heads[.ellipsis, 0..<keyDim]
        let k = heads[.ellipsis, keyDim..<(2 * keyDim)]
        let v = heads[.ellipsis, (2 * keyDim)...]
        let scale = MLXArray(Float(pow(Double(keyDim), -0.5)))
        let attention = softmax(matmul(q, k.transposed(0, 1, 3, 2)) * scale, axis: -1)
        let values = v.transposed(0, 2, 1, 3).reshaped(b, h, w, c)
        let out = matmul(attention, v).transposed(0, 2, 1, 3).reshaped(b, h, w, c)
        return proj(out + pe(values))
    }
}

/// Ultralytics `PSABlock`: residual attention followed by a residual two-layer 1×1 feed-forward network.
public final class PSABlock: Module, UnaryLayer {
    @ModuleInfo public var attn: YOLOAttention
    @ModuleInfo public var ffn: [ConvBlock]

    /// Creates a block.
    /// - Parameters:
    ///   - c: Channels.
    ///   - numHeads: Attention heads.
    ///   - attnRatio: Query/key width relative to the head width.
    public init(c: Int, numHeads: Int, attnRatio: Float = 0.5) {
        self.attn = YOLOAttention(dim: c, numHeads: numHeads, attnRatio: attnRatio)
        self.ffn = [ConvBlock(cIn: c, cOut: 2 * c, k: 1, s: 1),
                    ConvBlock(cIn: 2 * c, cOut: c, k: 1, s: 1, p: nil, g: 1, activates: false)]
        super.init()
    }

    /// Evaluates the block on an NHWC feature map.
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = x + attn(x)
        return y + ffn[1](ffn[0](y))
    }
}

/// YOLO11 `C2PSA`: splits the channels, applies ``PSABlock``s to one half, and fuses both halves.
public final class C2PSABlock: Module, UnaryLayer {
    @ModuleInfo public var cv1: ConvBlock
    @ModuleInfo public var cv2: ConvBlock
    @ModuleInfo public var m: [PSABlock]
    /// Channels of each half.
    public let cHidden: Int

    /// Creates a block (input and output channels are equal, as in Ultralytics).
    /// - Parameters:
    ///   - c: Input and output channels.
    ///   - n: Number of ``PSABlock``s.
    ///   - e: Expansion ratio of each half.
    public init(c: Int, n: Int = 1, e: Float = 0.5) {
        let hidden = Int(Float(c) * e)
        self.cHidden = hidden
        self.cv1 = ConvBlock(cIn: c, cOut: 2 * hidden, k: 1, s: 1)
        self.cv2 = ConvBlock(cIn: 2 * hidden, cOut: c, k: 1, s: 1)
        self.m = (0..<n).map { _ in PSABlock(c: hidden, numHeads: max(1, hidden / 64)) }
        super.init()
    }

    /// Evaluates the block on an NHWC feature map.
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let parts = split(cv1(x), parts: 2, axis: 3)
        var y = parts[1]
        for block in m { y = block(y) }
        return cv2(concatenated([parts[0], y], axis: 3))
    }
}

/// Spatial Pyramid Pooling - Fast (SPPF) block.
public class SPPFBlock: Module, UnaryLayer {
    @ModuleInfo public var cv1: ConvBlock
    @ModuleInfo public var cv2: ConvBlock
    @ModuleInfo public var m: MaxPool2d

    /// Kernel size for SPPF max pooling.
    public let k: Int

    /// Creates an SPPF block.
    /// - Parameters:
    ///   - cIn: Input channel count.
    ///   - cOut: Output channel count.
    ///   - k: Max pooling kernel size.
    public init(cIn: Int, cOut: Int, k: Int = 5) {
        self.k = k
        let cHidden = cIn / 2
        self.cv1 = ConvBlock(cIn: cIn, cOut: cHidden, k: 1, s: 1)
        self.cv2 = ConvBlock(cIn: cHidden * 4, cOut: cOut, k: 1, s: 1)
        self.m = MaxPool2d(kernelSize: IntOrPair(k), stride: IntOrPair(1), padding: IntOrPair(0))
        super.init()
    }

    private func pool(_ x: MLXArray) -> MLXArray {
        let padVal = (-Float.infinity).asMLXArray(dtype: x.dtype)
        let padSize = k / 2
        let widths: [IntOrPair] = [IntOrPair(0), IntOrPair(padSize), IntOrPair(padSize), IntOrPair(0)]
        let paddedX = padded(x, widths: widths, mode: .constant, value: padVal)
        return m(paddedX)
    }

    /// Evaluates forward pass through sequential 5x5 max pooling pyramids and channel fusion.
    /// - Parameter x: Input feature map.
    /// - Returns: SPPF output tensor.
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let x1 = cv1(x)
        let y1 = pool(x1)
        let y2 = pool(y1)
        let y3 = pool(y2)
        return cv2(concatenated([x1, y1, y2, y3], axis: 3))
    }
}

/// Backbone output containing multi-scale feature maps P3, P4, P5.
public struct YOLOBackboneOutput {
    /// P3 feature map (stride 8, 80x80x64 for 640x640 input).
    public let p3: MLXArray
    /// P4 feature map (stride 16, 40x40x128 for 640x640 input).
    public let p4: MLXArray
    /// P5 feature map (stride 32, 20x20x256 for 640x640 input).
    public let p5: MLXArray

    /// Creates a YOLOBackboneOutput structure.
    /// - Parameters:
    ///   - p3: P3 feature map tensor.
    ///   - p4: P4 feature map tensor.
    ///   - p5: P5 feature map tensor.
    public init(p3: MLXArray, p4: MLXArray, p5: MLXArray) {
        self.p3 = p3
        self.p4 = p4
        self.p5 = p5
    }
}

/// CSPDarknet Backbone for YOLOv8n (3.2M model).
public class YOLOBackbone: Module {
    @ModuleInfo public var b0: ConvBlock  // 3 -> 16, s=2
    @ModuleInfo public var b1: ConvBlock  // 16 -> 32, s=2
    @ModuleInfo public var b2: C2fBlock   // 32 -> 32, n=1
    @ModuleInfo public var b3: ConvBlock  // 32 -> 64, s=2 (P3)
    @ModuleInfo public var b4: C2fBlock   // 64 -> 64, n=2
    @ModuleInfo public var b5: ConvBlock  // 64 -> 128, s=2 (P4)
    @ModuleInfo public var b6: C2fBlock   // 128 -> 128, n=2
    @ModuleInfo public var b7: ConvBlock  // 128 -> 256, s=2 (P5)
    @ModuleInfo public var b8: C2fBlock   // 256 -> 256, n=1
    @ModuleInfo public var b9: SPPFBlock  // 256 -> 256, k=5
    /// YOLO11 `C2PSA` attention after SPPF (`model.10`); `nil` for YOLOv8.
    @ModuleInfo public var b10: C2PSABlock?

    /// Initializes a new CSPDarknet YOLOBackbone instance.
    /// Creates the YOLOv8n backbone.
    public override convenience init() {
        self.init(scale: .detection(.n))
    }

    /// Creates a YOLOv8 or YOLO11 detection backbone for any Ultralytics scale (`n`, `s`, `m`, `l`, `x`).
    ///
    /// YOLO11 scales (``YOLOScale/detection(_:architecture:)``) use `C3k2` blocks in ``b2``, ``b4``, ``b6``, and
    /// ``b8`` and add `C2PSA` attention as ``b10``.
    /// - Parameter scale: Depth and width multipliers; outputs have `scale.channels(256)`, `(512)`, `(1024)` channels.
    public init(scale: YOLOScale) {
        let c = scale.channels, r = scale.repeats
        if scale.architecture == .yolo11 {
            let st = YOLO11Stages(scale: scale).stages
            self.b0 = st.0; self.b1 = st.1; self.b2 = st.2; self.b3 = st.3; self.b4 = st.4
            self.b5 = st.5; self.b6 = st.6; self.b7 = st.7; self.b8 = st.8
            self.b9 = SPPFBlock(cIn: c(1024), cOut: c(1024), k: 5)
            self.b10 = C2PSABlock(c: c(1024), n: r(2))
            super.init()
            return
        }
        self.b10 = nil
        self.b0 = ConvBlock(cIn: 3, cOut: c(64), k: 3, s: 2)
        self.b1 = ConvBlock(cIn: c(64), cOut: c(128), k: 3, s: 2)
        self.b2 = C2fBlock(cIn: c(128), cOut: c(128), n: r(3))
        self.b3 = ConvBlock(cIn: c(128), cOut: c(256), k: 3, s: 2)
        self.b4 = C2fBlock(cIn: c(256), cOut: c(256), n: r(6))
        self.b5 = ConvBlock(cIn: c(256), cOut: c(512), k: 3, s: 2)
        self.b6 = C2fBlock(cIn: c(512), cOut: c(512), n: r(6))
        self.b7 = ConvBlock(cIn: c(512), cOut: c(1024), k: 3, s: 2)
        self.b8 = C2fBlock(cIn: c(1024), cOut: c(1024), n: r(3))
        self.b9 = SPPFBlock(cIn: c(1024), cOut: c(1024), k: 5)
        super.init()
    }

    /// Evaluates forward pass over CSPDarknet backbone generating multi-scale feature maps P3, P4, P5.
    /// - Parameter x: Preprocessed image tensor [Batch, 640, 640, 3].
    /// - Returns: `YOLOBackboneOutput` containing multi-scale P3, P4, P5 arrays.
    public func callAsFunction(_ x: MLXArray) -> YOLOBackboneOutput {
        let x0 = b0(x)
        let x1 = b1(x0)
        let x2 = b2(x1)
        let x3 = b3(x2)
        let p3 = b4(x3)  // P3 feature map (64 ch)
        let x5 = b5(p3)
        let p4 = b6(x5)  // P4 feature map (128 ch)
        let x7 = b7(p4)
        let x8 = b8(x7)
        let x9 = b9(x8)
        let p5 = b10.map { $0(x9) } ?? x9  // P5 feature map (256 ch)
        return YOLOBackboneOutput(p3: p3, p4: p4, p5: p5)
    }

    /// Loads weights for all CSPDarknet backbone stages from the given loader.
    /// - Parameters:
    ///   - loader: The YOLO weight loader providing tensors.
    ///   - prefix: The key prefix in the weight dictionary.
    public func loadWeights(from loader: YOLOWeightLoader, prefix: String = "model") {
        let params = weightParameters(from: loader, prefix: prefix)
        if !params.isEmpty {
            self.update(parameters: NestedDictionary.unflattened(params))
        }
    }

    /// Maps checkpoint tensors under `prefix` to this module's parameter paths without applying them.
    func weightParameters(from loader: YOLOWeightLoader, prefix: String) -> [String: MLXArray] {
        var params: [String: MLXArray] = [:]
        for index in [0, 1, 3, 5, 7] {   // strided ConvBlocks
            loader.mapConvBlock("\(prefix).\(index)", to: "b\(index)", into: &params)
        }
        for index in [2, 4, 6, 8] {      // C2f / C3k2 blocks
            loader.mapC2f("\(prefix).\(index)", to: "b\(index)", into: &params)
        }
        // SPPF (cv1, cv2; the max-pool has no parameters)
        loader.mapConvBlock("\(prefix).9.cv1", to: "b9.cv1", into: &params)
        loader.mapConvBlock("\(prefix).9.cv2", to: "b9.cv2", into: &params)
        if let b10 {
            loader.mapC2PSA("\(prefix).10", to: "b10", blocks: b10.m.count, into: &params)
        }
        return params
    }
}

/// YOLO11 stages 0–8 shared by the detection backbone and the classification network (`yolo11.yaml`,
/// `yolo11-cls.yaml`).
struct YOLO11Stages {
    let stages: (ConvBlock, ConvBlock, C2fBlock, ConvBlock, C2fBlock, ConvBlock, C2fBlock, ConvBlock, C2fBlock)

    init(scale: YOLOScale) {
        let c = scale.channels, r = scale.repeats, forced = scale.forcesC3k
        stages = (
            ConvBlock(cIn: 3, cOut: c(64), k: 3, s: 2),
            ConvBlock(cIn: c(64), cOut: c(128), k: 3, s: 2),
            C2fBlock.c3k2(cIn: c(128), cOut: c(256), n: r(2), c3k: forced, e: 0.25),
            ConvBlock(cIn: c(256), cOut: c(256), k: 3, s: 2),
            C2fBlock.c3k2(cIn: c(256), cOut: c(512), n: r(2), c3k: forced, e: 0.25),
            ConvBlock(cIn: c(512), cOut: c(512), k: 3, s: 2),
            C2fBlock.c3k2(cIn: c(512), cOut: c(512), n: r(2), c3k: true),
            ConvBlock(cIn: c(512), cOut: c(1024), k: 3, s: 2),
            C2fBlock.c3k2(cIn: c(1024), cOut: c(1024), n: r(2), c3k: true)
        )
    }
}
#endif // canImport(MLX)
