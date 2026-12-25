// SPDX-License-Identifier: Apache-2.0
// Ported from YOLOX (Megvii), Apache-2.0: yolox/models/darknet.py (CSPDarknet)
// and yolox/models/yolo_pafpn.py (YOLOPAFPN)
// https://github.com/Megvii-BaseDetection/YOLOX/tree/6ddff4824372906469a7fae2dc3206c7aa4bbaee/yolox/models
// Copyright (c) Megvii Inc. All rights reserved.
// Changed for SwiftSci: translated from PyTorch to Swift/MLX, with NHWC tensors instead of NCHW.
// See NOTICE and LICENSE-APACHE-2.0.

#if canImport(MLX)
import MLX
import MLXNN

/// Python's `round`, which rounds halves to even.
func pythonRound(_ value: Double) -> Int {
    Int(value.rounded(.toNearestOrEven))
}

/// `CSPDarknet`: the backbone. Returns the `dark3`, `dark4` and `dark5` features
/// (strides 8, 16 and 32).
final class CSPDarknet: Module {
    let stem: Focus
    let dark2: [YOLOXLayer]
    let dark3: [YOLOXLayer]
    let dark4: [YOLOXLayer]
    let dark5: [YOLOXLayer]

    init(depth: Double, width: Double, depthwise: Bool = false, activation: YOLOXActivation = .silu) {
        let base = Int(width * 64)
        let baseDepth = max(pythonRound(depth * 3), 1)
        func conv(_ i: Int, _ o: Int) -> YOLOXLayer {
            makeConv(i, o, kernelSize: 3, stride: 2, depthwise: depthwise, activation: activation)
        }
        stem = Focus(3, base, kernelSize: 3, activation: activation)
        dark2 = [
            conv(base, base * 2),
            CSPLayer(base * 2, base * 2, n: baseDepth, depthwise: depthwise, activation: activation),
        ]
        dark3 = [
            conv(base * 2, base * 4),
            CSPLayer(base * 4, base * 4, n: baseDepth * 3, depthwise: depthwise, activation: activation),
        ]
        dark4 = [
            conv(base * 4, base * 8),
            CSPLayer(base * 8, base * 8, n: baseDepth * 3, depthwise: depthwise, activation: activation),
        ]
        dark5 = [
            conv(base * 8, base * 16),
            SPPBottleneck(base * 16, base * 16, activation: activation),
            CSPLayer(base * 16, base * 16, n: baseDepth, shortcut: false, depthwise: depthwise,
                     activation: activation),
        ]
    }

    func callAsFunction(_ x: MLXArray) -> (dark3: MLXArray, dark4: MLXArray, dark5: MLXArray) {
        func run(_ layers: [YOLOXLayer], _ x: MLXArray) -> MLXArray {
            layers.reduce(x) { $1($0) }
        }
        let d2 = run(dark2, stem(x))
        let d3 = run(dark3, d2)
        let d4 = run(dark4, d3)
        let d5 = run(dark5, d4)
        return (d3, d4, d5)
    }
}

/// Doubles the height and width of an NHWC tensor by repeating each pixel
/// (`nn.Upsample(scale_factor=2, mode="nearest")`).
func upsampleNearest2x(_ x: MLXArray) -> MLXArray {
    let (n, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
    let expanded = broadcast(x.reshaped([n, h, 1, w, 1, c]), to: [n, h, 2, w, 2, c])
    return expanded.reshaped([n, h * 2, w * 2, c])
}

/// `YOLOPAFPN`: the backbone plus a top-down and bottom-up feature pyramid.
/// Returns features at strides 8, 16 and 32.
final class YOLOPAFPN: Module {
    let backbone: CSPDarknet
    @ModuleInfo(key: "lateral_conv0") var lateralConv0: BaseConv
    @ModuleInfo(key: "C3_p4") var c3P4: CSPLayer
    @ModuleInfo(key: "reduce_conv1") var reduceConv1: BaseConv
    @ModuleInfo(key: "C3_p3") var c3P3: CSPLayer
    @ModuleInfo(key: "bu_conv2") var buConv2: YOLOXLayer
    @ModuleInfo(key: "C3_n3") var c3N3: CSPLayer
    @ModuleInfo(key: "bu_conv1") var buConv1: YOLOXLayer
    @ModuleInfo(key: "C3_n4") var c3N4: CSPLayer

    init(depth: Double, width: Double, inChannels: [Int] = [256, 512, 1024], depthwise: Bool = false,
         activation: YOLOXActivation = .silu) {
        let c0 = Int(Double(inChannels[0]) * width)
        let c1 = Int(Double(inChannels[1]) * width)
        let c2 = Int(Double(inChannels[2]) * width)
        let n = pythonRound(3 * depth)
        backbone = CSPDarknet(depth: depth, width: width, depthwise: depthwise, activation: activation)
        _lateralConv0.wrappedValue = BaseConv(c2, c1, kernelSize: 1, stride: 1, activation: activation)
        _c3P4.wrappedValue = CSPLayer(Int(Double(2 * inChannels[1]) * width), c1, n: n, shortcut: false,
                                      depthwise: depthwise, activation: activation)
        _reduceConv1.wrappedValue = BaseConv(c1, c0, kernelSize: 1, stride: 1, activation: activation)
        _c3P3.wrappedValue = CSPLayer(Int(Double(2 * inChannels[0]) * width), c0, n: n, shortcut: false,
                                      depthwise: depthwise, activation: activation)
        _buConv2.wrappedValue = makeConv(c0, c0, kernelSize: 3, stride: 2, depthwise: depthwise,
                                         activation: activation)
        _c3N3.wrappedValue = CSPLayer(Int(Double(2 * inChannels[0]) * width), c1, n: n, shortcut: false,
                                      depthwise: depthwise, activation: activation)
        _buConv1.wrappedValue = makeConv(c1, c1, kernelSize: 3, stride: 2, depthwise: depthwise,
                                         activation: activation)
        _c3N4.wrappedValue = CSPLayer(Int(Double(2 * inChannels[1]) * width), c2, n: n, shortcut: false,
                                      depthwise: depthwise, activation: activation)
    }

    func callAsFunction(_ x: MLXArray) -> [MLXArray] {
        let (x2, x1, x0) = backbone(x)

        let fpnOut0 = lateralConv0(x0)
        var fOut0 = concatenated([upsampleNearest2x(fpnOut0), x1], axis: -1)
        fOut0 = c3P4(fOut0)

        let fpnOut1 = reduceConv1(fOut0)
        let fOut1 = concatenated([upsampleNearest2x(fpnOut1), x2], axis: -1)
        let panOut2 = c3P3(fOut1)

        let pOut1 = concatenated([buConv2(panOut2), fpnOut1], axis: -1)
        let panOut1 = c3N3(pOut1)

        let pOut0 = concatenated([buConv1(panOut1), fpnOut0], axis: -1)
        let panOut0 = c3N4(pOut0)

        return [panOut2, panOut1, panOut0]
    }
}
#endif
