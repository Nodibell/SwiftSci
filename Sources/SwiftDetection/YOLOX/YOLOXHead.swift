// SPDX-License-Identifier: Apache-2.0
// Ported from YOLOX (Megvii), Apache-2.0: yolox/models/yolo_head.py
// (YOLOXHead.__init__, the inference branch of forward, and decode_outputs)
// https://github.com/Megvii-BaseDetection/YOLOX/blob/6ddff4824372906469a7fae2dc3206c7aa4bbaee/yolox/models/yolo_head.py
// Copyright (c) Megvii Inc. All rights reserved.
// Changed for SwiftSci: translated from PyTorch to Swift/MLX, with NHWC tensors instead of NCHW;
// the training branch (losses, SimOTA) is not part of this file.
// See NOTICE and LICENSE-APACHE-2.0.

#if canImport(MLX)
import MLX
import MLXNN

/// `YOLOXHead`: the decoupled head. For each pyramid level, a 1x1 stem, then separate
/// classification and regression branches; the regression branch also predicts objectness.
final class YOLOXHead: Module {
    let numClasses: Int
    let strides: [Int]

    let stems: [BaseConv]
    @ModuleInfo(key: "cls_convs") var clsConvs: [[YOLOXLayer]]
    @ModuleInfo(key: "reg_convs") var regConvs: [[YOLOXLayer]]
    @ModuleInfo(key: "cls_preds") var clsPreds: [Conv2d]
    @ModuleInfo(key: "reg_preds") var regPreds: [Conv2d]
    @ModuleInfo(key: "obj_preds") var objPreds: [Conv2d]

    init(numClasses: Int, width: Double, strides: [Int] = [8, 16, 32],
         inChannels: [Int] = [256, 512, 1024], depthwise: Bool = false,
         activation: YOLOXActivation = .silu) {
        self.numClasses = numClasses
        self.strides = strides
        let hidden = Int(256 * width)
        func branch() -> [YOLOXLayer] {
            (0..<2).map { _ in
                makeConv(hidden, hidden, kernelSize: 3, stride: 1, depthwise: depthwise, activation: activation)
            }
        }
        func pred(_ outChannels: Int) -> Conv2d {
            Conv2d(inputChannels: hidden, outputChannels: outChannels, kernelSize: 1, stride: 1, padding: 0)
        }
        stems = inChannels.map {
            BaseConv(Int(Double($0) * width), hidden, kernelSize: 1, stride: 1, activation: activation)
        }
        _clsConvs.wrappedValue = inChannels.map { _ in branch() }
        _regConvs.wrappedValue = inChannels.map { _ in branch() }
        _clsPreds.wrappedValue = inChannels.map { _ in pred(numClasses) }
        _regPreds.wrappedValue = inChannels.map { _ in pred(4) }
        _objPreds.wrappedValue = inChannels.map { _ in pred(1) }
    }

    /// Predictions before decoding: `[batch, anchors, 5 + classes]` with box offsets
    /// `(x, y, log w, log h)` in grid units, then sigmoid objectness and class scores.
    /// Anchors run level by level, row by row (as `decode_in_inference = False`).
    func rawOutputs(_ features: [MLXArray]) -> MLXArray {
        var outputs: [MLXArray] = []
        for (k, feature) in features.enumerated() {
            let x = stems[k](feature)
            let clsFeature = clsConvs[k].reduce(x) { $1($0) }
            let regFeature = regConvs[k].reduce(x) { $1($0) }
            let output = concatenated([
                regPreds[k](regFeature),
                sigmoid(objPreds[k](regFeature)),
                sigmoid(clsPreds[k](clsFeature)),
            ], axis: -1)
            outputs.append(output.reshaped([output.dim(0), -1, output.dim(3)]))
        }
        return concatenated(outputs, axis: 1)
    }

    /// `decode_outputs`: turns offsets into boxes `(cx, cy, w, h)` in input pixels.
    /// `sizes` are the `(height, width)` of each level's feature map.
    func decode(_ raw: MLXArray, sizes: [(Int, Int)]) -> MLXArray {
        var grids: [MLXArray] = []
        var levelStrides: [MLXArray] = []
        for ((h, w), stride) in zip(sizes, strides) {
            let xs = MLXArray(0..<w).asType(.float32)
            let ys = MLXArray(0..<h).asType(.float32)
            let gx = broadcast(xs.reshaped([1, w]), to: [h, w])
            let gy = broadcast(ys.reshaped([h, 1]), to: [h, w])
            grids.append(stacked([gx, gy], axis: -1).reshaped([1, h * w, 2]))
            levelStrides.append(MLXArray.full([1, h * w, 1], values: MLXArray(Float(stride))))
        }
        let grid = concatenated(grids, axis: 1)
        let stride = concatenated(levelStrides, axis: 1)
        return concatenated([
            (raw[.ellipsis, 0..<2] + grid) * stride,
            exp(raw[.ellipsis, 2..<4]) * stride,
            raw[.ellipsis, 4...],
        ], axis: -1)
    }
}
#endif
