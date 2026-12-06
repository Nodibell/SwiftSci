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

/// Raw predictions output by YOLOHead across all 8,400 anchor cells.
public struct YOLOHeadOutput {
    /// Bounding boxes in xyxy format [Batch, 8400, 4].
    public let boxes: MLXArray
    /// Class probabilities [Batch, 8400, numClasses].
    public let scores: MLXArray

    /// Creates a YOLOHeadOutput container.
    /// - Parameters:
    ///   - boxes: Decoded bounding box tensor [Batch, 8400, 4].
    ///   - scores: Classification probabilities tensor [Batch, 8400, numClasses].
    public init(boxes: MLXArray, scores: MLXArray) {
        self.boxes = boxes
        self.scores = scores
    }
}

/// Decoupled Anchor-free Detection Head with Distribution Focal Loss (DFL) decoding for YOLOv8n.
public class YOLOHead: Module {
    /// Number of object classification categories (defaults to 80 for COCO).
    public let numClasses: Int
    /// Distribution Focal Loss maximum regression bin count (default 16).
    public let regMax: Int

    // Scale 0 (P3, stride 8, cIn=64)
    @ModuleInfo public var cv2_0_0: ConvBlock
    @ModuleInfo public var cv2_0_1: ConvBlock
    @ModuleInfo public var cv2_0_2: Conv2d
    @ModuleInfo public var cv3_0_0: ConvBlock
    @ModuleInfo public var cv3_0_1: ConvBlock
    @ModuleInfo public var cv3_0_2: Conv2d

    // Scale 1 (P4, stride 16, cIn=128)
    @ModuleInfo public var cv2_1_0: ConvBlock
    @ModuleInfo public var cv2_1_1: ConvBlock
    @ModuleInfo public var cv2_1_2: Conv2d
    @ModuleInfo public var cv3_1_0: ConvBlock
    @ModuleInfo public var cv3_1_1: ConvBlock
    @ModuleInfo public var cv3_1_2: Conv2d

    // Scale 2 (P5, stride 32, cIn=256)
    @ModuleInfo public var cv2_2_0: ConvBlock
    @ModuleInfo public var cv2_2_1: ConvBlock
    @ModuleInfo public var cv2_2_2: Conv2d
    @ModuleInfo public var cv3_2_0: ConvBlock
    @ModuleInfo public var cv3_2_1: ConvBlock
    @ModuleInfo public var cv3_2_2: Conv2d

    // YOLO11 class branch: a 3×3 depthwise ConvBlock precedes each hidden 1×1 ConvBlock (`nil` for YOLOv8).
    @ModuleInfo public var cv3_0_0_dw: ConvBlock?
    @ModuleInfo public var cv3_0_1_dw: ConvBlock?
    @ModuleInfo public var cv3_1_0_dw: ConvBlock?
    @ModuleInfo public var cv3_1_1_dw: ConvBlock?
    @ModuleInfo public var cv3_2_0_dw: ConvBlock?
    @ModuleInfo public var cv3_2_1_dw: ConvBlock?

    /// Pre-computed DFL projection array [16] = [0, 1, 2, ..., 15]
    public let dflProj: MLXArray
    /// Architecture family of the class branch.
    public let architecture: YOLOArchitecture

    /// Initializes a decoupled detection head.
    /// - Parameters:
    ///   - numClasses: Target category count (default 80).
    ///   - regMax: Regression bin count (default 16).
    public convenience init(numClasses: Int = 80, regMax: Int = 16) {
        self.init(numClasses: numClasses, regMax: regMax, inputChannels: [64, 128, 256])
    }

    /// Creates a detection head for neck outputs with the given channel counts (P3, P4, P5).
    ///
    /// Branch widths follow Ultralytics `Detect`: regression `max(16, ch0 / 4, 4 × regMax)` and classification
    /// `max(ch0, min(numClasses, 100))`.
    /// - Parameters:
    ///   - numClasses: Number of object classes.
    ///   - regMax: Distribution Focal Loss bins per box side.
    ///   - inputChannels: Channels of the P3, P4, and P5 feature maps, e.g. `scale.channels(256)`, `(512)`, `(1024)`.
    public convenience init(numClasses: Int, regMax: Int = 16, inputChannels: [Int]) {
        self.init(numClasses: numClasses, regMax: regMax, inputChannels: inputChannels, architecture: .yolov8)
    }

    /// Creates a YOLOv8 or YOLO11 detection head for neck outputs with the given channel counts (P3, P4, P5).
    ///
    /// The YOLO11 class branch is `DWConv(x, 3) → Conv(c, 1) → DWConv(c, 3) → Conv(c, 1) → Conv2d(nc, 1)` per level
    /// (Ultralytics `Detect` with `legacy=False`); the box branch is the same as YOLOv8.
    /// - Parameters:
    ///   - numClasses: Number of object classes.
    ///   - regMax: Distribution Focal Loss bins per box side.
    ///   - inputChannels: Channels of the P3, P4, and P5 feature maps.
    ///   - architecture: Architecture family.
    public init(numClasses: Int, regMax: Int, inputChannels: [Int], architecture: YOLOArchitecture) {
        precondition(inputChannels.count == 3, "YOLOHead expects P3, P4, and P5 channel counts")
        self.architecture = architecture
        self.numClasses = numClasses
        self.regMax = regMax
        self.dflProj = MLXArray(Array(0..<regMax).map { Float($0) })

        let ch = inputChannels
        let cReg = max(16, ch[0] / 4, regMax * 4)
        let cCls = max(ch[0], min(numClasses, 100))

        // P3 Branch
        self.cv2_0_0 = ConvBlock(cIn: ch[0], cOut: cReg, k: 3, s: 1)
        self.cv2_0_1 = ConvBlock(cIn: cReg, cOut: cReg, k: 3, s: 1)
        self.cv2_0_2 = Conv2d(inputChannels: cReg, outputChannels: 4 * regMax, kernelSize: IntOrPair(1))
        (self.cv3_0_0_dw, self.cv3_0_0, self.cv3_0_1_dw, self.cv3_0_1) =
            Self.classBranch(input: ch[0], width: cCls, architecture: architecture)
        self.cv3_0_2 = Conv2d(inputChannels: cCls, outputChannels: numClasses, kernelSize: IntOrPair(1))

        // P4 Branch
        self.cv2_1_0 = ConvBlock(cIn: ch[1], cOut: cReg, k: 3, s: 1)
        self.cv2_1_1 = ConvBlock(cIn: cReg, cOut: cReg, k: 3, s: 1)
        self.cv2_1_2 = Conv2d(inputChannels: cReg, outputChannels: 4 * regMax, kernelSize: IntOrPair(1))
        (self.cv3_1_0_dw, self.cv3_1_0, self.cv3_1_1_dw, self.cv3_1_1) =
            Self.classBranch(input: ch[1], width: cCls, architecture: architecture)
        self.cv3_1_2 = Conv2d(inputChannels: cCls, outputChannels: numClasses, kernelSize: IntOrPair(1))

        // P5 Branch
        self.cv2_2_0 = ConvBlock(cIn: ch[2], cOut: cReg, k: 3, s: 1)
        self.cv2_2_1 = ConvBlock(cIn: cReg, cOut: cReg, k: 3, s: 1)
        self.cv2_2_2 = Conv2d(inputChannels: cReg, outputChannels: 4 * regMax, kernelSize: IntOrPair(1))
        (self.cv3_2_0_dw, self.cv3_2_0, self.cv3_2_1_dw, self.cv3_2_1) =
            Self.classBranch(input: ch[2], width: cCls, architecture: architecture)
        self.cv3_2_2 = Conv2d(inputChannels: cCls, outputChannels: numClasses, kernelSize: IntOrPair(1))

        super.init()
    }

    /// Evaluates decoupled classification and DFL bounding box regression over all 8,400 anchor cells.
    /// - Parameter neckOut: Feature pyramid output maps from YOLONeck.
    /// - Returns: `YOLOHeadOutput` containing decoded bounding boxes and class scores.
    public func callAsFunction(_ neckOut: YOLONeckOutput) -> YOLOHeadOutput {
        let inputs = [neckOut.headP3, neckOut.headP4, neckOut.headP5]
        let strides: [Float] = [8.0, 16.0, 32.0]
        let batchSize = inputs[0].dim(0)

        var allDecodedBoxes = [MLXArray]()
        var allScores = [MLXArray]()

        for i in 0..<3 {
            let feat = inputs[i]
            let stride = strides[i]
            let h = feat.dim(1)
            let w = feat.dim(2)

            // Box regression branch
            let regFeat: MLXArray
            if i == 0 {
                regFeat = cv2_0_2(cv2_0_1(cv2_0_0(feat)))
            } else if i == 1 {
                regFeat = cv2_1_2(cv2_1_1(cv2_1_0(feat)))
            } else {
                regFeat = cv2_2_2(cv2_2_1(cv2_2_0(feat)))
            }

            // Classification branch
            let clsFeat = classLogits(level: i, feat)

            // Reshape regFeat [B, H, W, 4*16] -> [B, H*W, 4, 16]
            let regReshaped = regFeat.reshaped(batchSize, h * w, 4, regMax)
            let regSoftmax = softmax(regReshaped, axis: -1)
            // Dot product with dflProj [16] -> [B, H*W, 4]
            let distances = matmul(regSoftmax, dflProj.reshaped(regMax, 1)).reshaped(batchSize, h * w, 4)

            // Sigmoid class scores [B, H, W, numClasses] -> [B, H*W, numClasses]
            let scores = sigmoid(clsFeat.reshaped(batchSize, h * w, numClasses))

            // Build anchor center grid coordinates for (H, W) at this stride
            var gridX = [Float]()
            var gridY = [Float]()
            gridX.reserveCapacity(h * w)
            gridY.reserveCapacity(h * w)

            for gy in 0..<h {
                for gx in 0..<w {
                    gridX.append((Float(gx) + 0.5) * stride)
                    gridY.append((Float(gy) + 0.5) * stride)
                }
            }

            let cx = MLXArray(gridX).reshaped(1, h * w, 1)
            let cy = MLXArray(gridY).reshaped(1, h * w, 1)

            let distL = distances[.ellipsis, 0].reshaped(batchSize, h * w, 1) * stride
            let distT = distances[.ellipsis, 1].reshaped(batchSize, h * w, 1) * stride
            let distR = distances[.ellipsis, 2].reshaped(batchSize, h * w, 1) * stride
            let distB = distances[.ellipsis, 3].reshaped(batchSize, h * w, 1) * stride

            let xMin = cx - distL
            let yMin = cy - distT
            let xMax = cx + distR
            let yMax = cy + distB

            let decodedBoxes = concatenated([xMin, yMin, xMax, yMax], axis: 2)

            allDecodedBoxes.append(decodedBoxes)
            allScores.append(scores)
        }

        let totalBoxes = concatenated(allDecodedBoxes, axis: 1)
        let totalScores = concatenated(allScores, axis: 1)

        return YOLOHeadOutput(boxes: totalBoxes, scores: totalScores)
    }

    /// Loads weights for the decoupled detection head from the given loader.
    /// - Parameters:
    ///   - loader: The YOLO weight loader providing tensors.
    ///   - prefix: The key prefix in the weight dictionary.
    public func loadWeights(from loader: YOLOWeightLoader, prefix: String = "model.22") {
        let params = weightParameters(from: loader, prefix: prefix)
        if !params.isEmpty {
            self.update(parameters: NestedDictionary.unflattened(params))
        }
    }

    /// Maps checkpoint tensors under `prefix` to this module's parameter paths without applying them.
    func weightParameters(from loader: YOLOWeightLoader, prefix: String) -> [String: MLXArray] {
        var params: [String: MLXArray] = [:]

        func mapConvBlock(srcPfx: String, dstName: String) {
            if let w = loader.get("\(srcPfx).conv.weight") { params["\(dstName).conv.weight"] = w }
            if let b = loader.get("\(srcPfx).conv.bias") { params["\(dstName).conv.bias"] = b }
            if let w = loader.get("\(srcPfx).bn.weight") { params["\(dstName).bn.weight"] = w }
            if let b = loader.get("\(srcPfx).bn.bias") { params["\(dstName).bn.bias"] = b }
            if let rm = loader.get("\(srcPfx).bn.running_mean") { params["\(dstName).bn.running_mean"] = rm }
            if let rv = loader.get("\(srcPfx).bn.running_var") { params["\(dstName).bn.running_var"] = rv }
        }

        func mapConv2d(srcPfx: String, dstName: String) {
            if let w = loader.get("\(srcPfx).weight") { params["\(dstName).weight"] = w }
            if let b = loader.get("\(srcPfx).bias") { params["\(dstName).bias"] = b }
        }

        // P3 scale (scale 0)
        mapConvBlock(srcPfx: "\(prefix).cv2.0.0", dstName: "cv2_0_0")
        mapConvBlock(srcPfx: "\(prefix).cv2.0.1", dstName: "cv2_0_1")
        mapConv2d(srcPfx: "\(prefix).cv2.0.2", dstName: "cv2_0_2")
        if architecture == .yolo11 {
            mapConvBlock(srcPfx: "\(prefix).cv3.0.0.0", dstName: "cv3_0_0_dw")
            mapConvBlock(srcPfx: "\(prefix).cv3.0.0.1", dstName: "cv3_0_0")
            mapConvBlock(srcPfx: "\(prefix).cv3.0.1.0", dstName: "cv3_0_1_dw")
            mapConvBlock(srcPfx: "\(prefix).cv3.0.1.1", dstName: "cv3_0_1")
        } else {
            mapConvBlock(srcPfx: "\(prefix).cv3.0.0", dstName: "cv3_0_0")
            mapConvBlock(srcPfx: "\(prefix).cv3.0.1", dstName: "cv3_0_1")
        }
        mapConv2d(srcPfx: "\(prefix).cv3.0.2", dstName: "cv3_0_2")

        // P4 scale (scale 1)
        mapConvBlock(srcPfx: "\(prefix).cv2.1.0", dstName: "cv2_1_0")
        mapConvBlock(srcPfx: "\(prefix).cv2.1.1", dstName: "cv2_1_1")
        mapConv2d(srcPfx: "\(prefix).cv2.1.2", dstName: "cv2_1_2")
        if architecture == .yolo11 {
            mapConvBlock(srcPfx: "\(prefix).cv3.1.0.0", dstName: "cv3_1_0_dw")
            mapConvBlock(srcPfx: "\(prefix).cv3.1.0.1", dstName: "cv3_1_0")
            mapConvBlock(srcPfx: "\(prefix).cv3.1.1.0", dstName: "cv3_1_1_dw")
            mapConvBlock(srcPfx: "\(prefix).cv3.1.1.1", dstName: "cv3_1_1")
        } else {
            mapConvBlock(srcPfx: "\(prefix).cv3.1.0", dstName: "cv3_1_0")
            mapConvBlock(srcPfx: "\(prefix).cv3.1.1", dstName: "cv3_1_1")
        }
        mapConv2d(srcPfx: "\(prefix).cv3.1.2", dstName: "cv3_1_2")

        // P5 scale (scale 2)
        mapConvBlock(srcPfx: "\(prefix).cv2.2.0", dstName: "cv2_2_0")
        mapConvBlock(srcPfx: "\(prefix).cv2.2.1", dstName: "cv2_2_1")
        mapConv2d(srcPfx: "\(prefix).cv2.2.2", dstName: "cv2_2_2")
        if architecture == .yolo11 {
            mapConvBlock(srcPfx: "\(prefix).cv3.2.0.0", dstName: "cv3_2_0_dw")
            mapConvBlock(srcPfx: "\(prefix).cv3.2.0.1", dstName: "cv3_2_0")
            mapConvBlock(srcPfx: "\(prefix).cv3.2.1.0", dstName: "cv3_2_1_dw")
            mapConvBlock(srcPfx: "\(prefix).cv3.2.1.1", dstName: "cv3_2_1")
        } else {
            mapConvBlock(srcPfx: "\(prefix).cv3.2.0", dstName: "cv3_2_0")
            mapConvBlock(srcPfx: "\(prefix).cv3.2.1", dstName: "cv3_2_1")
        }
        mapConv2d(srcPfx: "\(prefix).cv3.2.2", dstName: "cv3_2_2")

        return params
    }
}

extension YOLOHead {
    /// Hidden class-branch modules of one level: `(depthwise0, conv0, depthwise1, conv1)`. YOLOv8 uses two 3×3
    /// ConvBlocks; YOLO11 a 3×3 depthwise ConvBlock before each 1×1 ConvBlock.
    static func classBranch(input: Int, width: Int, architecture: YOLOArchitecture)
        -> (ConvBlock?, ConvBlock, ConvBlock?, ConvBlock) {
        switch architecture {
        case .yolov8:
            return (nil, ConvBlock(cIn: input, cOut: width, k: 3, s: 1), nil, ConvBlock(cIn: width, cOut: width, k: 3, s: 1))
        case .yolo11:
            return (ConvBlock(cIn: input, cOut: input, k: 3, s: 1, p: nil, g: input, activates: true),
                    ConvBlock(cIn: input, cOut: width, k: 1, s: 1),
                    ConvBlock(cIn: width, cOut: width, k: 3, s: 1, p: nil, g: width, activates: true),
                    ConvBlock(cIn: width, cOut: width, k: 1, s: 1))
        }
    }

    /// Hidden class-branch modules of `level` in evaluation order, followed by the final 1×1 convolution.
    func classBranchModules(level: Int) -> (hidden: [ConvBlock], final: Conv2d) {
        let (dw0, c0, dw1, c1, final): (ConvBlock?, ConvBlock, ConvBlock?, ConvBlock, Conv2d) = switch level {
        case 0: (cv3_0_0_dw, cv3_0_0, cv3_0_1_dw, cv3_0_1, cv3_0_2)
        case 1: (cv3_1_0_dw, cv3_1_0, cv3_1_1_dw, cv3_1_1, cv3_1_2)
        default: (cv3_2_0_dw, cv3_2_0, cv3_2_1_dw, cv3_2_1, cv3_2_2)
        }
        return ([dw0, c0, dw1, c1].compactMap { $0 }, final)
    }

    /// Class logits `[B, H, W, numClasses]` of one level.
    func classLogits(level: Int, _ x: MLXArray) -> MLXArray {
        let (hidden, final) = classBranchModules(level: level)
        return final(hidden.reduce(x) { $1($0) })
    }

    /// Per-level raw outputs for training: box distribution logits `[B, H, W, 4·regMax]` and class logits
    /// `[B, H, W, numClasses]`, ordered P3, P4, P5.
    func rawOutputs(_ neckOut: YOLONeckOutput) -> [(distribution: MLXArray, logits: MLXArray)] {
        [
            (cv2_0_2(cv2_0_1(cv2_0_0(neckOut.headP3))), classLogits(level: 0, neckOut.headP3)),
            (cv2_1_2(cv2_1_1(cv2_1_0(neckOut.headP4))), classLogits(level: 1, neckOut.headP4)),
            (cv2_2_2(cv2_2_1(cv2_2_0(neckOut.headP5))), classLogits(level: 2, neckOut.headP5)),
        ]
    }

    /// Ultralytics `Detect.bias_init`: box logits start at 2 and class logits at the prior of about 5 objects per
    /// 640-pixel image, so training from scratch (or with a new class head) starts stable.
    func initializeBiases(imageSize: Int = 640) {
        let finals: [(Conv2d, Conv2d, Float)] = [(cv2_0_2, cv3_0_2, 8), (cv2_1_2, cv3_1_2, 16), (cv2_2_2, cv3_2_2, 32)]
        for (box, cls, stride) in finals {
            box.update(parameters: ModuleParameters.unflattened(["bias": MLXArray.full([4 * regMax], values: MLXArray(Float(2)))]))
            let prior = log(5 / Float(numClasses) / pow(Float(imageSize) / stride, 2))
            cls.update(parameters: ModuleParameters.unflattened(["bias": MLXArray.full([numClasses], values: MLXArray(prior))]))
        }
    }
}

extension YOLOHead {
    /// Width of the classification branch's hidden layers.
    var classBranchWidth: Int { cv3_0_0.conv.weight.dim(0) }

    /// Rebuilds the classification branch with `hiddenWidth` hidden channels (fresh weights, Ultralytics bias prior).
    ///
    /// Ultralytics sizes this branch `max(P3 channels, min(classes, 100))`, so fine-tuning a checkpoint to another
    /// class count changes it; Ultralytics keeps the checkpoint's width to transfer the hidden layers, and so does
    /// SwiftSci.
    func rebuildClassBranch(hiddenWidth: Int) {
        guard hiddenWidth != classBranchWidth else { return }
        let inputs = [cv3_0_0.conv.weight.dim(3), cv3_1_0.conv.weight.dim(3), cv3_2_0.conv.weight.dim(3)]
        var modules: [String: Module] = [:]
        for (level, input) in inputs.enumerated() {
            let (dw0, c0, dw1, c1) = Self.classBranch(input: input, width: hiddenWidth, architecture: architecture)
            if let dw0, let dw1 {
                modules["cv3_\(level)_0_dw"] = dw0
                modules["cv3_\(level)_1_dw"] = dw1
            }
            modules["cv3_\(level)_0"] = c0
            modules["cv3_\(level)_1"] = c1
            modules["cv3_\(level)_2"] = Conv2d(inputChannels: hiddenWidth, outputChannels: numClasses, kernelSize: IntOrPair(1))
        }
        update(modules: ModuleChildren.unflattened(modules))
        initializeBiases()
        train(training)
    }

    /// Hidden class-branch width stored in a parameter dictionary keyed by head paths (`cv3_0_0.conv.weight`, MLX
    /// layout), if present.
    static func classBranchWidth(in params: [String: MLXArray], prefix: String = "") -> Int? {
        params["\(prefix)cv3_0_0.conv.weight"]?.dim(0)
    }
}
#endif // canImport(MLX)
