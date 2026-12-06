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

/// Neck feature maps for detection head input (head_p3, head_p4, head_p5).
public struct YOLONeckOutput {
    /// P3 neck output (stride 8, 80x80x64).
    public let headP3: MLXArray
    /// P4 neck output (stride 16, 40x40x128).
    public let headP4: MLXArray
    /// P5 neck output (stride 32, 20x20x256).
    public let headP5: MLXArray

    /// Creates a YOLONeckOutput container.
    /// - Parameters:
    ///   - headP3: P3 neck feature map tensor.
    ///   - headP4: P4 neck feature map tensor.
    ///   - headP5: P5 neck feature map tensor.
    public init(headP3: MLXArray, headP4: MLXArray, headP5: MLXArray) {
        self.headP3 = headP3
        self.headP4 = headP4
        self.headP5 = headP5
    }
}

/// PANet Feature Pyramid Network (Neck) for YOLOv8n.
public class YOLONeck: Module {
    @ModuleInfo public var upsample: Upsample
    @ModuleInfo public var c2f_p4: C2fBlock   // 384 -> 128, n=1
    @ModuleInfo public var c2f_p3: C2fBlock   // 192 -> 64, n=1
    @ModuleInfo public var conv_p4: ConvBlock  // 64 -> 64, s=2
    @ModuleInfo public var c2f_n4: C2fBlock   // 192 -> 128, n=1
    @ModuleInfo public var conv_p5: ConvBlock  // 128 -> 128, s=2
    @ModuleInfo public var c2f_n5: C2fBlock   // 384 -> 256, n=1
    /// Ultralytics layer index of ``c2f_p4`` (`12` for YOLOv8, `13` for YOLO11); later layers follow it.
    let firstLayer: Int

    /// Initializes a new YOLONeck feature pyramid module.
    /// Creates the YOLOv8n neck.
    public override convenience init() {
        self.init(scale: .detection(.n))
    }

    /// Creates a YOLOv8 or YOLO11 PANet neck for any Ultralytics scale.
    ///
    /// YOLO11 scales build `C3k2` blocks (Ultralytics layers 13, 16, 19, 22) in place of `C2f`.
    /// - Parameter scale: Depth and width multipliers matching the backbone.
    public init(scale: YOLOScale) {
        let c = scale.channels, r = scale.repeats
        self.upsample = Upsample(scaleFactor: 2.0, mode: .nearest)
        if scale.architecture == .yolo11 {
            let forced = scale.forcesC3k
            self.firstLayer = 13
            self.c2f_p4 = C2fBlock.c3k2(cIn: c(1024) + c(512), cOut: c(512), n: r(2), c3k: forced)
            self.c2f_p3 = C2fBlock.c3k2(cIn: c(512) + c(512), cOut: c(256), n: r(2), c3k: forced)
            self.conv_p4 = ConvBlock(cIn: c(256), cOut: c(256), k: 3, s: 2)
            self.c2f_n4 = C2fBlock.c3k2(cIn: c(256) + c(512), cOut: c(512), n: r(2), c3k: forced)
            self.conv_p5 = ConvBlock(cIn: c(512), cOut: c(512), k: 3, s: 2)
            self.c2f_n5 = C2fBlock.c3k2(cIn: c(512) + c(1024), cOut: c(1024), n: r(2), c3k: true)
            super.init()
            return
        }
        self.firstLayer = 12
        self.c2f_p4 = C2fBlock(cIn: c(1024) + c(512), cOut: c(512), n: r(3), shortcut: false)
        self.c2f_p3 = C2fBlock(cIn: c(512) + c(256), cOut: c(256), n: r(3), shortcut: false)
        self.conv_p4 = ConvBlock(cIn: c(256), cOut: c(256), k: 3, s: 2)
        self.c2f_n4 = C2fBlock(cIn: c(256) + c(512), cOut: c(512), n: r(3), shortcut: false)
        self.conv_p5 = ConvBlock(cIn: c(512), cOut: c(512), k: 3, s: 2)
        self.c2f_n5 = C2fBlock(cIn: c(512) + c(1024), cOut: c(1024), n: r(3), shortcut: false)
        super.init()
    }

    /// Evaluates forward pass over PANet feature pyramid.
    /// - Parameter backboneOut: Multi-scale feature map output from CSPDarknet backbone.
    /// - Returns: `YOLONeckOutput` containing fused head feature maps (P3, P4, P5).
    public func callAsFunction(_ backboneOut: YOLOBackboneOutput) -> YOLONeckOutput {
        let p3 = backboneOut.p3  // [B, 80, 80, 64]
        let p4 = backboneOut.p4  // [B, 40, 40, 128]
        let p5 = backboneOut.p5  // [B, 20, 20, 256]

        // Top-down path
        let p5_up = upsample(p5)                      // [B, 40, 40, 256]
        let cat_p4 = concatenated([p5_up, p4], axis: 3) // [B, 40, 40, 384]
        let n_p4 = c2f_p4(cat_p4)                       // [B, 40, 40, 128]

        let p4_up = upsample(n_p4)                     // [B, 80, 80, 128]
        let cat_p3 = concatenated([p4_up, p3], axis: 3) // [B, 80, 80, 192]
        let headP3 = c2f_p3(cat_p3)                    // [B, 80, 80, 64]  (stride 8)

        // Bottom-up path
        let p3_down = conv_p4(headP3)                  // [B, 40, 40, 64]
        let cat_n4 = concatenated([p3_down, n_p4], axis: 3) // [B, 40, 40, 192]
        let headP4 = c2f_n4(cat_n4)                    // [B, 40, 40, 128] (stride 16)

        let p4_down = conv_p5(headP4)                  // [B, 20, 20, 128]
        let cat_n5 = concatenated([p4_down, p5], axis: 3)   // [B, 20, 20, 384]
        let headP5 = c2f_n5(cat_n5)                    // [B, 20, 20, 256] (stride 32)

        return YOLONeckOutput(headP3: headP3, headP4: headP4, headP5: headP5)
    }

    /// Loads weights for the PANet feature pyramid from the given loader.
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
        let f = firstLayer
        loader.mapC2f("\(prefix).\(f)", to: "c2f_p4", into: &params)
        loader.mapC2f("\(prefix).\(f + 3)", to: "c2f_p3", into: &params)
        loader.mapConvBlock("\(prefix).\(f + 4)", to: "conv_p4", into: &params)
        loader.mapC2f("\(prefix).\(f + 6)", to: "c2f_n4", into: &params)
        loader.mapConvBlock("\(prefix).\(f + 7)", to: "conv_p5", into: &params)
        loader.mapC2f("\(prefix).\(f + 9)", to: "c2f_n5", into: &params)
        return params
    }
}
#endif // canImport(MLX)
