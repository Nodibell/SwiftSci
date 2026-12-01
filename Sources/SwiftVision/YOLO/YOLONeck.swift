import Foundation
import MLX
import MLXNN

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

    /// Initializes a new YOLONeck feature pyramid module.
    public override init() {
        self.upsample = Upsample(scaleFactor: 2.0, mode: .nearest)
        self.c2f_p4 = C2fBlock(cIn: 384, cOut: 128, n: 1, shortcut: false)
        self.c2f_p3 = C2fBlock(cIn: 192, cOut: 64, n: 1, shortcut: false)
        self.conv_p4 = ConvBlock(cIn: 64, cOut: 64, k: 3, s: 2)
        self.c2f_n4 = C2fBlock(cIn: 192, cOut: 128, n: 1, shortcut: false)
        self.conv_p5 = ConvBlock(cIn: 128, cOut: 128, k: 3, s: 2)
        self.c2f_n5 = C2fBlock(cIn: 384, cOut: 256, n: 1, shortcut: false)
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

        func mapC2f(srcPfx: String, dstName: String) {
            if let w = loader.get("\(srcPfx).cv1.conv.weight") { params["\(dstName).cv1.conv.weight"] = w }
            if let w = loader.get("\(srcPfx).cv1.bn.weight") { params["\(dstName).cv1.bn.weight"] = w }
            if let b = loader.get("\(srcPfx).cv1.bn.bias") { params["\(dstName).cv1.bn.bias"] = b }
            if let w = loader.get("\(srcPfx).cv2.conv.weight") { params["\(dstName).cv2.conv.weight"] = w }
            if let w = loader.get("\(srcPfx).cv2.bn.weight") { params["\(dstName).cv2.bn.weight"] = w }
            if let b = loader.get("\(srcPfx).cv2.bn.bias") { params["\(dstName).cv2.bn.bias"] = b }

            for mIdx in 0..<10 {
                if let w = loader.get("\(srcPfx).m.\(mIdx).cv1.conv.weight") { params["\(dstName).bottleneckList.\(mIdx).cv1.conv.weight"] = w }
                if let w = loader.get("\(srcPfx).m.\(mIdx).cv1.bn.weight") { params["\(dstName).bottleneckList.\(mIdx).cv1.bn.weight"] = w }
                if let b = loader.get("\(srcPfx).m.\(mIdx).cv1.bn.bias") { params["\(dstName).bottleneckList.\(mIdx).cv1.bn.bias"] = b }
                if let w = loader.get("\(srcPfx).m.\(mIdx).cv2.conv.weight") { params["\(dstName).bottleneckList.\(mIdx).cv2.conv.weight"] = w }
                if let w = loader.get("\(srcPfx).m.\(mIdx).cv2.bn.weight") { params["\(dstName).bottleneckList.\(mIdx).cv2.bn.weight"] = w }
                if let b = loader.get("\(srcPfx).m.\(mIdx).cv2.bn.bias") { params["\(dstName).bottleneckList.\(mIdx).cv2.bn.bias"] = b }
            }
        }

        func mapConv(srcPfx: String, dstName: String) {
            if let w = loader.get("\(srcPfx).conv.weight") { params["\(dstName).conv.weight"] = w }
            if let b = loader.get("\(srcPfx).conv.bias") { params["\(dstName).conv.bias"] = b }
            if let w = loader.get("\(srcPfx).bn.weight") { params["\(dstName).bn.weight"] = w }
            if let b = loader.get("\(srcPfx).bn.bias") { params["\(dstName).bn.bias"] = b }
            if let rm = loader.get("\(srcPfx).bn.running_mean") { params["\(dstName).bn.runningMean"] = rm }
            if let rv = loader.get("\(srcPfx).bn.running_var") { params["\(dstName).bn.runningVar"] = rv }
        }

        mapC2f(srcPfx: "\(prefix).12", dstName: "c2f_p4")
        mapC2f(srcPfx: "\(prefix).15", dstName: "c2f_p3")
        mapConv(srcPfx: "\(prefix).16", dstName: "conv_p4")
        mapC2f(srcPfx: "\(prefix).18", dstName: "c2f_n4")
        mapConv(srcPfx: "\(prefix).19", dstName: "conv_p5")
        mapC2f(srcPfx: "\(prefix).21", dstName: "c2f_n5")

        return params
    }
}
