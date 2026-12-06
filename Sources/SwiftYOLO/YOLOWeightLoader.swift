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

/// Model weight loader for YOLOv8 neural network inference.
/// Parses and maps dictionary tensors (`[String: MLXArray]`) exported from Safetensors or ONNX models.
public struct YOLOWeightLoader {
    /// Raw tensor weights dictionary keyed by layer name.
    public let weights: [String: MLXArray]
    
    /// Creates a new weight loader instance.
    /// - Parameter weights: Dictionary of tensor weights keyed by parameter path.
    public init(weights: [String: MLXArray]) {
        self.weights = weights
    }

    /// Loads model weights from binary ONNX Protobuf data payload.
    /// - Parameter data: Raw `.onnx` file binary data.
    /// - Returns: `YOLOWeightLoader` instance with parsed tensor dictionary.
    public static func loadFromONNX(data: Data) -> YOLOWeightLoader {
        let parsed = ONNXWeightReader.parse(data: data)
        return YOLOWeightLoader(weights: parsed)
    }

    /// Retrieves a weight array for a given key path.
    /// - Parameter key: Parameter path (e.g. `model.0.conv.weight`).
    /// - Returns: The `MLXArray` tensor if present.
    public func get(_ key: String) -> MLXArray? {
        return weights[key] ?? weights[YOLOWeightLoader.normalizeKey(key)]
    }

    /// Normalizes Ultralytics PyTorch weight names into unified SwiftVision layer names.
    /// - Parameter key: PyTorch parameter key string.
    /// - Returns: Standardized layer path string.
    public static func normalizeKey(_ key: String) -> String {
        var k = key
        if k.hasPrefix("model.model.") {
            k = String(k.dropFirst(12))
        } else if k.hasPrefix("model.") {
            k = String(k.dropFirst(6))
        }
        return k
    }
}

extension YOLOWeightLoader {
    /// Maps every parameter of one `ConvBlock` (convolution weight and optional fused bias, plus BatchNorm affine
    /// parameters and running statistics) from checkpoint prefix `source` to module path `destination`.
    func mapConvBlock(_ source: String, to destination: String, into params: inout [String: MLXArray]) {
        for suffix in ["conv.weight", "conv.bias", "bn.weight", "bn.bias", "bn.running_mean", "bn.running_var"] {
            if let value = get("\(source).\(suffix)") { params["\(destination).\(suffix)"] = value }
        }
    }

    /// Maps a `C2fBlock` (`cv1`, `cv2`, and up to `maxBottlenecks` inner blocks). Inner blocks are YOLOv8/YOLO11
    /// bottlenecks (`m.i.cv1`, `m.i.cv2`) or YOLO11 `C3k` blocks (`m.i.cv1`–`cv3` and `m.i.m.j`).
    func mapC2f(_ source: String, to destination: String, into params: inout [String: MLXArray], maxBottlenecks: Int = 10) {
        mapConvBlock("\(source).cv1", to: "\(destination).cv1", into: &params)
        mapConvBlock("\(source).cv2", to: "\(destination).cv2", into: &params)
        for index in 0..<maxBottlenecks {
            let from = "\(source).m.\(index)", to = "\(destination).bottleneckList.\(index)"
            for conv in ["cv1", "cv2", "cv3"] {
                mapConvBlock("\(from).\(conv)", to: "\(to).\(conv)", into: &params)
            }
            for inner in 0..<maxBottlenecks {
                mapConvBlock("\(from).m.\(inner).cv1", to: "\(to).m.\(inner).cv1", into: &params)
                mapConvBlock("\(from).m.\(inner).cv2", to: "\(to).m.\(inner).cv2", into: &params)
            }
        }
    }

    /// Maps a YOLO11 `C2PSABlock` (`cv1`, `cv2`, and `blocks` ``PSABlock``s with attention and feed-forward convs).
    func mapC2PSA(_ source: String, to destination: String, blocks: Int, into params: inout [String: MLXArray]) {
        mapConvBlock("\(source).cv1", to: "\(destination).cv1", into: &params)
        mapConvBlock("\(source).cv2", to: "\(destination).cv2", into: &params)
        for index in 0..<blocks {
            let from = "\(source).m.\(index)", to = "\(destination).m.\(index)"
            for conv in ["attn.qkv", "attn.proj", "attn.pe", "ffn.0", "ffn.1"] {
                mapConvBlock("\(from).\(conv)", to: "\(to).\(conv)", into: &params)
            }
        }
    }
}

extension YOLOWeightLoader {
    /// BatchNorm epsilon of every SwiftSci `ConvBlock`.
    static let convBlockBatchNormEpsilon: Float = 1e-3

    /// Re-expresses BatchNorm running variances trained with `epsilon` for `ConvBlock`'s epsilon, so
    /// `running_var' + 1e-3 = running_var + epsilon` and inference is unchanged. Ultralytics classification models use
    /// PyTorch's default `1e-5`; detection models use `1e-3`, for which nothing changes.
    static func adjustingBatchNormEpsilon(_ params: [String: MLXArray], from epsilon: Float) -> [String: MLXArray] {
        let shift = epsilon - convBlockBatchNormEpsilon
        guard shift != 0 else { return params }
        var result = params
        for (key, value) in params where key.hasSuffix(".bn.running_var") {
            result[key] = value.asType(.float32) + shift
        }
        return result
    }
}
#endif // canImport(MLX)
