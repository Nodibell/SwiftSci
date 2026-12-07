// SPDX-License-Identifier: AGPL-3.0-only
// Part of SwiftSci's YOLO implementation: a Swift/MLX port of Ultralytics YOLO
// (https://github.com/ultralytics/ultralytics, Copyright Ultralytics, AGPL-3.0).
// Unlike the rest of SwiftSci (MIT), this file is licensed under the GNU AGPL-3.0.
// See NOTICE and LICENSE-AGPL-3.0.

// SwiftYOLO runs on MLX; without it the module is empty.
#if canImport(MLX)
import Foundation
import SwiftVision

/// YOLOv8 model size, matching the Ultralytics `n`, `s`, `m`, `l`, and `x` variants.
public struct YOLOSize: RawRepresentable, CaseIterable, Sendable, Equatable, Hashable, Codable {
    /// Stable string identifier for the model size (`"n"`, `"s"`, `"m"`, `"l"`, or `"x"`).
    public let rawValue: String

    /// Creates a `YOLOSize` from its string identifier, returning `nil` for unknown sizes.
    public init?(rawValue: String) {
        switch rawValue {
        case "n", "s", "m", "l", "x":
            self.rawValue = rawValue
        default:
            return nil
        }
    }

    /// Nano.
    public static let n = YOLOSize(rawValue: "n")!
    /// Small.
    public static let s = YOLOSize(rawValue: "s")!
    /// Medium.
    public static let m = YOLOSize(rawValue: "m")!
    /// Large.
    public static let l = YOLOSize(rawValue: "l")!
    /// Extra large.
    public static let x = YOLOSize(rawValue: "x")!

    /// All standard Ultralytics sizes in ascending order (`n`, `s`, `m`, `l`, `x`).
    public static let allCases: [YOLOSize] = [.n, .s, .m, .l, .x]

    /// Encodes the size as a single string value.
    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }

    /// Decodes a size from its string raw value.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = try container.decode(String.self)
        guard let value = Self(rawValue: raw) else {
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Unknown YOLOSize rawValue: '\(raw)'"
            )
        }
        self = value
    }
}

/// Ultralytics architecture family of a ``YOLOScale``.
public struct YOLOArchitecture: RawRepresentable, CaseIterable, Sendable, Equatable, Hashable, Codable {
    /// Stable string identifier for the architecture family (`"yolov8"` or `"yolo11"`).
    public let rawValue: String

    /// Creates a `YOLOArchitecture` from its string identifier, returning `nil` for unknown architectures.
    public init?(rawValue: String) {
        switch rawValue {
        case "yolov8", "yolo11":
            self.rawValue = rawValue
        default:
            return nil
        }
    }

    /// YOLOv8: `C2f` blocks, `SPPF`, and a detection head at layer 22.
    public static let yolov8 = YOLOArchitecture(rawValue: "yolov8")!
    /// YOLO11: `C3k2` blocks, `SPPF` followed by `C2PSA` attention, and a detection head at layer 23 whose class
    /// branch uses depthwise convolutions.
    public static let yolo11 = YOLOArchitecture(rawValue: "yolo11")!

    /// All supported Ultralytics architecture families.
    public static let allCases: [YOLOArchitecture] = [.yolov8, .yolo11]

    /// Encodes the architecture as a single string value.
    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }

    /// Decodes an architecture from its string raw value.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = try container.decode(String.self)
        guard let value = Self(rawValue: raw) else {
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Unknown YOLOArchitecture rawValue: '\(raw)'"
            )
        }
        self = value
    }
}

/// Depth and width multipliers that derive a YOLOv8 or YOLO11 variant from the base architecture.
///
/// Channel counts follow Ultralytics: `ceil(min(c, maxChannels) × widthMultiple / 8) × 8`. Block repeats follow
/// `max(round(n × depthMultiple), 1)` for blocks whose base repeat count is greater than one.
public struct YOLOScale: Sendable, Equatable, Hashable, Codable {
    /// Variant size.
    public let size: YOLOSize
    /// Multiplier applied to block repeat counts.
    public let depthMultiple: Double
    /// Multiplier applied to channel counts.
    public let widthMultiple: Double
    /// Upper bound on base channel counts before the width multiplier.
    public let maxChannels: Int
    /// Architecture family (``YOLOArchitecture/yolov8`` unless created for YOLO11).
    public let architecture: YOLOArchitecture

    /// Creates a custom YOLOv8 scale.
    /// - Parameters:
    ///   - size: Variant label.
    ///   - depthMultiple: Multiplier applied to block repeat counts.
    ///   - widthMultiple: Multiplier applied to channel counts.
    ///   - maxChannels: Upper bound on base channel counts before the width multiplier.
    public init(size: YOLOSize, depthMultiple: Double, widthMultiple: Double, maxChannels: Int) {
        self.size = size
        self.depthMultiple = depthMultiple
        self.widthMultiple = widthMultiple
        self.maxChannels = maxChannels
        self.architecture = .yolov8
    }

    /// Creates a custom scale for an architecture family.
    /// - Parameters:
    ///   - size: Variant label. For YOLO11, `m`, `l`, and `x` use `C3k` inner blocks in every `C3k2` (Ultralytics).
    ///   - depthMultiple: Multiplier applied to block repeat counts.
    ///   - widthMultiple: Multiplier applied to channel counts.
    ///   - maxChannels: Upper bound on base channel counts before the width multiplier.
    ///   - architecture: Architecture family.
    public init(size: YOLOSize, depthMultiple: Double, widthMultiple: Double, maxChannels: Int,
                architecture: YOLOArchitecture) {
        self.size = size
        self.depthMultiple = depthMultiple
        self.widthMultiple = widthMultiple
        self.maxChannels = maxChannels
        self.architecture = architecture
    }

    private enum CodingKeys: String, CodingKey {
        case size, depthMultiple, widthMultiple, maxChannels, architecture
    }

    /// Decodes a scale; values written before YOLO11 support carry no architecture and decode as YOLOv8.
    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.size = try c.decode(YOLOSize.self, forKey: .size)
        self.depthMultiple = try c.decode(Double.self, forKey: .depthMultiple)
        self.widthMultiple = try c.decode(Double.self, forKey: .widthMultiple)
        self.maxChannels = try c.decode(Int.self, forKey: .maxChannels)
        self.architecture = try c.decodeIfPresent(YOLOArchitecture.self, forKey: .architecture) ?? .yolov8
    }

    /// Detection scales from Ultralytics `yolov8.yaml`.
    public static func detection(_ size: YOLOSize) -> YOLOScale {
        switch size {
        case .s: return YOLOScale(size: .s, depthMultiple: 0.33, widthMultiple: 0.50, maxChannels: 1024)
        case .m: return YOLOScale(size: .m, depthMultiple: 0.67, widthMultiple: 0.75, maxChannels: 768)
        case .l: return YOLOScale(size: .l, depthMultiple: 1.00, widthMultiple: 1.00, maxChannels: 512)
        case .x: return YOLOScale(size: .x, depthMultiple: 1.00, widthMultiple: 1.25, maxChannels: 512)
        default: return YOLOScale(size: .n, depthMultiple: 0.33, widthMultiple: 0.25, maxChannels: 1024)
        }
    }

    /// Detection scales of an architecture family: Ultralytics `yolov8.yaml` or `yolo11.yaml`.
    /// - Parameters:
    ///   - size: Model size.
    ///   - architecture: Architecture family.
    public static func detection(_ size: YOLOSize, architecture: YOLOArchitecture) -> YOLOScale {
        if architecture == .yolo11 {
            return yolo11(size)
        } else {
            return detection(size)
        }
    }

    /// Classification scales of an architecture family: Ultralytics `yolov8-cls.yaml` or `yolo11-cls.yaml`.
    /// - Parameters:
    ///   - size: Model size.
    ///   - architecture: Architecture family.
    public static func classification(_ size: YOLOSize, architecture: YOLOArchitecture) -> YOLOScale {
        if architecture == .yolo11 {
            return yolo11(size)
        } else {
            return classification(size)
        }
    }

    /// YOLO11 scales (`[depth, width, maxChannels]`), shared by `yolo11.yaml` and `yolo11-cls.yaml`.
    private static func yolo11(_ size: YOLOSize) -> YOLOScale {
        let (depth, width, maxChannels): (Double, Double, Int) = switch size {
        case .s: (0.50, 0.50, 1024)
        case .m: (0.50, 1.00, 512)
        case .l: (1.00, 1.00, 512)
        case .x: (1.00, 1.50, 512)
        default: (0.50, 0.25, 1024)
        }
        return YOLOScale(size: size, depthMultiple: depth, widthMultiple: width, maxChannels: maxChannels,
                           architecture: .yolo11)
    }

    /// Whether YOLO11 `C3k2` blocks use `C3k` inner blocks everywhere (Ultralytics forces this for `m`, `l`, `x`).
    var forcesC3k: Bool { architecture == .yolo11 && [.m, .l, .x].contains(size) }

    /// Ultralytics layer index of the detection head (`model.22` for YOLOv8, `model.23` for YOLO11).
    var detectionHeadIndex: Int { architecture == .yolo11 ? 23 : 22 }

    /// Ultralytics layer index of the classification head (`model.9` for YOLOv8, `model.10` for YOLO11).
    var classificationHeadIndex: Int { architecture == .yolo11 ? 10 : 9 }

    /// Architecture family and size, e.g. `YOLOv8n` or `YOLO11s`.
    ///
    /// Detection and classification models of the same family and size share a name here; use
    /// ``YOLOClassifier/modelName`` or ``YOLOCheckpointInfo/modelName`` for the `-cls` suffix.
    public var displayName: String { (architecture == .yolo11 ? "YOLO11" : "YOLOv8") + size.rawValue }

    /// Classification scales from Ultralytics `yolov8-cls.yaml`.
    public static func classification(_ size: YOLOSize) -> YOLOScale {
        let detection = YOLOScale.detection(size)
        return YOLOScale(size: size, depthMultiple: detection.depthMultiple,
                           widthMultiple: detection.widthMultiple, maxChannels: 1024)
    }

    /// Scaled channel count for a base-architecture channel count.
    public func channels(_ base: Int) -> Int {
        let scaled = Double(min(base, maxChannels)) * widthMultiple
        return Int((scaled / 8).rounded(.up)) * 8
    }

    /// Scaled repeat count for a base-architecture repeat count.
    public func repeats(_ base: Int) -> Int {
        base > 1 ? max(Int((Double(base) * depthMultiple).rounded(.toNearestOrEven)), 1) : base
    }
}

// MARK: - 3.x names (removed in 4.0)

#if canImport(MLX)
/// The 3.x name of ``YOLODetector``. Removed in 4.0.
@available(*, deprecated, renamed: "YOLODetector", message: "Renamed in 3.17.0: the detector also runs YOLO11. Removed in 4.0.")
public typealias YOLOv8Detector = YOLODetector

/// The 3.x name of ``YOLOClassifier``. Removed in 4.0.
@available(*, deprecated, renamed: "YOLOClassifier", message: "Renamed in 3.17.0: the classifier also runs YOLO11. Removed in 4.0.")
public typealias YOLOv8Classifier = YOLOClassifier

/// The 3.x name of ``YOLOClassificationModel``. Removed in 4.0.
@available(*, deprecated, renamed: "YOLOClassificationModel", message: "Renamed in 3.17.0. Removed in 4.0.")
public typealias YOLOv8ClassificationModel = YOLOClassificationModel

/// The 3.x name of ``YOLOScale``. Removed in 4.0.
@available(*, deprecated, renamed: "YOLOScale", message: "Renamed in 3.17.0: scales cover YOLOv8 and YOLO11. Removed in 4.0.")
public typealias YOLOv8Scale = YOLOScale

/// The 3.x name of ``YOLOSize``. Removed in 4.0.
@available(*, deprecated, renamed: "YOLOSize", message: "Renamed in 3.17.0: sizes cover YOLOv8 and YOLO11. Removed in 4.0.")
public typealias YOLOv8Size = YOLOSize
#endif
#endif // canImport(MLX)
