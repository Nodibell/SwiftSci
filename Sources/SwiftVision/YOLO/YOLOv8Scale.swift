import Foundation

/// YOLOv8 model size, matching the Ultralytics `n`, `s`, `m`, `l`, and `x` variants.
public enum YOLOv8Size: String, CaseIterable, Sendable, Codable {
    /// Nano.
    case n
    /// Small.
    case s
    /// Medium.
    case m
    /// Large.
    case l
    /// Extra large.
    case x
}

/// Ultralytics architecture family of a ``YOLOv8Scale``.
public enum YOLOArchitecture: String, CaseIterable, Sendable, Codable {
    /// YOLOv8: `C2f` blocks, `SPPF`, and a detection head at layer 22.
    case yolov8
    /// YOLO11: `C3k2` blocks, `SPPF` followed by `C2PSA` attention, and a detection head at layer 23 whose class
    /// branch uses depthwise convolutions.
    case yolo11
}

/// Depth and width multipliers that derive a YOLOv8 or YOLO11 variant from the base architecture.
///
/// Channel counts follow Ultralytics: `ceil(min(c, maxChannels) × widthMultiple / 8) × 8`. Block repeats follow
/// `max(round(n × depthMultiple), 1)` for blocks whose base repeat count is greater than one.
public struct YOLOv8Scale: Sendable, Equatable, Hashable, Codable {
    /// Variant size.
    public let size: YOLOv8Size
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
    public init(size: YOLOv8Size, depthMultiple: Double, widthMultiple: Double, maxChannels: Int) {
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
    public init(size: YOLOv8Size, depthMultiple: Double, widthMultiple: Double, maxChannels: Int,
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
        self.size = try c.decode(YOLOv8Size.self, forKey: .size)
        self.depthMultiple = try c.decode(Double.self, forKey: .depthMultiple)
        self.widthMultiple = try c.decode(Double.self, forKey: .widthMultiple)
        self.maxChannels = try c.decode(Int.self, forKey: .maxChannels)
        self.architecture = try c.decodeIfPresent(YOLOArchitecture.self, forKey: .architecture) ?? .yolov8
    }

    /// Detection scales from Ultralytics `yolov8.yaml`.
    public static func detection(_ size: YOLOv8Size) -> YOLOv8Scale {
        switch size {
        case .n: return YOLOv8Scale(size: .n, depthMultiple: 0.33, widthMultiple: 0.25, maxChannels: 1024)
        case .s: return YOLOv8Scale(size: .s, depthMultiple: 0.33, widthMultiple: 0.50, maxChannels: 1024)
        case .m: return YOLOv8Scale(size: .m, depthMultiple: 0.67, widthMultiple: 0.75, maxChannels: 768)
        case .l: return YOLOv8Scale(size: .l, depthMultiple: 1.00, widthMultiple: 1.00, maxChannels: 512)
        case .x: return YOLOv8Scale(size: .x, depthMultiple: 1.00, widthMultiple: 1.25, maxChannels: 512)
        }
    }

    /// Detection scales of an architecture family: Ultralytics `yolov8.yaml` or `yolo11.yaml`.
    /// - Parameters:
    ///   - size: Model size.
    ///   - architecture: Architecture family.
    public static func detection(_ size: YOLOv8Size, architecture: YOLOArchitecture) -> YOLOv8Scale {
        switch architecture {
        case .yolov8: return detection(size)
        case .yolo11: return yolo11(size)
        }
    }

    /// Classification scales of an architecture family: Ultralytics `yolov8-cls.yaml` or `yolo11-cls.yaml`.
    /// - Parameters:
    ///   - size: Model size.
    ///   - architecture: Architecture family.
    public static func classification(_ size: YOLOv8Size, architecture: YOLOArchitecture) -> YOLOv8Scale {
        switch architecture {
        case .yolov8: return classification(size)
        case .yolo11: return yolo11(size)
        }
    }

    /// YOLO11 scales (`[depth, width, maxChannels]`), shared by `yolo11.yaml` and `yolo11-cls.yaml`.
    private static func yolo11(_ size: YOLOv8Size) -> YOLOv8Scale {
        let (depth, width, maxChannels): (Double, Double, Int) = switch size {
        case .n: (0.50, 0.25, 1024)
        case .s: (0.50, 0.50, 1024)
        case .m: (0.50, 1.00, 512)
        case .l: (1.00, 1.00, 512)
        case .x: (1.00, 1.50, 512)
        }
        return YOLOv8Scale(size: size, depthMultiple: depth, widthMultiple: width, maxChannels: maxChannels,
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
    /// ``YOLOv8Classifier/modelName`` or ``YOLOCheckpointInfo/modelName`` for the `-cls` suffix.
    public var displayName: String { (architecture == .yolo11 ? "YOLO11" : "YOLOv8") + size.rawValue }

    /// Classification scales from Ultralytics `yolov8-cls.yaml`.
    public static func classification(_ size: YOLOv8Size) -> YOLOv8Scale {
        let detection = YOLOv8Scale.detection(size)
        return YOLOv8Scale(size: size, depthMultiple: detection.depthMultiple,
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

/// Version-neutral name for ``YOLOv8Detector``, which runs YOLOv8 and YOLO11 detection models.
public typealias YOLODetector = YOLOv8Detector

/// Version-neutral name for ``YOLOv8Classifier``, which runs YOLOv8 and YOLO11 classification models.
public typealias YOLOClassifier = YOLOv8Classifier
