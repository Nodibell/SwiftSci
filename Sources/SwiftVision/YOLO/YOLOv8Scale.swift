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

/// Depth and width multipliers that derive a YOLOv8 variant from the base architecture.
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

    /// Creates a custom scale.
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
