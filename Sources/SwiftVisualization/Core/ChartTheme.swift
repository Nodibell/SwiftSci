import CoreGraphics
import Foundation

/// A normalized RGBA color representation safe for cross-platform chart styling and export.
public struct ChartRGBA: Sendable, Equatable {
    /// Red channel in `0...1`.
    public let r: Double
    /// Green channel in `0...1`.
    public let g: Double
    /// Blue channel in `0...1`.
    public let b: Double
    /// Alpha (opacity) channel in `0...1`.
    public let a: Double

    /// Creates a clamped RGBA color.
    /// - Parameters:
    ///   - r: Red channel (`0...1`).
    ///   - g: Green channel (`0...1`).
    ///   - b: Blue channel (`0...1`).
    ///   - a: Alpha channel (`0...1`). Defaults to `1.0`.
    public init(r: Double, g: Double, b: Double, a: Double = 1.0) {
        self.r = Self.clampUnit(r)
        self.g = Self.clampUnit(g)
        self.b = Self.clampUnit(b)
        self.a = Self.clampUnit(a)
    }

    /// Lowercase `#rrggbb` hexadecimal representation (ignoring alpha).
    public var hexString: String {
        let ri = Int((r * 255.0).rounded())
        let gi = Int((g * 255.0).rounded())
        let bi = Int((b * 255.0).rounded())
        return String(format: "#%02x%02x%02x", ri, gi, bi)
    }

    /// Standard sRGB relative luminance (`0.2126*r + 0.7152*g + 0.0722*b`) for contrast-aware text overlays.
    public var luminance: Double {
        0.2126 * r + 0.7152 * g + 0.0722 * b
    }

    /// Linearly interpolates between two `ChartRGBA` colors by `t` clamped to `0...1`.
    /// - Parameters:
    ///   - c0: Starting color (`t = 0`).
    ///   - c1: Ending color (`t = 1`).
    ///   - t: Interpolation factor in `0...1`.
    /// - Returns: Interpolated `ChartRGBA`.
    public static func lerp(_ c0: ChartRGBA, _ c1: ChartRGBA, t: Double) -> ChartRGBA {
        let u = clampUnit(t)
        return ChartRGBA(
            r: c0.r + (c1.r - c0.r) * u,
            g: c0.g + (c1.g - c0.g) * u,
            b: c0.b + (c1.b - c0.b) * u,
            a: c0.a + (c1.a - c0.a) * u
        )
    }

    private static func clampUnit(_ value: Double) -> Double {
        guard value.isFinite else { return 0.0 }
        return Swift.min(1.0, Swift.max(0.0, value))
    }
}

/// Extensible perceptual colormap definitions for heatmaps and scalar encodings.
public struct ChartColormap: Hashable, Sendable {
    /// Stable colormap identifier.
    public let rawValue: String

    /// Creates a colormap descriptor from its raw identifier.
    /// - Parameter rawValue: Colormap identifier string.
    public init(rawValue: String) {
        self.rawValue = rawValue
    }

    /// Perceptually uniform Viridis colormap (CC0).
    public static let viridis = ChartColormap(rawValue: "viridis")
    /// Perceptually uniform Plasma colormap (CC0).
    public static let plasma = ChartColormap(rawValue: "plasma")
    /// Perceptually uniform Inferno colormap (CC0).
    public static let inferno = ChartColormap(rawValue: "inferno")
    /// Colorblind-friendly Cividis colormap (CC0).
    public static let cividis = ChartColormap(rawValue: "cividis")
    /// Sequential Blues colormap.
    public static let blues = ChartColormap(rawValue: "blues")
    /// Modulates the series' own color opacity between `0.12` and `1.0`.
    public static let seriesColor = ChartColormap(rawValue: "seriesColor")

    /// Evaluates the colormap at a normalized scalar in `0...1`.
    /// - Parameters:
    ///   - normalizedValue: Scalar position in `0...1` (non-finite values default to `0`).
    ///   - fallback: Base color used by `.seriesColor` or unrecognized custom colormaps.
    /// - Returns: Sampled `ChartRGBA` color.
    public func color(
        at normalizedValue: Double,
        fallback: ChartRGBA = ChartRGBA(r: 0.04, g: 0.52, b: 1.0)
    ) -> ChartRGBA {
        let t = normalizedValue.isFinite ? Swift.min(1.0, Swift.max(0.0, normalizedValue)) : 0.0

        switch self {
        case .seriesColor:
            return ChartRGBA(r: fallback.r, g: fallback.g, b: fallback.b, a: Swift.max(0.12, t))
        case .viridis:
            return Self.sample(stops: Self.viridisStops, t: t)
        case .plasma:
            return Self.sample(stops: Self.plasmaStops, t: t)
        case .inferno:
            return Self.sample(stops: Self.infernoStops, t: t)
        case .cividis:
            return Self.sample(stops: Self.cividisStops, t: t)
        case .blues:
            return Self.sample(stops: Self.bluesStops, t: t)
        default:
            return ChartRGBA(r: fallback.r, g: fallback.g, b: fallback.b, a: Swift.max(0.12, t))
        }
    }

    private static func sample(stops: [ChartRGBA], t: Double) -> ChartRGBA {
        guard stops.count > 1 else {
            return stops.first ?? ChartRGBA(r: 0, g: 0, b: 0)
        }
        let scaled = t * Double(stops.count - 1)
        let lowerIndex = Swift.min(stops.count - 2, Swift.max(0, Int(scaled)))
        let localT = scaled - Double(lowerIndex)
        return ChartRGBA.lerp(stops[lowerIndex], stops[lowerIndex + 1], t: localT)
    }

    private static let viridisStops: [ChartRGBA] = [
        ChartRGBA(r: 0.267, g: 0.005, b: 0.329),
        ChartRGBA(r: 0.283, g: 0.141, b: 0.458),
        ChartRGBA(r: 0.244, g: 0.287, b: 0.537),
        ChartRGBA(r: 0.191, g: 0.407, b: 0.557),
        ChartRGBA(r: 0.149, g: 0.510, b: 0.558),
        ChartRGBA(r: 0.122, g: 0.621, b: 0.537),
        ChartRGBA(r: 0.208, g: 0.718, b: 0.473),
        ChartRGBA(r: 0.431, g: 0.808, b: 0.345),
        ChartRGBA(r: 0.993, g: 0.906, b: 0.144),
    ]

    private static let plasmaStops: [ChartRGBA] = [
        ChartRGBA(r: 0.050, g: 0.030, b: 0.528),
        ChartRGBA(r: 0.295, g: 0.012, b: 0.631),
        ChartRGBA(r: 0.494, g: 0.012, b: 0.658),
        ChartRGBA(r: 0.660, g: 0.131, b: 0.588),
        ChartRGBA(r: 0.798, g: 0.280, b: 0.470),
        ChartRGBA(r: 0.899, g: 0.424, b: 0.360),
        ChartRGBA(r: 0.973, g: 0.586, b: 0.252),
        ChartRGBA(r: 0.994, g: 0.766, b: 0.159),
        ChartRGBA(r: 0.940, g: 0.975, b: 0.131),
    ]

    private static let infernoStops: [ChartRGBA] = [
        ChartRGBA(r: 0.001, g: 0.000, b: 0.014),
        ChartRGBA(r: 0.133, g: 0.047, b: 0.295),
        ChartRGBA(r: 0.342, g: 0.062, b: 0.429),
        ChartRGBA(r: 0.541, g: 0.135, b: 0.415),
        ChartRGBA(r: 0.735, g: 0.216, b: 0.330),
        ChartRGBA(r: 0.891, g: 0.348, b: 0.200),
        ChartRGBA(r: 0.978, g: 0.558, b: 0.035),
        ChartRGBA(r: 0.979, g: 0.793, b: 0.184),
        ChartRGBA(r: 0.988, g: 0.998, b: 0.645),
    ]

    private static let cividisStops: [ChartRGBA] = [
        ChartRGBA(r: 0.000, g: 0.135, b: 0.305),
        ChartRGBA(r: 0.127, g: 0.238, b: 0.426),
        ChartRGBA(r: 0.259, g: 0.309, b: 0.431),
        ChartRGBA(r: 0.367, g: 0.386, b: 0.431),
        ChartRGBA(r: 0.488, g: 0.482, b: 0.471),
        ChartRGBA(r: 0.614, g: 0.586, b: 0.464),
        ChartRGBA(r: 0.742, g: 0.690, b: 0.442),
        ChartRGBA(r: 0.875, g: 0.802, b: 0.371),
        ChartRGBA(r: 0.996, g: 0.910, b: 0.220),
    ]

    private static let bluesStops: [ChartRGBA] = [
        ChartRGBA(r: 0.969, g: 0.984, b: 1.000),
        ChartRGBA(r: 0.871, g: 0.922, b: 0.969),
        ChartRGBA(r: 0.776, g: 0.859, b: 0.937),
        ChartRGBA(r: 0.620, g: 0.792, b: 0.882),
        ChartRGBA(r: 0.420, g: 0.682, b: 0.839),
        ChartRGBA(r: 0.259, g: 0.573, b: 0.776),
        ChartRGBA(r: 0.129, g: 0.443, b: 0.710),
        ChartRGBA(r: 0.031, g: 0.318, b: 0.612),
        ChartRGBA(r: 0.031, g: 0.188, b: 0.420),
    ]
}

/// Extensible palette theme for multi-series charts.
public struct ChartTheme: Hashable, Sendable {
    /// Stable theme identifier.
    public let rawValue: String

    /// Creates a theme descriptor from its raw identifier.
    /// - Parameter rawValue: Theme identifier string.
    public init(rawValue: String) {
        self.rawValue = rawValue
    }

    /// Balanced Apple-inspired categorical palette.
    public static let `default` = ChartTheme(rawValue: "default")
    /// Colorblind-safe Okabe-Ito-inspired scientific palette.
    public static let scientific = ChartTheme(rawValue: "scientific")
    /// High-contrast vivid categorical palette.
    public static let vibrant = ChartTheme(rawValue: "vibrant")

    /// Ordered series colors for this theme.
    public var palette: [ChartRGBA] {
        switch self {
        case .scientific:
            return [
                ChartRGBA(r: 0.000, g: 0.447, b: 0.698), // Blue
                ChartRGBA(r: 0.835, g: 0.369, b: 0.000), // Vermilion
                ChartRGBA(r: 0.000, g: 0.620, b: 0.451), // Bluish green
                ChartRGBA(r: 0.800, g: 0.475, b: 0.655), // Reddish purple
                ChartRGBA(r: 0.902, g: 0.624, b: 0.000), // Orange
                ChartRGBA(r: 0.337, g: 0.706, b: 0.914), // Sky blue
                ChartRGBA(r: 0.941, g: 0.894, b: 0.259), // Yellow
            ]
        case .vibrant:
            return [
                ChartRGBA(r: 0.145, g: 0.388, b: 0.922), // Royal blue
                ChartRGBA(r: 0.937, g: 0.267, b: 0.267), // Coral red
                ChartRGBA(r: 0.063, g: 0.725, b: 0.506), // Emerald
                ChartRGBA(r: 0.961, g: 0.620, b: 0.043), // Amber
                ChartRGBA(r: 0.545, g: 0.361, b: 0.965), // Violet
                ChartRGBA(r: 0.925, g: 0.282, b: 0.600), // Magenta
                ChartRGBA(r: 0.024, g: 0.714, b: 0.831), // Cyan
            ]
        default:
            return [
                ChartRGBA(r: 0.000, g: 0.478, b: 1.000), // System blue
                ChartRGBA(r: 0.204, g: 0.780, b: 0.349), // System green
                ChartRGBA(r: 1.000, g: 0.584, b: 0.000), // System orange
                ChartRGBA(r: 0.686, g: 0.322, b: 0.871), // System purple
                ChartRGBA(r: 1.000, g: 0.231, b: 0.188), // System red
                ChartRGBA(r: 0.353, g: 0.784, b: 0.980), // System teal
                ChartRGBA(r: 0.996, g: 0.800, b: 0.000), // System yellow
            ]
        }
    }
}
