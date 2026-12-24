import Foundation
import CoreGraphics

/// Rendering mode for native and SVG chart visualizations.
public enum ChartType: String, Sendable, CaseIterable {
    /// Connected line segments between ordered data points.
    case line
    /// Filled area beneath connected line segments.
    case area
    /// Vertical bars representing discrete values.
    case bar
    /// Unconnected point markers in 2D space.
    case scatter
    /// Binned frequency distribution of Y values.
    case histogram
    /// 2D matrix of color-intensity cells.
    case heatmap
    /// Five-number summary box-and-whisker plot with outliers.
    case boxPlot
    /// Multi-axis radial polygon chart.
    case radar
    /// Proportions displayed as circular ring slices.
    case donut
    /// Mathematical XY coordinate plane with origin axes, arrowheads, and optional equal aspect ratio.
    case cartesian
    /// Polar `(theta, r)` coordinate grid with concentric rings and angular spokes.
    case polar
}

/// Five-number statistical summary and outlier set for a box plot series.
public struct ChartBoxPlotStats: Sendable, Equatable {
    /// Lower whisker endpoint (smallest inlier `>= q1 - 1.5 * IQR`).
    public let minWhisker: Double
    /// First quartile (25th percentile).
    public let q1: Double
    /// Sample median (50th percentile).
    public let median: Double
    /// Third quartile (75th percentile).
    public let q3: Double
    /// Upper whisker endpoint (largest inlier `<= q3 + 1.5 * IQR`).
    public let maxWhisker: Double
    /// Values falling outside `[q1 - 1.5 * IQR, q3 + 1.5 * IQR]`.
    public let outliers: [Double]

    /// Creates a box-plot statistical summary.
    /// - Parameters:
    ///   - minWhisker: Lower whisker bound.
    ///   - q1: 25th percentile.
    ///   - median: 50th percentile.
    ///   - q3: 75th percentile.
    ///   - maxWhisker: Upper whisker bound.
    ///   - outliers: Values outside the Tukey `1.5 × IQR` fences.
    public init(
        minWhisker: Double,
        q1: Double,
        median: Double,
        q3: Double,
        maxWhisker: Double,
        outliers: [Double]
    ) {
        self.minWhisker = minWhisker
        self.q1 = q1
        self.median = median
        self.q3 = q3
        self.maxWhisker = maxWhisker
        self.outliers = outliers
    }
}

/// A 2D Cartesian coordinate pair in data space.
public struct ChartPoint: Sendable, Equatable {
    /// Horizontal coordinate value.
    public let x: Double
    /// Vertical coordinate value.
    public let y: Double

    /// Creates a chart point.
    /// - Parameters:
    ///   - x: Horizontal coordinate value.
    ///   - y: Vertical coordinate value.
    public init(x: Double, y: Double) {
        self.x = x
        self.y = y
    }
}

/// Axis bounds for a 2D chart plot area.
public struct ChartDomain: Sendable, Equatable {
    /// Minimum X-axis value across all plotted data.
    public let minX: Double
    /// Maximum X-axis value across all plotted data.
    public let maxX: Double
    /// Minimum Y-axis value across all plotted data.
    public let minY: Double
    /// Maximum Y-axis value across all plotted data.
    public let maxY: Double

    /// Non-zero span along the X axis (`1.0` when `maxX <= minX`).
    public var rangeX: Double {
        maxX > minX ? maxX - minX : 1.0
    }

    /// Non-zero span along the Y axis (`1.0` when `maxY <= minY`).
    public var rangeY: Double {
        maxY > minY ? maxY - minY : 1.0
    }

    /// Creates a chart domain from explicit axis bounds.
    /// - Parameters:
    ///   - minX: Minimum X-axis value.
    ///   - maxX: Maximum X-axis value.
    ///   - minY: Minimum Y-axis value.
    ///   - maxY: Maximum Y-axis value.
    public init(minX: Double, maxX: Double, minY: Double, maxY: Double) {
        self.minX = minX
        self.maxX = maxX
        self.minY = minY
        self.maxY = maxY
    }
}

/// A single tick mark along a chart axis.
public struct ChartTick: Sendable, Equatable {
    /// Numeric value represented by the tick.
    public let value: Double
    /// Human-readable formatted label for the tick.
    public let label: String
    /// Position normalized to `0.0...1.0` along the axis domain.
    public let normalizedPosition: Double

    /// Creates a chart tick descriptor.
    /// - Parameters:
    ///   - value: Numeric tick value.
    ///   - label: Formatted tick label.
    ///   - normalizedPosition: Normalized position in `0.0...1.0`.
    public init(value: Double, label: String, normalizedPosition: Double) {
        self.value = value
        self.label = label
        self.normalizedPosition = normalizedPosition
    }
}

/// Adaptive layout padding, tick density, and visibility settings for a chart frame.
public struct ChartMetrics: Sendable, Equatable {
    /// Top inset from the canvas edge to the plot area.
    public let top: CGFloat
    /// Leading inset from the canvas edge to the plot area.
    public let leading: CGFloat
    /// Bottom inset from the canvas edge to the plot area.
    public let bottom: CGFloat
    /// Trailing inset from the canvas edge to the plot area.
    public let trailing: CGFloat
    /// Target number of ticks along the X axis.
    public let xTickCount: Int
    /// Target number of ticks along the Y axis.
    public let yTickCount: Int
    /// Whether axis title labels should be rendered.
    public let showAxisLabels: Bool
    /// Whether the series legend should be rendered.
    public let showLegend: Bool
    /// Base font size for tick and axis labels.
    public let fontSize: CGFloat

    /// Creates adaptive chart layout metrics.
    public init(
        top: CGFloat,
        leading: CGFloat,
        bottom: CGFloat,
        trailing: CGFloat,
        xTickCount: Int,
        yTickCount: Int,
        showAxisLabels: Bool,
        showLegend: Bool,
        fontSize: CGFloat
    ) {
        self.top = top
        self.leading = leading
        self.bottom = bottom
        self.trailing = trailing
        self.xTickCount = xTickCount
        self.yTickCount = yTickCount
        self.showAxisLabels = showAxisLabels
        self.showLegend = showLegend
        self.fontSize = fontSize
    }
}

/// Result of hit-testing a normalized pointer or touch coordinate against plotted series.
public struct ChartHitResult: Sendable, Equatable {
    /// Zero-based index of the matched series.
    public let seriesIndex: Int
    /// Identifier of the matched series.
    public let seriesID: String
    /// Zero-based index of the matched point within the series.
    public let pointIndex: Int
    /// Data-space X value of the matched point.
    public let x: Double
    /// Data-space Y value of the matched point.
    public let y: Double
    /// Optional lower uncertainty bound at `pointIndex`.
    public let lowerBound: Double?
    /// Optional upper uncertainty bound at `pointIndex`.
    public let upperBound: Double?
    /// Euclidean distance in normalized `[0, 1] × [0, 1]` plot space.
    public let distance: Double

    /// Creates a chart hit-test result.
    public init(
        seriesIndex: Int,
        seriesID: String,
        pointIndex: Int,
        x: Double,
        y: Double,
        lowerBound: Double? = nil,
        upperBound: Double? = nil,
        distance: Double
    ) {
        self.seriesIndex = seriesIndex
        self.seriesID = seriesID
        self.pointIndex = pointIndex
        self.x = x
        self.y = y
        self.lowerBound = lowerBound
        self.upperBound = upperBound
        self.distance = distance
    }
}

/// Framework-independent series payload shared by layout, hit-testing, and SVG export.
public struct ChartSeriesData: Sendable, Identifiable, Equatable {
    /// Unique identifier for the series.
    public let id: String
    /// Optional display name shown in legends and tooltips.
    public let name: String?
    /// X-axis values.
    public let x: [Double]
    /// Y-axis values.
    public let y: [Double]
    /// Optional lower confidence/uncertainty bounds aligned with `x` and `y`.
    public let lowerBound: [Double]?
    /// Optional upper confidence/uncertainty bounds aligned with `x` and `y`.
    public let upperBound: [Double]?
    /// CSS hex color string used when exporting or styling the series.
    public let hexColor: String

    /// Creates a framework-independent chart series payload.
    /// - Parameters:
    ///   - id: Unique series identifier. Defaults to a generated UUID string.
    ///   - name: Optional human-readable series name.
    ///   - x: X-axis coordinate values.
    ///   - y: Y-axis coordinate values.
    ///   - lowerBound: Optional lower uncertainty band values.
    ///   - upperBound: Optional upper uncertainty band values.
    ///   - hexColor: CSS hex color string (for example `"#007AFF"`).
    public init(
        id: String = UUID().uuidString,
        name: String? = nil,
        x: [Double],
        y: [Double],
        lowerBound: [Double]? = nil,
        upperBound: [Double]? = nil,
        hexColor: String = "#007AFF"
    ) {
        self.id = id
        self.name = name
        self.x = x
        self.y = y
        self.lowerBound = lowerBound
        self.upperBound = upperBound
        self.hexColor = hexColor
    }
}

/// Pure, platform-independent layout, domain, tick, binning, and hit-testing engine.
public enum ChartLayoutEngine {
    /// Computes the combined finite domain across multiple series, including optional uncertainty bounds.
    /// - Parameter seriesData: Tuples of X values, Y values, and optional lower/upper bounds.
    /// - Returns: The tight bounding `ChartDomain`, or `nil` if no finite X and Y values exist.
    public static func computeDomain(
        seriesData: [(x: [Double], y: [Double], lower: [Double]?, upper: [Double]?)]
    ) -> ChartDomain? {
        var minX = Double.infinity
        var maxX = -Double.infinity
        var minY = Double.infinity
        var maxY = -Double.infinity
        var hasX = false
        var hasY = false

        for entry in seriesData {
            for value in entry.x where value.isFinite {
                minX = Swift.min(minX, value)
                maxX = Swift.max(maxX, value)
                hasX = true
            }
            for value in entry.y where value.isFinite {
                minY = Swift.min(minY, value)
                maxY = Swift.max(maxY, value)
                hasY = true
            }
            if let lower = entry.lower {
                for value in lower where value.isFinite {
                    minY = Swift.min(minY, value)
                    maxY = Swift.max(maxY, value)
                    hasY = true
                }
            }
            if let upper = entry.upper {
                for value in upper where value.isFinite {
                    minY = Swift.min(minY, value)
                    maxY = Swift.max(maxY, value)
                    hasY = true
                }
            }
        }

        guard hasX, hasY else { return nil }
        return ChartDomain(minX: minX, maxX: maxX, minY: minY, maxY: maxY)
    }

    /// Computes the combined finite domain across `ChartSeriesData` entries.
    /// - Parameter series: Array of series payloads.
    /// - Returns: The tight bounding `ChartDomain`, or `nil` if no finite X and Y values exist.
    public static func computeDomain(series: [ChartSeriesData]) -> ChartDomain? {
        computeDomain(seriesData: series.map { ($0.x, $0.y, $0.lowerBound, $0.upperBound) })
    }

    /// Computes a chart-type-aware padded domain so marks, bars, and edge markers are never clipped.
    /// - Parameters:
    ///   - type: Target `ChartType` whose geometric rules determine padding and baselines.
    ///   - seriesData: Tuples of X values, Y values, and optional lower/upper bounds.
    /// - Returns: A padded `ChartDomain` suited for `type`, or `nil` if insufficient finite data exists.
    public static func computeDomain(
        for type: ChartType,
        seriesData: [(x: [Double], y: [Double], lower: [Double]?, upper: [Double]?)]
    ) -> ChartDomain? {
        switch type {
        case .histogram:
            let allY = seriesData.flatMap { $0.y.filter(\.isFinite) }
            guard let rawMinY = allY.min(), let rawMaxY = allY.max() else { return nil }
            let minYVal = rawMinY == rawMaxY ? rawMinY - 0.5 : rawMinY
            let maxYVal = rawMinY == rawMaxY ? rawMaxY + 0.5 : rawMaxY
            let bins = computeHistogramBins(values: allY, minY: minYVal, maxY: maxYVal)
            let maxCount = Swift.max(1, bins.map(\.count).max() ?? 1)
            return ChartDomain(minX: minYVal, maxX: maxYVal, minY: 0, maxY: Double(maxCount) * 1.12)

        case .bar:
            var pairs: [(x: Double, y: Double)] = []
            for entry in seriesData {
                let count = Swift.min(entry.x.count, entry.y.count)
                for idx in 0..<count {
                    let xv = entry.x[idx]
                    let yv = entry.y[idx]
                    if xv.isFinite, yv.isFinite {
                        pairs.append((xv, yv))
                    }
                }
            }
            guard !pairs.isEmpty else { return nil }
            let rawMinX = pairs.map(\.x).min()!
            let rawMaxX = pairs.map(\.x).max()!
            let rawMinY = pairs.map(\.y).min()!
            let rawMaxY = pairs.map(\.y).max()!

            let minY = rawMinY < 0 ? rawMinY * 1.10 : 0.0
            let maxY = rawMaxY > 0 ? rawMaxY * 1.10 : (rawMinY < 0 ? 0.0 : 1.0)

            let distinctX = Array(Set(pairs.map(\.x))).sorted()
            var minStep = Double.infinity
            if distinctX.count >= 2 {
                for idx in 0..<(distinctX.count - 1) {
                    let diff = distinctX[idx + 1] - distinctX[idx]
                    if diff > 0 {
                        minStep = Swift.min(minStep, diff)
                    }
                }
            }
            let step = minStep.isFinite ? minStep : 1.0
            return ChartDomain(
                minX: rawMinX - step * 0.6,
                maxX: rawMaxX + step * 0.6,
                minY: minY,
                maxY: maxY
            )

        case .scatter:
            var rawMinX = Double.infinity
            var rawMaxX = -Double.infinity
            var rawMinY = Double.infinity
            var rawMaxY = -Double.infinity
            var hasPair = false
            for entry in seriesData {
                let count = Swift.min(entry.x.count, entry.y.count)
                for idx in 0..<count {
                    let xv = entry.x[idx]
                    let yv = entry.y[idx]
                    if xv.isFinite, yv.isFinite {
                        rawMinX = Swift.min(rawMinX, xv)
                        rawMaxX = Swift.max(rawMaxX, xv)
                        rawMinY = Swift.min(rawMinY, yv)
                        rawMaxY = Swift.max(rawMaxY, yv)
                        hasPair = true
                    }
                }
            }
            guard hasPair else { return nil }
            let spanX = rawMaxX > rawMinX ? rawMaxX - rawMinX : 1.0
            let spanY = rawMaxY > rawMinY ? rawMaxY - rawMinY : 1.0
            let padX = spanX * 0.06
            let padY = spanY * 0.06
            return ChartDomain(
                minX: rawMinX - padX,
                maxX: rawMaxX + padX,
                minY: rawMinY - padY,
                maxY: rawMaxY + padY
            )

        case .line, .area:
            guard let raw = computeDomain(seriesData: seriesData) else { return nil }
            let spanX = raw.rangeX
            let spanY = raw.rangeY
            let padX = spanX * 0.02
            let padY = spanY * 0.06
            let minY: Double
            if type == .area, raw.minY >= 0, raw.minY < raw.maxY * 0.35 {
                minY = 0.0
            } else {
                minY = raw.minY - padY
            }
            return ChartDomain(
                minX: raw.minX - padX,
                maxX: raw.maxX + padX,
                minY: minY,
                maxY: raw.maxY + padY
            )

        case .boxPlot:
            let allY = seriesData.flatMap { $0.y.filter(\.isFinite) }
            guard let rawMinY = allY.min(), let rawMaxY = allY.max() else { return nil }
            let spanY = rawMaxY > rawMinY ? rawMaxY - rawMinY : 1.0
            let padY = spanY * 0.08
            return ChartDomain(
                minX: -0.5,
                maxX: Swift.max(0.5, Double(seriesData.count) - 0.5),
                minY: rawMinY - padY,
                maxY: rawMaxY + padY
            )

        case .heatmap:
            let hasFiniteY = seriesData.contains { $0.y.contains(where: \.isFinite) }
            guard hasFiniteY else { return nil }
            let numRows = seriesData.count
            let maxCols = seriesData.map(\.y.count).max() ?? 1
            return ChartDomain(
                minX: 0,
                maxX: Double(Swift.max(1, maxCols)),
                minY: 0,
                maxY: Double(Swift.max(1, numRows))
            )

        case .radar, .donut:
            let allY = seriesData.flatMap { $0.y.filter(\.isFinite) }
            guard let rawMaxY = allY.max() else { return nil }
            return ChartDomain(minX: 0, maxX: 1, minY: 0, maxY: Swift.max(1e-9, rawMaxY))

        case .cartesian:
            guard let raw = computeDomain(seriesData: seriesData) else { return nil }
            let padX = raw.rangeX * 0.06
            let padY = raw.rangeY * 0.06
            return ChartDomain(
                minX: raw.minX - padX,
                maxX: raw.maxX + padX,
                minY: raw.minY - padY,
                maxY: raw.maxY + padY
            )

        case .polar:
            let allY = seriesData.flatMap { $0.y.filter(\.isFinite) }
            guard let maxR = allY.map(abs).max() else { return nil }
            let paddedR = (maxR > 0 ? maxR : 1.0) * 1.06
            return ChartDomain(minX: -paddedR, maxX: paddedR, minY: -paddedR, maxY: paddedR)
        }
    }

    /// Computes a chart-type-aware padded domain across `ChartSeriesData` entries.
    /// - Parameters:
    ///   - type: Target `ChartType` whose geometric rules determine padding and baselines.
    ///   - series: Array of series payloads.
    /// - Returns: A padded `ChartDomain` suited for `type`, or `nil` if insufficient finite data exists.
    public static func computeDomain(for type: ChartType, series: [ChartSeriesData]) -> ChartDomain? {
        computeDomain(for: type, seriesData: series.map { ($0.x, $0.y, $0.lowerBound, $0.upperBound) })
    }

    /// Computes Tukey five-number summary statistics and outliers for a sample array.
    /// - Parameter values: Raw numeric samples (non-finite values are filtered out).
    /// - Returns: Computed `ChartBoxPlotStats`, or `nil` if no finite values are provided.
    public static func computeBoxPlotStats(values: [Double]) -> ChartBoxPlotStats? {
        let sorted = values.filter(\.isFinite).sorted()
        guard !sorted.isEmpty else { return nil }

        func quantile(_ p: Double) -> Double {
            if sorted.count == 1 { return sorted[0] }
            let pos = p * Double(sorted.count - 1)
            let lo = Int(floor(pos))
            let hi = Int(ceil(pos))
            let frac = pos - Double(lo)
            return sorted[lo] + (sorted[hi] - sorted[lo]) * frac
        }

        let q1 = quantile(0.25)
        let median = quantile(0.50)
        let q3 = quantile(0.75)
        let iqr = q3 - q1
        let lowerFence = q1 - 1.5 * iqr
        let upperFence = q3 + 1.5 * iqr

        var inliers: [Double] = []
        var outliers: [Double] = []
        for val in sorted {
            if val >= lowerFence && val <= upperFence {
                inliers.append(val)
            } else {
                outliers.append(val)
            }
        }

        return ChartBoxPlotStats(
            minWhisker: inliers.first ?? sorted[0],
            q1: q1,
            median: median,
            q3: q3,
            maxWhisker: inliers.last ?? sorted[sorted.count - 1],
            outliers: outliers
        )
    }

    /// Generates human-friendly axis ticks using `1, 2, 5 × 10^k` nice-number spacing.
    /// - Parameters:
    ///   - min: Lower bound of the axis range.
    ///   - max: Upper bound of the axis range.
    ///   - desiredCount: Preferred number of ticks (must be greater than zero).
    /// - Returns: Ordered array of `ChartTick` values within `[min, max]`, or `[]` for invalid inputs.
    public static func generateTicks(min: Double, max: Double, desiredCount: Int) -> [ChartTick] {
        guard min.isFinite, max.isFinite, desiredCount > 0 else { return [] }

        let lo = Swift.min(min, max)
        let hi = Swift.max(min, max)

        if lo == hi {
            return [ChartTick(value: lo, label: formatTickValue(lo, step: 1.0), normalizedPosition: 0.5)]
        }

        let count = Swift.max(2, desiredCount)
        let range = hi - lo
        let roughStep = range / Double(count - 1)
        let step = niceStep(for: roughStep)
        guard step.isFinite, step > 0 else { return [] }

        let epsilon = step * 1e-9
        let rawStart = ceil((lo - epsilon) / step)
        let rawEnd = floor((hi + epsilon) / step)
        let maxTickCount = 10_000
        let maxIndexMagnitude = 1e12

        guard rawStart.isFinite,
              rawEnd.isFinite,
              abs(rawStart) <= maxIndexMagnitude,
              abs(rawEnd) <= maxIndexMagnitude,
              rawEnd >= rawStart,
              (rawEnd - rawStart) <= Double(maxTickCount) else {
            return [
                ChartTick(value: lo, label: formatTickValue(lo, step: range), normalizedPosition: 0.0),
                ChartTick(value: hi, label: formatTickValue(hi, step: range), normalizedPosition: 1.0),
            ]
        }

        let startIndex = Int(rawStart)
        let endIndex = Int(rawEnd)

        var ticks: [ChartTick] = []
        ticks.reserveCapacity(endIndex - startIndex + 1)

        for idx in startIndex...endIndex {
            let raw = Double(idx) * step
            let value = abs(raw) < epsilon ? 0.0 : raw
            let clampedPos = Swift.min(1.0, Swift.max(0.0, (value - lo) / range))
            ticks.append(ChartTick(
                value: value,
                label: formatTickValue(value, step: step),
                normalizedPosition: clampedPos
            ))
        }

        return ticks
    }

    /// Computes adaptive plot insets, tick counts, and chrome visibility for a target container size.
    /// - Parameters:
    ///   - size: Available chart canvas size in points.
    ///   - isCompactWidth: Whether horizontal size class or layout is compact.
    ///   - isCompactHeight: Whether vertical size class or layout is compact.
    ///   - hasXAxisLabel: Whether a horizontal axis title is configured.
    ///   - hasYAxisLabel: Whether a vertical axis title is configured.
    ///   - showAxes: Whether coordinate axes and tick marks are enabled.
    ///   - showLegend: Whether the series legend is enabled.
    /// - Returns: Computed `ChartMetrics` tailored to the container dimensions.
    public static func metrics(
        for size: CGSize,
        isCompactWidth: Bool,
        isCompactHeight: Bool,
        hasXAxisLabel: Bool,
        hasYAxisLabel: Bool,
        showAxes: Bool,
        showLegend: Bool
    ) -> ChartMetrics {
        let compactW = isCompactWidth || size.width < 320
        let compactH = isCompactHeight || size.height < 220

        let fontSize: CGFloat = (size.width < 180 || size.height < 140) ? 9 : (compactW || compactH ? 10 : 12)
        let xTickCount = showAxes
            ? (compactW ? Swift.max(2, Swift.min(4, Int(size.width / 70))) : Swift.max(4, Swift.min(8, Int(size.width / 100))))
            : 0
        let yTickCount = showAxes
            ? (compactH ? Swift.max(2, Swift.min(4, Int(size.height / 50))) : Swift.max(4, Swift.min(7, Int(size.height / 65))))
            : 0

        let showAxisLabels = showAxes && !compactW && !compactH
        let legendVisible = showLegend && !compactH && size.height >= 150

        var top: CGFloat
        var leading: CGFloat
        var bottom: CGFloat
        var trailing: CGFloat

        if !showAxes {
            top = legendVisible ? 24 : 8
            leading = 8
            bottom = 8
            trailing = 8
        } else if compactW || compactH {
            top = legendVisible ? 20 : 8
            leading = compactW ? 28 : 38
            bottom = compactH ? 20 : 26
            trailing = 8
        } else {
            top = legendVisible ? 28 : 16
            leading = (hasYAxisLabel && showAxisLabels) ? 64 : 48
            bottom = (hasXAxisLabel && showAxisLabels) ? 48 : 32
            trailing = 20
        }

        // Guarantee positive plot area when the container is non-empty.
        if size.width > 24, leading + trailing > size.width - 20 {
            let scale = (size.width - 20) / (leading + trailing)
            leading *= scale
            trailing *= scale
        }
        if size.height > 24, top + bottom > size.height - 20 {
            let scale = (size.height - 20) / (top + bottom)
            top *= scale
            bottom *= scale
        }

        return ChartMetrics(
            top: top,
            leading: leading,
            bottom: bottom,
            trailing: trailing,
            xTickCount: xTickCount,
            yTickCount: yTickCount,
            showAxisLabels: showAxisLabels,
            showLegend: legendVisible,
            fontSize: fontSize
        )
    }

    /// Computes deterministic histogram bins for finite values within `[minY, maxY]`.
    /// - Parameters:
    ///   - values: Raw sample values (non-finite values are ignored).
    ///   - minY: Minimum bound of the histogram range.
    ///   - maxY: Maximum bound of the histogram range.
    ///   - binCount: Optional explicit bin count; defaults to an adaptive count in `5...20`.
    /// - Returns: Ordered bin tuples `(lower, upper, count)`.
    public static func computeHistogramBins(
        values: [Double],
        minY: Double,
        maxY: Double,
        binCount: Int? = nil
    ) -> [(lower: Double, upper: Double, count: Int)] {
        let finiteValues = values.filter(\.isFinite)
        guard !finiteValues.isEmpty, minY.isFinite, maxY.isFinite else { return [] }

        let numBins = Swift.max(1, binCount ?? Swift.min(20, Swift.max(5, finiteValues.count / 2)))
        let lo = Swift.min(minY, maxY)
        let hi = Swift.max(minY, maxY)
        let span = hi > lo ? hi - lo : 1.0
        let binWidth = span / Double(numBins)

        var counts = [Int](repeating: 0, count: numBins)
        for value in finiteValues {
            let idx: Int
            if hi == lo {
                idx = 0
            } else {
                let rawIdx = Int((value - lo) / span * Double(numBins))
                idx = Swift.min(numBins - 1, Swift.max(0, rawIdx))
            }
            counts[idx] += 1
        }

        return (0..<numBins).map { idx in
            let lower = lo + Double(idx) * binWidth
            let upper = lo + Double(idx + 1) * binWidth
            return (lower: lower, upper: upper, count: counts[idx])
        }
    }

    /// Finds the nearest finite data point to a normalized `[0, 1] × [0, 1]` location.
    /// - Parameters:
    ///   - normalizedX: Normalized horizontal query coordinate (`0` at `minX`, `1` at `maxX`).
    ///   - normalizedY: Normalized vertical query coordinate (`0` at `minY`, `1` at `maxY`).
    ///   - domain: Active chart domain used to normalize data coordinates.
    ///   - seriesData: Series arrays with identifiers, coordinates, and optional bounds.
    ///   - maxNormalizedDistance: Maximum Euclidean distance in normalized space to accept a hit.
    /// - Returns: The closest `ChartHitResult` within `maxNormalizedDistance`, or `nil`.
    public static func nearestPoint(
        normalizedX: Double,
        normalizedY: Double,
        domain: ChartDomain,
        seriesData: [(id: String, x: [Double], y: [Double], lower: [Double]?, upper: [Double]?)],
        maxNormalizedDistance: Double = 0.15
    ) -> ChartHitResult? {
        guard normalizedX.isFinite,
              normalizedY.isFinite,
              maxNormalizedDistance.isFinite,
              maxNormalizedDistance >= 0 else {
            return nil
        }

        var best: ChartHitResult?
        let rangeX = domain.rangeX
        let rangeY = domain.rangeY

        for (seriesIndex, series) in seriesData.enumerated() {
            let count = Swift.min(series.x.count, series.y.count)
            for pointIndex in 0..<count {
                let xVal = series.x[pointIndex]
                let yVal = series.y[pointIndex]
                guard xVal.isFinite, yVal.isFinite else { continue }

                let nx = (xVal - domain.minX) / rangeX
                let ny = (yVal - domain.minY) / rangeY
                let dist = hypot(nx - normalizedX, ny - normalizedY)

                if dist <= maxNormalizedDistance, best.map({ dist < $0.distance }) ?? true {
                    let lowerVal = series.lower.flatMap { pointIndex < $0.count && $0[pointIndex].isFinite ? $0[pointIndex] : nil }
                    let upperVal = series.upper.flatMap { pointIndex < $0.count && $0[pointIndex].isFinite ? $0[pointIndex] : nil }
                    best = ChartHitResult(
                        seriesIndex: seriesIndex,
                        seriesID: series.id,
                        pointIndex: pointIndex,
                        x: xVal,
                        y: yVal,
                        lowerBound: lowerVal,
                        upperBound: upperVal,
                        distance: dist
                    )
                }
            }
        }

        return best
    }

    /// Finds the nearest finite data point across `ChartSeriesData` entries.
    public static func nearestPoint(
        normalizedX: Double,
        normalizedY: Double,
        domain: ChartDomain,
        series: [ChartSeriesData],
        maxNormalizedDistance: Double = 0.15
    ) -> ChartHitResult? {
        nearestPoint(
            normalizedX: normalizedX,
            normalizedY: normalizedY,
            domain: domain,
            seriesData: series.map { ($0.id, $0.x, $0.y, $0.lowerBound, $0.upperBound) },
            maxNormalizedDistance: maxNormalizedDistance
        )
    }

    // MARK: - Private Formatting & Nice Number Helpers

    private static func niceStep(for roughStep: Double) -> Double {
        let exponent = floor(log10(roughStep))
        let magnitude = pow(10.0, exponent)
        let fraction = roughStep / magnitude

        let niceFraction: Double
        if fraction < 1.5 {
            niceFraction = 1.0
        } else if fraction < 3.0 {
            niceFraction = 2.0
        } else if fraction < 7.0 {
            niceFraction = 5.0
        } else {
            niceFraction = 10.0
        }
        return niceFraction * magnitude
    }

    private static func formatTickValue(_ value: Double, step: Double) -> String {
        let normalized = abs(value) < 1e-12 ? 0.0 : value
        let absVal = abs(normalized)

        if absVal != 0 && (absVal >= 1_000_000 || absVal < 0.001) {
            return String(format: "%.2e", normalized)
        }

        let rounded = normalized.rounded()
        if abs(normalized - rounded) < 1e-9 {
            return rounded == 0 ? "0" : String(format: "%.0f", Double(rounded))
        }

        let stepDigits = step > 0 && step < 1.0 ? Int(ceil(-log10(step))) : 0
        let decimals = Swift.min(6, Swift.max(1, stepDigits))
        let formatted = String(format: "%.\(decimals)f", normalized)
        return trimTrailingZeros(formatted)
    }

    private static func trimTrailingZeros(_ text: String) -> String {
        guard text.contains(".") else { return text }
        var result = text
        while result.last == "0" {
            result.removeLast()
        }
        if result.last == "." {
            result.removeLast()
        }
        return result == "-0" ? "0" : result
    }
}

/// Deterministic series downsampling utilities for dense plots.
public enum ChartDecimator {
    /// Downsamples paired `(x, y)` coordinates using Largest-Triangle-Three-Buckets (LTTB).
    ///
    /// Non-finite pairs are filtered out first. When the finite count is at or below
    /// `targetCount`, or when `targetCount < 3`, the finite pairs are returned unchanged.
    /// - Parameters:
    ///   - x: Input X coordinates.
    ///   - y: Input Y coordinates.
    ///   - targetCount: Desired maximum number of output points.
    /// - Returns: Downsampled `(x, y)` arrays preserving the first and last finite points.
    public static func downsampleLTTB(x: [Double], y: [Double], targetCount: Int) -> (x: [Double], y: [Double]) {
        let pairCount = Swift.min(x.count, y.count)
        var points: [ChartPoint] = []
        points.reserveCapacity(pairCount)

        for idx in 0..<pairCount {
            let xVal = x[idx]
            let yVal = y[idx]
            if xVal.isFinite, yVal.isFinite {
                points.append(ChartPoint(x: xVal, y: yVal))
            }
        }

        let count = points.count
        guard count > targetCount, targetCount >= 3 else {
            return (points.map(\.x), points.map(\.y))
        }

        var sampledX: [Double] = []
        var sampledY: [Double] = []
        sampledX.reserveCapacity(targetCount)
        sampledY.reserveCapacity(targetCount)

        // Always retain the first point.
        sampledX.append(points[0].x)
        sampledY.append(points[0].y)

        let bucketSize = Double(count - 2) / Double(targetCount - 2)
        var anchorIndex = 0

        for bucket in 0..<(targetCount - 2) {
            let avgRangeStart = Int(floor(Double(bucket + 1) * bucketSize)) + 1
            let avgRangeEnd = Swift.min(count, Int(floor(Double(bucket + 2) * bucketSize)) + 1)

            var avgX = 0.0
            var avgY = 0.0
            let avgCount = Swift.max(1, avgRangeEnd - avgRangeStart)
            if avgRangeStart < avgRangeEnd {
                for idx in avgRangeStart..<avgRangeEnd {
                    avgX += points[idx].x
                    avgY += points[idx].y
                }
                avgX /= Double(avgCount)
                avgY /= Double(avgCount)
            } else {
                avgX = points[count - 1].x
                avgY = points[count - 1].y
            }

            let rangeStart = Int(floor(Double(bucket) * bucketSize)) + 1
            let rangeEnd = Swift.min(count - 1, Int(floor(Double(bucket + 1) * bucketSize)) + 1)

            let anchorX = points[anchorIndex].x
            let anchorY = points[anchorIndex].y

            var maxArea = -1.0
            var nextAnchorIndex = rangeStart

            for idx in rangeStart..<rangeEnd {
                let area = abs(
                    (anchorX - avgX) * (points[idx].y - anchorY)
                    - (anchorX - points[idx].x) * (avgY - anchorY)
                ) * 0.5
                if area > maxArea {
                    maxArea = area
                    nextAnchorIndex = idx
                }
            }

            sampledX.append(points[nextAnchorIndex].x)
            sampledY.append(points[nextAnchorIndex].y)
            anchorIndex = nextAnchorIndex
        }

        // Always retain the last point.
        sampledX.append(points[count - 1].x)
        sampledY.append(points[count - 1].y)

        return (sampledX, sampledY)
    }
}
