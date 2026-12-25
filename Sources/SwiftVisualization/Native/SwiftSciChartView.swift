#if canImport(SwiftUI)
import SwiftUI
#if canImport(AppKit)
import AppKit
#elseif canImport(UIKit)
import UIKit
#endif

/// Extensible rendering backend selector for `SwiftSciChartView`.
public struct ChartRenderer: Hashable, Sendable {
    /// Stable string identifier for the rendering backend.
    public let rawValue: String

    /// Creates a chart renderer descriptor from its raw identifier.
    /// - Parameter rawValue: Backend identifier string.
    public init(rawValue: String) {
        self.rawValue = rawValue
    }

    /// Automatically chooses SpriteKit for dense scatter plots (`>= 500` points) when available,
    /// and SwiftUI `Canvas` otherwise.
    public static let automatic = ChartRenderer(rawValue: "automatic")
    /// Forces SwiftUI `Canvas` rendering on all platforms.
    public static let canvas = ChartRenderer(rawValue: "canvas")
    /// Prefers SpriteKit GPU-batched rendering when available, falling back to `Canvas` on visionOS.
    public static let spriteKit = ChartRenderer(rawValue: "spriteKit")
}

/// Rendering options and customization for `SwiftSciChartView`.
public struct ChartOptions: Sendable {
    /// Whether to render coordinate axes and tick marks.
    public var showAxes: Bool
    /// Whether to render subtle background gridlines aligned with ticks.
    public var showGrid: Bool
    /// Whether to render a series legend when space permits.
    public var showLegend: Bool
    /// Whether interactive pointer/touch inspection or zoom/pan is enabled.
    public var interactive: Bool
    /// Stroke line width for line and scatter plots.
    public var lineWidth: CGFloat
    /// Width ratio for bars in bar chart, histogram, and box plot (`0.1...1.0`).
    public var barWidthRatio: CGFloat
    /// Optional LTTB downsampling cap for dense line and scatter series.
    public var maxRenderedPoints: Int?
    /// Preferred rendering backend (`automatic`, `canvas`, or `spriteKit`).
    public var renderer: ChartRenderer
    /// Optional label displayed on the horizontal X axis.
    public var xAxisLabel: String?
    /// Optional label displayed on the vertical Y axis.
    public var yAxisLabel: String?
    /// Perceptual colormap applied to `.heatmap` cells.
    public var colormap: ChartColormap
    /// Whether `.heatmap` cells display numeric annotations when cell dimensions allow.
    public var showCellValues: Bool
    /// Optional discrete category labels for `.bar`, `.heatmap`, `.boxPlot`, `.radar`, and `.donut`.
    public var categoryLabels: [String]?
    /// Whether `.cartesian` charts preserve a 1:1 data-unit aspect ratio (`dx == dy` in points).
    public var equalAspect: Bool
    /// Angular unit used for `.polar` spoke labels (`.radians` or `.degrees`).
    public var polarAngleUnit: ChartPolarAngleUnit

    /// Creates a new chart options configuration.
    /// - Parameters:
    ///   - showAxes: Whether to draw axes and tick marks. Defaults to `true`.
    ///   - lineWidth: Stroke line width in points. Defaults to `2.0`.
    ///   - barWidthRatio: Bar fill ratio clamped to `0.1...1.0`. Defaults to `0.8`.
    ///   - xAxisLabel: Optional horizontal axis label.
    ///   - yAxisLabel: Optional vertical axis label.
    ///   - showGrid: Whether to draw background gridlines. Defaults to `true`.
    ///   - showLegend: Whether to display the legend when multiple/named series exist. Defaults to `true`.
    ///   - interactive: Whether interactive hover/drag inspection is enabled. Defaults to `true`.
    ///   - maxRenderedPoints: Optional LTTB point budget per series. Defaults to `nil`.
    ///   - renderer: Preferred chart rendering backend. Defaults to `.automatic`.
    ///   - colormap: Colormap used for `.heatmap` rendering. Defaults to `.viridis`.
    ///   - showCellValues: Whether heatmap cells display formatted values. Defaults to `true`.
    ///   - categoryLabels: Optional discrete axis/slice/spoke labels.
    ///   - equalAspect: Whether `.cartesian` enforces 1:1 axis scaling. Defaults to `false`.
    ///   - polarAngleUnit: Angular label unit for `.polar` charts. Defaults to `.radians`.
    public init(
        showAxes: Bool = true,
        lineWidth: CGFloat = 2.0,
        barWidthRatio: CGFloat = 0.8,
        xAxisLabel: String? = nil,
        yAxisLabel: String? = nil,
        showGrid: Bool = true,
        showLegend: Bool = true,
        interactive: Bool = true,
        maxRenderedPoints: Int? = nil,
        renderer: ChartRenderer = .automatic,
        colormap: ChartColormap = .viridis,
        showCellValues: Bool = true,
        categoryLabels: [String]? = nil,
        equalAspect: Bool = false,
        polarAngleUnit: ChartPolarAngleUnit = .radians
    ) {
        self.showAxes = showAxes
        self.lineWidth = lineWidth
        self.barWidthRatio = max(0.1, min(1.0, barWidthRatio))
        self.xAxisLabel = xAxisLabel
        self.yAxisLabel = yAxisLabel
        self.showGrid = showGrid
        self.showLegend = showLegend
        self.interactive = interactive
        self.maxRenderedPoints = maxRenderedPoints
        self.renderer = renderer
        self.colormap = colormap
        self.showCellValues = showCellValues
        self.categoryLabels = categoryLabels
        self.equalAspect = equalAspect
        self.polarAngleUnit = polarAngleUnit
    }

    /// Default configuration.
    public static let `default` = ChartOptions()
}

/// Data series for native SwiftUI rendering.
public struct ChartSeries: Sendable, Identifiable {
    /// Unique identifier for the data series.
    public let id: String
    /// Optional human-readable display name shown in legends and tooltips.
    public let name: String?
    /// X-axis coordinate values.
    public let x: [Double]
    /// Y-axis coordinate values.
    public let y: [Double]
    /// Optional lower uncertainty bounds aligned with `x` and `y`.
    public let lowerBound: [Double]?
    /// Optional upper uncertainty bounds aligned with `x` and `y`.
    public let upperBound: [Double]?
    /// Display color for the series.
    public let color: Color

    /// Creates a new data series for SwiftUI chart rendering.
    /// - Parameters:
    ///   - id: Unique identifier for the series. Defaults to a random UUID.
    ///   - x: Array of X-axis coordinates.
    ///   - y: Array of Y-axis coordinates matching `x` length.
    ///   - color: Rendering color for lines or bars. Defaults to blue.
    ///   - name: Optional series display name.
    ///   - lowerBound: Optional lower uncertainty band values.
    ///   - upperBound: Optional upper uncertainty band values.
    public init(
        id: String = UUID().uuidString,
        x: [Double],
        y: [Double],
        color: Color = .blue,
        name: String? = nil,
        lowerBound: [Double]? = nil,
        upperBound: [Double]? = nil
    ) {
        self.id = id
        self.name = name
        self.x = x
        self.y = y
        self.lowerBound = lowerBound
        self.upperBound = upperBound
        self.color = color
    }

    /// Samples a scalar mathematical function `y = f(x)` uniformly across `range`.
    /// - Parameters:
    ///   - id: Unique identifier for the series.
    ///   - name: Optional series display name.
    ///   - color: Rendering color for the curve. Defaults to `.blue`.
    ///   - range: Closed domain interval to sample.
    ///   - samples: Number of sample points (`>= 2`). Defaults to `400`.
    ///   - asymptoteThreshold: Optional vertical-jump threshold for breaking asymptotes with `NaN`.
    ///   - function: Scalar function evaluated at each `x`.
    /// - Returns: A `ChartSeries` ready for `.cartesian` or `.line` plotting.
    public static func function(
        id: String = UUID().uuidString,
        name: String? = nil,
        color: Color = .blue,
        in range: ClosedRange<Double>,
        samples: Int = 400,
        asymptoteThreshold: Double? = nil,
        _ function: (Double) -> Double
    ) -> ChartSeries {
        let sampled = ChartMathSampler.sampleFunction(
            id: id,
            name: name,
            in: range,
            samples: samples,
            asymptoteThreshold: asymptoteThreshold,
            function
        )
        return ChartSeries(id: sampled.id, x: sampled.x, y: sampled.y, color: color, name: sampled.name)
    }

    /// Samples a 2D parametric curve `(x(t), y(t))` over parameter interval `range`.
    /// - Parameters:
    ///   - id: Unique identifier for the series.
    ///   - name: Optional series display name.
    ///   - color: Rendering color for the curve. Defaults to `.purple`.
    ///   - range: Closed parameter interval to sample.
    ///   - samples: Number of sample points (`>= 2`). Defaults to `400`.
    ///   - x: Horizontal coordinate function `x(t)`.
    ///   - y: Vertical coordinate function `y(t)`.
    /// - Returns: A `ChartSeries` ready for `.cartesian` plotting.
    public static func parametric(
        id: String = UUID().uuidString,
        name: String? = nil,
        color: Color = .purple,
        in range: ClosedRange<Double>,
        samples: Int = 400,
        x: (Double) -> Double,
        y: (Double) -> Double
    ) -> ChartSeries {
        let sampled = ChartMathSampler.sampleParametric(
            id: id,
            name: name,
            in: range,
            samples: samples,
            x: x,
            y: y
        )
        return ChartSeries(id: sampled.id, x: sampled.x, y: sampled.y, color: color, name: sampled.name)
    }

    /// Samples a polar curve `r = f(theta)` over `thetaRange` (in radians).
    /// - Parameters:
    ///   - id: Unique identifier for the series.
    ///   - name: Optional series display name.
    ///   - color: Rendering color for the curve. Defaults to `.orange`.
    ///   - thetaRange: Closed angular interval in radians. Defaults to `0...(2 * .pi)`.
    ///   - samples: Number of sample points (`>= 2`). Defaults to `400`.
    ///   - radius: Polar radius function `r(theta)`.
    /// - Returns: A `ChartSeries` ready for `.polar` plotting.
    public static func polar(
        id: String = UUID().uuidString,
        name: String? = nil,
        color: Color = .orange,
        in thetaRange: ClosedRange<Double> = 0...(2.0 * .pi),
        samples: Int = 400,
        _ radius: (Double) -> Double
    ) -> ChartSeries {
        let sampled = ChartMathSampler.samplePolar(
            id: id,
            name: name,
            in: thetaRange,
            samples: samples,
            radius
        )
        return ChartSeries(id: sampled.id, x: sampled.x, y: sampled.y, color: color, name: sampled.name)
    }
}

/// A native, adaptive SwiftUI chart component for SwiftSci datasets.
///
/// `SwiftSciChartView` adapts padding, tick density, labels, and legend visibility to container size
/// and platform size classes, supports interactive inspection, uncertainty bands, perceptual colormaps,
/// and switches seamlessly between SwiftUI `Canvas` and GPU-batched `SpriteKit` rendering.
@MainActor
public struct SwiftSciChartView: View {
    /// Title header text displayed above the chart canvas.
    public let title: String
    /// Rendering mode for the dataset across all `ChartType` variants.
    public let type: ChartType
    /// Collection of data series to plot on the canvas.
    public let series: [ChartSeries]
    /// Visual customization options.
    public let options: ChartOptions

    #if !os(macOS)
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    @Environment(\.verticalSizeClass) private var verticalSizeClass
    #endif
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize
    @Environment(\.self) private var environment

    @State private var inspectedHit: ChartHitResult?
    @State private var crosshairNormalized: CGPoint?

    /// Initializes a native SwiftUI chart view.
    /// - Parameters:
    ///   - title: Header title displayed above the chart.
    ///   - type: Rendering layout mode. Defaults to `.line`.
    ///   - series: Array of data series to draw.
    ///   - options: Custom chart display options.
    public init(
        title: String,
        type: ChartType = .line,
        series: [ChartSeries],
        options: ChartOptions = .default
    ) {
        self.title = title
        self.type = type
        self.series = series
        self.options = options
    }

    /// The content and behavior of the SwiftUI view.
    public var body: some View {
        let renderedSeries = decimatedSeries()
        let domainInput = renderedSeries.map { (id: $0.id, x: $0.x, y: $0.y, lower: $0.lowerBound, upper: $0.upperBound) }
        let domain = ChartLayoutEngine.computeDomain(for: type, seriesData: domainInput.map { ($0.x, $0.y, $0.lower, $0.upper) })
        let useSpriteKit = shouldUseSpriteKit(for: renderedSeries)
        let isCartesian = (type != .radar && type != .donut && type != .polar)

        GeometryReader { outerGeo in
            let compactW = isCompactWidth(for: outerGeo.size)
            let compactH = isCompactHeight(for: outerGeo.size)
            let isCompact = compactW || compactH
            let outerPadding: CGFloat = isCompact ? 8 : 14
            let suppressLegend = outerGeo.size.height > 0 && outerGeo.size.height < 130
            let showLegendRow = !suppressLegend && shouldShowExternalLegend(for: renderedSeries)

            VStack(alignment: .leading, spacing: isCompact ? 4 : 6) {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(title)
                        .font(
                            dynamicTypeSize.isAccessibilitySize
                                ? .title3
                                : (compactH ? .subheadline.weight(.semibold) : .headline)
                        )
                        .lineLimit(2)

                    Spacer(minLength: 8)

                    if let hit = inspectedHit {
                        readoutPill(for: hit)
                    }
                }
                .padding(.horizontal, 4)
                .fixedSize(horizontal: false, vertical: true)
                .layoutPriority(1)

                GeometryReader { geo in
                    let metrics = ChartLayoutEngine.metrics(
                        for: geo.size,
                        isCompactWidth: compactW,
                        isCompactHeight: compactH,
                        hasXAxisLabel: isCartesian && !(options.xAxisLabel?.isEmpty ?? true),
                        hasYAxisLabel: isCartesian && !(options.yAxisLabel?.isEmpty ?? true),
                        showAxes: isCartesian && options.showAxes,
                        showLegend: options.showLegend
                    )

                    let rawPlotRect = CGRect(
                        x: metrics.leading,
                        y: metrics.top,
                        width: max(1.0, geo.size.width - metrics.leading - metrics.trailing),
                        height: max(1.0, geo.size.height - metrics.top - metrics.bottom)
                    )
                    let plotRect: CGRect = {
                        guard type == .cartesian, options.equalAspect, let domain else { return rawPlotRect }
                        let scale = min(rawPlotRect.width / CGFloat(domain.rangeX), rawPlotRect.height / CGFloat(domain.rangeY))
                        let eqW = max(1.0, CGFloat(domain.rangeX) * scale)
                        let eqH = max(1.0, CGFloat(domain.rangeY) * scale)
                        return CGRect(
                            x: rawPlotRect.midX - eqW / 2.0,
                            y: rawPlotRect.midY - eqH / 2.0,
                            width: eqW,
                            height: eqH
                        )
                    }()

                    ZStack(alignment: .topLeading) {
                        Canvas { context, size in
                            guard let domain else {
                                context.draw(
                                    Text("No data")
                                        .font(.system(size: metrics.fontSize))
                                        .foregroundStyle(.secondary),
                                    at: CGPoint(x: size.width / 2.0, y: size.height / 2.0),
                                    anchor: .center
                                )
                                return
                            }

                            let xTicks = (isCartesian && type != .heatmap && type != .boxPlot && (options.showAxes || options.showGrid))
                                ? ChartLayoutEngine.generateTicks(min: domain.minX, max: domain.maxX, desiredCount: max(2, metrics.xTickCount))
                                : []
                            let yTicks = (isCartesian && type != .heatmap && (options.showAxes || options.showGrid))
                                ? ChartLayoutEngine.generateTicks(min: domain.minY, max: domain.maxY, desiredCount: max(2, metrics.yTickCount))
                                : []

                            if isCartesian {
                                drawChrome(
                                    context: &context,
                                    size: size,
                                    plotRect: plotRect,
                                    domain: domain,
                                    metrics: metrics,
                                    series: renderedSeries,
                                    xTicks: xTicks,
                                    yTicks: yTicks
                                )
                            }

                            if !useSpriteKit {
                                drawCanvasData(
                                    context: &context,
                                    plotRect: plotRect,
                                    domain: domain,
                                    metrics: metrics,
                                    series: renderedSeries
                                )
                            }

                            if isCartesian, let hit = inspectedHit, crosshairNormalized != nil {
                                drawCrosshair(
                                    context: &context,
                                    plotRect: plotRect,
                                    domain: domain,
                                    hit: hit
                                )
                            }
                        }

                        #if canImport(SpriteKit)
                        if useSpriteKit, let domain {
                            SpriteKitChartView(
                                type: type,
                                series: makeSpriteSeries(from: renderedSeries),
                                domain: domain,
                                lineWidth: options.lineWidth,
                                barWidthRatio: options.barWidthRatio,
                                animated: false,
                                colormap: options.colormap
                            )
                            .frame(width: plotRect.width, height: plotRect.height)
                            .offset(x: plotRect.minX, y: plotRect.minY)
                        }
                        #endif
                    }
                    .contentShape(Rectangle())
                    .modifier(
                        InteractiveInspectionModifier(
                            enabled: options.interactive && isCartesian,
                            allowDrag: !useSpriteKit,
                            plotRect: plotRect,
                            onInspect: { location in
                                updateInspection(at: location, plotRect: plotRect, domain: domain, domainInput: domainInput)
                            },
                            onEnd: {
                                inspectedHit = nil
                                crosshairNormalized = nil
                            }
                        )
                    )
                }
                .frame(minHeight: 80, maxHeight: .infinity)

                if showLegendRow {
                    legendView(for: renderedSeries)
                        .padding(.horizontal, 4)
                        .fixedSize(horizontal: false, vertical: true)
                        .layoutPriority(1)
                }
            }
            .padding(outerPadding)
        }
        .frame(minHeight: 120, idealHeight: 260)
        .accessibilityElement(children: .combine)
        .accessibilityLabel(title)
        .accessibilityValue(accessibilitySummary(domain: domain, seriesCount: renderedSeries.count))
    }

    /// Renders this SwiftUI chart view to PNG image data offscreen using `ImageRenderer`.
    /// - Parameters:
    ///   - size: Output image dimensions in points. Defaults to `800×480`.
    ///   - scale: Pixel scale factor. Defaults to `2.0`.
    /// - Returns: Encoded PNG bytes, or `nil` if rasterization fails.
    @MainActor
    public func renderPNGData(
        size: CGSize = CGSize(width: 800, height: 480),
        scale: CGFloat = 2.0
    ) -> Data? {
        // Force SwiftUI Canvas rendering offscreen because SpriteView does not rasterize inside ImageRenderer.
        var pngOptions = options
        pngOptions.renderer = .canvas
        let canvasView = SwiftSciChartView(
            title: title,
            type: type,
            series: series,
            options: pngOptions
        )
        let renderer = ImageRenderer(
            content: canvasView
                .frame(width: max(1, size.width), height: max(1, size.height))
        )
        renderer.scale = max(1.0, scale)

        #if canImport(AppKit)
        guard let nsImage = renderer.nsImage,
              let tiffData = nsImage.tiffRepresentation,
              let bitmap = NSBitmapImageRep(data: tiffData) else {
            return nil
        }
        return bitmap.representation(using: .png, properties: [:])
        #elseif canImport(UIKit)
        return renderer.uiImage?.pngData()
        #else
        return nil
        #endif
    }

    // MARK: - Adaptive Helpers

    private func isCompactWidth(for size: CGSize) -> Bool {
        #if !os(macOS)
        return horizontalSizeClass == .compact || (size.width > 0 && size.width < 420)
        #else
        return size.width > 0 && size.width < 420
        #endif
    }

    private func isCompactHeight(for size: CGSize) -> Bool {
        #if !os(macOS)
        return verticalSizeClass == .compact || (size.height > 0 && size.height < 220)
        #else
        return size.height > 0 && size.height < 220
        #endif
    }

    private func shouldUseSpriteKit(for renderedSeries: [ChartSeries]) -> Bool {
        #if canImport(SpriteKit)
        if options.renderer == .spriteKit {
            return true
        }
        if options.renderer == .automatic && type == .scatter {
            let totalPoints = renderedSeries.reduce(0) { $0 + min($1.x.count, $1.y.count) }
            return totalPoints >= 500
        }
        return false
        #else
        return false
        #endif
    }

    private func shouldDisplayLegend(for renderedSeries: [ChartSeries]) -> Bool {
        type == .donut || renderedSeries.count > 1 || renderedSeries.contains { !($0.name?.isEmpty ?? true) }
    }

    private func shouldShowExternalLegend(for renderedSeries: [ChartSeries]) -> Bool {
        options.showLegend && shouldDisplayLegend(for: renderedSeries)
    }

    private func decimatedSeries() -> [ChartSeries] {
        guard let maxPts = options.maxRenderedPoints,
              maxPts >= 3,
              type == .line || type == .area || type == .scatter else {
            return series
        }

        return series.map { item in
            guard item.x.count > maxPts, item.y.count > maxPts else { return item }
            let sampled = ChartDecimator.downsampleLTTB(x: item.x, y: item.y, targetCount: maxPts)
            let sampledLower: [Double]?
            let sampledUpper: [Double]?
            if let lower = item.lowerBound, lower.count >= item.x.count {
                sampledLower = ChartDecimator.downsampleLTTB(x: item.x, y: lower, targetCount: maxPts).y
            } else {
                sampledLower = nil
            }
            if let upper = item.upperBound, upper.count >= item.x.count {
                sampledUpper = ChartDecimator.downsampleLTTB(x: item.x, y: upper, targetCount: maxPts).y
            } else {
                sampledUpper = nil
            }
            return ChartSeries(
                id: item.id,
                x: sampled.x,
                y: sampled.y,
                color: item.color,
                name: item.name,
                lowerBound: sampledLower,
                upperBound: sampledUpper
            )
        }
    }

    #if canImport(SpriteKit)
    private func makeSpriteSeries(from renderedSeries: [ChartSeries]) -> [ChartSpriteSeries] {
        renderedSeries.map { item in
            let resolved = item.color.resolve(in: environment)
            return ChartSpriteSeries(
                id: item.id,
                x: item.x,
                y: item.y,
                lowerBound: item.lowerBound,
                upperBound: item.upperBound,
                red: CGFloat(resolved.red),
                green: CGFloat(resolved.green),
                blue: CGFloat(resolved.blue),
                alpha: CGFloat(resolved.opacity),
                name: item.name
            )
        }
    }
    #endif

    // MARK: - Inspection & Subviews

    private func updateInspection(
        at location: CGPoint,
        plotRect: CGRect,
        domain: ChartDomain?,
        domainInput: [(id: String, x: [Double], y: [Double], lower: [Double]?, upper: [Double]?)]
    ) {
        guard let domain, plotRect.width > 0, plotRect.height > 0 else {
            inspectedHit = nil
            crosshairNormalized = nil
            return
        }

        let nx = max(0.0, min(1.0, Double((location.x - plotRect.minX) / plotRect.width)))
        let ny = max(0.0, min(1.0, Double((plotRect.maxY - location.y) / plotRect.height)))
        crosshairNormalized = CGPoint(x: nx, y: ny)
        inspectedHit = ChartLayoutEngine.nearestPoint(
            normalizedX: nx,
            normalizedY: ny,
            domain: domain,
            seriesData: domainInput
        )
    }

    @ViewBuilder
    private func readoutPill(for hit: ChartHitResult) -> some View {
        let base = "x: \(formatReadout(hit.x))  y: \(formatReadout(hit.y))"
        let text: String = {
            if let lo = hit.lowerBound, let hi = hit.upperBound {
                return "\(base) [\(formatReadout(lo)), \(formatReadout(hi))]"
            }
            return base
        }()

        Text(text)
            .font(.caption2.monospacedDigit())
            .foregroundStyle(.primary)
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(.quaternary, in: Capsule())
    }

    private func donutLegendItems(for renderedSeries: [ChartSeries]) -> [(id: String, label: String, color: Color)] {
        let rawSlices: [(id: String, label: String, value: Double, color: Color)]
        if renderedSeries.count > 1 {
            rawSlices = renderedSeries.enumerated().compactMap { idx, item in
                let sum = item.y.filter { $0.isFinite && $0 > 0 }.reduce(0.0, +)
                guard sum > 0 else { return nil }
                let label = (item.name?.isEmpty == false)
                    ? item.name!
                    : (options.categoryLabels != nil && idx < options.categoryLabels!.count ? options.categoryLabels![idx] : "Series \(idx + 1)")
                return (item.id, label, sum, item.color)
            }
        } else if let first = renderedSeries.first {
            let palette = ChartTheme.default.palette
            rawSlices = first.y.enumerated().compactMap { idx, val in
                guard val.isFinite, val > 0 else { return nil }
                let label = (options.categoryLabels != nil && idx < options.categoryLabels!.count) ? options.categoryLabels![idx] : "Slice \(idx + 1)"
                let sliceColor: Color = first.y.count == 1 ? first.color : {
                    let c = palette[idx % palette.count]
                    return Color(.sRGB, red: c.r, green: c.g, blue: c.b, opacity: 1.0)
                }()
                return ("\(first.id)-\(idx)", label, val, sliceColor)
            }
        } else {
            rawSlices = []
        }

        let total = max(1e-9, rawSlices.map(\.value).reduce(0.0, +))
        return rawSlices.map { slice in
            let pct = Int((slice.value / total * 100.0).rounded())
            return (slice.id, "\(slice.label) (\(pct)%)", slice.color)
        }
    }

    @ViewBuilder
    private func legendView(for renderedSeries: [ChartSeries]) -> some View {
        let items: [(id: String, label: String, color: Color)] = {
            if type == .donut {
                return donutLegendItems(for: renderedSeries)
            }
            return renderedSeries.enumerated().map { idx, item in
                let label = item.name?.isEmpty == false ? item.name! : "Series \(idx + 1)"
                return (item.id, label, item.color)
            }
        }()

        ChartLegendFlowLayout(spacing: 12, lineSpacing: 6) {
            ForEach(items, id: \.id) { item in
                HStack(spacing: 5) {
                    RoundedRectangle(cornerRadius: 2)
                        .fill(item.color)
                        .frame(width: 10, height: 10)
                    Text(item.label)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }
        }
    }

    // MARK: - Canvas Drawing

    private func drawChrome(
        context: inout GraphicsContext,
        size: CGSize,
        plotRect: CGRect,
        domain: ChartDomain,
        metrics: ChartMetrics,
        series renderedSeries: [ChartSeries],
        xTicks: [ChartTick],
        yTicks: [ChartTick]
    ) {
        if options.showGrid && type != .heatmap {
            var gridPath = Path()
            for tick in xTicks {
                let px = plotRect.minX + CGFloat(tick.normalizedPosition) * plotRect.width
                gridPath.move(to: CGPoint(x: px, y: plotRect.minY))
                gridPath.addLine(to: CGPoint(x: px, y: plotRect.maxY))
            }
            for tick in yTicks {
                let py = plotRect.maxY - CGFloat(tick.normalizedPosition) * plotRect.height
                gridPath.move(to: CGPoint(x: plotRect.minX, y: py))
                gridPath.addLine(to: CGPoint(x: plotRect.maxX, y: py))
            }
            context.stroke(
                gridPath,
                with: .color(.gray.opacity(0.2)),
                style: StrokeStyle(lineWidth: 0.75, dash: [3, 3])
            )
        }

        if options.showAxes {
            var tickPath = Path()

            if type == .cartesian {
                let originXVal = min(domain.maxX, max(domain.minX, 0.0))
                let originYVal = min(domain.maxY, max(domain.minY, 0.0))
                let axisX = plotRect.minX + CGFloat((originXVal - domain.minX) / domain.rangeX) * plotRect.width
                let axisY = plotRect.maxY - CGFloat((originYVal - domain.minY) / domain.rangeY) * plotRect.height
                let crossesAtOrigin = (domain.minX <= 0 && domain.maxX >= 0 && domain.minY <= 0 && domain.maxY >= 0)

                var originAxes = Path()
                originAxes.move(to: CGPoint(x: axisX, y: plotRect.maxY))
                originAxes.addLine(to: CGPoint(x: axisX, y: plotRect.minY + 6))
                originAxes.move(to: CGPoint(x: plotRect.minX, y: axisY))
                originAxes.addLine(to: CGPoint(x: plotRect.maxX - 6, y: axisY))
                context.stroke(originAxes, with: .color(.gray.opacity(0.7)), lineWidth: 1.25)

                // Arrowheads at +Y (top) and +X (right)
                var yArrow = Path()
                yArrow.move(to: CGPoint(x: axisX, y: plotRect.minY))
                yArrow.addLine(to: CGPoint(x: axisX - 3.5, y: plotRect.minY + 7))
                yArrow.addLine(to: CGPoint(x: axisX + 3.5, y: plotRect.minY + 7))
                yArrow.closeSubpath()
                context.fill(yArrow, with: .color(.gray.opacity(0.8)))

                var xArrow = Path()
                xArrow.move(to: CGPoint(x: plotRect.maxX, y: axisY))
                xArrow.addLine(to: CGPoint(x: plotRect.maxX - 7, y: axisY - 3.5))
                xArrow.addLine(to: CGPoint(x: plotRect.maxX - 7, y: axisY + 3.5))
                xArrow.closeSubpath()
                context.fill(xArrow, with: .color(.gray.opacity(0.8)))

                let xLabelBelow = (plotRect.maxY - axisY) >= 16.0
                for tick in xTicks {
                    if crossesAtOrigin && abs(tick.value) < 1e-9 { continue }
                    let px = plotRect.minX + CGFloat(tick.normalizedPosition) * plotRect.width
                    tickPath.move(to: CGPoint(x: px, y: axisY - 3))
                    tickPath.addLine(to: CGPoint(x: px, y: axisY + 3))
                    context.draw(
                        Text(tick.label)
                            .font(.system(size: metrics.fontSize))
                            .foregroundStyle(.secondary),
                        at: CGPoint(x: px, y: xLabelBelow ? (axisY + 5) : (axisY - 5)),
                        anchor: xLabelBelow ? .top : .bottom
                    )
                }

                let yLabelLeft = (axisX - plotRect.minX) >= 24.0
                for tick in yTicks {
                    if crossesAtOrigin && abs(tick.value) < 1e-9 { continue }
                    let py = plotRect.maxY - CGFloat(tick.normalizedPosition) * plotRect.height
                    tickPath.move(to: CGPoint(x: axisX - 3, y: py))
                    tickPath.addLine(to: CGPoint(x: axisX + 3, y: py))
                    context.draw(
                        Text(tick.label)
                            .font(.system(size: metrics.fontSize))
                            .foregroundStyle(.secondary),
                        at: CGPoint(x: yLabelLeft ? (axisX - 6) : (axisX + 6), y: py),
                        anchor: yLabelLeft ? .trailing : .leading
                    )
                }

                if crossesAtOrigin {
                    let originAnchor: UnitPoint = (yLabelLeft && xLabelBelow) ? .topTrailing
                        : (!yLabelLeft && xLabelBelow) ? .topLeading
                        : (yLabelLeft && !xLabelBelow) ? .bottomTrailing : .bottomLeading
                    context.draw(
                        Text("0")
                            .font(.system(size: metrics.fontSize))
                            .foregroundStyle(.secondary),
                        at: CGPoint(
                            x: yLabelLeft ? (axisX - 6) : (axisX + 6),
                            y: xLabelBelow ? (axisY + 5) : (axisY - 5)
                        ),
                        anchor: originAnchor
                    )
                }
            } else {
                var axisPath = Path()
                axisPath.move(to: CGPoint(x: plotRect.minX, y: plotRect.minY))
                axisPath.addLine(to: CGPoint(x: plotRect.minX, y: plotRect.maxY))
                axisPath.addLine(to: CGPoint(x: plotRect.maxX, y: plotRect.maxY))
                context.stroke(axisPath, with: .color(.gray.opacity(0.6)), lineWidth: 1.0)

                if type == .heatmap {
                    let numRows = max(1, renderedSeries.count)
                    let numCols = max(1, renderedSeries.map(\.y.count).max() ?? 1)
                    let cellW = plotRect.width / CGFloat(numCols)
                    let cellH = plotRect.height / CGFloat(numRows)

                    for cIdx in 0..<numCols {
                        let cx = plotRect.minX + (CGFloat(cIdx) + 0.5) * cellW
                        tickPath.move(to: CGPoint(x: cx, y: plotRect.maxY))
                        tickPath.addLine(to: CGPoint(x: cx, y: plotRect.maxY + 4))
                        let label = (options.categoryLabels != nil && cIdx < options.categoryLabels!.count)
                            ? options.categoryLabels![cIdx]
                            : "\(cIdx)"
                        context.draw(
                            Text(label)
                                .font(.system(size: metrics.fontSize))
                                .foregroundStyle(.secondary),
                            at: CGPoint(x: cx, y: plotRect.maxY + 6),
                            anchor: .top
                        )
                    }

                    for rIdx in 0..<numRows {
                        let cy = plotRect.minY + (CGFloat(rIdx) + 0.5) * cellH
                        tickPath.move(to: CGPoint(x: plotRect.minX - 4, y: cy))
                        tickPath.addLine(to: CGPoint(x: plotRect.minX, y: cy))
                        let rowLabel: String
                        if let name = renderedSeries[rIdx].name, !name.isEmpty {
                            rowLabel = name
                        } else if let cat = options.categoryLabels, rIdx < cat.count {
                            rowLabel = cat[rIdx]
                        } else {
                            rowLabel = "R\(rIdx)"
                        }
                        context.draw(
                            Text(rowLabel)
                                .font(.system(size: metrics.fontSize))
                                .foregroundStyle(.secondary),
                            at: CGPoint(x: plotRect.minX - 6, y: cy),
                            anchor: .trailing
                        )
                    }
                } else {
                    if type == .boxPlot {
                        for (idx, item) in renderedSeries.enumerated() {
                            let px = plotRect.minX + CGFloat((Double(idx) - domain.minX) / domain.rangeX) * plotRect.width
                            tickPath.move(to: CGPoint(x: px, y: plotRect.maxY))
                            tickPath.addLine(to: CGPoint(x: px, y: plotRect.maxY + 4))
                            let label = (item.name?.isEmpty == false ? item.name! : (options.categoryLabels != nil && idx < options.categoryLabels!.count ? options.categoryLabels![idx] : item.id))
                            context.draw(
                                Text(label)
                                    .font(.system(size: metrics.fontSize))
                                    .foregroundStyle(.secondary),
                                at: CGPoint(x: px, y: plotRect.maxY + 6),
                                anchor: .top
                            )
                        }
                    } else if type == .bar, let catLabels = options.categoryLabels, let firstX = renderedSeries.first?.x {
                        let count = min(catLabels.count, firstX.count)
                        for idx in 0..<count where firstX[idx].isFinite {
                            let px = plotRect.minX + CGFloat((firstX[idx] - domain.minX) / domain.rangeX) * plotRect.width
                            tickPath.move(to: CGPoint(x: px, y: plotRect.maxY))
                            tickPath.addLine(to: CGPoint(x: px, y: plotRect.maxY + 4))
                            context.draw(
                                Text(catLabels[idx])
                                    .font(.system(size: metrics.fontSize))
                                    .foregroundStyle(.secondary),
                                at: CGPoint(x: px, y: plotRect.maxY + 6),
                                anchor: .top
                            )
                        }
                    } else {
                        for tick in xTicks {
                            let px = plotRect.minX + CGFloat(tick.normalizedPosition) * plotRect.width
                            tickPath.move(to: CGPoint(x: px, y: plotRect.maxY))
                            tickPath.addLine(to: CGPoint(x: px, y: plotRect.maxY + 4))
                            context.draw(
                                Text(tick.label)
                                    .font(.system(size: metrics.fontSize))
                                    .foregroundStyle(.secondary),
                                at: CGPoint(x: px, y: plotRect.maxY + 6),
                                anchor: .top
                            )
                        }
                    }

                    for tick in yTicks {
                        let py = plotRect.maxY - CGFloat(tick.normalizedPosition) * plotRect.height
                        tickPath.move(to: CGPoint(x: plotRect.minX - 4, y: py))
                        tickPath.addLine(to: CGPoint(x: plotRect.minX, y: py))
                        context.draw(
                            Text(tick.label)
                                .font(.system(size: metrics.fontSize))
                                .foregroundStyle(.secondary),
                            at: CGPoint(x: plotRect.minX - 6, y: py),
                            anchor: .trailing
                        )
                    }
                }
            }
            context.stroke(tickPath, with: .color(.gray.opacity(0.5)), lineWidth: 1.0)

            if metrics.showAxisLabels, let xLabel = options.xAxisLabel, !xLabel.isEmpty {
                context.draw(
                    Text(xLabel)
                        .font(.system(size: metrics.fontSize + 1, weight: .medium))
                        .foregroundStyle(.primary),
                    at: CGPoint(x: plotRect.midX, y: size.height - 4),
                    anchor: .bottom
                )
            }

            if metrics.showAxisLabels, let yLabel = options.yAxisLabel, !yLabel.isEmpty {
                var rotated = context
                rotated.translateBy(x: 12, y: plotRect.midY)
                rotated.rotate(by: .degrees(-90))
                rotated.draw(
                    Text(yLabel)
                        .font(.system(size: metrics.fontSize + 1, weight: .medium))
                        .foregroundStyle(.primary),
                    at: .zero,
                    anchor: .center
                )
            }
        }
    }

    private func drawCanvasData(
        context: inout GraphicsContext,
        plotRect: CGRect,
        domain: ChartDomain,
        metrics: ChartMetrics,
        series renderedSeries: [ChartSeries]
    ) {
        var clipped = context
        if type != .radar && type != .donut && type != .polar {
            clipped.clip(to: Path(plotRect))
        }

        func mapPoint(_ xVal: Double, _ yVal: Double) -> CGPoint {
            let px = plotRect.minX + CGFloat((xVal - domain.minX) / domain.rangeX) * plotRect.width
            let py = plotRect.maxY - CGFloat((yVal - domain.minY) / domain.rangeY) * plotRect.height
            return CGPoint(x: px, y: py)
        }

        switch type {
        case .line, .area, .cartesian:
            let baselineY = (domain.minY <= 0 && domain.maxY >= 0) ? 0.0 : domain.minY
            let pyBase = mapPoint(domain.minX, baselineY).y

            for item in renderedSeries {
                if let lower = item.lowerBound, let upper = item.upperBound {
                    let boundCount = min(item.x.count, min(lower.count, upper.count))
                    var upperPts: [CGPoint] = []
                    var lowerPts: [CGPoint] = []

                    func flushBand() {
                        guard upperPts.count >= 2 else {
                            upperPts.removeAll(keepingCapacity: true)
                            lowerPts.removeAll(keepingCapacity: true)
                            return
                        }
                        var band = Path()
                        band.move(to: upperPts[0])
                        for pt in upperPts.dropFirst() { band.addLine(to: pt) }
                        for pt in lowerPts.reversed() { band.addLine(to: pt) }
                        band.closeSubpath()
                        clipped.fill(band, with: .color(item.color.opacity(0.18)))
                        upperPts.removeAll(keepingCapacity: true)
                        lowerPts.removeAll(keepingCapacity: true)
                    }

                    for idx in 0..<boundCount {
                        let xv = item.x[idx]
                        let lv = lower[idx]
                        let uv = upper[idx]
                        if xv.isFinite, lv.isFinite, uv.isFinite {
                            upperPts.append(mapPoint(xv, uv))
                            lowerPts.append(mapPoint(xv, lv))
                        } else {
                            flushBand()
                        }
                    }
                    flushBand()
                }

                let count = min(item.x.count, item.y.count)
                var runPts: [CGPoint] = []

                func flushRun() {
                    if runPts.count >= 2 {
                        if type == .area {
                            var areaPath = Path()
                            areaPath.move(to: CGPoint(x: runPts[0].x, y: pyBase))
                            for pt in runPts { areaPath.addLine(to: pt) }
                            areaPath.addLine(to: CGPoint(x: runPts[runPts.count - 1].x, y: pyBase))
                            areaPath.closeSubpath()
                            clipped.fill(
                                areaPath,
                                with: .linearGradient(
                                    Gradient(colors: [item.color.opacity(0.32), item.color.opacity(0.02)]),
                                    startPoint: CGPoint(x: plotRect.midX, y: plotRect.minY),
                                    endPoint: CGPoint(x: plotRect.midX, y: pyBase)
                                )
                            )
                        }

                        var linePath = Path()
                        linePath.move(to: runPts[0])
                        for pt in runPts.dropFirst() { linePath.addLine(to: pt) }
                        clipped.stroke(
                            linePath,
                            with: .color(item.color),
                            style: StrokeStyle(lineWidth: options.lineWidth, lineCap: .round, lineJoin: .round)
                        )
                    } else if let single = runPts.first {
                        let r = max(2.0, options.lineWidth)
                        clipped.fill(
                            Path(ellipseIn: CGRect(x: single.x - r, y: single.y - r, width: r * 2, height: r * 2)),
                            with: .color(item.color)
                        )
                    }
                    runPts.removeAll(keepingCapacity: true)
                }

                for idx in 0..<count {
                    let xv = item.x[idx]
                    let yv = item.y[idx]
                    if xv.isFinite, yv.isFinite {
                        runPts.append(mapPoint(xv, yv))
                    } else {
                        flushRun()
                    }
                }
                flushRun()
            }

        case .scatter:
            let radius = max(2.0, options.lineWidth * 2.0)
            for item in renderedSeries {
                let count = min(item.x.count, item.y.count)
                for idx in 0..<count {
                    let xv = item.x[idx]
                    let yv = item.y[idx]
                    guard xv.isFinite, yv.isFinite else { continue }
                    let pt = mapPoint(xv, yv)
                    let rect = CGRect(x: pt.x - radius, y: pt.y - radius, width: radius * 2, height: radius * 2)
                    clipped.fill(Path(ellipseIn: rect), with: .color(item.color.opacity(0.85)))
                }
            }

        case .bar:
            let baselineY = (domain.minY <= 0 && domain.maxY >= 0) ? 0.0 : (domain.maxY < 0 ? domain.maxY : domain.minY)
            let pyBase = mapPoint(domain.minX, baselineY).y
            let seriesCount = max(1, renderedSeries.count)

            let distinctX = Array(Set(renderedSeries.flatMap { item in
                zip(item.x, item.y).compactMap { ($0.0.isFinite && $0.1.isFinite) ? $0.0 : nil }
            })).sorted()
            var minStep = Double.infinity
            if distinctX.count >= 2 {
                for idx in 0..<(distinctX.count - 1) {
                    let diff = distinctX[idx + 1] - distinctX[idx]
                    if diff > 0 { minStep = min(minStep, diff) }
                }
            }
            let step = minStep.isFinite ? minStep : 1.0
            let stepPx = CGFloat(step / domain.rangeX) * plotRect.width
            let groupWidth = max(4.0, stepPx * options.barWidthRatio)
            let barWidth = max(2.0, groupWidth / CGFloat(seriesCount))

            for (sIdx, item) in renderedSeries.enumerated() {
                let count = min(item.x.count, item.y.count)
                for idx in 0..<count {
                    let xv = item.x[idx]
                    let yv = item.y[idx]
                    guard xv.isFinite, yv.isFinite else { continue }
                    let pt = mapPoint(xv, yv)
                    let centerX = pt.x - groupWidth / 2.0 + (CGFloat(sIdx) + 0.5) * barWidth
                    let rectY = min(pt.y, pyBase)
                    let rectH = max(1.0, abs(pt.y - pyBase))
                    let rect = CGRect(x: centerX - barWidth / 2.0, y: rectY, width: barWidth, height: rectH)
                    clipped.fill(Path(roundedRect: rect, cornerRadius: 1.5), with: .color(item.color))
                }
            }

        case .histogram:
            let pyZero = mapPoint(domain.minX, 0.0).y
            for item in renderedSeries {
                let bins = ChartLayoutEngine.computeHistogramBins(values: item.y, minY: domain.minX, maxY: domain.maxX)
                guard !bins.isEmpty else { continue }

                for bin in bins {
                    let x0 = mapPoint(bin.lower, 0.0).x
                    let x1 = mapPoint(bin.upper, 0.0).x
                    let slotW = max(1.0, x1 - x0)
                    let barW = max(1.0, slotW * options.barWidthRatio)
                    let barX = x0 + (slotW - barW) / 2.0
                    let barTop = mapPoint(bin.lower, Double(bin.count)).y
                    let barH = max(0.0, pyZero - barTop)
                    let rect = CGRect(x: barX, y: barTop, width: barW, height: barH)
                    clipped.fill(Path(roundedRect: rect, cornerRadius: 1.0), with: .color(item.color))
                }
            }

        case .heatmap:
            let numRows = max(1, renderedSeries.count)
            let numCols = max(1, renderedSeries.map(\.y.count).max() ?? 1)
            let cellW = plotRect.width / CGFloat(numCols)
            let cellH = plotRect.height / CGFloat(numRows)

            let finiteVals = renderedSeries.flatMap { $0.y.filter(\.isFinite) }
            let valMin = finiteVals.min() ?? 0.0
            let valMax = finiteVals.max() ?? 1.0
            let valSpan = valMax > valMin ? valMax - valMin : 1.0

            for (rIdx, item) in renderedSeries.enumerated() {
                let resolved = item.color.resolve(in: environment)
                let fallback = ChartRGBA(
                    r: Double(resolved.red),
                    g: Double(resolved.green),
                    b: Double(resolved.blue),
                    a: Double(resolved.opacity)
                )

                for (cIdx, val) in item.y.enumerated() {
                    guard val.isFinite else { continue }
                    let norm = (val - valMin) / valSpan
                    let rgba = options.colormap.color(at: norm, fallback: fallback)
                    let cellColor = Color(.sRGB, red: rgba.r, green: rgba.g, blue: rgba.b, opacity: rgba.a)
                    let cellRect = CGRect(
                        x: plotRect.minX + CGFloat(cIdx) * cellW,
                        y: plotRect.minY + CGFloat(rIdx) * cellH,
                        width: max(1.0, cellW - 1.0),
                        height: max(1.0, cellH - 1.0)
                    )
                    clipped.fill(Path(roundedRect: cellRect, cornerRadius: 2.0), with: .color(cellColor))

                    if options.showCellValues && min(cellW, cellH) >= 28.0 {
                        let ink = rgba.luminance < 0.45
                            ? Color.white
                            : Color(red: 0.08, green: 0.1, blue: 0.14)
                        clipped.draw(
                            Text(String(format: "%.2f", val))
                                .font(.system(size: min(11, metrics.fontSize), weight: .semibold).monospacedDigit())
                                .foregroundStyle(ink),
                            at: CGPoint(x: cellRect.midX, y: cellRect.midY),
                            anchor: .center
                        )
                    }
                }
            }

        case .boxPlot:
            let slotW = plotRect.width / CGFloat(max(1, renderedSeries.count))
            let boxW = min(56.0, slotW * 0.45 * options.barWidthRatio)
            let capW = boxW * 0.5

            for (idx, item) in renderedSeries.enumerated() {
                guard let stats = ChartLayoutEngine.computeBoxPlotStats(values: item.y) else { continue }
                let cx = mapPoint(Double(idx), stats.median).x
                let yMinW = mapPoint(Double(idx), stats.minWhisker).y
                let yQ1 = mapPoint(Double(idx), stats.q1).y
                let yMed = mapPoint(Double(idx), stats.median).y
                let yQ3 = mapPoint(Double(idx), stats.q3).y
                let yMaxW = mapPoint(Double(idx), stats.maxWhisker).y

                var whiskers = Path()
                whiskers.move(to: CGPoint(x: cx, y: yMinW))
                whiskers.addLine(to: CGPoint(x: cx, y: yQ1))
                whiskers.move(to: CGPoint(x: cx, y: yQ3))
                whiskers.addLine(to: CGPoint(x: cx, y: yMaxW))
                whiskers.move(to: CGPoint(x: cx - capW / 2.0, y: yMinW))
                whiskers.addLine(to: CGPoint(x: cx + capW / 2.0, y: yMinW))
                whiskers.move(to: CGPoint(x: cx - capW / 2.0, y: yMaxW))
                whiskers.addLine(to: CGPoint(x: cx + capW / 2.0, y: yMaxW))
                clipped.stroke(whiskers, with: .color(item.color), lineWidth: 1.5)

                let boxRect = CGRect(
                    x: cx - boxW / 2.0,
                    y: min(yQ3, yQ1),
                    width: boxW,
                    height: max(2.0, abs(yQ1 - yQ3))
                )
                let boxPath = Path(roundedRect: boxRect, cornerRadius: 2.0)
                clipped.fill(boxPath, with: .color(item.color.opacity(0.25)))
                clipped.stroke(boxPath, with: .color(item.color), lineWidth: 1.75)

                var medLine = Path()
                medLine.move(to: CGPoint(x: cx - boxW / 2.0, y: yMed))
                medLine.addLine(to: CGPoint(x: cx + boxW / 2.0, y: yMed))
                clipped.stroke(medLine, with: .color(item.color), lineWidth: 2.75)

                for outVal in stats.outliers {
                    let py = mapPoint(Double(idx), outVal).y
                    let dotRect = CGRect(x: cx - 3.5, y: py - 3.5, width: 7, height: 7)
                    clipped.stroke(Path(ellipseIn: dotRect), with: .color(item.color), lineWidth: 1.5)
                }
            }

        case .radar:
            let numAxes = max(3, renderedSeries.map(\.y.count).max() ?? 3)
            let center = CGPoint(x: plotRect.midX, y: plotRect.midY)
            let radius = max(12.0, min(plotRect.width, plotRect.height) * 0.36)
            let maxVal = max(1e-9, domain.maxY)

            for ringIdx in 1...4 {
                let r = radius * (CGFloat(ringIdx) / 4.0)
                var ring = Path()
                for axis in 0..<numAxes {
                    let angle = -Double.pi / 2.0 + (2.0 * Double.pi * Double(axis) / Double(numAxes))
                    let pt = CGPoint(x: center.x + CGFloat(cos(angle)) * r, y: center.y + CGFloat(sin(angle)) * r)
                    if axis == 0 { ring.move(to: pt) } else { ring.addLine(to: pt) }
                }
                ring.closeSubpath()
                clipped.stroke(ring, with: .color(.gray.opacity(0.28)), lineWidth: 0.85)
            }

            var spokes = Path()
            for axis in 0..<numAxes {
                let angle = -Double.pi / 2.0 + (2.0 * Double.pi * Double(axis) / Double(numAxes))
                let vx = center.x + CGFloat(cos(angle)) * radius
                let vy = center.y + CGFloat(sin(angle)) * radius
                spokes.move(to: center)
                spokes.addLine(to: CGPoint(x: vx, y: vy))

                let label = (options.categoryLabels != nil && axis < options.categoryLabels!.count)
                    ? options.categoryLabels![axis]
                    : "Metric \(axis + 1)"
                let lx = center.x + CGFloat(cos(angle)) * (radius + 14.0)
                let ly = center.y + CGFloat(sin(angle)) * (radius + 14.0)
                let anchor: UnitPoint = cos(angle) > 0.25 ? .leading : (cos(angle) < -0.25 ? .trailing : .center)
                clipped.draw(
                    Text(label)
                        .font(.system(size: max(9, metrics.fontSize - 1)))
                        .foregroundStyle(.secondary),
                    at: CGPoint(x: lx, y: ly),
                    anchor: anchor
                )
            }
            clipped.stroke(spokes, with: .color(.gray.opacity(0.32)), lineWidth: 0.85)

            for item in renderedSeries {
                var poly = Path()
                var pts: [CGPoint] = []
                for axis in 0..<numAxes {
                    let raw = axis < item.y.count && item.y[axis].isFinite ? max(0.0, item.y[axis]) : 0.0
                    let norm = CGFloat(min(1.0, raw / maxVal))
                    let angle = -Double.pi / 2.0 + (2.0 * Double.pi * Double(axis) / Double(numAxes))
                    let pt = CGPoint(
                        x: center.x + CGFloat(cos(angle)) * radius * norm,
                        y: center.y + CGFloat(sin(angle)) * radius * norm
                    )
                    pts.append(pt)
                    if axis == 0 { poly.move(to: pt) } else { poly.addLine(to: pt) }
                }
                poly.closeSubpath()
                clipped.fill(poly, with: .color(item.color.opacity(0.22)))
                clipped.stroke(poly, with: .color(item.color), style: StrokeStyle(lineWidth: options.lineWidth, lineJoin: .round))
                for pt in pts {
                    clipped.fill(Path(ellipseIn: CGRect(x: pt.x - 3, y: pt.y - 3, width: 6, height: 6)), with: .color(item.color))
                }
            }

        case .donut:
            var slices: [(value: Double, color: Color)] = []
            if renderedSeries.count > 1 {
                for item in renderedSeries {
                    let sum = item.y.filter { $0.isFinite && $0 > 0 }.reduce(0.0, +)
                    if sum > 0 { slices.append((sum, item.color)) }
                }
            } else if let first = renderedSeries.first {
                let palette = ChartTheme.default.palette
                for (idx, val) in first.y.enumerated() where val.isFinite && val > 0 {
                    let sliceColor: Color = first.y.count == 1 ? first.color : {
                        let c = palette[idx % palette.count]
                        return Color(.sRGB, red: c.r, green: c.g, blue: c.b, opacity: 1.0)
                    }()
                    slices.append((val, sliceColor))
                }
            }

            let total = slices.map(\.value).reduce(0.0, +)
            guard total > 0 else { break }

            let center = CGPoint(x: plotRect.midX, y: plotRect.midY)
            let outerR = max(16.0, min(plotRect.width, plotRect.height) * 0.40)
            let innerR = outerR * 0.56
            let gap = slices.count > 1 ? 0.02 : 0.0
            var startAngle = -Double.pi / 2.0

            for slice in slices {
                let sweep = (slice.value / total) * 2.0 * Double.pi
                let a0 = Angle(radians: startAngle + gap / 2.0)
                let a1 = Angle(radians: startAngle + sweep - gap / 2.0)
                startAngle += sweep
                guard a1.radians > a0.radians else { continue }

                var slicePath = Path()
                slicePath.addArc(center: center, radius: outerR, startAngle: a0, endAngle: a1, clockwise: false)
                slicePath.addArc(center: center, radius: innerR, startAngle: a1, endAngle: a0, clockwise: true)
                slicePath.closeSubpath()
                clipped.fill(slicePath, with: .color(slice.color))
            }

            clipped.draw(
                Text(formatReadout(total))
                    .font(.system(size: max(12, metrics.fontSize + 3), weight: .semibold).monospacedDigit())
                    .foregroundStyle(.primary),
                at: CGPoint(x: center.x, y: center.y - 6),
                anchor: .center
            )
            clipped.draw(
                Text("Total")
                    .font(.system(size: max(9, metrics.fontSize - 1)))
                    .foregroundStyle(.secondary),
                at: CGPoint(x: center.x, y: center.y + 10),
                anchor: .center
            )

        case .polar:
            let center = CGPoint(x: plotRect.midX, y: plotRect.midY)
            let outerR = max(12.0, min(plotRect.width, plotRect.height) * 0.41)
            let rMax = max(1e-9, domain.maxX)
            let isCompact = min(plotRect.width, plotRect.height) < 170.0

            // 4 concentric rings and radius tick labels along +0 ray
            for ringIdx in 1...4 {
                let frac = Double(ringIdx) / 4.0
                let rad = outerR * CGFloat(frac)
                let ringRect = CGRect(x: center.x - rad, y: center.y - rad, width: rad * 2, height: rad * 2)
                clipped.stroke(
                    Path(ellipseIn: ringRect),
                    with: .color(.gray.opacity(0.28)),
                    style: StrokeStyle(lineWidth: 0.85, dash: [3, 3])
                )
                if !isCompact || ringIdx % 2 == 0 {
                    clipped.draw(
                        Text(formatReadout(rMax * frac))
                            .font(.system(size: max(8, metrics.fontSize - 2)))
                            .foregroundStyle(.secondary),
                        at: CGPoint(x: center.x + rad, y: center.y + 8),
                        anchor: .top
                    )
                }
            }

            // 12 radial spokes every 30 deg (pi/6)
            let radianLabels = ["0", "π/6", "π/3", "π/2", "2π/3", "5π/6", "π", "7π/6", "4π/3", "3π/2", "5π/3", "11π/6"]
            let degreeLabels = ["0°", "30°", "60°", "90°", "120°", "150°", "180°", "210°", "240°", "270°", "300°", "330°"]
            let angleLabels = options.polarAngleUnit == .degrees ? degreeLabels : radianLabels

            var spokes = Path()
            for spokeIdx in 0..<12 {
                let theta = Double(spokeIdx) * (Double.pi / 6.0)
                let cosT = cos(theta)
                let sinT = sin(theta)
                spokes.move(to: center)
                spokes.addLine(to: CGPoint(x: center.x + CGFloat(cosT) * outerR, y: center.y - CGFloat(sinT) * outerR))

                if !isCompact || spokeIdx % 3 == 0 {
                    let lx = center.x + CGFloat(cosT) * (outerR + 14.0)
                    let ly = center.y - CGFloat(sinT) * (outerR + 14.0)
                    let anchor: UnitPoint = cosT > 0.25 ? .leading : (cosT < -0.25 ? .trailing : .center)
                    clipped.draw(
                        Text(angleLabels[spokeIdx])
                            .font(.system(size: max(9, metrics.fontSize - 1)))
                            .foregroundStyle(.secondary),
                        at: CGPoint(x: lx, y: ly),
                        anchor: anchor
                    )
                }
            }
            clipped.stroke(spokes, with: .color(.gray.opacity(0.32)), lineWidth: 0.85)

            // Polar curve series (x = theta in radians, y = r)
            for item in renderedSeries {
                let count = min(item.x.count, item.y.count)
                var runPts: [CGPoint] = []
                func flushPolarRun() {
                    if runPts.count >= 2 {
                        var path = Path()
                        path.move(to: runPts[0])
                        for pt in runPts.dropFirst() { path.addLine(to: pt) }
                        clipped.stroke(
                            path,
                            with: .color(item.color),
                            style: StrokeStyle(lineWidth: options.lineWidth, lineCap: .round, lineJoin: .round)
                        )
                    } else if let single = runPts.first {
                        let r = max(2.0, options.lineWidth)
                        clipped.fill(
                            Path(ellipseIn: CGRect(x: single.x - r, y: single.y - r, width: r * 2, height: r * 2)),
                            with: .color(item.color)
                        )
                    }
                    runPts.removeAll(keepingCapacity: true)
                }

                for idx in 0..<count {
                    let theta = item.x[idx]
                    let r = item.y[idx]
                    if theta.isFinite, r.isFinite {
                        let normR = CGFloat(r / rMax) * outerR
                        runPts.append(CGPoint(
                            x: center.x + normR * CGFloat(cos(theta)),
                            y: center.y - normR * CGFloat(sin(theta))
                        ))
                    } else {
                        flushPolarRun()
                    }
                }
                flushPolarRun()
            }
        }
    }

    private func drawCrosshair(
        context: inout GraphicsContext,
        plotRect: CGRect,
        domain: ChartDomain,
        hit: ChartHitResult
    ) {
        let px = plotRect.minX + CGFloat((hit.x - domain.minX) / domain.rangeX) * plotRect.width
        let py = plotRect.maxY - CGFloat((hit.y - domain.minY) / domain.rangeY) * plotRect.height
        guard px >= plotRect.minX, px <= plotRect.maxX, py >= plotRect.minY, py <= plotRect.maxY else { return }

        var crosshair = Path()
        crosshair.move(to: CGPoint(x: px, y: plotRect.minY))
        crosshair.addLine(to: CGPoint(x: px, y: plotRect.maxY))
        crosshair.move(to: CGPoint(x: plotRect.minX, y: py))
        crosshair.addLine(to: CGPoint(x: plotRect.maxX, y: py))
        context.stroke(
            crosshair,
            with: .color(.primary.opacity(0.35)),
            style: StrokeStyle(lineWidth: 1.0, dash: [4, 3])
        )

        let ringRect = CGRect(x: px - 5, y: py - 5, width: 10, height: 10)
        context.stroke(Path(ellipseIn: ringRect), with: .color(.primary), lineWidth: 1.5)
    }

    private func formatReadout(_ value: Double) -> String {
        let absVal = abs(value)
        if absVal >= 1_000_000 || (value != 0 && absVal < 0.001) {
            return String(format: "%.2e", value)
        }
        let rounded = value.rounded()
        if abs(value - rounded) < 1e-6 {
            return rounded == 0 ? "0" : String(format: "%.0f", rounded)
        }
        var str = String(format: "%.2f", value)
        while str.last == "0" { str.removeLast() }
        if str.last == "." { str.removeLast() }
        return str == "-0" ? "0" : str
    }

    private func accessibilitySummary(domain: ChartDomain?, seriesCount: Int) -> String {
        guard let domain else {
            return "\(type.rawValue) chart with no finite data"
        }
        return "\(type.rawValue) chart, \(seriesCount) series, Y range \(formatReadout(domain.minY)) to \(formatReadout(domain.maxY))"
    }
}

private struct ChartLegendFlowLayout: Layout {
    var spacing: CGFloat = 12
    var lineSpacing: CGFloat = 6

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxWidth = proposal.width ?? .greatestFiniteMagnitude
        var currentX: CGFloat = 0
        var currentY: CGFloat = 0
        var rowHeight: CGFloat = 0
        var maxRowWidth: CGFloat = 0

        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if currentX > 0 && currentX + size.width > maxWidth {
                maxRowWidth = max(maxRowWidth, currentX - spacing)
                currentX = 0
                currentY += rowHeight + lineSpacing
                rowHeight = 0
            }
            currentX += size.width + spacing
            rowHeight = max(rowHeight, size.height)
        }
        maxRowWidth = max(maxRowWidth, max(0, currentX - spacing))
        let totalHeight = subviews.isEmpty ? 0 : (currentY + rowHeight)
        return CGSize(width: proposal.width ?? maxRowWidth, height: totalHeight)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var currentX = bounds.minX
        var currentY = bounds.minY
        var rowHeight: CGFloat = 0

        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if currentX > bounds.minX && currentX + size.width > bounds.maxX {
                currentX = bounds.minX
                currentY += rowHeight + lineSpacing
                rowHeight = 0
            }
            subview.place(at: CGPoint(x: currentX, y: currentY), proposal: .unspecified)
            currentX += size.width + spacing
            rowHeight = max(rowHeight, size.height)
        }
    }
}

private struct InteractiveInspectionModifier: ViewModifier {
    let enabled: Bool
    let allowDrag: Bool
    let plotRect: CGRect
    let onInspect: (CGPoint) -> Void
    let onEnd: () -> Void

    func body(content: Content) -> some View {
        if !enabled {
            content
        } else if allowDrag {
            content
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { value in
                            onInspect(value.location)
                        }
                        .onEnded { _ in
                            onEnd()
                        }
                )
                .onContinuousHover { phase in
                    switch phase {
                    case .active(let location):
                        onInspect(location)
                    case .ended:
                        onEnd()
                    }
                }
        } else {
            content
                .onContinuousHover { phase in
                    switch phase {
                    case .active(let location):
                        onInspect(location)
                    case .ended:
                        onEnd()
                    }
                }
        }
    }
}

extension ChartExporter {
    /// Renders a self-contained SVG string directly from SwiftUI `ChartSeries` and `ChartOptions`.
    /// - Parameters:
    ///   - title: Chart title displayed at the top of the SVG canvas.
    ///   - type: Chart rendering mode. Defaults to `.line`.
    ///   - series: SwiftUI series models to convert and export.
    ///   - options: Native chart configuration mapped to SVG export options.
    ///   - width: Target SVG width in pixels. Defaults to `800`.
    ///   - height: Target SVG height in pixels. Defaults to `480`.
    /// - Returns: Self-contained `<svg ...>...</svg>` markup.
    public static func renderSVG(
        title: String,
        type: ChartType = .line,
        series: [ChartSeries],
        options: ChartOptions = .default,
        width: Int = 800,
        height: Int = 480
    ) -> String {
        let env = EnvironmentValues()
        let convertedSeries: [ChartSeriesData] = series.map { item in
            let resolved = item.color.resolve(in: env)
            let r = Int(max(0, min(255, (resolved.red * 255.0).rounded())))
            let g = Int(max(0, min(255, (resolved.green * 255.0).rounded())))
            let b = Int(max(0, min(255, (resolved.blue * 255.0).rounded())))
            let hex = String(format: "#%02X%02X%02X", r, g, b)
            return ChartSeriesData(
                id: item.id,
                name: item.name,
                x: item.x,
                y: item.y,
                lowerBound: item.lowerBound,
                upperBound: item.upperBound,
                hexColor: hex
            )
        }
        let svgOptions = ChartSVGOptions(
            showAxes: options.showAxes,
            showGrid: options.showGrid,
            showLegend: options.showLegend,
            lineWidth: Double(options.lineWidth),
            barWidthRatio: Double(options.barWidthRatio),
            xAxisLabel: options.xAxisLabel,
            yAxisLabel: options.yAxisLabel,
            colormap: options.colormap,
            showCellValues: options.showCellValues,
            categoryLabels: options.categoryLabels,
            equalAspect: options.equalAspect,
            polarAngleUnit: options.polarAngleUnit
        )
        return renderSVG(
            title: title,
            type: type,
            series: convertedSeries,
            options: svgOptions,
            width: width,
            height: height
        )
    }
}
#endif
