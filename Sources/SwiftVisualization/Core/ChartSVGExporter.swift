import CoreGraphics
import Foundation

/// Configuration options for pure-Swift SVG chart generation.
public struct ChartSVGOptions: Sendable, Equatable {
    /// Whether to render coordinate axes, tick marks, and tick labels.
    public var showAxes: Bool
    /// Whether to render background gridlines aligned with axis ticks.
    public var showGrid: Bool
    /// Whether to render a series legend when multiple or named series are present.
    public var showLegend: Bool
    /// Stroke width for line series and marker scaling for scatter plots.
    public var lineWidth: Double
    /// Width ratio for bars in bar charts, histograms, and box plots (`0.1...1.0`).
    public var barWidthRatio: Double
    /// Optional label rendered beneath the horizontal X axis.
    public var xAxisLabel: String?
    /// Optional label rendered alongside the vertical Y axis.
    public var yAxisLabel: String?
    /// Perceptual colormap applied to `.heatmap` cells.
    public var colormap: ChartColormap
    /// Whether `.heatmap` cells display numeric value annotations when cell dimensions allow.
    public var showCellValues: Bool
    /// Optional discrete category labels for `.bar`, `.heatmap`, `.boxPlot`, `.radar`, and `.donut`.
    public var categoryLabels: [String]?
    /// Whether `.cartesian` charts preserve a 1:1 data-unit aspect ratio (`dx == dy` in pixels).
    public var equalAspect: Bool
    /// Angular unit used for `.polar` spoke labels (`.radians` or `.degrees`).
    public var polarAngleUnit: ChartPolarAngleUnit

    /// Creates SVG rendering options.
    /// - Parameters:
    ///   - showAxes: Whether to draw axes and ticks. Defaults to `true`.
    ///   - showGrid: Whether to draw background gridlines. Defaults to `true`.
    ///   - showLegend: Whether to draw the series legend. Defaults to `true`.
    ///   - lineWidth: Stroke width in SVG user units. Defaults to `2.0`.
    ///   - barWidthRatio: Relative bar fill width clamped to `0.1...1.0`. Defaults to `0.8`.
    ///   - xAxisLabel: Optional horizontal axis title.
    ///   - yAxisLabel: Optional vertical axis title.
    ///   - colormap: Colormap used for `.heatmap` rendering. Defaults to `.viridis`.
    ///   - showCellValues: Whether heatmap cells display formatted values. Defaults to `true`.
    ///   - categoryLabels: Optional discrete axis/slice/spoke labels.
    ///   - equalAspect: Whether `.cartesian` enforces 1:1 axis scaling. Defaults to `false`.
    ///   - polarAngleUnit: Angular label unit for `.polar` charts. Defaults to `.radians`.
    public init(
        showAxes: Bool = true,
        showGrid: Bool = true,
        showLegend: Bool = true,
        lineWidth: Double = 2.0,
        barWidthRatio: Double = 0.8,
        xAxisLabel: String? = nil,
        yAxisLabel: String? = nil,
        colormap: ChartColormap = .viridis,
        showCellValues: Bool = true,
        categoryLabels: [String]? = nil,
        equalAspect: Bool = false,
        polarAngleUnit: ChartPolarAngleUnit = .radians
    ) {
        self.showAxes = showAxes
        self.showGrid = showGrid
        self.showLegend = showLegend
        self.lineWidth = max(0.25, lineWidth.isFinite ? lineWidth : 2.0)
        self.barWidthRatio = max(0.1, min(1.0, barWidthRatio.isFinite ? barWidthRatio : 0.8))
        self.xAxisLabel = xAxisLabel
        self.yAxisLabel = yAxisLabel
        self.colormap = colormap
        self.showCellValues = showCellValues
        self.categoryLabels = categoryLabels
        self.equalAspect = equalAspect
        self.polarAngleUnit = polarAngleUnit
    }

    /// Default SVG chart export configuration.
    public static let `default` = ChartSVGOptions()
}

extension ChartExporter {
    /// Renders a self-contained, zero-dependency SVG document for one or more data series.
    ///
    /// The generated SVG embeds inline CSS supporting light and dark color schemes and makes
    /// zero external network or CDN requests. All user-provided strings are XML-escaped.
    /// - Parameters:
    ///   - title: Chart title displayed at the top of the SVG canvas.
    ///   - type: Chart rendering mode across all `ChartType` variants.
    ///   - series: Series payloads to render.
    ///   - options: Visual layout and formatting options.
    ///   - width: Target SVG width in pixels/user units. Defaults to `800`.
    ///   - height: Target SVG height in pixels/user units. Defaults to `480`.
    /// - Returns: A complete, self-contained `<svg ...>...</svg>` XML string.
    public static func renderSVG(
        title: String,
        type: ChartType,
        series: [ChartSeriesData],
        options: ChartSVGOptions = .default,
        width: Int = 800,
        height: Int = 480
    ) -> String {
        let w = max(1, width)
        let h = max(1, height)
        let safeTitle = escapeXML(title)
        let ariaLabel = safeTitle.isEmpty ? "Chart" : safeTitle

        var lines: [String] = []
        lines.append(#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 \#(w) \#(h)" width="\#(w)" height="\#(h)" role="img" aria-label="\#(ariaLabel)">"#)
        lines.append("""
          <style>
            :root {
              --bg: #ffffff;
              --fg: #111827;
              --muted: #6b7280;
              --grid: #e5e7eb;
              --axis: #9ca3af;
            }
            @media (prefers-color-scheme: dark) {
              :root {
                --bg: #111827;
                --fg: #f9fafb;
                --muted: #9ca3af;
                --grid: #374151;
                --axis: #6b7280;
              }
            }
            svg { background: var(--bg); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
            .title { fill: var(--fg); font-weight: 600; }
            .axis-label { fill: var(--fg); font-weight: 500; }
            .tick-label { fill: var(--muted); }
            .legend-label { fill: var(--fg); }
            .grid-line { stroke: var(--grid); stroke-width: 1; stroke-dasharray: 3,3; }
            .axis-line { stroke: var(--axis); stroke-width: 1.25; }
            .tick-mark { stroke: var(--axis); stroke-width: 1; }
            .empty-label { fill: var(--muted); }
          </style>
        """)
        lines.append(#"  <rect width="\#(w)" height="\#(h)" fill="var(--bg)" />"#)

        let titleOffset: CGFloat = title.isEmpty ? 0 : 28
        if !title.isEmpty {
            let titleFontSize = w < 320 ? 13 : 16
            lines.append(#"  <text x="16" y="22" class="title" font-size="\#(titleFontSize)">\#(safeTitle)</text>"#)
        }

        guard let domain = ChartLayoutEngine.computeDomain(for: type, series: series) else {
            lines.append(#"  <text x="\#(fmt(Double(w) / 2.0))" y="\#(fmt(Double(h) / 2.0))" text-anchor="middle" dominant-baseline="middle" class="empty-label" font-size="14">No data</text>"#)
            lines.append("</svg>")
            return lines.joined(separator: "\n")
        }

        let isCartesian = (type != .radar && type != .donut && type != .polar)
        let contentHeight = max(1, CGFloat(h) - titleOffset)
        let hasXLabel = isCartesian && !(options.xAxisLabel?.isEmpty ?? true)
        let hasYLabel = isCartesian && !(options.yAxisLabel?.isEmpty ?? true)
        let metrics = ChartLayoutEngine.metrics(
            for: CGSize(width: CGFloat(w), height: contentHeight),
            isCompactWidth: w < 360,
            isCompactHeight: h < 260,
            hasXAxisLabel: hasXLabel,
            hasYAxisLabel: hasYLabel,
            showAxes: isCartesian && options.showAxes,
            showLegend: options.showLegend
        )

        var plotLeft = Double(metrics.leading)
        var plotTop = Double(metrics.top + titleOffset)
        var plotWidth = max(1.0, Double(w) - Double(metrics.leading + metrics.trailing))
        var plotHeight = max(1.0, Double(h) - Double(metrics.top + titleOffset + metrics.bottom))
        if type == .cartesian && options.equalAspect {
            let scale = min(plotWidth / domain.rangeX, plotHeight / domain.rangeY)
            let eqW = max(1.0, domain.rangeX * scale)
            let eqH = max(1.0, domain.rangeY * scale)
            plotLeft += (plotWidth - eqW) / 2.0
            plotTop += (plotHeight - eqH) / 2.0
            plotWidth = eqW
            plotHeight = eqH
        }
        let plotBottom = plotTop + plotHeight
        let plotRight = plotLeft + plotWidth

        func mapX(_ xVal: Double) -> Double {
            plotLeft + ((xVal - domain.minX) / domain.rangeX) * plotWidth
        }

        func mapY(_ yVal: Double) -> Double {
            plotBottom - ((yVal - domain.minY) / domain.rangeY) * plotHeight
        }

        let xTicks = (isCartesian && type != .heatmap && type != .boxPlot && (options.showAxes || options.showGrid))
            ? ChartLayoutEngine.generateTicks(min: domain.minX, max: domain.maxX, desiredCount: max(2, metrics.xTickCount))
            : []
        let yTicks = (isCartesian && type != .heatmap && (options.showAxes || options.showGrid))
            ? ChartLayoutEngine.generateTicks(min: domain.minY, max: domain.maxY, desiredCount: max(2, metrics.yTickCount))
            : []

        // Gridlines (cartesian non-heatmap charts only)
        if isCartesian && type != .heatmap && options.showGrid {
            lines.append(#"  <g class="grid">"#)
            for tick in xTicks {
                let px = plotLeft + tick.normalizedPosition * plotWidth
                lines.append(#"    <line x1="\#(fmt(px))" y1="\#(fmt(plotTop))" x2="\#(fmt(px))" y2="\#(fmt(plotBottom))" class="grid-line" />"#)
            }
            for tick in yTicks {
                let py = plotBottom - tick.normalizedPosition * plotHeight
                lines.append(#"    <line x1="\#(fmt(plotLeft))" y1="\#(fmt(py))" x2="\#(fmt(plotRight))" y2="\#(fmt(py))" class="grid-line" />"#)
            }
            lines.append("  </g>")
        }

        // Axes & labels
        if isCartesian && options.showAxes {
            let fontPx = Int(metrics.fontSize.rounded())
            lines.append(#"  <g class="axes">"#)

            if type == .cartesian {
                let originXVal = min(domain.maxX, max(domain.minX, 0.0))
                let originYVal = min(domain.maxY, max(domain.minY, 0.0))
                let axisX = mapX(originXVal)
                let axisY = mapY(originYVal)
                let crossesAtOrigin = (domain.minX <= 0 && domain.maxX >= 0 && domain.minY <= 0 && domain.maxY >= 0)

                // Origin axis lines with +X and +Y arrowheads
                lines.append(#"    <line x1="\#(fmt(axisX))" y1="\#(fmt(plotBottom))" x2="\#(fmt(axisX))" y2="\#(fmt(plotTop + 6))" class="axis-line" />"#)
                lines.append(#"    <polygon points="\#(fmt(axisX)),\#(fmt(plotTop)) \#(fmt(axisX - 3.5)),\#(fmt(plotTop + 7)) \#(fmt(axisX + 3.5)),\#(fmt(plotTop + 7))" fill="var(--axis)" />"#)
                lines.append(#"    <line x1="\#(fmt(plotLeft))" y1="\#(fmt(axisY))" x2="\#(fmt(plotRight - 6))" y2="\#(fmt(axisY))" class="axis-line" />"#)
                lines.append(#"    <polygon points="\#(fmt(plotRight)),\#(fmt(axisY)) \#(fmt(plotRight - 7)),\#(fmt(axisY - 3.5)) \#(fmt(plotRight - 7)),\#(fmt(axisY + 3.5))" fill="var(--axis)" />"#)

                let xLabelBelow = (plotBottom - axisY) >= 16.0
                for tick in xTicks {
                    if crossesAtOrigin && abs(tick.value) < 1e-9 { continue }
                    let px = plotLeft + tick.normalizedPosition * plotWidth
                    let textY = xLabelBelow ? (axisY + Double(fontPx) + 5.0) : (axisY - 6.0)
                    lines.append(#"    <line x1="\#(fmt(px))" y1="\#(fmt(axisY - 3))" x2="\#(fmt(px))" y2="\#(fmt(axisY + 3))" class="tick-mark" />"#)
                    lines.append(#"    <text x="\#(fmt(px))" y="\#(fmt(textY))" text-anchor="middle" class="tick-label" font-size="\#(fontPx)">\#(escapeXML(tick.label))</text>"#)
                }

                let yLabelLeft = (axisX - plotLeft) >= 24.0
                for tick in yTicks {
                    if crossesAtOrigin && abs(tick.value) < 1e-9 { continue }
                    let py = plotBottom - tick.normalizedPosition * plotHeight
                    let textX = yLabelLeft ? (axisX - 6.0) : (axisX + 6.0)
                    let anchor = yLabelLeft ? "end" : "start"
                    lines.append(#"    <line x1="\#(fmt(axisX - 3))" y1="\#(fmt(py))" x2="\#(fmt(axisX + 3))" y2="\#(fmt(py))" class="tick-mark" />"#)
                    lines.append(#"    <text x="\#(fmt(textX))" y="\#(fmt(py))" text-anchor="\#(anchor)" dominant-baseline="middle" class="tick-label" font-size="\#(fontPx)">\#(escapeXML(tick.label))</text>"#)
                }

                if crossesAtOrigin {
                    let ox = yLabelLeft ? (axisX - 6.0) : (axisX + 6.0)
                    let oAnchor = yLabelLeft ? "end" : "start"
                    let oy = xLabelBelow ? (axisY + Double(fontPx) + 5.0) : (axisY - 6.0)
                    lines.append(#"    <text x="\#(fmt(ox))" y="\#(fmt(oy))" text-anchor="\#(oAnchor)" class="tick-label" font-size="\#(fontPx)">0</text>"#)
                }
            } else {
                lines.append(#"    <line x1="\#(fmt(plotLeft))" y1="\#(fmt(plotTop))" x2="\#(fmt(plotLeft))" y2="\#(fmt(plotBottom))" class="axis-line" />"#)
                lines.append(#"    <line x1="\#(fmt(plotLeft))" y1="\#(fmt(plotBottom))" x2="\#(fmt(plotRight))" y2="\#(fmt(plotBottom))" class="axis-line" />"#)

                if type == .heatmap {
                    let numRows = max(1, series.count)
                    let numCols = max(1, series.map(\.y.count).max() ?? 1)
                    let cellW = plotWidth / Double(numCols)
                    let cellH = plotHeight / Double(numRows)

                    for cIdx in 0..<numCols {
                        let cx = plotLeft + (Double(cIdx) + 0.5) * cellW
                        let label = (options.categoryLabels != nil && cIdx < options.categoryLabels!.count)
                            ? options.categoryLabels![cIdx]
                            : "\(cIdx)"
                        lines.append(#"    <line x1="\#(fmt(cx))" y1="\#(fmt(plotBottom))" x2="\#(fmt(cx))" y2="\#(fmt(plotBottom + 4))" class="tick-mark" />"#)
                        lines.append(#"    <text x="\#(fmt(cx))" y="\#(fmt(plotBottom + Double(fontPx) + 5))" text-anchor="middle" class="tick-label" font-size="\#(fontPx)">\#(escapeXML(label))</text>"#)
                    }

                    for rIdx in 0..<numRows {
                        let cy = plotTop + (Double(rIdx) + 0.5) * cellH
                        let rowLabel: String
                        if let name = series[rIdx].name, !name.isEmpty {
                            rowLabel = name
                        } else if let cat = options.categoryLabels, rIdx < cat.count {
                            rowLabel = cat[rIdx]
                        } else {
                            rowLabel = "R\(rIdx)"
                        }
                        lines.append(#"    <line x1="\#(fmt(plotLeft - 4))" y1="\#(fmt(cy))" x2="\#(fmt(plotLeft))" y2="\#(fmt(cy))" class="tick-mark" />"#)
                        lines.append(#"    <text x="\#(fmt(plotLeft - 7))" y="\#(fmt(cy))" text-anchor="end" dominant-baseline="middle" class="tick-label" font-size="\#(fontPx)">\#(escapeXML(rowLabel))</text>"#)
                    }
                } else {
                    if type == .boxPlot {
                        for (idx, item) in series.enumerated() {
                            let px = mapX(Double(idx))
                            let label = (item.name?.isEmpty == false ? item.name! : (options.categoryLabels != nil && idx < options.categoryLabels!.count ? options.categoryLabels![idx] : item.id))
                            lines.append(#"    <line x1="\#(fmt(px))" y1="\#(fmt(plotBottom))" x2="\#(fmt(px))" y2="\#(fmt(plotBottom + 4))" class="tick-mark" />"#)
                            lines.append(#"    <text x="\#(fmt(px))" y="\#(fmt(plotBottom + Double(fontPx) + 5))" text-anchor="middle" class="tick-label" font-size="\#(fontPx)">\#(escapeXML(label))</text>"#)
                        }
                    } else if type == .bar, let catLabels = options.categoryLabels, let firstX = series.first?.x {
                        let count = min(catLabels.count, firstX.count)
                        for idx in 0..<count where firstX[idx].isFinite {
                            let px = mapX(firstX[idx])
                            lines.append(#"    <line x1="\#(fmt(px))" y1="\#(fmt(plotBottom))" x2="\#(fmt(px))" y2="\#(fmt(plotBottom + 4))" class="tick-mark" />"#)
                            lines.append(#"    <text x="\#(fmt(px))" y="\#(fmt(plotBottom + Double(fontPx) + 5))" text-anchor="middle" class="tick-label" font-size="\#(fontPx)">\#(escapeXML(catLabels[idx]))</text>"#)
                        }
                    } else {
                        for tick in xTicks {
                            let px = plotLeft + tick.normalizedPosition * plotWidth
                            lines.append(#"    <line x1="\#(fmt(px))" y1="\#(fmt(plotBottom))" x2="\#(fmt(px))" y2="\#(fmt(plotBottom + 4))" class="tick-mark" />"#)
                            lines.append(#"    <text x="\#(fmt(px))" y="\#(fmt(plotBottom + Double(fontPx) + 5))" text-anchor="middle" class="tick-label" font-size="\#(fontPx)">\#(escapeXML(tick.label))</text>"#)
                        }
                    }

                    for tick in yTicks {
                        let py = plotBottom - tick.normalizedPosition * plotHeight
                        lines.append(#"    <line x1="\#(fmt(plotLeft - 4))" y1="\#(fmt(py))" x2="\#(fmt(plotLeft))" y2="\#(fmt(py))" class="tick-mark" />"#)
                        lines.append(#"    <text x="\#(fmt(plotLeft - 7))" y="\#(fmt(py))" text-anchor="end" dominant-baseline="middle" class="tick-label" font-size="\#(fontPx)">\#(escapeXML(tick.label))</text>"#)
                    }
                }
            }

            if metrics.showAxisLabels, let xLabel = options.xAxisLabel, !xLabel.isEmpty {
                let labelY = min(Double(h) - 6.0, plotBottom + Double(fontPx) + 22.0)
                lines.append(#"    <text x="\#(fmt(plotLeft + plotWidth / 2.0))" y="\#(fmt(labelY))" text-anchor="middle" class="axis-label" font-size="\#(fontPx + 1)">\#(escapeXML(xLabel))</text>"#)
            }

            if metrics.showAxisLabels, let yLabel = options.yAxisLabel, !yLabel.isEmpty {
                let labelX = 14.0
                let labelY = plotTop + plotHeight / 2.0
                lines.append(#"    <text x="\#(fmt(labelX))" y="\#(fmt(labelY))" text-anchor="middle" transform="rotate(-90 \#(fmt(labelX)) \#(fmt(labelY)))" class="axis-label" font-size="\#(fontPx + 1)">\#(escapeXML(yLabel))</text>"#)
            }
            lines.append("  </g>")
        }

        // Data marks
        var legendEntries: [(label: String, color: String)] = []
        lines.append(#"  <g class="series">"#)
        switch type {
        case .line, .cartesian:
            for item in series {
                let color = sanitizeHexColor(item.hexColor)
                emitUncertaintyBand(item: item, color: color, mapX: mapX, mapY: mapY, into: &lines)

                let count = min(item.x.count, item.y.count)
                var runPoints: [(Double, Double)] = []
                for idx in 0..<count {
                    let xv = item.x[idx]
                    let yv = item.y[idx]
                    if xv.isFinite, yv.isFinite {
                        runPoints.append((mapX(xv), mapY(yv)))
                    } else {
                        emitLineRun(runPoints, color: color, lineWidth: options.lineWidth, into: &lines)
                        runPoints.removeAll(keepingCapacity: true)
                    }
                }
                emitLineRun(runPoints, color: color, lineWidth: options.lineWidth, into: &lines)
            }

        case .area:
            let baselineY = (domain.minY <= 0 && domain.maxY >= 0) ? 0.0 : domain.minY
            let pyBase = mapY(baselineY)
            lines.append("    <defs>")
            for (sIdx, item) in series.enumerated() {
                let color = sanitizeHexColor(item.hexColor)
                lines.append("""
                      <linearGradient id="area-grad-\(sIdx)" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stop-color="\(color)" stop-opacity="0.34" />
                        <stop offset="100%" stop-color="\(color)" stop-opacity="0.03" />
                      </linearGradient>
                """)
            }
            lines.append("    </defs>")

            for (sIdx, item) in series.enumerated() {
                let color = sanitizeHexColor(item.hexColor)
                emitUncertaintyBand(item: item, color: color, mapX: mapX, mapY: mapY, into: &lines)

                let count = min(item.x.count, item.y.count)
                var runPoints: [(Double, Double)] = []
                func flushAreaRun() {
                    if runPoints.count >= 2 {
                        let firstX = runPoints.first!.0
                        let lastX = runPoints.last!.0
                        var poly = runPoints.map { "\(fmt($0.0)),\(fmt($0.1))" }
                        poly.append("\(fmt(lastX)),\(fmt(pyBase))")
                        poly.append("\(fmt(firstX)),\(fmt(pyBase))")
                        lines.append(#"    <polygon points="\#(poly.joined(separator: " "))" fill="url(#area-grad-\#(sIdx))" stroke="none" />"#)
                    }
                    emitLineRun(runPoints, color: color, lineWidth: options.lineWidth, into: &lines)
                    runPoints.removeAll(keepingCapacity: true)
                }

                for idx in 0..<count {
                    let xv = item.x[idx]
                    let yv = item.y[idx]
                    if xv.isFinite, yv.isFinite {
                        runPoints.append((mapX(xv), mapY(yv)))
                    } else {
                        flushAreaRun()
                    }
                }
                flushAreaRun()
            }

        case .scatter:
            let radius = max(2.0, options.lineWidth * 1.8)
            for item in series {
                let color = sanitizeHexColor(item.hexColor)
                let count = min(item.x.count, item.y.count)
                for idx in 0..<count {
                    let xv = item.x[idx]
                    let yv = item.y[idx]
                    guard xv.isFinite, yv.isFinite else { continue }
                    lines.append(#"    <circle cx="\#(fmt(mapX(xv)))" cy="\#(fmt(mapY(yv)))" r="\#(fmt(radius))" fill="\#(color)" fill-opacity="0.85" />"#)
                }
            }

        case .bar:
            let baselineY = (domain.minY <= 0 && domain.maxY >= 0) ? 0.0 : (domain.maxY < 0 ? domain.maxY : domain.minY)
            let pyBaseline = mapY(baselineY)
            let seriesCount = max(1, series.count)

            let distinctX = Array(Set(series.flatMap { item in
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
            let stepPx = (step / domain.rangeX) * plotWidth
            let groupWidth = max(4.0, stepPx * options.barWidthRatio)
            let barWidth = max(2.0, groupWidth / Double(seriesCount))

            for (sIdx, item) in series.enumerated() {
                let color = sanitizeHexColor(item.hexColor)
                let count = min(item.x.count, item.y.count)
                for idx in 0..<count {
                    let xv = item.x[idx]
                    let yv = item.y[idx]
                    guard xv.isFinite, yv.isFinite else { continue }
                    let centerX = mapX(xv) - groupWidth / 2.0 + (Double(sIdx) + 0.5) * barWidth
                    let py = mapY(yv)
                    let rectY = min(py, pyBaseline)
                    let rectH = max(1.0, abs(py - pyBaseline))
                    lines.append(#"    <rect x="\#(fmt(centerX - barWidth / 2.0))" y="\#(fmt(rectY))" width="\#(fmt(barWidth))" height="\#(fmt(rectH))" fill="\#(color)" rx="1.5" />"#)
                }
            }

        case .histogram:
            let pyZero = mapY(0.0)
            for item in series {
                let color = sanitizeHexColor(item.hexColor)
                let bins = ChartLayoutEngine.computeHistogramBins(values: item.y, minY: domain.minX, maxY: domain.maxX)
                guard !bins.isEmpty else { continue }

                for bin in bins {
                    let x0 = mapX(bin.lower)
                    let x1 = mapX(bin.upper)
                    let slotW = max(1.0, x1 - x0)
                    let barW = max(1.0, slotW * options.barWidthRatio)
                    let barX = x0 + (slotW - barW) / 2.0
                    let barTop = mapY(Double(bin.count))
                    let barH = max(0.0, pyZero - barTop)
                    lines.append(#"    <rect x="\#(fmt(barX))" y="\#(fmt(barTop))" width="\#(fmt(barW))" height="\#(fmt(barH))" fill="\#(color)" rx="1" />"#)
                }
            }

        case .heatmap:
            let numRows = max(1, series.count)
            let numCols = max(1, series.map(\.y.count).max() ?? 1)
            let cellW = plotWidth / Double(numCols)
            let cellH = plotHeight / Double(numRows)

            let finiteVals = series.flatMap { $0.y.filter(\.isFinite) }
            let valMin = finiteVals.min() ?? 0.0
            let valMax = finiteVals.max() ?? 1.0
            let valSpan = valMax > valMin ? valMax - valMin : 1.0

            for (rIdx, item) in series.enumerated() {
                let fallbackRGBA = parseHexColor(sanitizeHexColor(item.hexColor))
                for (cIdx, val) in item.y.enumerated() {
                    guard val.isFinite else { continue }
                    let norm = (val - valMin) / valSpan
                    let rgba = options.colormap.color(at: norm, fallback: fallbackRGBA)
                    let cx = plotLeft + Double(cIdx) * cellW
                    let cy = plotTop + Double(rIdx) * cellH
                    let rw = max(1.0, cellW - 1.0)
                    let rh = max(1.0, cellH - 1.0)
                    lines.append(#"    <rect x="\#(fmt(cx))" y="\#(fmt(cy))" width="\#(fmt(rw))" height="\#(fmt(rh))" fill="\#(rgba.hexString)" fill-opacity="\#(fmt(rgba.a))" rx="2" />"#)

                    if options.showCellValues && min(cellW, cellH) >= 26.0 {
                        let textFill = rgba.luminance < 0.45 ? "#ffffff" : "#141824"
                        let label = String(format: "%.2f", val)
                        lines.append(#"    <text x="\#(fmt(cx + rw / 2.0))" y="\#(fmt(cy + rh / 2.0))" text-anchor="middle" dominant-baseline="middle" fill="\#(textFill)" font-size="10" font-weight="600">\#(label)</text>"#)
                    }
                }
            }

        case .boxPlot:
            let slotW = plotWidth / Double(max(1, series.count))
            let boxW = min(56.0, slotW * 0.45 * options.barWidthRatio)
            let capW = boxW * 0.5

            for (idx, item) in series.enumerated() {
                guard let stats = ChartLayoutEngine.computeBoxPlotStats(values: item.y) else { continue }
                let color = sanitizeHexColor(item.hexColor)
                let cx = mapX(Double(idx))
                let yMinW = mapY(stats.minWhisker)
                let yQ1 = mapY(stats.q1)
                let yMed = mapY(stats.median)
                let yQ3 = mapY(stats.q3)
                let yMaxW = mapY(stats.maxWhisker)

                // Whisker stems & caps
                lines.append(#"    <line x1="\#(fmt(cx))" y1="\#(fmt(yMinW))" x2="\#(fmt(cx))" y2="\#(fmt(yQ1))" stroke="\#(color)" stroke-width="1.5" />"#)
                lines.append(#"    <line x1="\#(fmt(cx))" y1="\#(fmt(yQ3))" x2="\#(fmt(cx))" y2="\#(fmt(yMaxW))" stroke="\#(color)" stroke-width="1.5" />"#)
                lines.append(#"    <line x1="\#(fmt(cx - capW / 2.0))" y1="\#(fmt(yMinW))" x2="\#(fmt(cx + capW / 2.0))" y2="\#(fmt(yMinW))" stroke="\#(color)" stroke-width="1.5" />"#)
                lines.append(#"    <line x1="\#(fmt(cx - capW / 2.0))" y1="\#(fmt(yMaxW))" x2="\#(fmt(cx + capW / 2.0))" y2="\#(fmt(yMaxW))" stroke="\#(color)" stroke-width="1.5" />"#)

                // IQR box
                let boxTop = min(yQ3, yQ1)
                let boxH = max(2.0, abs(yQ1 - yQ3))
                lines.append(#"    <rect x="\#(fmt(cx - boxW / 2.0))" y="\#(fmt(boxTop))" width="\#(fmt(boxW))" height="\#(fmt(boxH))" fill="\#(color)" fill-opacity="0.25" stroke="\#(color)" stroke-width="1.75" rx="2" />"#)

                // Median line
                lines.append(#"    <line x1="\#(fmt(cx - boxW / 2.0))" y1="\#(fmt(yMed))" x2="\#(fmt(cx + boxW / 2.0))" y2="\#(fmt(yMed))" stroke="\#(color)" stroke-width="2.75" />"#)

                // Outliers
                for outVal in stats.outliers {
                    lines.append(#"    <circle cx="\#(fmt(cx))" cy="\#(fmt(mapY(outVal)))" r="3.5" fill="none" stroke="\#(color)" stroke-width="1.5" />"#)
                }
            }

        case .radar:
            let numAxes = max(3, series.map(\.y.count).max() ?? 3)
            let cx = plotLeft + plotWidth / 2.0
            let cy = plotTop + plotHeight / 2.0
            let radius = max(12.0, min(plotWidth, plotHeight) * 0.36)
            let maxVal = max(1e-9, domain.maxY)

            // Concentric rings
            for ringIdx in 1...4 {
                let r = radius * (Double(ringIdx) / 4.0)
                let ringPts = (0..<numAxes).map { axis -> String in
                    let angle = -Double.pi / 2.0 + (2.0 * Double.pi * Double(axis) / Double(numAxes))
                    return "\(fmt(cx + cos(angle) * r)),\(fmt(cy + sin(angle) * r))"
                }.joined(separator: " ")
                lines.append(#"    <polygon points="\#(ringPts)" fill="none" class="grid-line" />"#)
            }

            // Spokes & spoke labels
            let labelFont = max(9, Int(metrics.fontSize.rounded()) - 1)
            for axis in 0..<numAxes {
                let angle = -Double.pi / 2.0 + (2.0 * Double.pi * Double(axis) / Double(numAxes))
                let vx = cx + cos(angle) * radius
                let vy = cy + sin(angle) * radius
                lines.append(#"    <line x1="\#(fmt(cx))" y1="\#(fmt(cy))" x2="\#(fmt(vx))" y2="\#(fmt(vy))" class="grid-line" />"#)

                let lx = cx + cos(angle) * (radius + 14.0)
                let ly = cy + sin(angle) * (radius + 14.0)
                let anchor: String
                if cos(angle) > 0.25 {
                    anchor = "start"
                } else if cos(angle) < -0.25 {
                    anchor = "end"
                } else {
                    anchor = "middle"
                }
                let spokeLabel = (options.categoryLabels != nil && axis < options.categoryLabels!.count)
                    ? options.categoryLabels![axis]
                    : "Metric \(axis + 1)"
                lines.append(#"    <text x="\#(fmt(lx))" y="\#(fmt(ly))" text-anchor="\#(anchor)" dominant-baseline="middle" class="tick-label" font-size="\#(labelFont)">\#(escapeXML(spokeLabel))</text>"#)
            }

            // Series polygons
            for item in series {
                let color = sanitizeHexColor(item.hexColor)
                var polyPts: [(Double, Double)] = []
                for axis in 0..<numAxes {
                    let raw = axis < item.y.count && item.y[axis].isFinite ? max(0.0, item.y[axis]) : 0.0
                    let norm = min(1.0, raw / maxVal)
                    let angle = -Double.pi / 2.0 + (2.0 * Double.pi * Double(axis) / Double(numAxes))
                    polyPts.append((cx + cos(angle) * radius * norm, cy + sin(angle) * radius * norm))
                }
                let encoded = polyPts.map { "\(fmt($0.0)),\(fmt($0.1))" }.joined(separator: " ")
                lines.append(#"    <polygon points="\#(encoded)" fill="\#(color)" fill-opacity="0.22" stroke="\#(color)" stroke-width="\#(fmt(options.lineWidth))" stroke-linejoin="round" />"#)
                for pt in polyPts {
                    lines.append(#"    <circle cx="\#(fmt(pt.0))" cy="\#(fmt(pt.1))" r="3" fill="\#(color)" />"#)
                }
            }

        case .donut:
            let slices = buildDonutSlices(series: series, categoryLabels: options.categoryLabels)
            let total = slices.map(\.value).reduce(0.0, +)
            if total > 0 {
                let cx = plotLeft + plotWidth / 2.0
                let cy = plotTop + plotHeight / 2.0
                let outerR = max(16.0, min(plotWidth, plotHeight) * 0.40)
                let innerR = outerR * 0.56
                let gap = slices.count > 1 ? 0.02 : 0.0
                var startAngle = -Double.pi / 2.0

                for slice in slices {
                    let fraction = slice.value / total
                    let sweep = fraction * 2.0 * Double.pi
                    let a0 = startAngle + gap / 2.0
                    let a1 = startAngle + sweep - gap / 2.0
                    startAngle += sweep

                    if a1 > a0 {
                        if fraction > 0.9999 {
                            // Full ring path via two semicircles
                            let mid = a0 + Double.pi
                            let d = [
                                "M \(fmt(cx + cos(a0) * outerR)) \(fmt(cy + sin(a0) * outerR))",
                                "A \(fmt(outerR)) \(fmt(outerR)) 0 0 1 \(fmt(cx + cos(mid) * outerR)) \(fmt(cy + sin(mid) * outerR))",
                                "A \(fmt(outerR)) \(fmt(outerR)) 0 0 1 \(fmt(cx + cos(a0) * outerR)) \(fmt(cy + sin(a0) * outerR))",
                                "M \(fmt(cx + cos(a0) * innerR)) \(fmt(cy + sin(a0) * innerR))",
                                "A \(fmt(innerR)) \(fmt(innerR)) 0 0 0 \(fmt(cx + cos(mid) * innerR)) \(fmt(cy + sin(mid) * innerR))",
                                "A \(fmt(innerR)) \(fmt(innerR)) 0 0 0 \(fmt(cx + cos(a0) * innerR)) \(fmt(cy + sin(a0) * innerR))",
                                "Z",
                            ].joined(separator: " ")
                            lines.append(#"    <path d="\#(d)" fill="\#(slice.color)" />"#)
                        } else {
                            let largeArc = (a1 - a0) > Double.pi ? 1 : 0
                            let ox0 = cx + cos(a0) * outerR
                            let oy0 = cy + sin(a0) * outerR
                            let ox1 = cx + cos(a1) * outerR
                            let oy1 = cy + sin(a1) * outerR
                            let ix1 = cx + cos(a1) * innerR
                            let iy1 = cy + sin(a1) * innerR
                            let ix0 = cx + cos(a0) * innerR
                            let iy0 = cy + sin(a0) * innerR
                            let d = "M \(fmt(ox0)) \(fmt(oy0)) A \(fmt(outerR)) \(fmt(outerR)) 0 \(largeArc) 1 \(fmt(ox1)) \(fmt(oy1)) L \(fmt(ix1)) \(fmt(iy1)) A \(fmt(innerR)) \(fmt(innerR)) 0 \(largeArc) 0 \(fmt(ix0)) \(fmt(iy0)) Z"
                            lines.append(#"    <path d="\#(d)" fill="\#(slice.color)" />"#)
                        }
                    }

                    let pct = Int((fraction * 100.0).rounded())
                    legendEntries.append(("\(slice.label) (\(pct)%)", slice.color))
                }

                let totalText = fmt(total)
                lines.append(#"    <text x="\#(fmt(cx))" y="\#(fmt(cy - 6.0))" text-anchor="middle" dominant-baseline="middle" class="title" font-size="15">\#(totalText)</text>"#)
                lines.append(#"    <text x="\#(fmt(cx))" y="\#(fmt(cy + 11.0))" text-anchor="middle" dominant-baseline="middle" class="tick-label" font-size="10">Total</text>"#)
            }

        case .polar:
            let cx = plotLeft + plotWidth / 2.0
            let cy = plotTop + plotHeight / 2.0
            let outerR = max(12.0, min(plotWidth, plotHeight) * 0.41)
            let rMax = max(1e-9, domain.maxX)
            let isCompact = min(plotWidth, plotHeight) < 170.0
            let labelFont = max(9, Int(metrics.fontSize.rounded()) - 1)

            // 4 concentric circles and radius labels along +0 ray
            for ringIdx in 1...4 {
                let frac = Double(ringIdx) / 4.0
                let rad = outerR * frac
                lines.append(#"    <circle cx="\#(fmt(cx))" cy="\#(fmt(cy))" r="\#(fmt(rad))" fill="none" class="grid-line" />"#)
                if !isCompact || ringIdx % 2 == 0 {
                    let rLabel = fmt(rMax * frac)
                    lines.append(#"    <text x="\#(fmt(cx + rad))" y="\#(fmt(cy + 10.0))" text-anchor="middle" class="tick-label" font-size="\#(max(8, labelFont - 1))">\#(rLabel)</text>"#)
                }
            }

            // 12 spokes every 30 degrees (pi/6)
            let radianLabels = ["0", "π/6", "π/3", "π/2", "2π/3", "5π/6", "π", "7π/6", "4π/3", "3π/2", "5π/3", "11π/6"]
            let degreeLabels = ["0°", "30°", "60°", "90°", "120°", "150°", "180°", "210°", "240°", "270°", "300°", "330°"]
            let angleLabels = options.polarAngleUnit == .degrees ? degreeLabels : radianLabels

            for spokeIdx in 0..<12 {
                let theta = Double(spokeIdx) * (Double.pi / 6.0)
                let cosT = cos(theta)
                let sinT = sin(theta)
                let vx = cx + outerR * cosT
                let vy = cy - outerR * sinT
                lines.append(#"    <line x1="\#(fmt(cx))" y1="\#(fmt(cy))" x2="\#(fmt(vx))" y2="\#(fmt(vy))" class="grid-line" />"#)

                if !isCompact || spokeIdx % 3 == 0 {
                    let lx = cx + (outerR + 14.0) * cosT
                    let ly = cy - (outerR + 14.0) * sinT
                    let anchor: String
                    if cosT > 0.25 {
                        anchor = "start"
                    } else if cosT < -0.25 {
                        anchor = "end"
                    } else {
                        anchor = "middle"
                    }
                    lines.append(#"    <text x="\#(fmt(lx))" y="\#(fmt(ly))" text-anchor="\#(anchor)" dominant-baseline="middle" class="tick-label" font-size="\#(labelFont)">\#(angleLabels[spokeIdx])</text>"#)
                }
            }

            // Polar curve plots
            for item in series {
                let color = sanitizeHexColor(item.hexColor)
                let count = min(item.x.count, item.y.count)
                var runPoints: [(Double, Double)] = []
                for idx in 0..<count {
                    let theta = item.x[idx]
                    let r = item.y[idx]
                    if theta.isFinite, r.isFinite {
                        let px = cx + (r / rMax) * outerR * cos(theta)
                        let py = cy - (r / rMax) * outerR * sin(theta)
                        runPoints.append((px, py))
                    } else {
                        emitLineRun(runPoints, color: color, lineWidth: options.lineWidth, into: &lines)
                        runPoints.removeAll(keepingCapacity: true)
                    }
                }
                emitLineRun(runPoints, color: color, lineWidth: options.lineWidth, into: &lines)
            }
        }
        lines.append("  </g>")

        // Legend
        if legendEntries.isEmpty {
            let hasNamedSeries = series.contains { !($0.name ?? "").isEmpty }
            if series.count > 1 || hasNamedSeries {
                legendEntries = series.enumerated().map { idx, item in
                    let labelText = (item.name?.isEmpty == false ? item.name! : "Series \(idx + 1)")
                    return (labelText, sanitizeHexColor(item.hexColor))
                }
            }
        }

        if options.showLegend && metrics.showLegend && !legendEntries.isEmpty {
            let legendFont = max(9, Int(metrics.fontSize.rounded()) - 1)
            let legendY = Double(titleOffset) + 12.0
            var cursorX = plotLeft
            lines.append(#"  <g class="legend">"#)
            for entry in legendEntries {
                let estWidth = Double(entry.label.count) * Double(legendFont) * 0.62 + 22.0
                if cursorX + estWidth > plotRight, cursorX > plotLeft {
                    break
                }
                lines.append(#"    <rect x="\#(fmt(cursorX))" y="\#(fmt(legendY - 5.0))" width="10" height="10" rx="2" fill="\#(entry.color)" />"#)
                lines.append(#"    <text x="\#(fmt(cursorX + 14.0))" y="\#(fmt(legendY))" dominant-baseline="middle" class="legend-label" font-size="\#(legendFont)">\#(escapeXML(entry.label))</text>"#)
                cursorX += estWidth
            }
            lines.append("  </g>")
        }

        lines.append("</svg>")
        return lines.joined(separator: "\n")
    }

    // MARK: - Private SVG Helpers

    private static func emitUncertaintyBand(
        item: ChartSeriesData,
        color: String,
        mapX: (Double) -> Double,
        mapY: (Double) -> Double,
        into lines: inout [String]
    ) {
        guard let lower = item.lowerBound, let upper = item.upperBound else { return }
        let boundCount = min(item.x.count, min(lower.count, upper.count))
        var upperRun: [String] = []
        var lowerRun: [String] = []

        for idx in 0..<boundCount {
            let xv = item.x[idx]
            let lv = lower[idx]
            let uv = upper[idx]
            if xv.isFinite, lv.isFinite, uv.isFinite {
                let px = fmt(mapX(xv))
                upperRun.append("\(px),\(fmt(mapY(uv)))")
                lowerRun.append("\(px),\(fmt(mapY(lv)))")
            } else if upperRun.count >= 2 {
                let polygonPoints = (upperRun + lowerRun.reversed()).joined(separator: " ")
                lines.append(#"    <polygon points="\#(polygonPoints)" fill="\#(color)" fill-opacity="0.18" stroke="none" />"#)
                upperRun.removeAll(keepingCapacity: true)
                lowerRun.removeAll(keepingCapacity: true)
            } else {
                upperRun.removeAll(keepingCapacity: true)
                lowerRun.removeAll(keepingCapacity: true)
            }
        }
        if upperRun.count >= 2 {
            let polygonPoints = (upperRun + lowerRun.reversed()).joined(separator: " ")
            lines.append(#"    <polygon points="\#(polygonPoints)" fill="\#(color)" fill-opacity="0.18" stroke="none" />"#)
        }
    }

    private static func buildDonutSlices(
        series: [ChartSeriesData],
        categoryLabels: [String]?
    ) -> [(label: String, value: Double, color: String)] {
        if series.count > 1 {
            return series.enumerated().compactMap { idx, item in
                let sum = item.y.filter { $0.isFinite && $0 > 0 }.reduce(0.0, +)
                guard sum > 0 else { return nil }
                let label = (item.name?.isEmpty == false)
                    ? item.name!
                    : (categoryLabels != nil && idx < categoryLabels!.count ? categoryLabels![idx] : "Series \(idx + 1)")
                return (label, sum, sanitizeHexColor(item.hexColor))
            }
        } else if let first = series.first {
            let palette = ChartTheme.default.palette
            return first.y.enumerated().compactMap { idx, val in
                guard val.isFinite, val > 0 else { return nil }
                let label = (categoryLabels != nil && idx < categoryLabels!.count) ? categoryLabels![idx] : "Slice \(idx + 1)"
                let color = first.y.count == 1 ? sanitizeHexColor(first.hexColor) : palette[idx % palette.count].hexString
                return (label, val, color)
            }
        }
        return []
    }

    private static func emitLineRun(
        _ points: [(Double, Double)],
        color: String,
        lineWidth: Double,
        into lines: inout [String]
    ) {
        if points.count >= 2 {
            let encoded = points.map { "\(fmt($0.0)),\(fmt($0.1))" }.joined(separator: " ")
            lines.append(#"    <polyline fill="none" stroke="\#(color)" stroke-width="\#(fmt(lineWidth))" stroke-linecap="round" stroke-linejoin="round" points="\#(encoded)" />"#)
        } else if let single = points.first {
            lines.append(#"    <circle cx="\#(fmt(single.0))" cy="\#(fmt(single.1))" r="\#(fmt(max(2.0, lineWidth)))" fill="\#(color)" />"#)
        }
    }

    private static func parseHexColor(_ hex: String) -> ChartRGBA {
        let body = hex.trimmingCharacters(in: .whitespacesAndNewlines).dropFirst()
        guard body.count >= 6,
              let value = UInt64(body.prefix(6), radix: 16) else {
            return ChartRGBA(r: 0.04, g: 0.52, b: 1.0)
        }
        let r = Double((value >> 16) & 0xFF) / 255.0
        let g = Double((value >> 8) & 0xFF) / 255.0
        let b = Double(value & 0xFF) / 255.0
        return ChartRGBA(r: r, g: g, b: b)
    }

    private static func escapeXML(_ string: String) -> String {
        string
            .replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
            .replacingOccurrences(of: "\"", with: "&quot;")
            .replacingOccurrences(of: "'", with: "&#39;")
    }

    private static func sanitizeHexColor(_ hex: String) -> String {
        let trimmed = hex.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("#") else { return "#007AFF" }
        let body = trimmed.dropFirst()
        let validCount = body.count == 3 || body.count == 6 || body.count == 8
        let validDigits = body.allSatisfy { $0.isHexDigit }
        return (validCount && validDigits) ? trimmed : "#007AFF"
    }

    private static func fmt(_ value: Double) -> String {
        guard value.isFinite else { return "0" }
        let rounded = (value * 100.0).rounded() / 100.0
        if rounded == rounded.rounded() {
            return rounded == 0 ? "0" : String(format: "%.0f", Double(rounded))
        }
        var str = String(format: "%.2f", rounded)
        while str.last == "0" { str.removeLast() }
        if str.last == "." { str.removeLast() }
        return str == "-0" ? "0" : str
    }
}
