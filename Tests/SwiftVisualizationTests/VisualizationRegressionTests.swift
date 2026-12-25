#if canImport(SwiftUI)
#if canImport(CoreGraphics)
import CoreGraphics
#endif
import Foundation
#if canImport(ImageIO)
import ImageIO
#endif
import SwiftUI
import Testing
@testable import SwiftVisualization

@Suite("SwiftVisualization Regression Coverage Tests", .serialized)
@MainActor
struct VisualizationRegressionTests {

    private static func assertValidPNG(_ data: Data?) {
        #expect(data != nil)
        if let data {
            #expect(data.count > 8)
            #expect(Array(data.prefix(4)) == [0x89, 0x50, 0x4E, 0x47])
        }
    }

    #if canImport(CoreGraphics) && canImport(ImageIO)
    private static func decodeRGBAPixels(_ data: Data?) -> (width: Int, height: Int, pixels: [UInt8])? {
        guard let data,
              let source = CGImageSourceCreateWithData(data as CFData, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            return nil
        }
        let width = cgImage.width
        let height = cgImage.height
        guard width > 0, height > 0 else { return nil }
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        let drew: Bool = pixels.withUnsafeMutableBytes { buf in
            guard let baseAddress = buf.baseAddress,
                  let ctx = CGContext(
                    data: baseAddress,
                    width: width,
                    height: height,
                    bitsPerComponent: 8,
                    bytesPerRow: width * 4,
                    space: colorSpace,
                    bitmapInfo: bitmapInfo
                  ) else {
                return false
            }
            ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drew else { return nil }
        return (width, height, pixels)
    }
    #endif

    @Test("SwiftSciChartView renders valid PNG across all 11 chart types")
    func testAllChartTypesPNGExport() {
        let multiSeries = [
            ChartSeries(
                id: "s1",
                x: [0, 1, 2, 3, 4],
                y: [1.0, 4.0, 2.5, 5.0, 3.5],
                color: .blue,
                name: "Alpha",
                lowerBound: [0.5, 3.2, 2.0, 4.2, 2.8],
                upperBound: [1.5, 4.8, 3.0, 5.8, 4.2]
            ),
            ChartSeries(
                id: "s2",
                x: [0, 1, 2, 3, 4],
                y: [2.0, 1.5, 3.5, 2.0, 4.5],
                color: .orange,
                name: "Beta"
            ),
        ]

        let boxSeries = [
            ChartSeries(id: "b1", x: [], y: [1, 2, 3, 4, 5, 6, 7, 25], color: .blue, name: "Control"),
            ChartSeries(id: "b2", x: [], y: [2, 3, 4, 5, 6, 7, 8, -10], color: .green, name: "Treatment"),
        ]

        let heatmapSeries = [
            ChartSeries(id: "r0", x: [0, 1, 2], y: [0.1, 0.5, 0.9], color: .purple, name: "Row 0"),
            ChartSeries(id: "r1", x: [0, 1, 2], y: [0.8, 0.3, 0.2], color: .purple, name: "Row 1"),
        ]

        let cases: [(ChartType, [ChartSeries], ChartOptions)] = [
            (.line, multiSeries, ChartOptions(xAxisLabel: "Step", yAxisLabel: "Value", renderer: .canvas)),
            (.area, multiSeries, ChartOptions(xAxisLabel: "Step", yAxisLabel: "Value", renderer: .canvas)),
            (.scatter, multiSeries, ChartOptions(xAxisLabel: "X", yAxisLabel: "Y", renderer: .canvas)),
            (.bar, multiSeries, ChartOptions(xAxisLabel: "Cat", yAxisLabel: "Count", renderer: .canvas, categoryLabels: ["Q1", "Q2", "Q3", "Q4", "Q5"])),
            (.histogram, [ChartSeries(id: "h", x: [], y: [1, 1.2, 1.5, 2, 2.1, 3, 4, 4.5, 5], color: .teal, name: "Dist")], ChartOptions(renderer: .canvas)),
            (.heatmap, heatmapSeries, ChartOptions(renderer: .canvas, colormap: .viridis, showCellValues: true, categoryLabels: ["C0", "C1", "C2"])),
            (.boxPlot, boxSeries, ChartOptions(xAxisLabel: "Group", yAxisLabel: "Score", renderer: .canvas, categoryLabels: ["Control", "Treatment"])),
            (.radar, [
                ChartSeries(id: "rad1", x: [], y: [0.9, 0.7, 0.8, 0.6, 0.95], color: .blue, name: "Model A"),
                ChartSeries(id: "rad2", x: [], y: [0.6, 0.85, 0.7, 0.9, 0.5], color: .red, name: "Model B"),
            ], ChartOptions(renderer: .canvas, categoryLabels: ["Acc", "F1", "Prec", "Rec", "AUC"])),
            (.donut, [
                ChartSeries(id: "d1", x: [], y: [45, 30, 15, 10], color: .blue),
            ], ChartOptions(renderer: .canvas, categoryLabels: ["Train", "Val", "Test", "Holdout"])),
            (.cartesian, [
                ChartSeries.function(name: "cos", color: .blue, in: -Double.pi...Double.pi, samples: 64) { cos($0) },
            ], ChartOptions(xAxisLabel: "x", yAxisLabel: "y", renderer: .canvas, equalAspect: true)),
            (.polar, [
                ChartSeries.polar(name: "Rose", color: .orange, samples: 64) { abs(cos(2 * $0)) },
            ], ChartOptions(renderer: .canvas, polarAngleUnit: .radians)),
        ]

        for (type, series, options) in cases {
            let view = SwiftSciChartView(title: "Chart \(type.rawValue)", type: type, series: series, options: options)
            Self.assertValidPNG(view.renderPNGData(size: CGSize(width: 480, height: 320), scale: 1.0))
        }
    }

    @Test("SwiftSciChartView adapts across compact, suppressed-legend, and regular layouts")
    func testCompactVsRegularLayoutRendering() {
        let manySeries: [ChartSeries] = (0..<6).map { (idx: Int) -> ChartSeries in
            let base = Double(idx)
            return ChartSeries(
                id: "series_\(idx)",
                x: [0.0, 1.0, 2.0, 3.0],
                y: [base, base + 1.0, base + 2.0, base + 1.0],
                color: .blue,
                name: "Long Series Name \(idx + 1)"
            )
        }
        let view = SwiftSciChartView(
            title: "Adaptive Layout Test",
            type: .line,
            series: manySeries,
            options: ChartOptions(xAxisLabel: "Time", yAxisLabel: "Metric", showLegend: true, renderer: .canvas)
        )

        // Very compact height (< 130) suppresses legend row; compact width (< 420) wraps legend and tightens ticks
        Self.assertValidPNG(view.renderPNGData(size: CGSize(width: 260, height: 110), scale: 1.0))
        Self.assertValidPNG(view.renderPNGData(size: CGSize(width: 300, height: 190), scale: 1.0))
        Self.assertValidPNG(view.renderPNGData(size: CGSize(width: 720, height: 420), scale: 1.0))

        // Compact polar (< 170) hides intermediate spoke and ring labels
        let polarView = SwiftSciChartView(
            title: "Compact Polar",
            type: .polar,
            series: [ChartSeries.polar(name: "Spiral", color: .purple, samples: 40) { $0 / (2 * .pi) }],
            options: ChartOptions(renderer: .canvas, polarAngleUnit: .degrees)
        )
        Self.assertValidPNG(polarView.renderPNGData(size: CGSize(width: 180, height: 150), scale: 1.0))

        // Multi-series donut + single-slice donut legend paths
        let multiDonut = SwiftSciChartView(
            title: "Multi Donut",
            type: .donut,
            series: [
                ChartSeries(id: "a", x: [], y: [25, 25], color: .blue, name: "Compute"),
                ChartSeries(id: "b", x: [], y: [50], color: .green, name: "IO"),
            ],
            options: ChartOptions(renderer: .canvas)
        )
        Self.assertValidPNG(multiDonut.renderPNGData(size: CGSize(width: 360, height: 240), scale: 1.0))

        let singleSliceDonut = SwiftSciChartView(
            title: "Single Slice",
            type: .donut,
            series: [ChartSeries(id: "only", x: [], y: [100], color: .orange)],
            options: ChartOptions(renderer: .canvas)
        )
        Self.assertValidPNG(singleSliceDonut.renderPNGData(size: CGSize(width: 360, height: 240), scale: 1.0))
    }

    @Test("SwiftSciChartView handles empty, single-point, and NaN/Inf data safely")
    func testEmptySinglePointAndNaNData() {
        // Empty series -> "No data" placeholder
        let emptyView = SwiftSciChartView(title: "Empty", type: .line, series: [], options: ChartOptions(renderer: .canvas))
        Self.assertValidPNG(emptyView.renderPNGData(size: CGSize(width: 320, height: 200), scale: 1.0))

        // All-NaN series -> "No data" placeholder
        let allNaNView = SwiftSciChartView(
            title: "All NaN",
            type: .scatter,
            series: [ChartSeries(x: [.nan, .infinity], y: [.nan, -.infinity], color: .red)],
            options: ChartOptions(renderer: .canvas)
        )
        Self.assertValidPNG(allNaNView.renderPNGData(size: CGSize(width: 320, height: 200), scale: 1.0))

        // Single-point line, area, cartesian, polar, bar
        let singlePoint = [ChartSeries(id: "pt", x: [5.0], y: [10.0], color: .blue, name: "Solo")]
        for type in [ChartType.line, .area, .cartesian, .polar, .bar, .scatter] {
            let v = SwiftSciChartView(title: "Single \(type.rawValue)", type: type, series: singlePoint, options: ChartOptions(renderer: .canvas))
            Self.assertValidPNG(v.renderPNGData(size: CGSize(width: 320, height: 200), scale: 1.0))
        }

        // Mixed-NaN series splitting line & uncertainty band runs
        let gapped = ChartSeries(
            id: "gap",
            x: [0, 1, 2, 3, 4, 5],
            y: [1, 2, .nan, 4, 5, .infinity],
            color: .indigo,
            name: "Gapped",
            lowerBound: [0.5, 1.5, .nan, 3.5, 4.5, 5.0],
            upperBound: [1.5, 2.5, .nan, 4.5, 5.5, 6.0]
        )
        for type in [ChartType.line, .area, .polar] {
            let v = SwiftSciChartView(title: "Gapped \(type.rawValue)", type: type, series: [gapped], options: ChartOptions(renderer: .canvas))
            Self.assertValidPNG(v.renderPNGData(size: CGSize(width: 360, height: 220), scale: 1.0))
        }
    }

    @Test("SwiftSciChartView applies LTTB decimation with and without uncertainty bounds")
    func testLTTBDecimationInChartView() {
        let count = 600
        let xs = (0..<count).map { Double($0) }
        let ys = xs.map { sin($0 * 0.05) * 10.0 }
        let lo = ys.map { $0 - 1.0 }
        let hi = ys.map { $0 + 1.0 }

        let decimated = ChartDecimator.downsampleLTTB(x: xs, y: ys, targetCount: 40)
        #expect(decimated.x.count == 40)
        #expect(decimated.y.count == 40)
        #expect(decimated.x.first == xs.first)
        #expect(decimated.x.last == xs.last)

        let bandedSeries = [ChartSeries(id: "dense", x: xs, y: ys, color: .blue, name: "Signal", lowerBound: lo, upperBound: hi)]
        let plainSeries = [ChartSeries(id: "plain", x: xs, y: ys, color: .green, name: "Plain")]

        for type in [ChartType.line, .area, .scatter] {
            let viewBanded = SwiftSciChartView(
                title: "Decimated Banded \(type.rawValue)",
                type: type,
                series: bandedSeries,
                options: ChartOptions(maxRenderedPoints: 40, renderer: .canvas)
            )
            Self.assertValidPNG(viewBanded.renderPNGData(size: CGSize(width: 400, height: 240), scale: 1.0))

            let viewPlain = SwiftSciChartView(
                title: "Decimated Plain \(type.rawValue)",
                type: type,
                series: plainSeries,
                options: ChartOptions(maxRenderedPoints: 40, renderer: .canvas)
            )
            Self.assertValidPNG(viewPlain.renderPNGData(size: CGSize(width: 400, height: 240), scale: 1.0))
        }
    }

    @Test("Theme, colormap switching, and SVG export across all chart types")
    func testThemesColormapsAndSVGExport() {
        #expect(ChartTheme.scientific.palette.count >= 6)
        #expect(ChartTheme.vibrant.palette.count >= 6)
        #expect(ChartTheme.scientific != ChartTheme.vibrant)

        let heatmapSeries = [
            ChartSeries(id: "r0", x: [0, 1], y: [0.0, 0.5], color: .blue),
            ChartSeries(id: "r1", x: [0, 1], y: [0.5, 1.0], color: .blue),
        ]

        let colormaps: [ChartColormap] = [.viridis, .plasma, .inferno, .cividis, .blues, .seriesColor]
        for cmap in colormaps {
            let options = ChartOptions(renderer: .canvas, colormap: cmap, showCellValues: cmap != .seriesColor)
            let view = SwiftSciChartView(title: "Heatmap \(cmap.rawValue)", type: .heatmap, series: heatmapSeries, options: options)
            Self.assertValidPNG(view.renderPNGData(size: CGSize(width: 300, height: 220), scale: 1.0))

            let svg = ChartExporter.renderSVG(title: "Heatmap \(cmap.rawValue)", type: .heatmap, series: heatmapSeries, options: options, width: 320, height: 240)
            #expect(svg.contains("<svg"))
            #expect(svg.contains("</svg>"))
        }

        // SVG export for all chart types via SwiftUI convenience overload
        let sampleSeries = [
            ChartSeries(id: "s1", x: [0, 1, 2, 3], y: [10, 25, 18, 30], color: .blue, name: "Series 1"),
        ]
        for type in [ChartType.line, .bar, .scatter, .histogram, .heatmap, .area, .boxPlot, .radar, .donut, .cartesian, .polar] {
            let svg = ChartExporter.renderSVG(
                title: "SVG \(type.rawValue)",
                type: type,
                series: sampleSeries,
                options: ChartOptions(xAxisLabel: "X", yAxisLabel: "Y", equalAspect: type == .cartesian, polarAngleUnit: .degrees),
                width: 400,
                height: 260
            )
            #expect(svg.contains("<svg"))
            #expect(svg.contains("SVG \(type.rawValue)"))
            #expect(svg.contains("</svg>"))
        }
    }

    #if canImport(SpriteKit)
    @Test("SpriteKitChartView and ChartSpriteScene cover all chart types, edge cases, and camera guards")
    func testSpriteKitChartViewAndSceneRegression() {
        let domain = ChartDomain(minX: -5.0, maxX: 5.0, minY: -5.0, maxY: 10.0)
        let scene = ChartSpriteScene(size: CGSize(width: 400, height: 300))

        // Zero plotSize is a safe no-op
        scene.configure(
            type: .scatter,
            series: [ChartSpriteSeries(x: [1], y: [1], red: 1, green: 0, blue: 0)],
            domain: domain,
            plotSize: .zero,
            lineWidth: 2.0,
            barWidthRatio: 0.8,
            animated: false
        )
        #expect(scene.scatterNodeCount == 0)
        #expect(scene.renderedShapeCount == 0)

        // Bar (multi-series with negative values and NaN)
        let barSeries = [
            ChartSpriteSeries(id: "b1", x: [0, 1, 2, .nan], y: [-2, 4, 6, 1], red: 0.2, green: 0.4, blue: 0.9, name: "A"),
            ChartSpriteSeries(id: "b2", x: [0, 1, 2], y: [3, -1, 5], red: 0.9, green: 0.3, blue: 0.2, name: "B"),
        ]
        scene.configure(type: .bar, series: barSeries, domain: domain, plotSize: CGSize(width: 320, height: 220), lineWidth: 2.0, barWidthRatio: 0.7, animated: false)
        #expect(scene.renderedShapeCount == 6)

        // Histogram
        let histSeries = [ChartSpriteSeries(id: "h1", x: [], y: [1, 1.5, 2, 2.2, 3, 4, 4.5, 5], red: 0.1, green: 0.7, blue: 0.6)]
        let histDomain = ChartLayoutEngine.computeDomain(for: .histogram, seriesData: [(x: [], y: histSeries[0].y, lower: nil, upper: nil)]) ?? domain
        scene.configure(type: .histogram, series: histSeries, domain: histDomain, plotSize: CGSize(width: 320, height: 220), lineWidth: 2.0, barWidthRatio: 0.8, animated: false)
        #expect(scene.renderedShapeCount > 0)

        // BoxPlot with outliers
        let boxSeries = [ChartSpriteSeries(id: "bx", x: [], y: [1, 2, 3, 4, 5, 6, 7, 30], red: 0.3, green: 0.5, blue: 0.8)]
        let boxDomain = ChartLayoutEngine.computeDomain(for: .boxPlot, seriesData: [(x: [], y: boxSeries[0].y, lower: nil, upper: nil)]) ?? domain
        scene.configure(type: .boxPlot, series: boxSeries, domain: boxDomain, plotSize: CGSize(width: 320, height: 220), lineWidth: 2.0, barWidthRatio: 0.8, animated: false)
        #expect(scene.renderedShapeCount >= 4) // whiskers + box + median + outlier dot

        // Line / Area / Polar with single-point and NaN gaps
        let gappedSeries = [
            ChartSpriteSeries(
                id: "gap",
                x: [0, .nan, 2, 3, .nan, 4],
                y: [1, 2, 3, 4, .nan, 5],
                lowerBound: [0, .nan, 2, 3, .nan, 4],
                upperBound: [2, .nan, 4, 5, .nan, 6],
                red: 0.4,
                green: 0.2,
                blue: 0.8
            )
        ]
        for mode in [ChartType.line, .area, .polar] {
            scene.configure(type: mode, series: gappedSeries, domain: domain, plotSize: CGSize(width: 320, height: 220), lineWidth: 2.0, barWidthRatio: 0.8, animated: false)
            #expect(scene.renderedShapeCount > 0)
        }

        // Multi-series donut and single-slice donut
        let multiDonut = [
            ChartSpriteSeries(id: "d1", x: [], y: [30, 20], red: 0.1, green: 0.5, blue: 0.9),
            ChartSpriteSeries(id: "d2", x: [], y: [50], red: 0.9, green: 0.5, blue: 0.1),
        ]
        scene.configure(type: .donut, series: multiDonut, domain: domain, plotSize: CGSize(width: 320, height: 220), lineWidth: 2.0, barWidthRatio: 0.8, animated: false)
        #expect(scene.renderedShapeCount == 2)

        let singleDonut = [ChartSpriteSeries(id: "d0", x: [], y: [100], red: 0.2, green: 0.8, blue: 0.3)]
        scene.configure(type: .donut, series: singleDonut, domain: domain, plotSize: CGSize(width: 320, height: 220), lineWidth: 2.0, barWidthRatio: 0.8, animated: false)
        #expect(scene.renderedShapeCount == 1)

        // Heatmap colormap switching
        let heatSeries = [
            ChartSpriteSeries(id: "hm0", x: [0, 1], y: [0.1, .nan], red: 0.2, green: 0.3, blue: 0.9),
            ChartSpriteSeries(id: "hm1", x: [0, 1], y: [0.5, 0.9], red: 0.2, green: 0.3, blue: 0.9),
        ]
        for cmap in [ChartColormap.viridis, .plasma, .inferno, .cividis, .blues, .seriesColor] {
            scene.configure(type: .heatmap, series: heatSeries, domain: domain, plotSize: CGSize(width: 320, height: 220), lineWidth: 2.0, barWidthRatio: 0.8, animated: false, colormap: cmap)
            #expect(scene.renderedShapeCount == 3)
        }

        // Scatter count-change rebuild + non-animated in-place update + empty scatter
        let sc2 = [ChartSpriteSeries(id: "s", x: [0, 1], y: [0, 1], red: 0.1, green: 0.2, blue: 0.3)]
        scene.configure(type: .scatter, series: sc2, domain: domain, plotSize: CGSize(width: 320, height: 220), lineWidth: 2.0, barWidthRatio: 0.8, animated: false)
        #expect(scene.scatterNodeCount == 2)
        scene.configure(type: .scatter, series: sc2, domain: domain, plotSize: CGSize(width: 320, height: 220), lineWidth: 2.5, barWidthRatio: 0.8, animated: false)
        #expect(scene.scatterNodeCount == 2)
        scene.configure(type: .scatter, series: [], domain: domain, plotSize: CGSize(width: 320, height: 220), lineWidth: 2.0, barWidthRatio: 0.8, animated: false)
        #expect(scene.scatterNodeCount == 0)

        // Camera guards against non-finite / non-positive inputs and animated reset
        let zoomBefore = scene.cameraZoomScale
        scene.applyZoom(.nan)
        scene.applyZoom(0)
        scene.applyZoom(-2)
        #expect(scene.cameraZoomScale == zoomBefore)

        let posBefore = scene.camera?.position ?? .zero
        scene.pan(by: CGSize(width: CGFloat.nan, height: 10))
        scene.pan(by: CGSize(width: 10, height: CGFloat.infinity))
        #expect(scene.camera?.position == posBefore)

        scene.applyZoom(2.0)
        scene.pan(by: CGSize(width: 20, height: 15))
        scene.resetCamera(animated: true)
        #expect(scene.cameraZoomScale == 1.0)

        // SpriteKitChartView wrapper construction
        let skView = SpriteKitChartView(
            type: .scatter,
            series: sc2,
            domain: domain,
            lineWidth: 2.0,
            barWidthRatio: 0.8,
            animated: true,
            colormap: .inferno
        )
        #expect(skView.type == .scatter)
        #expect(skView.series.count == 1)
        #expect(skView.colormap == .inferno)
    }

    @Test("renderPNGData forces Canvas offscreen so dense automatic and SpriteKit scatter plots rasterize points")
    func testDenseScatterPNGExportForcesCanvas() {
        let count = 600
        let xs = (0..<count).map { Double($0) }
        let ys = xs.map { sin($0 * 0.05) * 50.0 }
        let denseSeries = [ChartSeries(id: "dense", x: xs, y: ys, color: .blue, name: "Dense")]
        let size = CGSize(width: 400, height: 240)

        let autoView = SwiftSciChartView(
            title: "Dense Scatter",
            type: .scatter,
            series: denseSeries,
            options: ChartOptions(renderer: .automatic)
        )
        let spriteKitView = SwiftSciChartView(
            title: "Dense Scatter",
            type: .scatter,
            series: denseSeries,
            options: ChartOptions(renderer: .spriteKit)
        )
        let canvasView = SwiftSciChartView(
            title: "Dense Scatter",
            type: .scatter,
            series: denseSeries,
            options: ChartOptions(renderer: .canvas)
        )

        let autoPNG = autoView.renderPNGData(size: size, scale: 1.0)
        let skPNG = spriteKitView.renderPNGData(size: size, scale: 1.0)
        let canvasPNG = canvasView.renderPNGData(size: size, scale: 1.0)

        Self.assertValidPNG(autoPNG)
        Self.assertValidPNG(skPNG)
        Self.assertValidPNG(canvasPNG)

        #if canImport(CoreGraphics) && canImport(ImageIO)
        // Compare decoded RGBA pixel buffers rather than raw PNG container bytes:
        // AppKit's NSBitmapImageRep PNG encoder can emit small zlib/metadata byte
        // differences across renders even when the rasterized pixels are identical.
        let autoRGBA = Self.decodeRGBAPixels(autoPNG)
        let skRGBA = Self.decodeRGBAPixels(skPNG)
        let canvasRGBA = Self.decodeRGBAPixels(canvasPNG)
        #expect(autoRGBA != nil)
        #expect(skRGBA != nil)
        #expect(canvasRGBA != nil)
        if let autoRGBA, let skRGBA, let canvasRGBA {
            #expect(autoRGBA.width == canvasRGBA.width && autoRGBA.height == canvasRGBA.height)
            #expect(skRGBA.width == canvasRGBA.width && skRGBA.height == canvasRGBA.height)
            #expect(autoRGBA.pixels == canvasRGBA.pixels)
            #expect(skRGBA.pixels == canvasRGBA.pixels)
            // Verify non-blank rasterized plot content (pixels distinct from top-left background).
            let bgR = canvasRGBA.pixels[0]
            let bgG = canvasRGBA.pixels[1]
            let bgB = canvasRGBA.pixels[2]
            var nonBackgroundPixels = 0
            for idx in stride(from: 0, to: canvasRGBA.pixels.count, by: 4) {
                if canvasRGBA.pixels[idx] != bgR || canvasRGBA.pixels[idx + 1] != bgG || canvasRGBA.pixels[idx + 2] != bgB {
                    nonBackgroundPixels += 1
                }
            }
            #expect(nonBackgroundPixels > 100)
        }
        #else
        #expect(autoPNG == canvasPNG)
        #expect(skPNG == canvasPNG)
        #endif
    }
    #endif
}
#endif
