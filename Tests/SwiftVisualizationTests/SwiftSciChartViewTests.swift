#if canImport(SwiftUI)
import Foundation
import SwiftUI
import Testing
@testable import SwiftVisualization

@Suite("SwiftSciChartView Native Rendering Tests")
@MainActor
struct SwiftSciChartViewTests {

    @Test("SwiftSciChartView line chart initialization")
    func testLineChartInitialization() {
        let series = ChartSeries(
            id: "series_1",
            x: [1.0, 2.0, 3.0, 4.0],
            y: [10.0, 25.0, 15.0, 30.0],
            color: .blue
        )

        let view = SwiftSciChartView(title: "Sample Line Chart", type: .line, series: [series])

        #expect(view.title == "Sample Line Chart")
        #expect(view.type == .line)
        #expect(view.series.count == 1)
        #expect(view.series[0].x.count == 4)
    }

    @Test("SwiftSciChartView bar chart initialization")
    func testBarChartInitialization() {
        let series = ChartSeries(
            id: "bar_1",
            x: [0.0, 1.0, 2.0],
            y: [5.0, 10.0, 15.0],
            color: .green
        )

        let view = SwiftSciChartView(title: "Bar Chart", type: .bar, series: [series])

        #expect(view.type == .bar)
        #expect(view.series[0].y == [5.0, 10.0, 15.0])
    }

    @Test("SwiftSciChartView supports scatter, histogram, and heatmap modes")
    func testOtherChartModesInitialization() {
        let scatterSeries = ChartSeries(
            x: [1.0, 2.0, 3.0],
            y: [4.0, 5.0, 6.0],
            color: .orange,
            name: "Observations"
        )
        let scatterView = SwiftSciChartView(title: "Scatter", type: .scatter, series: [scatterSeries])
        #expect(scatterView.type == .scatter)
        #expect(scatterView.series[0].name == "Observations")

        let histView = SwiftSciChartView(
            title: "Histogram",
            type: .histogram,
            series: [ChartSeries(x: [], y: [1, 2, 2, 3, 4, 5, 5, 5], color: .teal)]
        )
        #expect(histView.type == .histogram)

        let heatView = SwiftSciChartView(
            title: "Heatmap",
            type: .heatmap,
            series: [
                ChartSeries(x: [0, 1], y: [0.2, 0.8], color: .purple),
                ChartSeries(x: [0, 1], y: [0.6, 0.4], color: .purple),
            ]
        )
        #expect(heatView.type == .heatmap)
        #expect(heatView.series.count == 2)
    }

    @Test("ChartOptions, ChartSeries, and ChartRenderer expose adaptive configuration properties")
    func testOptionsAndSeriesExtensions() {
        let customRenderer = ChartRenderer(rawValue: "custom-metal")
        #expect(ChartRenderer.automatic.rawValue == "automatic")
        #expect(ChartRenderer.canvas.rawValue == "canvas")
        #expect(ChartRenderer.spriteKit.rawValue == "spriteKit")
        #expect(customRenderer.rawValue == "custom-metal")

        let options = ChartOptions(
            showAxes: true,
            lineWidth: 3.0,
            barWidthRatio: 0.65,
            xAxisLabel: "Epoch",
            yAxisLabel: "Loss",
            showGrid: false,
            showLegend: false,
            interactive: false,
            maxRenderedPoints: 250,
            renderer: .canvas
        )

        #expect(options.showAxes == true)
        #expect(options.lineWidth == 3.0)
        #expect(options.barWidthRatio == 0.65)
        #expect(options.xAxisLabel == "Epoch")
        #expect(options.yAxisLabel == "Loss")
        #expect(options.showGrid == false)
        #expect(options.showLegend == false)
        #expect(options.interactive == false)
        #expect(options.maxRenderedPoints == 250)
        #expect(options.renderer == .canvas)

        let series = ChartSeries(
            id: "band_series",
            x: [0.0, 1.0, 2.0],
            y: [1.0, 2.0, 3.0],
            color: .red,
            name: "Model A",
            lowerBound: [0.8, 1.7, 2.6],
            upperBound: [1.2, 2.3, 3.4]
        )
        #expect(series.name == "Model A")
        #expect(series.lowerBound == [0.8, 1.7, 2.6])
        #expect(series.upperBound == [1.2, 2.3, 3.4])
    }

    @Test("ChartExporter.renderSVG SwiftUI convenience overload renders valid SVG")
    func testSwiftUISVGConvenienceOverload() {
        let series = [
            ChartSeries(
                x: [1.0, 2.0, 3.0],
                y: [2.0, 4.0, 3.0],
                color: .blue,
                name: "Train",
                lowerBound: [1.5, 3.5, 2.5],
                upperBound: [2.5, 4.5, 3.5]
            )
        ]
        let options = ChartOptions(xAxisLabel: "Step", yAxisLabel: "Metric")

        let svg = ChartExporter.renderSVG(
            title: "Training Metric",
            type: .line,
            series: series,
            options: options,
            width: 640,
            height: 360
        )

        #expect(svg.contains("<svg"))
        #expect(svg.contains("Training Metric"))
        #expect(svg.contains("<polygon points="))
        #expect(svg.contains("<polyline"))
        #expect(svg.contains("</svg>"))
    }

    @Test("SwiftSciChartView.renderPNGData emits valid PNG bytes")
    func testRenderPNGData() {
        let view = SwiftSciChartView(
            title: "PNG Export Test",
            type: .line,
            series: [
                ChartSeries(
                    x: [1.0, 2.0, 3.0, 4.0],
                    y: [1.0, 3.0, 2.0, 4.0],
                    color: .blue,
                    name: "Series A",
                    lowerBound: [0.5, 2.5, 1.5, 3.5],
                    upperBound: [1.5, 3.5, 2.5, 4.5]
                )
            ],
            options: ChartOptions(xAxisLabel: "X", yAxisLabel: "Y", renderer: .canvas)
        )

        let pngData = view.renderPNGData(size: CGSize(width: 400, height: 240), scale: 1.0)
        #expect(pngData != nil)
        if let pngData {
            #expect(pngData.count > 8)
            let magicBytes = Array(pngData.prefix(4))
            #expect(magicBytes == [0x89, 0x50, 0x4E, 0x47])
        }
    }

    #if canImport(SpriteKit)
    @Test("ChartSpriteScene configures batched scatter sprites, line shapes, and camera controls")
    func testSpriteKitSceneConfigurationAndCamera() {
        let scene = ChartSpriteScene(size: CGSize(width: 400, height: 300))
        let domain = ChartDomain(minX: 0.0, maxX: 10.0, minY: 0.0, maxY: 10.0)
        let scatterSeries = [
            ChartSpriteSeries(
                id: "pts",
                x: [1.0, 2.0, 3.0, .nan, 4.0],
                y: [2.0, 4.0, 6.0, 5.0, 8.0],
                red: 0.1,
                green: 0.5,
                blue: 0.9,
                alpha: 1.0
            )
        ]

        scene.configure(
            type: .scatter,
            series: scatterSeries,
            domain: domain,
            plotSize: CGSize(width: 320, height: 220),
            lineWidth: 2.0,
            barWidthRatio: 0.8,
            animated: false
        )
        // 4 finite points out of 5
        #expect(scene.scatterNodeCount == 4)
        #expect(scene.renderedShapeCount == 0)

        // Reconfigure in-place with animation when point count matches
        scene.configure(
            type: .scatter,
            series: scatterSeries,
            domain: domain,
            plotSize: CGSize(width: 320, height: 220),
            lineWidth: 2.0,
            barWidthRatio: 0.8,
            animated: true
        )
        #expect(scene.scatterNodeCount == 4)

        // Switch to line with uncertainty band
        let lineSeries = [
            ChartSpriteSeries(
                id: "line",
                x: [0.0, 5.0, 10.0],
                y: [2.0, 5.0, 8.0],
                lowerBound: [1.0, 4.0, 7.0],
                upperBound: [3.0, 6.0, 9.0],
                red: 0.2,
                green: 0.7,
                blue: 0.3
            )
        ]
        scene.configure(
            type: .line,
            series: lineSeries,
            domain: domain,
            plotSize: CGSize(width: 320, height: 220),
            lineWidth: 2.0,
            barWidthRatio: 0.8,
            animated: false
        )
        #expect(scene.scatterNodeCount == 0)
        #expect(scene.renderedShapeCount >= 2)

        // Camera zoom clamping and pan/reset
        scene.applyZoom(20.0)
        #expect(scene.cameraZoomScale == 8.0)
        scene.applyZoom(0.01)
        #expect(scene.cameraZoomScale == 0.25)

        scene.applyZoom(8.0) // zoom -> 2.0
        #expect(scene.cameraZoomScale == 2.0)
        scene.pan(by: CGSize(width: 40, height: -20))
        #expect(scene.camera?.position != .zero)

        scene.resetCamera(animated: false)
        #expect(scene.cameraZoomScale == 1.0)
        #expect(scene.camera?.position == .zero)

        // Additional modes: area, boxPlot, radar, donut, heatmap, cartesian, polar
        for extraType in [ChartType.area, .boxPlot, .radar, .donut, .heatmap, .cartesian, .polar] {
            let extraDomain = ChartLayoutEngine.computeDomain(
                for: extraType,
                seriesData: [(x: [0, 1, 2, 3], y: [10, 20, 15, 30], lower: nil, upper: nil)]
            ) ?? domain
            scene.configure(
                type: extraType,
                series: [
                    ChartSpriteSeries(
                        id: "extra",
                        x: [0, 1, 2, 3],
                        y: [10, 20, 15, 30],
                        red: 0.2,
                        green: 0.5,
                        blue: 0.9,
                        name: "Extra"
                    )
                ],
                domain: extraDomain,
                plotSize: CGSize(width: 320, height: 220),
                lineWidth: 2.0,
                barWidthRatio: 0.8,
                animated: false,
                colormap: .viridis
            )
            #expect(scene.renderedShapeCount > 0)
        }
    }

    @Test("AI-SYS-10: ChartSpriteScene reuses static sharedCircleTexture and SpriteKitChartView init is lazy")
    func testSpriteKitSharedTextureAndLazyInit() {
        let texA = ChartSpriteScene.sharedCircleTexture
        let domain = ChartDomain(minX: 0, maxX: 1, minY: 0, maxY: 1)
        for _ in 0..<5 {
            _ = SpriteKitChartView(type: .scatter, series: [], domain: domain)
        }
        let texB = ChartSpriteScene.sharedCircleTexture
        #expect(texA === texB)
    }
    #endif

    @Test("SwiftSciChartView supports area, boxPlot, radar, donut, and extended ChartOptions fields")
    func testNewChartTypesAndExtendedOptions() {
        let options = ChartOptions(
            showAxes: true,
            lineWidth: 2.5,
            barWidthRatio: 0.75,
            xAxisLabel: "Category",
            yAxisLabel: "Score",
            showGrid: true,
            showLegend: true,
            interactive: true,
            maxRenderedPoints: 300,
            renderer: .canvas,
            colormap: .plasma,
            showCellValues: false,
            categoryLabels: ["A", "B", "C", "D"]
        )

        #expect(options.colormap == .plasma)
        #expect(options.showCellValues == false)
        #expect(options.categoryLabels == ["A", "B", "C", "D"])

        let areaView = SwiftSciChartView(
            title: "Area",
            type: .area,
            series: [ChartSeries(x: [1, 2, 3], y: [2, 5, 4], color: .blue, name: "Trend")],
            options: options
        )
        let boxView = SwiftSciChartView(
            title: "Box",
            type: .boxPlot,
            series: [ChartSeries(x: [], y: [1, 2, 3, 4, 5, 12], color: .orange, name: "Run")],
            options: options
        )
        let radarView = SwiftSciChartView(
            title: "Radar",
            type: .radar,
            series: [ChartSeries(x: [], y: [0.8, 0.9, 0.7, 0.85], color: .purple, name: "Model")],
            options: options
        )
        let donutView = SwiftSciChartView(
            title: "Donut",
            type: .donut,
            series: [ChartSeries(x: [], y: [40, 30, 20, 10], color: .green)],
            options: options
        )

        #expect(areaView.type == .area)
        #expect(boxView.type == .boxPlot)
        #expect(radarView.type == .radar)
        #expect(donutView.type == .donut)
        #expect(donutView.renderPNGData(size: CGSize(width: 360, height: 180), scale: 1.0) != nil)
    }

    @Test("ChartSeries math factories and cartesian/polar SwiftSciChartView PNG rendering")
    func testCartesianAndPolarMathPlots() {
        let fnSeries = ChartSeries.function(name: "sin", color: .blue, in: -Double.pi...Double.pi, samples: 120) { sin($0) }
        let paramSeries = ChartSeries.parametric(
            name: "Circle",
            color: .purple,
            in: 0...(2 * .pi),
            samples: 120,
            x: { cos($0) },
            y: { sin($0) }
        )
        let polarSeries = ChartSeries.polar(name: "Cardioid", color: .orange, samples: 120) { 1.0 + cos($0) }

        #expect(fnSeries.x.count == 120)
        #expect(paramSeries.y.count == 120)
        #expect(polarSeries.x.count == 120)

        let cartView = SwiftSciChartView(
            title: "Cartesian Test",
            type: .cartesian,
            series: [fnSeries, paramSeries],
            options: ChartOptions(xAxisLabel: "x", yAxisLabel: "y", equalAspect: true)
        )
        let cartPNG = cartView.renderPNGData(size: CGSize(width: 480, height: 320), scale: 1.0)
        #expect(cartPNG != nil)
        if let cartPNG {
            #expect(Array(cartPNG.prefix(4)) == [0x89, 0x50, 0x4E, 0x47])
        }

        let polarView = SwiftSciChartView(
            title: "Polar Test",
            type: .polar,
            series: [polarSeries],
            options: ChartOptions(polarAngleUnit: .degrees)
        )
        let polarPNG = polarView.renderPNGData(size: CGSize(width: 480, height: 320), scale: 1.0)
        #expect(polarPNG != nil)
        if let polarPNG {
            #expect(Array(polarPNG.prefix(4)) == [0x89, 0x50, 0x4E, 0x47])
        }
    }
}
#endif
