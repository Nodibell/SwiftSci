import Foundation
import Testing
@testable import SwiftVisualization

@Suite("ChartSVGExporter Tests")
struct ChartSVGExporterTests {

    @Test("renderSVG supports all 11 chart types with zero external URLs")
    func testRenderSVGAllChartTypes() {
        let series = [
            ChartSeriesData(
                id: "s1",
                name: "Primary",
                x: [1.0, 2.0, 3.0, 4.0],
                y: [2.0, 5.0, 3.0, 8.0],
                hexColor: "#2563EB"
            ),
            ChartSeriesData(
                id: "s2",
                name: "Secondary",
                x: [1.0, 2.0, 3.0, 4.0],
                y: [1.5, 4.0, 6.0, 7.0],
                hexColor: "#16A34A"
            ),
        ]

        for chartType in ChartType.allCases {
            let svg = ChartExporter.renderSVG(
                title: "Test \(chartType.rawValue)",
                type: chartType,
                series: series,
                options: ChartSVGOptions(
                    xAxisLabel: "X Axis",
                    yAxisLabel: "Y Axis",
                    colormap: .viridis,
                    showCellValues: true,
                    categoryLabels: ["A", "B", "C", "D"]
                )
            )

            #expect(svg.hasPrefix("<svg xmlns=\"http://www.w3.org/2000/svg\""))
            #expect(svg.hasSuffix("</svg>"))
            #expect(svg.contains("Test \(chartType.rawValue)"))
            #expect(!svg.contains("cdn.plot.ly"))
            #expect(!svg.contains("https://"))

            switch chartType {
            case .line, .cartesian, .polar:
                #expect(svg.contains("<polyline"))
            case .area:
                #expect(svg.contains("<linearGradient"))
                #expect(svg.contains("<polygon"))
                #expect(svg.contains("<polyline"))
            case .scatter:
                #expect(svg.contains("<circle"))
            case .bar, .histogram, .heatmap, .boxPlot:
                #expect(svg.contains("<rect"))
            case .radar:
                #expect(svg.contains("<polygon"))
            case .donut:
                #expect(svg.contains("<path d="))
            }
        }
    }

    @Test("renderSVG renders heatmap Viridis colors with contrasting annotations and donut/radar/area markup")
    func testRenderSVGNewChartDetails() {
        let heatSVG = ChartExporter.renderSVG(
            title: "Correlation",
            type: .heatmap,
            series: [
                ChartSeriesData(name: "Row 0", x: [0, 1], y: [0.0, 1.0]),
                ChartSeriesData(name: "Row 1", x: [0, 1], y: [0.5, 0.25]),
            ],
            options: ChartSVGOptions(colormap: .viridis, showCellValues: true, categoryLabels: ["C0", "C1"])
        )
        #expect(heatSVG.contains("0.00"))
        #expect(heatSVG.contains("1.00"))
        #expect(heatSVG.contains("#ffffff"))
        #expect(heatSVG.contains("#141824"))
        #expect(heatSVG.contains("Row 0"))
        #expect(heatSVG.contains("C1"))

        let areaSVG = ChartExporter.renderSVG(
            title: "Area",
            type: .area,
            series: [ChartSeriesData(name: "Rev", x: [1, 2, 3], y: [10, 20, 15], hexColor: "#007AFF")]
        )
        #expect(areaSVG.contains("<linearGradient id=\"area-grad-0\""))
        #expect(areaSVG.contains("url(#area-grad-0)"))

        let radarSVG = ChartExporter.renderSVG(
            title: "Radar",
            type: .radar,
            series: [ChartSeriesData(name: "M1", x: [], y: [0.9, 0.7, 0.8, 0.6, 0.95])],
            options: ChartSVGOptions(categoryLabels: ["A", "B", "C", "D", "E"])
        )
        #expect(radarSVG.contains("<polygon points="))
        #expect(radarSVG.contains(">E</text>"))

        let donutSVG = ChartExporter.renderSVG(
            title: "Donut",
            type: .donut,
            series: [ChartSeriesData(x: [], y: [60, 40])],
            options: ChartSVGOptions(categoryLabels: ["Alpha", "Beta"])
        )
        #expect(donutSVG.contains("<path d="))
        #expect(donutSVG.contains("Alpha (60%)"))
        #expect(donutSVG.contains("Beta (40%)"))
    }

    @Test("renderSVG emits uncertainty band polygon when lowerBound and upperBound are present")
    func testRenderSVGUncertaintyBand() {
        let series = [
            ChartSeriesData(
                name: "Prediction",
                x: [1.0, 2.0, 3.0],
                y: [10.0, 12.0, 15.0],
                lowerBound: [8.0, 10.0, 13.0],
                upperBound: [12.0, 14.0, 17.0],
                hexColor: "#FF5733"
            )
        ]

        let svg = ChartExporter.renderSVG(title: "Uncertainty Band", type: .line, series: series)
        #expect(svg.contains("<polygon points="))
        #expect(svg.contains("<polyline"))
        #expect(svg.contains("fill-opacity=\"0.18\""))
    }

    @Test("renderSVG escapes XML and neutralizes XSS in labels and colors")
    func testRenderSVGXSSEscaping() {
        let maliciousSeries = [
            ChartSeriesData(
                id: "id\"<script>",
                name: "<script>alert('name')</script>",
                x: [1.0, 2.0],
                y: [3.0, 4.0],
                hexColor: "#ff0000\" onload=\"alert(1)"
            )
        ]
        let options = ChartSVGOptions(
            xAxisLabel: "<img src=x onerror=alert(1)>",
            yAxisLabel: "Y & \"Loss\" <1>"
        )

        let svg = ChartExporter.renderSVG(
            title: "</text><script>alert('xss')</script>",
            type: .line,
            series: maliciousSeries,
            options: options
        )

        #expect(!svg.contains("<script>"))
        #expect(!svg.contains("onload=\"alert(1)\""))
        #expect(!svg.contains("<img src=x"))
        #expect(svg.contains("&lt;/text&gt;&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt;"))
        #expect(svg.contains("&lt;script&gt;alert(&#39;name&#39;)&lt;/script&gt;"))
        #expect(svg.contains("#007AFF"))
    }

    @Test("renderSVG handles empty and all-NaN series gracefully without external URLs")
    func testRenderSVGEmptyAndAllNaN() {
        let emptySeries: [ChartSeriesData] = []
        let emptySVG = ChartExporter.renderSVG(title: "Empty", type: .line, series: emptySeries)
        #expect(emptySVG.contains("<svg"))
        #expect(emptySVG.contains("No data"))
        #expect(emptySVG.contains("</svg>"))
        #expect(!emptySVG.contains("cdn.plot.ly"))
        #expect(!emptySVG.contains("https://"))

        let nanSeries = [
            ChartSeriesData(x: [.nan, .infinity], y: [.nan, -.infinity])
        ]
        let nanSVG = ChartExporter.renderSVG(title: "All NaN", type: .scatter, series: nanSeries)
        #expect(nanSVG.contains("<svg"))
        #expect(nanSVG.contains("No data"))
        #expect(nanSVG.contains("</svg>"))
        let strippedNamespace = nanSVG.replacingOccurrences(of: "http://www.w3.org/2000/svg", with: "")
        #expect(!strippedNamespace.contains("http://"))
        #expect(!strippedNamespace.contains("https://"))
    }

    @Test("renderSVG renders cartesian equalAspect origin axes with arrowheads and polar radians/degrees grids")
    func testRenderSVGCartesianAndPolar() {
        let circle = ChartMathSampler.sampleParametric(
            name: "Circle",
            in: 0.0...(2.0 * .pi),
            samples: 120,
            x: { cos($0) },
            y: { sin($0) }
        )
        let cartesianSVG = ChartExporter.renderSVG(
            title: "Cartesian Plane",
            type: .cartesian,
            series: [circle],
            options: ChartSVGOptions(xAxisLabel: "x", yAxisLabel: "y", equalAspect: true)
        )
        #expect(cartesianSVG.contains("<polygon points="))
        #expect(cartesianSVG.contains("<polyline"))
        #expect(cartesianSVG.contains(">0</text>"))
        #expect(!cartesianSVG.contains("cdn.plot.ly"))
        #expect(!cartesianSVG.contains("https://"))

        let rose = ChartMathSampler.samplePolar(name: "Rose", in: 0.0...(2.0 * .pi), samples: 120) { cos(2.0 * $0) }
        let polarRadSVG = ChartExporter.renderSVG(
            title: "Polar Radians",
            type: .polar,
            series: [rose],
            options: ChartSVGOptions(polarAngleUnit: .radians)
        )
        #expect(polarRadSVG.contains("<circle"))
        #expect(polarRadSVG.contains(">π/2</text>"))
        #expect(polarRadSVG.contains(">11π/6</text>"))
        #expect(polarRadSVG.contains("<polyline"))

        let polarDegSVG = ChartExporter.renderSVG(
            title: "Polar Degrees",
            type: .polar,
            series: [rose],
            options: ChartSVGOptions(polarAngleUnit: .degrees)
        )
        #expect(polarDegSVG.contains(">90°</text>"))
        #expect(polarDegSVG.contains(">330°</text>"))
        #expect(!polarDegSVG.contains("https://"))
    }
}
