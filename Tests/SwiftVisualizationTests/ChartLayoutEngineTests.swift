import CoreGraphics
import Testing
@testable import SwiftVisualization

@Suite("ChartLayoutEngine & ChartDecimator Tests")
struct ChartLayoutEngineTests {

    @Test("computeDomain computes tight bounds across series and uncertainty bands")
    func testComputeDomainNormalAndBands() {
        let s1 = ChartSeriesData(
            id: "s1",
            name: "Series 1",
            x: [1.0, 2.0, 3.0],
            y: [10.0, 20.0, 15.0],
            lowerBound: [5.0, 18.0, 12.0],
            upperBound: [12.0, 28.0, 19.0]
        )
        let s2 = ChartSeriesData(
            id: "s2",
            x: [-2.0, 5.0],
            y: [12.0, 14.0]
        )

        let domain = ChartLayoutEngine.computeDomain(series: [s1, s2])
        #expect(domain != nil)
        #expect(domain?.minX == -2.0)
        #expect(domain?.maxX == 5.0)
        #expect(domain?.minY == 5.0)
        #expect(domain?.maxY == 28.0)
        #expect(domain?.rangeX == 7.0)
        #expect(domain?.rangeY == 23.0)
    }

    @Test("computeDomain handles empty, constant, and non-finite inputs")
    func testComputeDomainEdgeCases() {
        #expect(ChartLayoutEngine.computeDomain(series: []) == nil)
        #expect(ChartLayoutEngine.computeDomain(series: [ChartSeriesData(x: [], y: [])]) == nil)
        #expect(ChartLayoutEngine.computeDomain(series: [ChartSeriesData(x: [.nan, .infinity], y: [1.0, 2.0])]) == nil)
        #expect(ChartLayoutEngine.computeDomain(series: [ChartSeriesData(x: [1.0, 2.0], y: [.nan, -.infinity])]) == nil)

        // Mixed finite + non-finite filters out non-finite entries
        let filtered = ChartLayoutEngine.computeDomain(series: [
            ChartSeriesData(
                x: [.nan, 2.0, 4.0, .infinity],
                y: [10.0, .infinity, 30.0, -.infinity],
                lowerBound: [.nan, 8.0, 25.0, 0.0],
                upperBound: [12.0, 22.0, .infinity, 0.0]
            )
        ])
        #expect(filtered == ChartDomain(minX: 2.0, maxX: 4.0, minY: 0.0, maxY: 30.0))

        // Constant domain yields safe non-zero ranges
        let constant = ChartLayoutEngine.computeDomain(series: [
            ChartSeriesData(x: [3.0, 3.0], y: [7.0, 7.0])
        ])
        #expect(constant?.minX == 3.0)
        #expect(constant?.maxX == 3.0)
        #expect(constant?.rangeX == 1.0)
        #expect(constant?.rangeY == 1.0)
    }

    @Test("generateTicks produces clean nice-number ticks and handles edge cases")
    func testGenerateTicks() {
        let ticks = ChartLayoutEngine.generateTicks(min: 0.0, max: 100.0, desiredCount: 6)
        #expect(ticks.map(\.value) == [0.0, 20.0, 40.0, 60.0, 80.0, 100.0])
        #expect(ticks.map(\.label) == ["0", "20", "40", "60", "80", "100"])
        #expect(ticks.first?.normalizedPosition == 0.0)
        #expect(ticks.last?.normalizedPosition == 1.0)

        let fractional = ChartLayoutEngine.generateTicks(min: 0.0, max: 1.0, desiredCount: 6)
        #expect(fractional.count == 6)
        #expect(fractional.first?.label == "0")
        #expect(fractional.last?.label == "1")

        let constant = ChartLayoutEngine.generateTicks(min: 5.0, max: 5.0, desiredCount: 5)
        #expect(constant.count == 1)
        #expect(constant[0].value == 5.0)
        #expect(constant[0].normalizedPosition == 0.5)

        #expect(ChartLayoutEngine.generateTicks(min: .nan, max: 10.0, desiredCount: 5).isEmpty)
        #expect(ChartLayoutEngine.generateTicks(min: 0.0, max: .infinity, desiredCount: 5).isEmpty)
        #expect(ChartLayoutEngine.generateTicks(min: 0.0, max: 10.0, desiredCount: 0).isEmpty)
    }

    @Test("metrics adapts padding, tick density, and chrome between compact and desktop frames")
    func testAdaptiveMetrics() {
        let compact = ChartLayoutEngine.metrics(
            for: CGSize(width: 200, height: 140),
            isCompactWidth: true,
            isCompactHeight: true,
            hasXAxisLabel: true,
            hasYAxisLabel: true,
            showAxes: true,
            showLegend: true
        )
        let regular = ChartLayoutEngine.metrics(
            for: CGSize(width: 800, height: 480),
            isCompactWidth: false,
            isCompactHeight: false,
            hasXAxisLabel: true,
            hasYAxisLabel: true,
            showAxes: true,
            showLegend: true
        )

        #expect(compact.leading < regular.leading)
        #expect(compact.bottom < regular.bottom)
        #expect(compact.xTickCount < regular.xTickCount)
        #expect(compact.yTickCount < regular.yTickCount)
        #expect(compact.showAxisLabels == false)
        #expect(regular.showAxisLabels == true)
        #expect(compact.showLegend == false)
        #expect(regular.showLegend == true)
        #expect(compact.fontSize < regular.fontSize)
    }

    @Test("downsampleLTTB preserves endpoints, skips non-finite values, and is deterministic")
    func testDownsampleLTTB() {
        let rawX = [0.0, 1.0, .nan, 2.0, 3.0, 4.0, .infinity, 5.0, 6.0, 7.0, 8.0, 9.0]
        let rawY = [0.0, 5.0, 99.0, 1.0, 8.0, 2.0, 42.0, 9.0, 3.0, 7.0, 4.0, 10.0]

        let sampled1 = ChartDecimator.downsampleLTTB(x: rawX, y: rawY, targetCount: 5)
        let sampled2 = ChartDecimator.downsampleLTTB(x: rawX, y: rawY, targetCount: 5)

        #expect(sampled1.x.count == 5)
        #expect(sampled1.y.count == 5)
        #expect(sampled1.x == sampled2.x)
        #expect(sampled1.y == sampled2.y)
        #expect(sampled1.x.first == 0.0)
        #expect(sampled1.y.first == 0.0)
        #expect(sampled1.x.last == 9.0)
        #expect(sampled1.y.last == 10.0)
        let allXFinite = sampled1.x.allSatisfy(\.isFinite)
        let allYFinite = sampled1.y.allSatisfy(\.isFinite)
        #expect(allXFinite)
        #expect(allYFinite)

        // Unchanged when count <= targetCount or targetCount < 3
        let unchanged1 = ChartDecimator.downsampleLTTB(x: [1, 2, 3], y: [4, 5, 6], targetCount: 5)
        #expect(unchanged1.x == [1, 2, 3])
        #expect(unchanged1.y == [4, 5, 6])

        let unchanged2 = ChartDecimator.downsampleLTTB(x: [1, 2, 3, 4], y: [4, 5, 6, 7], targetCount: 2)
        #expect(unchanged2.x == [1, 2, 3, 4])
        #expect(unchanged2.y == [4, 5, 6, 7])
    }

    @Test("computeHistogramBins handles normal, constant, empty, and non-finite inputs")
    func testComputeHistogramBins() {
        let bins = ChartLayoutEngine.computeHistogramBins(
            values: [0.0, 1.0, 2.0, 3.0, 4.0, .nan, .infinity],
            minY: 0.0,
            maxY: 4.0,
            binCount: 4
        )
        #expect(bins.count == 4)
        #expect(bins.map(\.count).reduce(0, +) == 5)

        let constantBins = ChartLayoutEngine.computeHistogramBins(values: [2.0, 2.0, 2.0], minY: 2.0, maxY: 2.0, binCount: 3)
        #expect(constantBins.count == 3)
        #expect(constantBins[0].count == 3)

        #expect(ChartLayoutEngine.computeHistogramBins(values: [], minY: 0, maxY: 1).isEmpty)
        #expect(ChartLayoutEngine.computeHistogramBins(values: [.nan, .infinity], minY: 0, maxY: 1).isEmpty)
    }

    @Test("nearestPoint finds exact matches, skips non-finite points, and respects maxNormalizedDistance")
    func testNearestPoint() {
        let domain = ChartDomain(minX: 0.0, maxX: 10.0, minY: 0.0, maxY: 100.0)
        let series = [
            ChartSeriesData(
                id: "s1",
                x: [.nan, 2.0, 8.0],
                y: [50.0, 25.0, 75.0],
                lowerBound: [40.0, 20.0, 70.0],
                upperBound: [60.0, 30.0, 80.0]
            )
        ]

        // Exact hit at (2.0, 25.0) -> normalized (0.2, 0.25)
        let exact = ChartLayoutEngine.nearestPoint(normalizedX: 0.2, normalizedY: 0.25, domain: domain, series: series)
        #expect(exact?.seriesIndex == 0)
        #expect(exact?.seriesID == "s1")
        #expect(exact?.pointIndex == 1)
        #expect(exact?.x == 2.0)
        #expect(exact?.y == 25.0)
        #expect(exact?.lowerBound == 20.0)
        #expect(exact?.upperBound == 30.0)
        #expect(exact?.distance == 0.0)

        // Outside threshold
        let miss = ChartLayoutEngine.nearestPoint(
            normalizedX: 0.5,
            normalizedY: 0.5,
            domain: domain,
            series: series,
            maxNormalizedDistance: 0.05
        )
        #expect(miss == nil)
    }

    @Test("ChartColormap interpolates perceptual LUTs, clamps bounds, and computes luminance")
    func testChartColormapsAndLuminance() {
        let colormaps: [ChartColormap] = [.viridis, .plasma, .inferno, .cividis, .blues, .seriesColor]
        for map in colormaps {
            let low = map.color(at: -0.5)
            let mid = map.color(at: 0.5)
            let high = map.color(at: 1.5)
            let nanVal = map.color(at: .nan)

            #expect(low.r >= 0 && low.r <= 1)
            #expect(mid.g >= 0 && mid.g <= 1)
            #expect(high.b >= 0 && high.b <= 1)
            #expect(nanVal == map.color(at: 0.0))
        }

        // Viridis dark purple low stop vs bright yellow high stop luminance
        let vLow = ChartColormap.viridis.color(at: 0.0)
        let vHigh = ChartColormap.viridis.color(at: 1.0)
        #expect(vLow.luminance < 0.2)
        #expect(vHigh.luminance > 0.7)

        // seriesColor modulates opacity >= 0.12
        let fallback = ChartRGBA(r: 0.2, g: 0.4, b: 0.8, a: 1.0)
        let sc0 = ChartColormap.seriesColor.color(at: 0.0, fallback: fallback)
        let sc1 = ChartColormap.seriesColor.color(at: 1.0, fallback: fallback)
        #expect(sc0.a == 0.12)
        #expect(sc1.a == 1.0)
    }

    @Test("ChartTheme exposes accessible palettes for default, scientific, and vibrant")
    func testChartThemes() {
        #expect(ChartTheme.default.palette.count >= 6)
        #expect(ChartTheme.scientific.palette.count >= 6)
        #expect(ChartTheme.vibrant.palette.count >= 6)
        #expect(ChartTheme.default.palette != ChartTheme.scientific.palette)
        for rgba in ChartTheme.scientific.palette {
            #expect(rgba.hexString.hasPrefix("#"))
            #expect(rgba.hexString.count == 7)
        }
    }

    @Test("computeBoxPlotStats computes quartiles, whiskers, outliers, and filters non-finite inputs")
    func testComputeBoxPlotStats() {
        #expect(ChartLayoutEngine.computeBoxPlotStats(values: []) == nil)
        #expect(ChartLayoutEngine.computeBoxPlotStats(values: [.nan, .infinity, -.infinity]) == nil)

        let stats = ChartLayoutEngine.computeBoxPlotStats(values: [10, 12, 13, 14, 15, 16, 18, 45, .nan])
        #expect(stats != nil)
        if let stats {
            #expect(stats.q1 < stats.median)
            #expect(stats.median < stats.q3)
            #expect(stats.minWhisker == 10.0)
            #expect(stats.maxWhisker == 18.0)
            #expect(stats.outliers == [45.0])
        }
    }

    @Test("computeDomain(for:) pads domains appropriately for histogram, bar, scatter, boxPlot, and heatmap")
    func testComputeDomainForChartTypes() {
        let histDomain = ChartLayoutEngine.computeDomain(
            for: .histogram,
            series: [ChartSeriesData(x: [], y: [1, 2, 2, 3, 3, 3, 4])]
        )
        #expect(histDomain != nil)
        #expect(histDomain?.minX == 1.0)
        #expect(histDomain?.maxX == 4.0)
        #expect(histDomain?.minY == 0.0)
        #expect((histDomain?.maxY ?? 0) > 3.0)

        let barDomain = ChartLayoutEngine.computeDomain(
            for: .bar,
            series: [ChartSeriesData(x: [1, 2, 3], y: [5, 10, 8])]
        )
        #expect(barDomain != nil)
        #expect((barDomain?.minX ?? 1) < 1.0)
        #expect((barDomain?.maxX ?? 3) > 3.0)
        #expect(barDomain?.minY == 0.0)
        #expect((barDomain?.maxY ?? 0) >= 10.0)

        let scatterDomain = ChartLayoutEngine.computeDomain(
            for: .scatter,
            series: [ChartSeriesData(x: [0, 10], y: [0, 100])]
        )
        #expect(scatterDomain != nil)
        #expect((scatterDomain?.minX ?? 0) < 0.0)
        #expect((scatterDomain?.maxX ?? 10) > 10.0)
        #expect((scatterDomain?.minY ?? 0) < 0.0)
        #expect((scatterDomain?.maxY ?? 100) > 100.0)

        let boxDomain = ChartLayoutEngine.computeDomain(
            for: .boxPlot,
            series: [
                ChartSeriesData(x: [], y: [1, 2, 3]),
                ChartSeriesData(x: [], y: [4, 5, 6]),
            ]
        )
        #expect(boxDomain?.minX == -0.5)
        #expect(boxDomain?.maxX == 1.5)
        #expect((boxDomain?.minY ?? 1) < 1.0)
        #expect((boxDomain?.maxY ?? 6) > 6.0)

        let heatDomain = ChartLayoutEngine.computeDomain(
            for: .heatmap,
            series: [
                ChartSeriesData(x: [], y: [0.1, 0.2, 0.3]),
                ChartSeriesData(x: [], y: [0.4, 0.5, 0.6]),
            ]
        )
        #expect(heatDomain == ChartDomain(minX: 0, maxX: 3, minY: 0, maxY: 2))

        let cartesianDomain = ChartLayoutEngine.computeDomain(
            for: .cartesian,
            series: [ChartSeriesData(x: [-2.0, 2.0], y: [-1.0, 3.0])]
        )
        #expect((cartesianDomain?.minX ?? 0) < -2.0)
        #expect((cartesianDomain?.maxX ?? 0) > 2.0)
        #expect((cartesianDomain?.minY ?? 0) < -1.0)
        #expect((cartesianDomain?.maxY ?? 0) > 3.0)

        let polarDomain = ChartLayoutEngine.computeDomain(
            for: .polar,
            series: [ChartSeriesData(x: [0.0, .pi], y: [-2.0, 1.5])]
        )
        #expect(polarDomain != nil)
        if let polarDomain {
            #expect(polarDomain.minX == -polarDomain.maxX)
            #expect(polarDomain.minY == -polarDomain.maxY)
            #expect(polarDomain.maxX > 2.0)
        }
    }

    @Test("ChartMathSampler samples functions with asymptote breaks, parametric, and polar curves")
    func testChartMathSampler() {
        let sinSeries = ChartMathSampler.sampleFunction(
            name: "sin",
            in: (-Double.pi)...Double.pi,
            samples: 100
        ) { sin($0) }
        #expect(sinSeries.x.count == 100)
        #expect(sinSeries.y.count == 100)
        let sinAllFinite = sinSeries.y.allSatisfy(\.isFinite)
        #expect(sinAllFinite)

        let tanSeries = ChartMathSampler.sampleFunction(
            name: "tan",
            in: 0.0...Double.pi,
            samples: 100,
            asymptoteThreshold: 5.0
        ) { tan($0) }
        #expect(tanSeries.x.count == 100)
        #expect(tanSeries.y.contains { $0.isNaN })

        let circle = ChartMathSampler.sampleParametric(
            name: "unit_circle",
            in: 0.0...(2.0 * .pi),
            samples: 200,
            x: { cos($0) },
            y: { sin($0) }
        )
        #expect(circle.x.count == 200)
        #expect((circle.x.min() ?? 0) >= -1.0001)
        #expect((circle.x.max() ?? 0) <= 1.0001)
        #expect((circle.y.min() ?? 0) >= -1.0001)
        #expect((circle.y.max() ?? 0) <= 1.0001)

        let rose = ChartMathSampler.samplePolar(
            name: "rose",
            in: 0.0...(2.0 * .pi),
            samples: 180
        ) { cos(3.0 * $0) }
        #expect(rose.x.count == 180)
        #expect(rose.y.count == 180)
        #expect((rose.y.min() ?? 0) < 0.0)
        #expect((rose.y.max() ?? 0) > 0.95)
    }
}
