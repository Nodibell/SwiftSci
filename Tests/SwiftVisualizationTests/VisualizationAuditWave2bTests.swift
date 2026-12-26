#if canImport(SwiftUI)
import Foundation
import CoreGraphics
import SwiftUI
import Testing
@testable import SwiftVisualization

@Suite("SwiftVisualization Wave 2b Audit Regression Tests (Round 3 3.1, 3.2, 3.3)")
@MainActor
struct VisualizationAuditWave2bTests {

    @Test("Round 3 3.1: generateTicks handles extreme Double ranges without overflowing Int or looping")
    func testGenerateTicksExtremeRanges() {
        let huge = ChartLayoutEngine.generateTicks(min: -1e30, max: 1e30, desiredCount: 5)
        #expect(!huge.isEmpty && huge.count <= 10_002)
        #expect(huge.allSatisfy { $0.value.isFinite && $0.normalizedPosition.isFinite })

        let tiny = ChartLayoutEngine.generateTicks(min: 1.0, max: 1.0 + 1e-12, desiredCount: 5)
        #expect(!tiny.isEmpty && tiny.count <= 10_002)
        #expect(tiny.allSatisfy { $0.value.isFinite && $0.normalizedPosition.isFinite })

        let maxFinite = ChartLayoutEngine.generateTicks(min: -Double.greatestFiniteMagnitude / 4, max: Double.greatestFiniteMagnitude / 4, desiredCount: 5)
        #expect(!maxFinite.isEmpty && maxFinite.count <= 10_002)
        #expect(maxFinite.allSatisfy { $0.value.isFinite })

        let hugeDesired = ChartLayoutEngine.generateTicks(min: 0, max: 10, desiredCount: 50_000)
        #expect(!hugeDesired.isEmpty && hugeDesired.count <= 10_002)
    }

    @Test("Round 3 3.2: LTTB handles very large, very small, and near-identical coordinates cleanly")
    func testLTTBExtremeCoordinates() {
        let largeX = (0..<100).map { Double($0) * 1e12 }
        let largeY = (0..<100).map { sin(Double($0) * 0.2) * 1e12 }
        let largeOut = ChartDecimator.downsampleLTTB(x: largeX, y: largeY, targetCount: 15)
        #expect(largeOut.x.count == 15 && largeOut.y.count == 15)
        #expect(largeOut.x.allSatisfy(\.isFinite) && largeOut.y.allSatisfy(\.isFinite))

        let smallX = (0..<100).map { Double($0) * 1e-12 }
        let smallY = (0..<100).map { cos(Double($0) * 0.3) * 1e-12 }
        let smallOut = ChartDecimator.downsampleLTTB(x: smallX, y: smallY, targetCount: 15)
        #expect(smallOut.x.count == 15 && smallOut.y.count == 15)
        #expect(smallOut.x.allSatisfy(\.isFinite) && smallOut.y.allSatisfy(\.isFinite))

        let nearIdenticalX = (0..<100).map { 1.0 + Double($0) * 1e-15 }
        let nearIdenticalY = (0..<100).map { 2.0 + Double($0) * 1e-15 }
        let nearOut = ChartDecimator.downsampleLTTB(x: nearIdenticalX, y: nearIdenticalY, targetCount: 12)
        #expect(nearOut.x.count == 12 && nearOut.y.count == 12)
        #expect(nearOut.x.allSatisfy(\.isFinite) && nearOut.y.allSatisfy(\.isFinite))
    }

    @Test("Round 3 3.3: SwiftSciChartView & SpriteKitChartView handle repeated replacement, resize, and renderer switches")
    func testChartLifecycleReplacementResizeAndModeSwitch() {
        let denseX = (0..<600).map { Double($0) }
        let denseY = (0..<600).map { sin(Double($0) * 0.05) }
        let denseSeries = [ChartSeries(id: "dense", x: denseX, y: denseY, color: .blue, name: "Dense")]
        let smallSeries = [ChartSeries(id: "small", x: [0, 1, 2], y: [1, 3, 2], color: .orange, name: "Small")]

        let sizes = [CGSize(width: 240, height: 180), CGSize(width: 640, height: 420), CGSize(width: 320, height: 240)]
        let renderers: [ChartRenderer] = [.canvas, .automatic, .spriteKit]

        for (i, size) in sizes.enumerated() {
            let renderer = renderers[i % renderers.count]
            let series = i % 2 == 0 ? denseSeries : smallSeries
            let view = SwiftSciChartView(
                title: "Cycle \(i)",
                type: .scatter,
                series: series,
                options: ChartOptions(renderer: renderer)
            )
            let png = view.renderPNGData(size: size)
            #expect(png != nil && (png?.count ?? 0) > 8)
        }

        #if canImport(SpriteKit) && !os(visionOS)
        let scene = ChartSpriteScene(size: CGSize(width: 320, height: 240))
        scene.configure(
            type: .scatter,
            series: [ChartSpriteSeries(x: denseX, y: denseY, red: 0, green: 0.48, blue: 1)],
            domain: ChartDomain(minX: 0, maxX: 600, minY: -1.5, maxY: 1.5),
            plotSize: CGSize(width: 260, height: 180),
            lineWidth: 2,
            barWidthRatio: 0.7,
            animated: false,
            colormap: .viridis
        )
        scene.configure(
            type: .line,
            series: [ChartSpriteSeries(x: [0, 5], y: [0, 5], red: 1, green: 0.58, blue: 0)],
            domain: ChartDomain(minX: 0, maxX: 5, minY: 0, maxY: 5),
            plotSize: CGSize(width: 720, height: 520),
            lineWidth: 2,
            barWidthRatio: 0.7,
            animated: false,
            colormap: .plasma
        )
        scene.size = CGSize(width: 800, height: 600)
        #expect(scene.size.width == 800 && scene.size.height == 600)
        #endif
    }
}
#endif
