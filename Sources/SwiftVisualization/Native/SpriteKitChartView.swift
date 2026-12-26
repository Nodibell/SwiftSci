#if canImport(SpriteKit) && canImport(SwiftUI)
import CoreGraphics
import SpriteKit
import SwiftUI

/// A framework-independent series payload with resolved RGBA components for SpriteKit rendering.
public struct ChartSpriteSeries: Sendable, Equatable {
    /// Unique identifier for the series.
    public let id: String
    /// Optional series display name.
    public let name: String?
    /// X-axis data values.
    public let x: [Double]
    /// Y-axis data values.
    public let y: [Double]
    /// Optional lower uncertainty bounds aligned with `x` and `y`.
    public let lowerBound: [Double]?
    /// Optional upper uncertainty bounds aligned with `x` and `y`.
    public let upperBound: [Double]?
    /// Red color channel in `0...1`.
    public let red: CGFloat
    /// Green color channel in `0...1`.
    public let green: CGFloat
    /// Blue color channel in `0...1`.
    public let blue: CGFloat
    /// Opacity channel in `0...1`.
    public let alpha: CGFloat

    /// Creates a SpriteKit-ready chart series payload.
    /// - Parameters:
    ///   - id: Unique identifier for the series.
    ///   - x: X-axis data values.
    ///   - y: Y-axis data values.
    ///   - lowerBound: Optional lower uncertainty bounds.
    ///   - upperBound: Optional upper uncertainty bounds.
    ///   - red: Red component in `0...1`.
    ///   - green: Green component in `0...1`.
    ///   - blue: Blue component in `0...1`.
    ///   - alpha: Alpha component in `0...1`. Defaults to `1.0`.
    ///   - name: Optional series display name.
    public init(
        id: String = UUID().uuidString,
        x: [Double],
        y: [Double],
        lowerBound: [Double]? = nil,
        upperBound: [Double]? = nil,
        red: CGFloat,
        green: CGFloat,
        blue: CGFloat,
        alpha: CGFloat = 1.0,
        name: String? = nil
    ) {
        self.id = id
        self.name = name
        self.x = x
        self.y = y
        self.lowerBound = lowerBound
        self.upperBound = upperBound
        self.red = red
        self.green = green
        self.blue = blue
        self.alpha = alpha
    }

    var skColor: SKColor {
        SKColor(red: red, green: green, blue: blue, alpha: alpha)
    }

    var chartRGBA: ChartRGBA {
        ChartRGBA(r: Double(red), g: Double(green), b: Double(blue), a: Double(alpha))
    }
}

/// Interactive SpriteKit scene that renders high-density scatter plots and vector chart geometry
/// with hardware-batched sprite nodes and camera zoom/pan support.
public final class ChartSpriteScene: SKScene {
    /// Current camera magnification factor (`0.25...8.0`).
    public private(set) var cameraZoomScale: CGFloat = 1.0
    /// Number of active pooled scatter sprite nodes currently rendered in the scene.
    public private(set) var scatterNodeCount: Int = 0
    /// Number of non-scatter shape/tile nodes currently rendered in the scene.
    public private(set) var renderedShapeCount: Int = 0

    private let cameraNode = SKCameraNode()
    private let plotLayer = SKNode()
    private var scatterPool: [SKSpriteNode] = []
    private var lastConfiguredType: ChartType?
    /// Process-wide shared circle texture reused across all `ChartSpriteScene` instances.
    static let sharedCircleTexture: SKTexture = ChartSpriteScene.makeCircleTexture(diameter: 32)

    /// Creates a SpriteKit chart scene with the given canvas size.
    /// - Parameter size: Initial scene size in points.
    override public init(size: CGSize) {
        super.init(size: size)
        configureSceneDefaults()
    }

    /// Creates a scene from an unarchiver.
    /// - Parameter aDecoder: Archive decoder.
    required public init?(coder aDecoder: NSCoder) {
        super.init(coder: aDecoder)
        configureSceneDefaults()
    }

    private func configureSceneDefaults() {
        backgroundColor = .clear
        scaleMode = .resizeFill
        anchorPoint = CGPoint(x: 0.5, y: 0.5)
        if cameraNode.parent == nil {
            addChild(cameraNode)
        }
        camera = cameraNode
        if plotLayer.parent == nil {
            addChild(plotLayer)
        }
    }

    /// Updates scene nodes for the given chart type, series payloads, domain, and plot dimensions.
    /// - Parameters:
    ///   - type: Chart rendering mode.
    ///   - series: Series data with resolved RGBA colors.
    ///   - domain: Active 2D coordinate bounds.
    ///   - plotSize: Target plot area size in points.
    ///   - lineWidth: Base stroke width and scatter marker scale.
    ///   - barWidthRatio: Relative bar fill width (`0.1...1.0`).
    ///   - animated: Whether matching scatter node counts animate smoothly to updated positions.
    ///   - colormap: Colormap used when rendering `.heatmap` cells. Defaults to `.viridis`.
    public func configure(
        type: ChartType,
        series: [ChartSpriteSeries],
        domain: ChartDomain,
        plotSize: CGSize,
        lineWidth: CGFloat,
        barWidthRatio: CGFloat,
        animated: Bool,
        colormap: ChartColormap = .viridis
    ) {
        guard plotSize.width > 0, plotSize.height > 0 else { return }

        let halfW = plotSize.width / 2.0
        let halfH = plotSize.height / 2.0

        func mapPoint(x xVal: Double, y yVal: Double) -> CGPoint {
            let nx = (xVal - domain.minX) / domain.rangeX
            let ny = (yVal - domain.minY) / domain.rangeY
            return CGPoint(
                x: CGFloat(nx) * plotSize.width - halfW,
                y: CGFloat(ny) * plotSize.height - halfH
            )
        }

        if type == .scatter {
            var targets: [(position: CGPoint, color: SKColor)] = []
            for item in series {
                let color = item.skColor
                let count = Swift.min(item.x.count, item.y.count)
                for idx in 0..<count {
                    let xv = item.x[idx]
                    let yv = item.y[idx]
                    guard xv.isFinite, yv.isFinite else { continue }
                    targets.append((mapPoint(x: xv, y: yv), color))
                }
            }

            let diameter = Swift.max(4.0, lineWidth * 3.5)
            let nodeSize = CGSize(width: diameter, height: diameter)

            if lastConfiguredType == .scatter, scatterPool.count == targets.count {
                for (node, target) in zip(scatterPool, targets) {
                    node.color = target.color
                    node.size = nodeSize
                    if animated {
                        node.removeAction(forKey: "move")
                        node.run(SKAction.move(to: target.position, duration: 0.2), withKey: "move")
                    } else {
                        node.position = target.position
                    }
                }
            } else {
                plotLayer.removeAllChildren()
                scatterPool.removeAll(keepingCapacity: true)
                scatterPool.reserveCapacity(targets.count)

                for target in targets {
                    let node = SKSpriteNode(texture: Self.sharedCircleTexture, color: target.color, size: nodeSize)
                    node.colorBlendFactor = 1.0
                    node.position = target.position
                    plotLayer.addChild(node)
                    scatterPool.append(node)
                }
            }

            scatterNodeCount = targets.count
            renderedShapeCount = 0
            lastConfiguredType = .scatter
            return
        }

        // Non-scatter modes rebuild vector/grid geometry cleanly.
        scatterPool.removeAll()
        scatterNodeCount = 0
        plotLayer.removeAllChildren()
        var shapeCount = 0

        switch type {
        case .scatter:
            break

        case .line, .area, .cartesian:
            if type == .cartesian {
                let originXVal = Swift.min(domain.maxX, Swift.max(domain.minX, 0.0))
                let originYVal = Swift.min(domain.maxY, Swift.max(domain.minY, 0.0))
                let axisX = mapPoint(x: originXVal, y: domain.minY).x
                let axisY = mapPoint(x: domain.minX, y: originYVal).y
                let axisPath = CGMutablePath()
                axisPath.move(to: CGPoint(x: axisX, y: -halfH))
                axisPath.addLine(to: CGPoint(x: axisX, y: halfH))
                axisPath.move(to: CGPoint(x: -halfW, y: axisY))
                axisPath.addLine(to: CGPoint(x: halfW, y: axisY))
                let axisNode = SKShapeNode(path: axisPath)
                axisNode.strokeColor = SKColor.gray.withAlphaComponent(0.5)
                axisNode.lineWidth = 1.0
                plotLayer.addChild(axisNode)
                shapeCount += 1
            }
            let baselineY = (domain.minY <= 0 && domain.maxY >= 0) ? 0.0 : domain.minY
            let basePointY = mapPoint(x: domain.minX, y: baselineY).y

            for item in series {
                let color = item.skColor
                if let lower = item.lowerBound, let upper = item.upperBound {
                    let boundCount = Swift.min(item.x.count, Swift.min(lower.count, upper.count))
                    var upperPts: [CGPoint] = []
                    var lowerPts: [CGPoint] = []

                    func flushBand() {
                        guard upperPts.count >= 2 else {
                            upperPts.removeAll(keepingCapacity: true)
                            lowerPts.removeAll(keepingCapacity: true)
                            return
                        }
                        let bandPath = CGMutablePath()
                        bandPath.move(to: upperPts[0])
                        for pt in upperPts.dropFirst() { bandPath.addLine(to: pt) }
                        for pt in lowerPts.reversed() { bandPath.addLine(to: pt) }
                        bandPath.closeSubpath()

                        let bandNode = SKShapeNode(path: bandPath)
                        bandNode.fillColor = color.withAlphaComponent(0.18)
                        bandNode.strokeColor = .clear
                        plotLayer.addChild(bandNode)
                        shapeCount += 1
                        upperPts.removeAll(keepingCapacity: true)
                        lowerPts.removeAll(keepingCapacity: true)
                    }

                    for idx in 0..<boundCount {
                        let xv = item.x[idx]
                        let lv = lower[idx]
                        let uv = upper[idx]
                        if xv.isFinite, lv.isFinite, uv.isFinite {
                            upperPts.append(mapPoint(x: xv, y: uv))
                            lowerPts.append(mapPoint(x: xv, y: lv))
                        } else {
                            flushBand()
                        }
                    }
                    flushBand()
                }

                let count = Swift.min(item.x.count, item.y.count)
                var currentRun: [CGPoint] = []

                func flushLineRun() {
                    if currentRun.count >= 2 {
                        if type == .area {
                            let areaPath = CGMutablePath()
                            areaPath.move(to: CGPoint(x: currentRun[0].x, y: basePointY))
                            for pt in currentRun { areaPath.addLine(to: pt) }
                            areaPath.addLine(to: CGPoint(x: currentRun[currentRun.count - 1].x, y: basePointY))
                            areaPath.closeSubpath()
                            let areaNode = SKShapeNode(path: areaPath)
                            areaNode.fillColor = color.withAlphaComponent(0.24)
                            areaNode.strokeColor = .clear
                            plotLayer.addChild(areaNode)
                            shapeCount += 1
                        }

                        let path = CGMutablePath()
                        path.move(to: currentRun[0])
                        for pt in currentRun.dropFirst() { path.addLine(to: pt) }
                        let lineNode = SKShapeNode(path: path)
                        lineNode.strokeColor = color
                        lineNode.fillColor = .clear
                        lineNode.lineWidth = Swift.max(1.0, lineWidth)
                        lineNode.lineCap = .round
                        lineNode.lineJoin = .round
                        plotLayer.addChild(lineNode)
                        shapeCount += 1
                    } else if let single = currentRun.first {
                        let dot = SKShapeNode(circleOfRadius: Swift.max(2.0, lineWidth))
                        dot.fillColor = color
                        dot.strokeColor = .clear
                        dot.position = single
                        plotLayer.addChild(dot)
                        shapeCount += 1
                    }
                    currentRun.removeAll(keepingCapacity: true)
                }

                for idx in 0..<count {
                    let xv = item.x[idx]
                    let yv = item.y[idx]
                    if xv.isFinite, yv.isFinite {
                        currentRun.append(mapPoint(x: xv, y: yv))
                    } else {
                        flushLineRun()
                    }
                }
                flushLineRun()
            }

        case .bar:
            let baselineY = (domain.minY <= 0 && domain.maxY >= 0) ? 0.0 : (domain.maxY < 0 ? domain.maxY : domain.minY)
            let basePointY = mapPoint(x: domain.minX, y: baselineY).y
            let seriesCount = Swift.max(1, series.count)
            let clampedRatio = Swift.max(0.1, Swift.min(1.0, barWidthRatio))

            let distinctX = Array(Set(series.flatMap { item in
                zip(item.x, item.y).compactMap { ($0.0.isFinite && $0.1.isFinite) ? $0.0 : nil }
            })).sorted()
            var minStep = Double.infinity
            if distinctX.count >= 2 {
                for idx in 0..<(distinctX.count - 1) {
                    let diff = distinctX[idx + 1] - distinctX[idx]
                    if diff > 0 { minStep = Swift.min(minStep, diff) }
                }
            }
            let step = minStep.isFinite ? minStep : 1.0
            let stepPx = CGFloat(step / domain.rangeX) * plotSize.width
            let groupWidth = Swift.max(4.0, stepPx * clampedRatio)
            let singleWidth = Swift.max(2.0, groupWidth / CGFloat(seriesCount))

            for (sIdx, item) in series.enumerated() {
                let color = item.skColor
                let count = Swift.min(item.x.count, item.y.count)
                guard count > 0 else { continue }

                for idx in 0..<count {
                    let xv = item.x[idx]
                    let yv = item.y[idx]
                    guard xv.isFinite, yv.isFinite else { continue }
                    let pt = mapPoint(x: xv, y: yv)
                    let centerX = pt.x - groupWidth / 2.0 + (CGFloat(sIdx) + 0.5) * singleWidth
                    let rectY = Swift.min(pt.y, basePointY)
                    let rectH = Swift.max(1.0, abs(pt.y - basePointY))
                    let rect = CGRect(x: centerX - singleWidth / 2.0, y: rectY, width: singleWidth, height: rectH)
                    let barNode = SKShapeNode(rect: rect, cornerRadius: 1.5)
                    barNode.fillColor = color
                    barNode.strokeColor = .clear
                    plotLayer.addChild(barNode)
                    shapeCount += 1
                }
            }

        case .histogram:
            let clampedRatio = Swift.max(0.1, Swift.min(1.0, barWidthRatio))
            let pyZero = mapPoint(x: domain.minX, y: 0).y
            for item in series {
                let color = item.skColor
                let bins = ChartLayoutEngine.computeHistogramBins(values: item.y, minY: domain.minX, maxY: domain.maxX)
                guard !bins.isEmpty else { continue }

                for bin in bins {
                    let x0 = mapPoint(x: bin.lower, y: 0).x
                    let x1 = mapPoint(x: bin.upper, y: 0).x
                    let slotW = Swift.max(1.0, x1 - x0)
                    let barW = Swift.max(1.0, slotW * clampedRatio)
                    let barX = x0 + (slotW - barW) / 2.0
                    let barTop = mapPoint(x: bin.lower, y: Double(bin.count)).y
                    let barH = Swift.max(0.0, barTop - pyZero)
                    let rect = CGRect(x: barX, y: pyZero, width: barW, height: barH)
                    let barNode = SKShapeNode(rect: rect, cornerRadius: 1.0)
                    barNode.fillColor = color
                    barNode.strokeColor = .clear
                    plotLayer.addChild(barNode)
                    shapeCount += 1
                }
            }

        case .heatmap:
            let numRows = Swift.max(1, series.count)
            let numCols = Swift.max(1, series.map(\.y.count).max() ?? 1)
            let cellW = plotSize.width / CGFloat(numCols)
            let cellH = plotSize.height / CGFloat(numRows)

            let finiteVals = series.flatMap { $0.y.filter(\.isFinite) }
            let valMin = finiteVals.min() ?? 0.0
            let valMax = finiteVals.max() ?? 1.0
            let valSpan = valMax > valMin ? valMax - valMin : 1.0

            for (rIdx, item) in series.enumerated() {
                let fallback = item.chartRGBA
                for (cIdx, val) in item.y.enumerated() {
                    guard val.isFinite else { continue }
                    let norm = (val - valMin) / valSpan
                    let rgba = colormap.color(at: norm, fallback: fallback)
                    let cx = -halfW + CGFloat(cIdx) * cellW
                    let cy = halfH - CGFloat(rIdx + 1) * cellH
                    let rect = CGRect(
                        x: cx,
                        y: cy,
                        width: Swift.max(1.0, cellW - 1.0),
                        height: Swift.max(1.0, cellH - 1.0)
                    )
                    let cellNode = SKShapeNode(rect: rect, cornerRadius: 2.0)
                    cellNode.fillColor = SKColor(
                        red: CGFloat(rgba.r),
                        green: CGFloat(rgba.g),
                        blue: CGFloat(rgba.b),
                        alpha: CGFloat(rgba.a)
                    )
                    cellNode.strokeColor = .clear
                    plotLayer.addChild(cellNode)
                    shapeCount += 1
                }
            }

        case .boxPlot:
            let slotW = plotSize.width / CGFloat(Swift.max(1, series.count))
            let boxW = Swift.min(56.0, slotW * 0.45 * Swift.max(0.1, Swift.min(1.0, barWidthRatio)))
            let capW = boxW * 0.5

            for (idx, item) in series.enumerated() {
                guard let stats = ChartLayoutEngine.computeBoxPlotStats(values: item.y) else { continue }
                let color = item.skColor
                let cx = mapPoint(x: Double(idx), y: stats.median).x
                let yMinW = mapPoint(x: Double(idx), y: stats.minWhisker).y
                let yQ1 = mapPoint(x: Double(idx), y: stats.q1).y
                let yMed = mapPoint(x: Double(idx), y: stats.median).y
                let yQ3 = mapPoint(x: Double(idx), y: stats.q3).y
                let yMaxW = mapPoint(x: Double(idx), y: stats.maxWhisker).y

                let whiskerPath = CGMutablePath()
                whiskerPath.move(to: CGPoint(x: cx, y: yMinW))
                whiskerPath.addLine(to: CGPoint(x: cx, y: yQ1))
                whiskerPath.move(to: CGPoint(x: cx, y: yQ3))
                whiskerPath.addLine(to: CGPoint(x: cx, y: yMaxW))
                whiskerPath.move(to: CGPoint(x: cx - capW / 2.0, y: yMinW))
                whiskerPath.addLine(to: CGPoint(x: cx + capW / 2.0, y: yMinW))
                whiskerPath.move(to: CGPoint(x: cx - capW / 2.0, y: yMaxW))
                whiskerPath.addLine(to: CGPoint(x: cx + capW / 2.0, y: yMaxW))

                let whiskerNode = SKShapeNode(path: whiskerPath)
                whiskerNode.strokeColor = color
                whiskerNode.lineWidth = 1.5
                plotLayer.addChild(whiskerNode)
                shapeCount += 1

                let boxRect = CGRect(x: cx - boxW / 2.0, y: Swift.min(yQ1, yQ3), width: boxW, height: Swift.max(2.0, abs(yQ3 - yQ1)))
                let boxNode = SKShapeNode(rect: boxRect, cornerRadius: 2.0)
                boxNode.fillColor = color.withAlphaComponent(0.25)
                boxNode.strokeColor = color
                boxNode.lineWidth = 1.75
                plotLayer.addChild(boxNode)
                shapeCount += 1

                let medPath = CGMutablePath()
                medPath.move(to: CGPoint(x: cx - boxW / 2.0, y: yMed))
                medPath.addLine(to: CGPoint(x: cx + boxW / 2.0, y: yMed))
                let medNode = SKShapeNode(path: medPath)
                medNode.strokeColor = color
                medNode.lineWidth = 2.5
                plotLayer.addChild(medNode)
                shapeCount += 1

                for outVal in stats.outliers {
                    let dot = SKShapeNode(circleOfRadius: 3.5)
                    dot.strokeColor = color
                    dot.fillColor = .clear
                    dot.lineWidth = 1.5
                    dot.position = CGPoint(x: cx, y: mapPoint(x: Double(idx), y: outVal).y)
                    plotLayer.addChild(dot)
                    shapeCount += 1
                }
            }

        case .radar:
            let numAxes = Swift.max(3, series.map(\.y.count).max() ?? 3)
            let radius = Swift.max(12.0, Swift.min(plotSize.width, plotSize.height) * 0.36)
            let maxVal = Swift.max(1e-9, domain.maxY)

            for ringIdx in 1...4 {
                let r = radius * (CGFloat(ringIdx) / 4.0)
                let ringPath = CGMutablePath()
                for axis in 0..<numAxes {
                    let angle = Double.pi / 2.0 - (2.0 * Double.pi * Double(axis) / Double(numAxes))
                    let pt = CGPoint(x: cos(angle) * Double(r), y: sin(angle) * Double(r))
                    if axis == 0 { ringPath.move(to: pt) } else { ringPath.addLine(to: pt) }
                }
                ringPath.closeSubpath()
                let ringNode = SKShapeNode(path: ringPath)
                ringNode.strokeColor = SKColor.gray.withAlphaComponent(0.3)
                ringNode.fillColor = .clear
                ringNode.lineWidth = 1.0
                plotLayer.addChild(ringNode)
                shapeCount += 1
            }

            for item in series {
                let color = item.skColor
                let polyPath = CGMutablePath()
                for axis in 0..<numAxes {
                    let raw = axis < item.y.count && item.y[axis].isFinite ? Swift.max(0.0, item.y[axis]) : 0.0
                    let norm = Swift.min(1.0, raw / maxVal)
                    let angle = Double.pi / 2.0 - (2.0 * Double.pi * Double(axis) / Double(numAxes))
                    let pt = CGPoint(x: cos(angle) * Double(radius) * norm, y: sin(angle) * Double(radius) * norm)
                    if axis == 0 { polyPath.move(to: pt) } else { polyPath.addLine(to: pt) }
                }
                polyPath.closeSubpath()
                let polyNode = SKShapeNode(path: polyPath)
                polyNode.fillColor = color.withAlphaComponent(0.22)
                polyNode.strokeColor = color
                polyNode.lineWidth = Swift.max(1.0, lineWidth)
                plotLayer.addChild(polyNode)
                shapeCount += 1
            }

        case .donut:
            var slices: [(value: Double, color: SKColor)] = []
            if series.count > 1 {
                for item in series {
                    let sum = item.y.filter { $0.isFinite && $0 > 0 }.reduce(0.0, +)
                    if sum > 0 { slices.append((sum, item.skColor)) }
                }
            } else if let first = series.first {
                let palette = ChartTheme.default.palette
                for (idx, val) in first.y.enumerated() where val.isFinite && val > 0 {
                    let c = first.y.count == 1 ? first.skColor : {
                        let p = palette[idx % palette.count]
                        return SKColor(red: CGFloat(p.r), green: CGFloat(p.g), blue: CGFloat(p.b), alpha: 1.0)
                    }()
                    slices.append((val, c))
                }
            }

            let total = slices.map(\.value).reduce(0.0, +)
            if total > 0 {
                let outerR = Swift.max(16.0, Swift.min(plotSize.width, plotSize.height) * 0.40)
                let innerR = outerR * 0.56
                let gap: CGFloat = slices.count > 1 ? 0.02 : 0.0
                var startAngle = CGFloat.pi / 2.0

                for slice in slices {
                    let sweep = CGFloat(slice.value / total) * 2.0 * CGFloat.pi
                    let a0 = startAngle - gap / 2.0
                    let a1 = startAngle - sweep + gap / 2.0
                    startAngle -= sweep
                    guard a0 > a1 else { continue }

                    let path = CGMutablePath()
                    path.addArc(center: .zero, radius: outerR, startAngle: a0, endAngle: a1, clockwise: true)
                    path.addArc(center: .zero, radius: innerR, startAngle: a1, endAngle: a0, clockwise: false)
                    path.closeSubpath()

                    let sliceNode = SKShapeNode(path: path)
                    sliceNode.fillColor = slice.color
                    sliceNode.strokeColor = .clear
                    plotLayer.addChild(sliceNode)
                    shapeCount += 1
                }
            }

        case .polar:
            let outerR = Swift.max(12.0, Swift.min(plotSize.width, plotSize.height) * 0.41)
            let rMax = Swift.max(1e-9, domain.maxX)

            for ringIdx in 1...4 {
                let r = outerR * (CGFloat(ringIdx) / 4.0)
                let ringNode = SKShapeNode(circleOfRadius: r)
                ringNode.strokeColor = SKColor.gray.withAlphaComponent(0.28)
                ringNode.fillColor = .clear
                ringNode.lineWidth = 0.85
                plotLayer.addChild(ringNode)
                shapeCount += 1
            }

            let spokePath = CGMutablePath()
            for spokeIdx in 0..<12 {
                let theta = Double(spokeIdx) * (Double.pi / 6.0)
                spokePath.move(to: .zero)
                spokePath.addLine(to: CGPoint(x: CGFloat(cos(theta)) * outerR, y: CGFloat(sin(theta)) * outerR))
            }
            let spokeNode = SKShapeNode(path: spokePath)
            spokeNode.strokeColor = SKColor.gray.withAlphaComponent(0.32)
            spokeNode.lineWidth = 0.85
            plotLayer.addChild(spokeNode)
            shapeCount += 1

            for item in series {
                let color = item.skColor
                let count = Swift.min(item.x.count, item.y.count)
                var currentRun: [CGPoint] = []

                func flushPolarRun() {
                    if currentRun.count >= 2 {
                        let path = CGMutablePath()
                        path.move(to: currentRun[0])
                        for pt in currentRun.dropFirst() { path.addLine(to: pt) }
                        let lineNode = SKShapeNode(path: path)
                        lineNode.strokeColor = color
                        lineNode.fillColor = .clear
                        lineNode.lineWidth = Swift.max(1.0, lineWidth)
                        lineNode.lineCap = .round
                        lineNode.lineJoin = .round
                        plotLayer.addChild(lineNode)
                        shapeCount += 1
                    } else if let single = currentRun.first {
                        let dot = SKShapeNode(circleOfRadius: Swift.max(2.0, lineWidth))
                        dot.fillColor = color
                        dot.strokeColor = .clear
                        dot.position = single
                        plotLayer.addChild(dot)
                        shapeCount += 1
                    }
                    currentRun.removeAll(keepingCapacity: true)
                }

                for idx in 0..<count {
                    let theta = item.x[idx]
                    let r = item.y[idx]
                    if theta.isFinite, r.isFinite {
                        let normR = CGFloat(r / rMax) * outerR
                        currentRun.append(CGPoint(
                            x: normR * CGFloat(cos(theta)),
                            y: normR * CGFloat(sin(theta))
                        ))
                    } else {
                        flushPolarRun()
                    }
                }
                flushPolarRun()
            }
        }

        renderedShapeCount = shapeCount
        lastConfiguredType = type
    }

    /// Multiplies the camera zoom factor by `scaleFactor`, clamped to `0.25...8.0`.
    /// - Parameter scaleFactor: Relative magnification multiplier.
    public func applyZoom(_ scaleFactor: CGFloat) {
        guard scaleFactor.isFinite, scaleFactor > 0 else { return }
        cameraZoomScale = Swift.min(8.0, Swift.max(0.25, cameraZoomScale * scaleFactor))
        cameraNode.setScale(1.0 / cameraZoomScale)
    }

    /// Pans the camera opposite the drag translation in view coordinates, scaled by current zoom.
    /// - Parameter translation: Incremental drag delta in points.
    public func pan(by translation: CGSize) {
        guard translation.width.isFinite, translation.height.isFinite else { return }
        cameraNode.position.x -= translation.width / cameraZoomScale
        cameraNode.position.y += translation.height / cameraZoomScale
    }

    /// Resets zoom and pan back to the centered default viewport.
    /// - Parameter animated: Whether to animate the reset transition.
    public func resetCamera(animated: Bool = false) {
        cameraZoomScale = 1.0
        if animated {
            let group = SKAction.group([
                SKAction.scale(to: 1.0, duration: 0.2),
                SKAction.move(to: .zero, duration: 0.2),
            ])
            cameraNode.run(group)
        } else {
            cameraNode.removeAllActions()
            cameraNode.setScale(1.0)
            cameraNode.position = .zero
        }
    }

    private static func makeCircleTexture(diameter: CGFloat) -> SKTexture {
        let pixelSize = Int(diameter)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue
        guard let ctx = CGContext(
            data: nil,
            width: pixelSize,
            height: pixelSize,
            bitsPerComponent: 8,
            bytesPerRow: 0,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            return SKTexture()
        }
        ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        ctx.fillEllipse(in: CGRect(x: 1, y: 1, width: diameter - 2, height: diameter - 2))
        if let cgImage = ctx.makeImage() {
            let texture = SKTexture(cgImage: cgImage)
            texture.filteringMode = .linear
            return texture
        }
        return SKTexture()
    }
}

/// A SwiftUI wrapper hosting `ChartSpriteScene` with pinch-to-zoom, pan, and double-tap reset gestures.
@MainActor
public struct SpriteKitChartView: View {
    /// Rendering mode for the dataset.
    public let type: ChartType
    /// Series payloads with resolved RGBA color channels.
    public let series: [ChartSpriteSeries]
    /// Active 2D coordinate bounds.
    public let domain: ChartDomain
    /// Line stroke width and marker scaling.
    public let lineWidth: CGFloat
    /// Relative bar width ratio (`0.1...1.0`).
    public let barWidthRatio: CGFloat
    /// Whether position updates animate when series sizes match.
    public let animated: Bool
    /// Colormap applied when rendering `.heatmap` cells.
    public let colormap: ChartColormap

    @State private var scene: ChartSpriteScene?
    @State private var lastDragTranslation: CGSize = .zero
    @State private var lastMagnification: CGFloat = 1.0

    /// Creates a SpriteKit-backed interactive chart plot view.
    public init(
        type: ChartType,
        series: [ChartSpriteSeries],
        domain: ChartDomain,
        lineWidth: CGFloat = 2.0,
        barWidthRatio: CGFloat = 0.8,
        animated: Bool = false,
        colormap: ChartColormap = .viridis
    ) {
        self.type = type
        self.series = series
        self.domain = domain
        self.lineWidth = lineWidth
        self.barWidthRatio = barWidthRatio
        self.animated = animated
        self.colormap = colormap
    }

    /// The content and gesture behavior of the SpriteKit chart view.
    public var body: some View {
        GeometryReader { proxy in
            Group {
                if let activeScene = scene {
                    SpriteView(scene: activeScene, options: [.allowsTransparency])
                        .gesture(
                            MagnifyGesture()
                                .onChanged { value in
                                    let delta = value.magnification / max(0.01, lastMagnification)
                                    activeScene.applyZoom(delta)
                                    lastMagnification = value.magnification
                                }
                                .onEnded { _ in
                                    lastMagnification = 1.0
                                }
                        )
                        .simultaneousGesture(
                            DragGesture()
                                .onChanged { value in
                                    let delta = CGSize(
                                        width: value.translation.width - lastDragTranslation.width,
                                        height: value.translation.height - lastDragTranslation.height
                                    )
                                    activeScene.pan(by: delta)
                                    lastDragTranslation = value.translation
                                }
                                .onEnded { _ in
                                    lastDragTranslation = .zero
                                }
                        )
                        .onTapGesture(count: 2) {
                            activeScene.resetCamera(animated: true)
                        }
                } else {
                    Color.clear
                }
            }
            .onAppear {
                configureScene(size: proxy.size)
            }
            .onChange(of: proxy.size) { _, newSize in
                configureScene(size: newSize)
            }
            .onChange(of: series) { _, _ in
                configureScene(size: proxy.size)
            }
            .onChange(of: type) { _, _ in
                configureScene(size: proxy.size)
            }
            .onChange(of: domain) { _, _ in
                configureScene(size: proxy.size)
            }
            .onChange(of: colormap) { _, _ in
                configureScene(size: proxy.size)
            }
        }
    }

    private func configureScene(size: CGSize) {
        guard size.width > 0, size.height > 0 else { return }
        let activeScene: ChartSpriteScene
        if let existing = scene {
            activeScene = existing
        } else {
            let created = ChartSpriteScene(size: size)
            scene = created
            activeScene = created
        }
        activeScene.size = size
        activeScene.configure(
            type: type,
            series: series,
            domain: domain,
            plotSize: size,
            lineWidth: lineWidth,
            barWidthRatio: barWidthRatio,
            animated: animated,
            colormap: colormap
        )
    }
}
#endif
