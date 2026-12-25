# Native SwiftUI Charting, Perceptual Heatmaps, Offline SVG/PNG & Plotly Exporters

Render adaptive charts across eleven chart types using `SwiftSciChartView` (SwiftUI `Canvas` or `SpriteKit`), sample mathematical functions with `ChartMathSampler`, style heatmaps with CC0 perceptual colormaps (`ChartColormap`) and `ChartTheme` palettes, export self-contained SVG/PNG graphics offline, or generate interactive Plotly HTML reports with `ChartExporter`.

## Overview

`SwiftVisualization` provides complementary rendering and export pipelines:
1. **Adaptive Native Engine (`SwiftSciChartView`)**: Zero-dependency `@MainActor` SwiftUI view rendering `.line`, `.area`, `.bar`, `.scatter`, `.histogram`, `.heatmap` (with `ChartColormap` and auto-contrasting `showCellValues` annotations), `.boxPlot`, `.radar`, `.donut`, `.cartesian` (origin axes with arrowheads and `equalAspect`), and `.polar` (circular grid with `ChartPolarAngleUnit`) charts. Automatically adapts padding, tick density, axis labels, and legend visibility to compact and regular containers, and supports `ChartRenderer` (`.automatic`, `.canvas`, `.spriteKit`, falling back to `Canvas` on visionOS), live `ChartDecimator` LTTB downsampling (`maxRenderedPoints`), interactive hover/drag inspection, and `renderPNGData`.
2. **Self-Contained SVG Exporter (`ChartExporter.renderSVG`)**: Pure-Swift, offline `<svg>` output with inline `prefers-color-scheme` CSS, nice-number ticks, uncertainty polygons, `ChartColormap` heatmaps, and XML-escaped labels.
3. **Interactive HTML Exporter (`ChartExporter`)**: Browser-ready HTML diagnostic reports that load Plotly.js from `cdn.plot.ly` (network access required) for ROC Curves with trapezoidal AUC computation, Feature Importances, and Confusion Matrices.

---

## 1. Adaptive Native Charting (`SwiftSciChartView`)

Embed responsive, interactive charts across iOS, macOS, and visionOS SwiftUI interfaces:

```swift
import SwiftUI
import SwiftVisualization

struct ModelDiagnosticsView: View {
    let epochs: [Double] = [1, 2, 3, 4, 5, 6, 7, 8]
    let lossHistory: [Double] = [0.85, 0.62, 0.45, 0.38, 0.29, 0.22, 0.18, 0.15]
    let lowerBand: [Double] = [0.78, 0.56, 0.40, 0.33, 0.25, 0.19, 0.15, 0.12]
    let upperBand: [Double] = [0.92, 0.68, 0.50, 0.43, 0.33, 0.25, 0.21, 0.18]

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            SwiftSciChartView(
                title: "Training Loss Convergence",
                type: .area,
                series: [
                    ChartSeries(
                        x: epochs,
                        y: lossHistory,
                        color: .blue,
                        name: "Validation Loss",
                        lowerBound: lowerBand,
                        upperBound: upperBand
                    )
                ],
                options: ChartOptions(
                    showAxes: true,
                    lineWidth: 2.5,
                    xAxisLabel: "Epoch",
                    yAxisLabel: "Loss (Cross-Entropy)",
                    maxRenderedPoints: 500,
                    renderer: .automatic
                )
            )
            .frame(minHeight: 220)
            .padding()
            .background(Color.secondary.opacity(0.1))
            .cornerRadius(12)
        }
        .padding()
    }
}
```

---

## 2. Annotated Perceptual Heatmaps, Box Plots, Radar & Donut Charts

Style heatmaps with perceptual CC0 colormaps (`ChartColormap.viridis`, `.plasma`, `.inferno`, `.cividis`, `.blues`, `.seriesColor`), automatic cell contrast annotations, and discrete `categoryLabels`:

```swift
import SwiftUI
import SwiftVisualization

struct CorrelationMatrixView: View {
    let matrix2D: [[Double]] = [
        [ 1.00,  0.82, -0.45],
        [ 0.82,  1.00, -0.30],
        [-0.45, -0.30,  1.00]
    ]
    let labels = ["Revenue", "Profit", "Expenses"]

    var body: some View {
        SwiftSciChartView(
            title: "Financial Feature Correlation",
            type: .heatmap,
            series: zip(labels, matrix2D).map { label, row in
                ChartSeries(x: [0, 1, 2], y: row, color: .purple, name: label)
            },
            options: ChartOptions(
                showAxes: true,
                renderer: .canvas,
                colormap: .viridis,
                showCellValues: true,
                categoryLabels: labels
            )
        )
        .frame(width: 360, height: 320)
    }

    @MainActor
    func exportSnapshot() -> Data? {
        SwiftSciChartView(
            title: "Model Benchmarks",
            type: .radar,
            series: [
                ChartSeries(x: [], y: [0.92, 0.85, 0.78, 0.88, 0.90], color: .blue, name: "SwiftSci 4.0")
            ],
            options: ChartOptions(categoryLabels: ["Speed", "Accuracy", "Recall", "Memory", "Stability"])
        )
        .renderPNGData(size: CGSize(width: 800, height: 480), scale: 2.0)
    }
}
```

And export self-contained SVG strings anywhere (including headless Linux or CLI tools) without SwiftUI:

```swift
import Foundation
import SwiftVisualization

let themeColors = ChartTheme.scientific.palette
let boxSVG = ChartExporter.renderSVG(
    title: "Latency Distribution (ms)",
    type: .boxPlot,
    series: [
        ChartSeriesData(name: "CPU", x: [], y: [12, 14, 15, 16, 18, 29], hexColor: themeColors[0].hexString),
        ChartSeriesData(name: "MLX", x: [], y: [4, 5, 5.5, 6, 7, 11], hexColor: themeColors[1].hexString),
    ],
    options: ChartSVGOptions(yAxisLabel: "Latency (ms)"),
    width: 800,
    height: 480
)

let donutSVG = ChartExporter.renderSVG(
    title: "Compute Budget",
    type: .donut,
    series: [ChartSeriesData(x: [], y: [45, 30, 25])],
    options: ChartSVGOptions(categoryLabels: ["Attention", "FFN", "IO"]),
    width: 480,
    height: 360
)
```

---

## 3. Mathematical Cartesian & Polar Plotting (`ChartMathSampler`)

Sample scalar functions (including automatic asymptote breaks via `asymptoteThreshold`), parametric curves with 1:1 `equalAspect` scaling, and polar curves with `ChartPolarAngleUnit`:

```swift
import SwiftUI
import SwiftVisualization

struct MathPlotViews: View {
    var body: some View {
        VStack(spacing: 16) {
            SwiftSciChartView(
                title: "Lissajous Curve (1:1 Aspect)",
                type: .cartesian,
                series: [
                    .parametric(name: "3:2 Lissajous", color: .purple, in: 0...(2 * .pi), samples: 500) { t in
                        sin(3 * t)
                    } y: { t in
                        sin(2 * t)
                    }
                ],
                options: ChartOptions(xAxisLabel: "x", yAxisLabel: "y", equalAspect: true)
            )
            .frame(height: 260)

            SwiftSciChartView(
                title: "4-Petal Rose",
                type: .polar,
                series: [
                    .polar(name: "r = cos(2θ)", color: .orange) { theta in
                        cos(2 * theta)
                    }
                ],
                options: ChartOptions(polarAngleUnit: .radians)
            )
            .frame(height: 260)
        }
    }
}
```

And export headless mathematical SVG curves with `ChartMathSampler`:

```swift
import Foundation
import SwiftVisualization

let tanSeries = ChartMathSampler.sampleFunction(
    name: "tan(x)",
    in: (-1.45 * .pi)...(1.45 * .pi),
    samples: 400,
    asymptoteThreshold: 8.0
) { x in
    max(-6.0, min(6.0, tan(x)))
}

let tanSVG = ChartExporter.renderSVG(
    title: "Tangent with Asymptotes",
    type: .cartesian,
    series: [tanSeries]
)
```

---

## 4. Interactive Plotly HTML Reports with AUC

Generate HTML diagnostics viewable in any modern browser with network access (Plotly.js is loaded from its CDN):

```swift
import Foundation
import SwiftVisualization

// 1. Export ROC Curve with exact trapezoidal AUC computation
let yTrue = [0, 0, 1, 1, 0, 1]
let yScores = [0.1, 0.35, 0.8, 0.92, 0.2, 0.75]

let rocHTML = ChartExporter.plotROCCurve(yTrue: yTrue, yScores: yScores)
let outputURL = URL(fileURLWithPath: "roc_curve_report.html")
try rocHTML.write(to: outputURL, atomically: true, encoding: .utf8)

// 2. Export Feature Importance bar chart
let featHTML = ChartExporter.plotFeatureImportances(
    featureNames: ["age", "income", "education"],
    importances: [0.35, 0.45, 0.20]
)
```
