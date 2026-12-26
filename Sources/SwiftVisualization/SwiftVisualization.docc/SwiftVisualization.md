# ``SwiftVisualization``

@Metadata {
    @Available(macOS, introduced: "26.0")
    @Available(iOS, introduced: "26.0")
    @Available(iPadOS, introduced: "26.0")
    @Available(visionOS, introduced: "26.0")
}

Adaptive SwiftUI/SpriteKit native charts, perceptual colormaps, self-contained SVG/PNG rendering, and Plotly HTML chart exporters.

## Overview

`SwiftVisualization` provides native cross-platform charting (`SwiftSciChartView`), pure-Swift layout, box-plot statistics, and LTTB decimation (`ChartLayoutEngine`, `ChartDecimator`), perceptual CC0 colormaps and themes (`ChartColormap`, `ChartTheme`), zero-dependency SVG/PNG export (`ChartExporter.renderSVG`, `SwiftSciChartView.renderPNGData`), and interactive Plotly HTML diagnostic charts (`ChartExporter`). The Plotly HTML documents inline their data and load Plotly.js from `cdn.plot.ly`, while `renderSVG` and `SwiftSciChartView` work completely offline.

### Key Capabilities

- **Eleven Chart Types**: `SwiftSciChartView` and `ChartExporter.renderSVG` support `.line`, `.area`, `.bar`, `.scatter`, `.histogram`, `.heatmap`, `.boxPlot`, `.radar`, `.donut`, `.cartesian` (origin axes with arrowheads and optional `equalAspect`), and `.polar` (circular `(theta, r)` grid with `ChartPolarAngleUnit`) with responsive padding, nice-number ticks, interactive inspection readouts, VoiceOver summaries, and optional uncertainty bands (`lowerBound` / `upperBound`).
- **Mathematical Function Sampling (`ChartMathSampler`)**: Sample scalar functions `y = f(x)` (with `asymptoteThreshold` break detection), 2D parametric curves `(x(t), y(t))`, and polar curves `r = f(theta)` via `ChartMathSampler` or `ChartSeries.function` / `.parametric` / `.polar`.
- **Perceptual Colormaps & Themes**: Colorblind-friendly CC0 LUTs (`ChartColormap.viridis`, `.plasma`, `.inferno`, `.cividis`, `.blues`, `.seriesColor`) with automatic luminance-contrasting cell annotations (`showCellValues`) and accessible multi-series palettes (`ChartTheme.default`, `.scientific`, `.vibrant`).
- **Dual Native Backends (`ChartRenderer`)**: Choose `.automatic`, `.canvas` (SwiftUI `Canvas`), or `.spriteKit` (`SpriteKitChartView` with GPU-batched sprite nodes and pinch/pan/double-tap camera controls; automatically falls back to `Canvas` on visionOS).
- **Live LTTB Decimation**: Configure `ChartOptions(maxRenderedPoints:)` to downsample dense line, area, and scatter series via `ChartDecimator.downsampleLTTB` without mutating source arrays.
- **Offline Vector & Raster Export**: Generate self-contained light/dark SVG documents with `ChartExporter.renderSVG` or offscreen PNG bytes with `SwiftSciChartView.renderPNGData`.
- **Correlation Heatmaps & Evaluation Visuals**: `ChartExporter.plotCorrelationHeatmap(df:)`, `plotROCCurve` (with AUC in the title), `plotConfusionMatrix`, `plotClassDistribution`, `plotFeatureImportances`, and `plotBoxPlot`.

### Platform Support

- **macOS 26, iOS 26, and iPadOS 26**: Adaptive SwiftUI `Canvas` (`SwiftSciChartView`) and GPU-batched `SpriteKit` (`SpriteKitChartView` for `.spriteKit` or `.automatic` scatter plots with 500+ points), plus offline SVG/PNG and Plotly HTML export.
- **visionOS 26**: Builds in CI and runs CPU-only (`MLX` is not linked); `.automatic` and `.spriteKit` automatically fall back to SwiftUI `Canvas`. visionOS has **not been tested on a physical Vision Pro device**.

### Example Usage

```swift
import SwiftVisualization

let df = try DataFrame(columns: [
    TypedColumn<Double>(name: "revenue", values: [10, 12, 15, 18]),
    TypedColumn<Double>(name: "profit", values: [2, 2.5, 3.4, 4.1])
])
let html = try ChartExporter.plotCorrelationHeatmap(df: df)

let svg = ChartExporter.renderSVG(
    title: "Revenue Trend",
    type: .area,
    series: [
        ChartSeriesData(
            name: "Revenue",
            x: [1, 2, 3, 4],
            y: [10, 12, 15, 18],
            lowerBound: [9, 11, 13.5, 16],
            upperBound: [11, 13, 16.5, 20]
        )
    ]
)
```

## Topics

### Guides & Tutorials
- <doc:ChartExporters>
