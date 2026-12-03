# ``SwiftVisualization``

Interactive SwiftUI charts and Plotly HTML chart exporters.

## Overview

`SwiftVisualization` renders native SwiftUI charts (`SwiftSciChartView`) and generates interactive Plotly HTML diagnostic charts (`ChartExporter`). The HTML documents inline their data but load Plotly.js from `cdn.plot.ly`, so viewing them needs network access.

### Key Capabilities

- **Correlation Heatmaps**: Interactive correlation matrix heatmaps exported directly from `DataFrame`.
- **Evaluation Visuals**: `ChartExporter.plotROCCurve` (with AUC in the title), `plotConfusionMatrix`, and `plotClassDistribution`.
- **Feature Diagnostics**: `ChartExporter.plotFeatureImportances` bar charts and `plotBoxPlot`.
- **Native Charts**: `SwiftSciChartView` draws line, bar, scatter, histogram and heatmap charts with SwiftUI `Canvas`.

### Example Usage

```swift
import SwiftVisualization

let df = try DataFrame(columns: [
    TypedColumn<Double>(name: "revenue", values: [10, 12, 15, 18]),
    TypedColumn<Double>(name: "profit", values: [2, 2.5, 3.4, 4.1])
])
let html = try ChartExporter.plotCorrelationHeatmap(df: df)
```

## Topics

### Guides & Tutorials
- <doc:ChartExporters>
