# ``SwiftVisualization``

Standalone Interactive HTML Chart Exporters.

## Overview

`SwiftVisualization` generates standalone, interactive HTML chart diagnostic visualizers viewable directly in web browsers.

### Key Capabilities

- **Correlation Heatmaps**: Interactive correlation matrix heatmaps exported directly from `DataFrame`.
- **Evaluation Visuals**: `ROCCurve` plots with AUC metrics and `ConfusionMatrix` displays.
- **Feature Diagnostics**: `FeatureImportance` bar charts and partial dependence visualizers.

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
