# ``SwiftExplain``

@Metadata {
    @Available(macOS, introduced: "26.0")
    @Available(iOS, introduced: "26.0")
    @Available(iPadOS, introduced: "26.0")
    @Available(visionOS, introduced: "26.0")
}

Model Explainability, SHAP & Feature Attributions.

## Overview

`SwiftExplain` provides game-theoretic feature attributions and diagnostic plots to interpret complex black-box models.

### Key Capabilities

- **SHAP Value Estimation**: Parallel `KernelSHAP` for arbitrary estimators (enumerates every coalition when they fit in the sample budget, otherwise samples them); exact polynomial `TreeSHAP` for tree models.
- **Tree-Accelerated Attributions**: Fast `TreeSHAP` for decision trees and random forests.
- **Feature Importance**: Model-agnostic `PermutationImportance` evaluation.
- **Partial Dependence**: `PartialDependencePlot` (PDP) for marginal feature response curves.

### Example Usage

```swift
import SwiftExplain

let X: [[Double]] = [[1, 2], [2, 1], [5, 4], [6, 5]]
let model = RandomForestRegressor(nEstimators: 10, maxDepth: 3)
try await model.fit(features: X, targets: [1.0, 1.5, 4.0, 5.0])

let treeShap = TreeSHAP()
let attributions = await treeShap.explain(randomForest: model, instance: X[0])
```

## Topics

### Guides & Tutorials
- <doc:ShapleyAttributions>
- <doc:ModelInterpretability>
