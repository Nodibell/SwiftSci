# ``SwiftCluster``

@Metadata {
    @Available(macOS, introduced: "26.0")
    @Available(iOS, introduced: "26.0")
    @Available(iPadOS, introduced: "26.0")
    @Available(visionOS, introduced: "26.0")
}

PCA Dimensionality Reduction & Unsupervised Clustering.

## Overview

`SwiftCluster` provides fast SVD-based dimensionality reduction, density-based clustering, and anomaly detection algorithms.

### Key Capabilities

- **Dimensionality Reduction**: SVD-based `PCA` with hardware auto-routing between CPU and UMA GPU.
- **Clustering**: Accelerated `KMeans` with KMeans++ initialization and `DBSCAN` density-based clustering.
- **Anomaly Detection**: `IsolationForest` and `LocalOutlierFactor` (LOF) density outlier identification.
- **Clustering Metrics**: `SilhouetteScore`, Calinski-Harabasz Index, and Davies-Bouldin Index.

### Example Usage

```swift
import SwiftCluster

let X: [[Double]] = [[2.5, 2.4, 0.5], [0.5, 0.7, 1.9], [2.2, 2.9, 0.4], [1.9, 2.2, 0.8]]
let pca = try PCA(nComponents: 2)
let X_pca = try await pca.fitTransform(X)
```

## Topics

### Guides & Tutorials
- <doc:DimensionalityReduction>
- <doc:ClusteringAndOutliers>
- <doc:VectorStoreAndRAG>
- <doc:HNSWVectorSearch>
