# Spatial Indexing, Clustering & Outlier Detection

High-performance clustering and density-based anomaly detection powered by `KDTree`, `DBSCAN`, `KMeans`, `LocalOutlierFactor`, and `IsolationForest`.

## Overview

Clustering and outlier detection algorithms often suffer from quadratic distance computation bottlenecks (`O(N²)`). `SwiftCluster` uses a **KD-Tree spatial index** for neighbor queries, avoiding a full distance matrix.

---

## ⚡ Spatial Indexing: KD-Tree vs Brute-Force

`DBSCAN` builds a `KDTree` over the input and answers each ε-neighborhood query from the tree instead of a full pairwise distance matrix, so memory grows with `N` rather than `N²`. For low-dimensional data the expected total query cost is about `O(N · log N)`; in high dimensions KD-tree pruning weakens and queries approach a linear scan.

> Note: Earlier versions of this article showed a KD-tree vs brute-force timing table. Those figures were not produced by the SwiftSci benchmark suite and have been removed; see the [performance reports](https://github.com/Nodibell/SwiftSci/blob/main/PERFORMANCE.md) for measured results.

---

## 1. Density-Based Clustering (`DBSCAN`)

`DBSCAN` discovers clusters of arbitrary shapes and isolates noise points without requiring a pre-specified cluster count `K`.

```swift
import Foundation
import SwiftCluster

// 1. Generate multi-cluster 2D coordinates
let cluster1 = (0..<100).map { _ in [Double.random(in: 0...2), Double.random(in: 0...2)] }
let cluster2 = (0..<100).map { _ in [Double.random(in: 10...12), Double.random(in: 10...12)] }
let noise = [[5.0, 5.0], [8.0, 2.0]]
let points = cluster1 + cluster2 + noise

// 2. Initialize DBSCAN with spatial neighborhood epsilon and minPoints
let dbscan = DBSCAN(eps: 1.5, minSamples: 5)
let labels = try await dbscan.fitTransform(features: points)

// -1 indicates noise / outlier points, 0, 1, ... indicate cluster IDs
let clusterCount = Set(labels.filter { $0 >= 0 }).count
let noiseCount = labels.filter { $0 == -1 }.count

print("DBSCAN identified \(clusterCount) clusters and \(noiseCount) noise outliers.")
```

---

## 2. K-Means++ Clustering (`KMeans`)

Fast centroid-based clustering using D² weighted probabilistic initialization for accelerated convergence:

<!-- docc-snippet-setup
var points: [[Double]] = (0..<50).map { (i: Int) -> [Double] in [Double(i % 5), Double(i / 5)] }
points.append([40.0, 40.0])
-->
```swift
import SwiftCluster

let kmeans = try KMeans(nClusters: 3, maxIterations: 100, tolerance: 1e-4, seed: 42)
try await kmeans.fit(features: points)

let centroids = await kmeans.getCentroids() ?? []
print("Learned Centroids: \(centroids)")

let clusterAssignments = try await kmeans.predict(features: points)
let inertia = ClusteringMetrics.inertia(features: points, labels: clusterAssignments, centroids: centroids)
print("Within-Cluster Sum of Squares (Inertia): \(String(format: "%.2f", inertia))")
```

---

## 3. Density-Based Outlier Detection (`LocalOutlierFactor`)

`LocalOutlierFactor` measures local density deviation of an observation relative to its K-nearest neighbors:

<!-- docc-snippet-setup
var points: [[Double]] = (0..<50).map { (i: Int) -> [Double] in [Double(i % 5), Double(i / 5)] }
points.append([40.0, 40.0])
-->
```swift
import SwiftCluster

let lof = LocalOutlierFactor(k: 15, contamination: 0.05, maxSamples: 5000)
let outliers = try lof.fitPredict(features: points)

// -1 indicates local density anomaly, +1 indicates inlier
let anomalies = outliers.labels.enumerated().filter { $0.element == -1 }.map { $0.offset }
print("LOF detected anomalies at indices: \(anomalies)")
```

---

## 4. Isolation Forest for High-Dimensional Anomaly Detection

`IsolationForest` recursively partitions feature subspaces using random split hyperplanes. Anomalies require significantly fewer splits to isolate:

<!-- docc-snippet-setup
var points: [[Double]] = (0..<50).map { (i: Int) -> [Double] in [Double(i % 5), Double(i / 5)] }
points.append([40.0, 40.0])
-->
```swift
import SwiftCluster

// Fit the forest (seeded), then score rows; labels are +1 (inlier) or -1 (outlier)
let isoForest = try IsolationForest.fit(data: points, nEstimators: 100, maxSamples: 256, contamination: 0.05, seed: 42)
let result = try isoForest.predict(features: points)
let anomalyScores = result.scores

print("Isolation Forest flagged \(result.labels.filter { $0 == -1 }.count) of \(result.labels.count) observations.")
```
