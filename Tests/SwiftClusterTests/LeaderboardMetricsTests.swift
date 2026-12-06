import Testing
import Foundation
@testable import SwiftCluster

@Suite("Cluster & Anomaly Leaderboard Metrics Tests (G-024)")
struct LeaderboardMetricsTests {

    @Test("SilhouetteScore with ignoreNoise excludes noise points and applies proportional scaling")
    func testSilhouetteWithIgnoreNoise() throws {
        // Two distinct clusters: cluster 0 around (0, 0), cluster 1 around (10, 10), and one noise point (-1)
        let features: [[Double]] = [
            [0.0, 0.0],
            [0.1, 0.1],
            [0.2, -0.1],
            [10.0, 10.0],
            [10.1, 9.9],
            [9.9, 10.2],
            [50.0, 50.0] // noise
        ]
        let labels = [0, 0, 0, 1, 1, 1, -1]

        let score = try SilhouetteScore.compute(features: features, labels: labels, ignoreNoise: true)
        #expect(score > 0.5)

        // Standard without ignoreNoise (treating -1 as single-element cluster)
        let standardScore = try SilhouetteScore.compute(features: features, labels: labels, ignoreNoise: false)
        #expect(standardScore >= 0.0)
    }

    @Test("evaluateClustering produces standardized leaderboard metrics record")
    func testEvaluateClustering() throws {
        let features: [[Double]] = [
            [1.0, 1.0], [1.1, 0.9], [0.9, 1.1],
            [8.0, 8.0], [8.1, 7.9], [7.9, 8.1]
        ]
        let labels = [0, 0, 0, 1, 1, 1]

        let metrics = try ClusteringMetrics.evaluateClustering(features: features, labels: labels)
        let silhouette = try #require(metrics.silhouette)
        #expect(silhouette > 0.5)
        #expect(metrics.calinskiHarabasz > 0.0)
        #expect(metrics.daviesBouldin >= 0.0)
        #expect(metrics.noiseRatio == 0.0)
        #expect(metrics.compositeScore > 0.5)
    }

    @Test("evaluateClustering returns nil silhouette and zero compositeScore when silhouette is undefined")
    func testEvaluateClusteringUndefinedSilhouette() throws {
        // n <= 1
        let singleSample = try ClusteringMetrics.evaluateClustering(features: [[1.0, 2.0]], labels: [0])
        #expect(singleSample.silhouette == nil)
        #expect(singleSample.compositeScore == 0.0)

        // Single cluster across multiple samples
        let singleCluster = try ClusteringMetrics.evaluateClustering(
            features: [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]],
            labels: [0, 0, 0]
        )
        #expect(singleCluster.silhouette == nil)
        #expect(singleCluster.compositeScore == 0.0)

        // All noise (-1)
        let allNoise = try ClusteringMetrics.evaluateClustering(
            features: [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]],
            labels: [-1, -1, -1]
        )
        #expect(allNoise.silhouette == nil)
        #expect(allNoise.noiseRatio == 1.0)
        #expect(allNoise.compositeScore == 0.0)

        // All non-noise clusters are singletons
        let singletons = try ClusteringMetrics.evaluateClustering(
            features: [[0.0, 0.0], [5.0, 5.0], [10.0, 10.0]],
            labels: [0, 1, 2]
        )
        #expect(singletons.silhouette == nil)
        #expect(singletons.compositeScore == 0.0)

        // Mismatched counts throw
        #expect(throws: ClusterError.self) {
            _ = try ClusteringMetrics.evaluateClustering(features: [[0.0], [1.0]], labels: [0])
        }
    }

    @Test("anomalySeparationScore measures distribution contrast between inliers and outliers")
    func testAnomalySeparationScore() {
        let scores = [0.1, 0.12, 0.08, 0.15, 0.85, 0.92, 0.88]
        let labels = [1, 1, 1, 1, -1, -1, -1]

        let sep = ClusteringMetrics.anomalySeparationScore(scores: scores, labels: labels)
        #expect(sep > 2.0)

        // Edge case: empty or single class
        #expect(ClusteringMetrics.anomalySeparationScore(scores: [], labels: []) == 0.0)
        #expect(ClusteringMetrics.anomalySeparationScore(scores: [0.5, 0.6], labels: [1, 1]) == 0.0)
    }
}
