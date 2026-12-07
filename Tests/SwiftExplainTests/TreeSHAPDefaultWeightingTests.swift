import Testing
import Foundation
import SwiftExplain
import SwiftML

@Suite("TreeSHAP default weighting (G-070)")
struct TreeSHAPDefaultWeightingTests {
    /// Skewed data: most rows fall in one leaf, so cover and uniform weighting give different base values.
    private func data() -> ([[Double]], [Double]) {
        var x: [[Double]] = [], y: [Double] = []
        for i in 0..<60 {
            let a = Double(i % 12), b = Double((i * 7) % 5)
            x.append([a, b])
            y.append(a < 9 ? 1.0 + 0.1 * b : 10.0 + b)
        }
        return (x, y)
    }

    @Test("Default baseValue is the mean training prediction, as in shap; uniformLeaf differs")
    func baseValueIsTrainingMean() async throws {
        let (x, y) = data()
        let tree = DecisionTreeRegressor(maxDepth: 3)
        try await tree.fit(features: x, targets: y)
        let nodes = await tree.flatNodes
        let predictions = try await tree.predict(features: x)
        let trainingMean = predictions.reduce(0, +) / Double(predictions.count)

        let defaultExplanation = TreeSHAP().explainDetailed(tree: nodes, instance: x[0], numFeatures: 2)
        let uniform = TreeSHAP(weighting: .uniformLeaf).explainDetailed(tree: nodes, instance: x[0], numFeatures: 2)
        #expect(TreeSHAP().weighting == .empiricalCover)
        #expect(abs(defaultExplanation.baseValue - trainingMean) < 1e-9)
        #expect(abs(uniform.baseValue - trainingMean) > 0.5)
        for explanation in [defaultExplanation, uniform] {   // both stay additive
            let total = explanation.baseValue + explanation.values.reduce(0, +)
            #expect(abs(total - explanation.prediction) < 1e-9)
        }
    }

    @Test("Trees without cover fall back to uniform leaf weights under the default")
    func legacyTreesFallBack() {
        let legacy = [
            FlatTreeNode(featureIndex: 0, threshold: 0.5, leftChild: 1, rightChild: 2, value: 0, isLeaf: false),
            FlatTreeNode(featureIndex: -1, threshold: 0, leftChild: -1, rightChild: -1, value: 2, isLeaf: true),
            FlatTreeNode(featureIndex: -1, threshold: 0, leftChild: -1, rightChild: -1, value: 6, isLeaf: true),
        ]
        let a = TreeSHAP().explainDetailed(tree: legacy, instance: [1], numFeatures: 1)
        let b = TreeSHAP(weighting: .uniformLeaf).explainDetailed(tree: legacy, instance: [1], numFeatures: 1)
        #expect(a == b)
        #expect(a.baseValue == 4)
    }

    @Test("TreeNodeWeighting supports Codable round-trip, Hashable, and legacy 3.x enum JSON decoding")
    func treeNodeWeightingCodableAndHashable() throws {
        let encoder = JSONEncoder()
        let decoder = JSONDecoder()

        #expect(Set([TreeNodeWeighting.uniformLeaf, .empiricalCover, .uniformLeaf]).count == 2)
        #expect(TreeNodeWeighting.uniformLeaf.rawValue == "uniformLeaf")
        #expect(TreeNodeWeighting.empiricalCover.rawValue == "empiricalCover")

        for weighting in [TreeNodeWeighting.uniformLeaf, .empiricalCover] {
            let data = try encoder.encode(weighting)
            let decoded = try decoder.decode(TreeNodeWeighting.self, from: data)
            #expect(decoded == weighting)
        }

        // Legacy 3.x synthesized enum JSON payloads
        let legacyUniform = Data(#"{"uniformLeaf":{}}"#.utf8)
        let legacyCover = Data(#"{"empiricalCover":{}}"#.utf8)
        #expect(try decoder.decode(TreeNodeWeighting.self, from: legacyUniform) == .uniformLeaf)
        #expect(try decoder.decode(TreeNodeWeighting.self, from: legacyCover) == .empiricalCover)

        // Unknown values fail decoding
        #expect(throws: DecodingError.self) {
            _ = try decoder.decode(TreeNodeWeighting.self, from: Data(#""unknownWeighting""#.utf8))
        }
    }
}
