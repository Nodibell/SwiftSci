import Testing
import Foundation
@testable import SwiftExplain
import SwiftML

/// Independent brute-force Shapley reference for the path-dependent value function
/// (leaf-count weighted marginalisation), used to validate `TreeSHAP`.
private enum ShapReference {
    static func leafCount(_ tree: [FlatTreeNode], _ i: Int) -> Double {
        let n = tree[i]
        return n.isLeaf ? 1 : leafCount(tree, n.leftChild) + leafCount(tree, n.rightChild)
    }

    static func value(_ tree: [FlatTreeNode], _ x: [Double], known: Set<Int>, node i: Int = 0) -> Double {
        let n = tree[i]
        if n.isLeaf { return n.value }
        if known.contains(n.featureIndex) {
            return value(tree, x, known: known, node: x[n.featureIndex] <= n.threshold ? n.leftChild : n.rightChild)
        }
        let wl = leafCount(tree, n.leftChild), wr = leafCount(tree, n.rightChild)
        return (wl * value(tree, x, known: known, node: n.leftChild)
              + wr * value(tree, x, known: known, node: n.rightChild)) / (wl + wr)
    }

    static func factorial(_ n: Int) -> Double { n <= 1 ? 1 : Double(n) * factorial(n - 1) }

    static func shapley(_ tree: [FlatTreeNode], _ x: [Double], features: [Int]) -> [Int: Double] {
        let k = features.count
        var out: [Int: Double] = [:]
        for (bit, f) in features.enumerated() {
            var phi = 0.0
            for mask in 0..<(1 << k) where mask & (1 << bit) == 0 {
                var s = Set<Int>()
                for (b, g) in features.enumerated() where mask & (1 << b) != 0 { s.insert(g) }
                let size = s.count
                let w = factorial(size) * factorial(k - size - 1) / factorial(k)
                phi += w * (value(tree, x, known: s.union([f])) - value(tree, x, known: s))
            }
            out[f] = phi
        }
        return out
    }

    /// Chain tree: node i splits feature `features[i]`; left child is a leaf, right child continues.
    static func chain(features: [Int], leaves: [Double]) -> [FlatTreeNode] {
        var nodes: [FlatTreeNode] = []
        let k = features.count
        for i in 0..<k {
            nodes.append(FlatTreeNode(featureIndex: features[i], threshold: 0.5, leftChild: 2 * i + 1, rightChild: 2 * i + 2, value: 0, isLeaf: false))
            nodes.append(FlatTreeNode(featureIndex: -1, threshold: 0, leftChild: -1, rightChild: -1, value: leaves[i], isLeaf: true))
        }
        nodes.append(FlatTreeNode(featureIndex: -1, threshold: 0, leftChild: -1, rightChild: -1, value: leaves[k], isLeaf: true))
        return nodes
    }
}

@Suite("TreeSHAP exact vs approximate contract")
struct TreeSHAPExactnessTests {
    private func leaves(_ n: Int) -> [Double] { (0...n).map { sin(Double($0) * 1.7) * 10 + Double($0) } }

    @Test(arguments: [1, 2, 5, 8, 12])
    func exactBranchMatchesBruteForce(k: Int) {
        let features = Array(0..<k)
        let tree = ShapReference.chain(features: features, leaves: leaves(k))
        let x = (0..<k).map { $0 % 3 == 0 ? 0.0 : 1.0 }
        let shap = TreeSHAP()
        #expect(shap.isExact(tree: tree, numFeatures: k))
        let got = shap.explainDetailed(tree: tree, instance: x, numFeatures: k)
        let ref = ShapReference.shapley(tree, x, features: features)
        for f in features { #expect(abs(got.values[f] - ref[f]!) < 1e-9) }
        #expect(abs(got.values.reduce(0, +) - (got.prediction - got.baseValue)) < 1e-9)
    }

    @Test func repeatedSplitFeatureMatchesBruteForce() {
        // Feature 0 is used twice (root and in the right subtree), feature 1 once.
        let leafNode = { (v: Double) in FlatTreeNode(featureIndex: -1, threshold: 0, leftChild: -1, rightChild: -1, value: v, isLeaf: true) }
        let tree = [
            FlatTreeNode(featureIndex: 0, threshold: 0.5, leftChild: 1, rightChild: 2, value: 0, isLeaf: false),
            leafNode(3),
            FlatTreeNode(featureIndex: 1, threshold: 0.5, leftChild: 3, rightChild: 4, value: 0, isLeaf: false),
            FlatTreeNode(featureIndex: 0, threshold: 0.8, leftChild: 5, rightChild: 6, value: 0, isLeaf: false),
            leafNode(-4),
            leafNode(0),   // zero leaf weight
            leafNode(9)
        ]
        for x in [[0.9, 0.1], [0.2, 0.9], [0.6, 0.3]] {
            let got = TreeSHAP().explainDetailed(tree: tree, instance: x, numFeatures: 2)
            let ref = ShapReference.shapley(tree, x, features: [0, 1])
            #expect(abs(got.values[0] - ref[0]!) < 1e-9)
            #expect(abs(got.values[1] - ref[1]!) < 1e-9)
        }
    }

    @Test func dummyFeatureGetsZero() {
        let tree = ShapReference.chain(features: [0, 2], leaves: [1, 5, 9])
        let phi = TreeSHAP().explain(tree: tree, instance: [0, 1, 0], numFeatures: 3)
        #expect(phi[1] == 0)
    }

    @Test(arguments: [13, 14])
    func highDimensionalTreesAreExactAndSeedIndependent(k: Int) {
        let features = Array(0..<k)
        let tree = ShapReference.chain(features: features, leaves: leaves(k))
        let x = (0..<k).map { $0 % 3 == 1 ? 0.0 : 1.0 }
        #expect(TreeSHAP().isExact(tree: tree, numFeatures: k))
        let ref = ShapReference.shapley(tree, x, features: features)
        let a = TreeSHAP(permutationSeed: 7).explainDetailed(tree: tree, instance: x, numFeatures: k)
        let b = TreeSHAP(permutationSeed: 8).explainDetailed(tree: tree, instance: x, numFeatures: k)
        #expect(a.values == b.values)
        #expect(abs(a.values.reduce(0, +) - (a.prediction - a.baseValue)) < 1e-9)
        for f in features {
            #expect(abs(a.values[f] - ref[f]!) < 1e-9)
        }
    }

    @Test func wideOneHotForestScalesInPolynomialTime() async throws {
        // G-058 regression: 100 features across 50 trees must finish quickly and satisfy efficiency exactly.
        let numFeatures = 100
        let numTrees = 50
        var trees: [[FlatTreeNode]] = []
        for t in 0..<numTrees {
            let offset = (t * 7) % (numFeatures - 20)
            let feats = Array(offset..<(offset + 20))
            let leafVals = (0...20).map { sin(Double(t + $0) * 0.9) * 3.0 }
            trees.append(ShapReference.chain(features: feats, leaves: leafVals))
        }
        var instance = [Double](repeating: 0.0, count: numFeatures)
        for i in stride(from: 0, to: numFeatures, by: 5) { instance[i] = 1.0 }

        let start = ContinuousClock.now
        let explainer = TreeSHAP()
        let exp = explainer.explainDetailed(trees: trees, instance: instance, numFeatures: numFeatures)
        let elapsed = start.duration(to: .now)

        #expect(elapsed < .seconds(2))
        #expect(abs(exp.values.reduce(0, +) - (exp.prediction - exp.baseValue)) < 1e-9)
        for i in 0..<numFeatures where instance[i] == 0.0 {
            // Active features with value 0 still influence marginalized splits, so just verify finiteness.
            #expect(exp.values[i].isFinite)
        }
    }

    @Test func empiricalCoverRepeatedFeatureMatchesBruteForce() {
        // Feature 0 splits twice with unequal leaf covers; verify exact cover-weighted polynomial TreeSHAP.
        let leaf = { (v: Double, cover: Double) in
            FlatTreeNode(featureIndex: -1, threshold: 0, leftChild: -1, rightChild: -1, value: v, isLeaf: true, cover: cover)
        }
        let tree = [
            FlatTreeNode(featureIndex: 0, threshold: 0.5, leftChild: 1, rightChild: 2, value: 0, isLeaf: false, cover: 100),
            leaf(2.0, 40),
            FlatTreeNode(featureIndex: 1, threshold: 0.5, leftChild: 3, rightChild: 4, value: 0, isLeaf: false, cover: 60),
            FlatTreeNode(featureIndex: 0, threshold: 0.8, leftChild: 5, rightChild: 6, value: 0, isLeaf: false, cover: 25),
            leaf(-5.0, 35),
            leaf(1.5, 10),
            leaf(8.0, 15)
        ]

        func coverWeight(_ i: Int) -> Double {
            let n = tree[i]
            return n.isLeaf ? (n.cover ?? 1.0) : coverWeight(n.leftChild) + coverWeight(n.rightChild)
        }
        func coverVal(_ x: [Double], known: Set<Int>, node i: Int = 0) -> Double {
            let n = tree[i]
            if n.isLeaf { return n.value }
            if known.contains(n.featureIndex) {
                return coverVal(x, known: known, node: x[n.featureIndex] <= n.threshold ? n.leftChild : n.rightChild)
            }
            let wl = coverWeight(n.leftChild), wr = coverWeight(n.rightChild)
            return (wl * coverVal(x, known: known, node: n.leftChild) + wr * coverVal(x, known: known, node: n.rightChild)) / (wl + wr)
        }

        let x = [0.9, 0.2]
        let got = TreeSHAP(weighting: .empiricalCover).explainDetailed(tree: tree, instance: x, numFeatures: 2)
        for bit in 0..<2 {
            let other = 1 - bit
            let phi = 0.5 * (coverVal(x, known: [bit]) - coverVal(x, known: []))
                    + 0.5 * (coverVal(x, known: [0, 1]) - coverVal(x, known: [other]))
            #expect(abs(got.values[bit] - phi) < 1e-10)
        }
    }

    @Test func explainBatchRespondsToTaskCancellation() async {
        let tree = ShapReference.chain(features: Array(0..<20), leaves: leaves(20))
        let trees = Array(repeating: tree, count: 10)
        let instances = Array(repeating: [Double](repeating: 1.0, count: 20), count: 32)
        let task = Task {
            await TreeSHAP().explainBatch(trees: trees, instances: instances, numFeatures: 20)
        }
        task.cancel()
        let out = await task.value
        // Returns cleanly without hanging regardless of timing.
        #expect(out.count == 32)
    }
}
