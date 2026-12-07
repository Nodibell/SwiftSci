import Foundation
import SwiftML

/// Explanation structure containing exact path-dependent TreeSHAP attributions and baseline predictions.
public struct TreeSHAPExplanation: Sendable, Codable, Equatable {
    /// Exact path-dependent Shapley attribution value for each feature.
    public let values: [Double]
    /// Expected base value (mean tree prediction over the training distribution).
    public let baseValue: Double
    /// Model prediction for the explained instance.
    public let prediction: Double

    /// Creates a new `TreeSHAPExplanation`.
    public init(values: [Double], baseValue: Double, prediction: Double) {
        self.values = values
        self.baseValue = baseValue
        self.prediction = prediction
    }
}

/// Leaf weighting strategy used by ``TreeSHAP`` when marginalizing unconditioned branches.
public struct TreeNodeWeighting: Sendable, Equatable, Hashable, Codable {
    private enum Kind: String, Sendable, Equatable, Hashable, Codable {
        case uniformLeaf
        case empiricalCover
    }

    private let kind: Kind

    /// Stable string identifier for the leaf weighting strategy.
    public var rawValue: String { kind.rawValue }

    private init(kind: Kind) {
        self.kind = kind
    }

    /// Assigns uniform weight `1.0` to every leaf and sums internal node weights bottom-up.
    ///
    /// The resulting `baseValue` is the unweighted mean of the leaf values, not the expected training prediction,
    /// and attributions differ from the `shap` package. Use it only to reproduce results from before 3.16.2.
    public static let uniformLeaf = TreeNodeWeighting(kind: .uniformLeaf)
    /// Uses empirical training sample counts (`FlatTreeNode.cover`) on leaves when all reachable leaves provide finite positive `cover`,
    /// falling back gracefully to ``uniformLeaf`` otherwise (e.g., for legacy `<= 3.13.3` serialized models).
    ///
    /// This is the path-dependent TreeSHAP of Lundberg et al. and the `shap` package: `baseValue` is the expected
    /// prediction over the training rows that built the tree. The default since 3.16.2.
    public static let empiricalCover = TreeNodeWeighting(kind: .empiricalCover)

    private enum LegacyCodingKeys: String, CodingKey {
        case uniformLeaf
        case empiricalCover
    }

    private enum EmptyKeys: CodingKey {}

    /// Encodes the leaf weighting strategy as a single string value.
    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(kind.rawValue)
    }

    /// Decodes a leaf weighting strategy from either its string identifier or the legacy 3.x synthesized enum JSON format.
    public init(from decoder: any Decoder) throws {
        if let single = try? decoder.singleValueContainer(),
           let raw = try? single.decode(String.self) {
            guard let parsed = Kind(rawValue: raw) else {
                throw DecodingError.dataCorruptedError(
                    in: single,
                    debugDescription: "Unknown TreeNodeWeighting rawValue: '\(raw)'"
                )
            }
            self.kind = parsed
            return
        }

        let legacy = try decoder.container(keyedBy: LegacyCodingKeys.self)
        if legacy.contains(.uniformLeaf) {
            _ = try legacy.nestedContainer(keyedBy: EmptyKeys.self, forKey: .uniformLeaf)
            self.kind = .uniformLeaf
        } else if legacy.contains(.empiricalCover) {
            _ = try legacy.nestedContainer(keyedBy: EmptyKeys.self, forKey: .empiricalCover)
            self.kind = .empiricalCover
        } else {
            throw DecodingError.dataCorrupted(
                DecodingError.Context(
                    codingPath: decoder.codingPath,
                    debugDescription: "Invalid TreeNodeWeighting representation"
                )
            )
        }
    }
}

/// TreeSHAP (Tree Shapley Additive Explanations) for decision trees, random forests, and gradient boosted trees
/// (exact polynomial-time path-dependent formulation following Lundberg et al., 2018; Nature Machine Intelligence).
///
/// The value function is the *path-dependent* conditional expectation over each tree's leaves,
/// configured via ``weighting``: ``TreeNodeWeighting/empiricalCover`` (the default since 3.16.2) weights branches by
/// `FlatTreeNode.cover` training-sample counts, as `shap` does, so `baseValue` is the expected training prediction;
/// ``TreeNodeWeighting/uniformLeaf`` reproduces the pre-3.16.2 default. It is solved in `O(T * L * D^2)` time across arbitrary numbers of features.
///
/// Supports:
/// - Regression trees and ensembles (`DecisionTreeRegressor`, `RandomForestRegressor`, `GradientBoostedTreesRegressor`).
/// - Scalar classification label explanations (`explain(decisionTree:)`, `explain(randomForest:)`) as well as
///   per-class calibrated probability explanations (`explainClassDetailed`, `explainAllClassesDetailed`, `explainBatchClass`).
/// - Cooperative `Task` cancellation across ensemble trees and concurrent batch instances.
///
/// Efficiency axiom:
/// \[
/// f(x) = \mathbb{E}[f(X)] + \sum_{i=1}^{M} \phi_i
/// \]
public struct TreeSHAP: Sendable {

    /// Leaf weighting strategy used when computing conditional expectations along unconditioned branches.
    public let weighting: TreeNodeWeighting

    /// Creates a new TreeSHAP explainer instance.
    /// - Parameter weighting: Leaf weighting strategy used during marginalization (default
    ///   ``TreeNodeWeighting/empiricalCover``, which falls back to uniform leaf weights for trees without `cover`).
    public init(weighting: TreeNodeWeighting = .empiricalCover) {
        self.weighting = weighting
    }

    /// Returns `true` when `tree` is non-empty (`O(T*L*D^2)` path-dependent TreeSHAP solves all finite trees exactly).
    public func isExact(tree: [FlatTreeNode], numFeatures: Int) -> Bool {
        return !tree.isEmpty && numFeatures >= 0
    }

    // MARK: - Tree Structure Analysis & Probability Modeling

    /// Checks whether every reachable leaf from the root has a finite, strictly positive `cover`.
    private func allReachableLeavesHaveValidCover(tree: [FlatTreeNode]) -> Bool {
        guard !tree.isEmpty else { return false }
        var stack: [Int] = [0]
        var visited = Set<Int>()
        var foundLeaf = false
        while let idx = stack.popLast() {
            guard idx >= 0 && idx < tree.count && visited.insert(idx).inserted else { continue }
            let node = tree[idx]
            if node.isLeaf {
                foundLeaf = true
                guard let c = node.cover, c.isFinite, c > 0.0 else {
                    return false
                }
            } else {
                stack.append(node.leftChild)
                stack.append(node.rightChild)
            }
        }
        return foundLeaf
    }

    /// Computes subtree sample weights (or leaf counts) to establish branching transition probabilities.
    private func computeSubtreeWeights(tree: [FlatTreeNode]) -> [Double] {
        guard !tree.isEmpty else { return [] }
        let useEmpiricalCover = (weighting == .empiricalCover) && allReachableLeavesHaveValidCover(tree: tree)
        var weights = [Double](repeating: 0.0, count: tree.count)
        func getWeight(idx: Int) -> Double {
            guard idx >= 0 && idx < tree.count else { return 0.0 }
            let node = tree[idx]
            if node.isLeaf {
                let leafWeight = useEmpiricalCover ? (node.cover ?? 1.0) : 1.0
                weights[idx] = leafWeight
                return leafWeight
            }
            let wL = getWeight(idx: node.leftChild)
            let wR = getWeight(idx: node.rightChild)
            let total = wL + wR
            weights[idx] = total > 0.0 ? total : 1.0
            return weights[idx]
        }
        _ = getWeight(idx: 0)
        return weights
    }

    private func computeExpectedValue(
        tree: [FlatTreeNode],
        weights: [Double],
        leafValue: (FlatTreeNode) -> Double
    ) -> Double {
        guard !tree.isEmpty else { return 0.0 }

        func expectNode(idx: Int) -> Double {
            guard idx >= 0 && idx < tree.count else { return 0.0 }
            let node = tree[idx]
            if node.isLeaf { return leafValue(node) }
            let wL = (node.leftChild >= 0 && node.leftChild < tree.count) ? weights[node.leftChild] : 0.0
            let wR = (node.rightChild >= 0 && node.rightChild < tree.count) ? weights[node.rightChild] : 0.0
            let total = wL + wR
            guard total > 0.0 else { return leafValue(node) }
            return (wL / total) * expectNode(idx: node.leftChild) + (wR / total) * expectNode(idx: node.rightChild)
        }

        return expectNode(idx: 0)
    }

    /// Evaluates the unconditioned expected prediction of the tree: \(\mathbb{E}[f(X)]\).
    public func computeExpectedValue(tree: [FlatTreeNode]) -> Double {
        guard !tree.isEmpty else { return 0.0 }
        let weights = computeSubtreeWeights(tree: tree)
        return computeExpectedValue(tree: tree, weights: weights) { (node: FlatTreeNode) -> Double in
            node.value
        }
    }

    private func predict(
        tree: [FlatTreeNode],
        instance: [Double],
        leafValue: (FlatTreeNode) -> Double
    ) -> Double {
        guard !tree.isEmpty else { return 0.0 }
        var curr = 0
        while curr >= 0 && curr < tree.count && !tree[curr].isLeaf {
            let node = tree[curr]
            guard node.featureIndex >= 0 && node.featureIndex < instance.count else {
                return leafValue(node)
            }
            if instance[node.featureIndex] <= node.threshold {
                curr = node.leftChild
            } else {
                curr = node.rightChild
            }
        }
        guard curr >= 0 && curr < tree.count else { return 0.0 }
        return leafValue(tree[curr])
    }

    /// Predicts scalar output of a single decision tree for an instance vector.
    public func predict(tree: [FlatTreeNode], instance: [Double]) -> Double {
        return predict(tree: tree, instance: instance) { (node: FlatTreeNode) -> Double in
            node.value
        }
    }

    // MARK: - Path-Dependent TreeSHAP (Lundberg et al. O(T * L * D^2))

    private struct PathElement {
        var featureIndex: Int
        var zeroFraction: Double
        var oneFraction: Double
        var pweight: Double
    }

    @inline(__always)
    private static func extendPath(
        _ uniquePath: inout [PathElement],
        uniqueDepth: Int,
        zeroFraction: Double,
        oneFraction: Double,
        featureIndex: Int
    ) {
        let depthP1 = Double(uniqueDepth + 1)
        uniquePath[uniqueDepth] = PathElement(
            featureIndex: featureIndex,
            zeroFraction: zeroFraction,
            oneFraction: oneFraction,
            pweight: uniqueDepth == 0 ? 1.0 : 0.0
        )
        if uniqueDepth > 0 {
            for i in stride(from: uniqueDepth - 1, through: 0, by: -1) {
                uniquePath[i + 1].pweight += oneFraction * uniquePath[i].pweight * Double(i + 1) / depthP1
                uniquePath[i].pweight = zeroFraction * uniquePath[i].pweight * Double(uniqueDepth - i) / depthP1
            }
        }
    }

    @inline(__always)
    private static func unwindPath(
        _ uniquePath: inout [PathElement],
        uniqueDepth: Int,
        pathIndex: Int
    ) {
        let oneFraction = uniquePath[pathIndex].oneFraction
        let zeroFraction = uniquePath[pathIndex].zeroFraction
        var nextOnePortion = uniquePath[uniqueDepth].pweight
        let depthP1 = Double(uniqueDepth + 1)

        if uniqueDepth > 0 {
            for i in stride(from: uniqueDepth - 1, through: 0, by: -1) {
                if oneFraction != 0.0 {
                    let tmp = uniquePath[i].pweight
                    uniquePath[i].pweight = nextOnePortion * depthP1 / (Double(i + 1) * oneFraction)
                    nextOnePortion = tmp - uniquePath[i].pweight * zeroFraction * Double(uniqueDepth - i) / depthP1
                } else {
                    uniquePath[i].pweight = (uniquePath[i].pweight * depthP1) / (zeroFraction * Double(uniqueDepth - i))
                }
            }
        }

        for i in pathIndex..<uniqueDepth {
            uniquePath[i].featureIndex = uniquePath[i + 1].featureIndex
            uniquePath[i].zeroFraction = uniquePath[i + 1].zeroFraction
            uniquePath[i].oneFraction = uniquePath[i + 1].oneFraction
        }
    }

    @inline(__always)
    private static func unwoundPathSum(
        _ uniquePath: [PathElement],
        uniqueDepth: Int,
        pathIndex: Int
    ) -> Double {
        let oneFraction = uniquePath[pathIndex].oneFraction
        let zeroFraction = uniquePath[pathIndex].zeroFraction
        var nextOnePortion = uniquePath[uniqueDepth].pweight
        var total = 0.0
        let depthP1 = Double(uniqueDepth + 1)

        if uniqueDepth > 0 {
            for i in stride(from: uniqueDepth - 1, through: 0, by: -1) {
                if oneFraction != 0.0 {
                    let tmp = nextOnePortion * depthP1 / (Double(i + 1) * oneFraction)
                    total += tmp
                    nextOnePortion = uniquePath[i].pweight - tmp * zeroFraction * (Double(uniqueDepth - i) / depthP1)
                } else {
                    total += (uniquePath[i].pweight / zeroFraction) / (Double(uniqueDepth - i) / depthP1)
                }
            }
        }
        return total
    }

    /// Computes exact path-dependent TreeSHAP attributions for a single decision tree in `O(L * D^2)` time.
    ///
    /// - Parameters:
    ///   - tree: Flat array of `FlatTreeNode` nodes representing the fitted decision tree.
    ///   - instance: Feature vector of the instance to explain.
    ///   - numFeatures: Total number of features in the feature space.
    /// - Returns: Exact Shapley attributions for each feature of length `numFeatures`.
    public func explain(tree: [FlatTreeNode], instance: [Double], numFeatures: Int) -> [Double] {
        return explainDetailed(tree: tree, instance: instance, numFeatures: numFeatures).values
    }

    /// Computes exact path-dependent TreeSHAP attributions and detailed baseline decomposition for a single decision tree.
    public func explainDetailed(tree: [FlatTreeNode], instance: [Double], numFeatures: Int) -> TreeSHAPExplanation {
        return explainDetailed(tree: tree, instance: instance, numFeatures: numFeatures) { (node: FlatTreeNode) -> Double in
            node.value
        }
    }

    private func explainDetailed(
        tree: [FlatTreeNode],
        instance: [Double],
        numFeatures: Int,
        leafValue: (FlatTreeNode) -> Double
    ) -> TreeSHAPExplanation {
        guard !tree.isEmpty, !instance.isEmpty, numFeatures > 0 else {
            return TreeSHAPExplanation(
                values: [Double](repeating: 0.0, count: max(0, numFeatures)),
                baseValue: 0.0,
                prediction: 0.0
            )
        }

        // Validate instance dimensions and finiteness
        guard instance.count >= numFeatures,
              instance.prefix(numFeatures).allSatisfy({ !$0.isNaN && !$0.isInfinite }) else {
            return TreeSHAPExplanation(
                values: [Double](repeating: 0.0, count: numFeatures),
                baseValue: 0.0,
                prediction: 0.0
            )
        }

        let weights = computeSubtreeWeights(tree: tree)
        let baseValue = computeExpectedValue(tree: tree, weights: weights, leafValue: leafValue)
        let prediction = predict(tree: tree, instance: instance, leafValue: leafValue)
        var phi = [Double](repeating: 0.0, count: numFeatures)

        var uniquePath = [PathElement](
            repeating: PathElement(featureIndex: -1, zeroFraction: 1.0, oneFraction: 1.0, pweight: 0.0),
            count: tree.count + 2
        )

        func recurse(
            nodeIndex: Int,
            uniqueDepth: Int,
            parentZeroFraction: Double,
            parentOneFraction: Double,
            parentFeatureIndex: Int,
            scale: Double
        ) {
            guard nodeIndex >= 0 && nodeIndex < tree.count else { return }
            Self.extendPath(
                &uniquePath,
                uniqueDepth: uniqueDepth,
                zeroFraction: parentZeroFraction,
                oneFraction: parentOneFraction,
                featureIndex: parentFeatureIndex
            )

            let node = tree[nodeIndex]
            if node.isLeaf {
                if uniqueDepth >= 1 {
                    let val = leafValue(node) * scale
                    for i in 1...uniqueDepth {
                        let w = Self.unwoundPathSum(uniquePath, uniqueDepth: uniqueDepth, pathIndex: i)
                        let el = uniquePath[i]
                        if el.featureIndex >= 0 && el.featureIndex < numFeatures {
                            phi[el.featureIndex] += w * (el.oneFraction - el.zeroFraction) * val
                        }
                    }
                }
                return
            }

            let wL = (node.leftChild >= 0 && node.leftChild < tree.count) ? weights[node.leftChild] : 0.0
            let wR = (node.rightChild >= 0 && node.rightChild < tree.count) ? weights[node.rightChild] : 0.0
            let totalWeight = wL + wR
            guard totalWeight > 0.0 else {
                if uniqueDepth >= 1 {
                    let val = leafValue(node) * scale
                    for i in 1...uniqueDepth {
                        let w = Self.unwoundPathSum(uniquePath, uniqueDepth: uniqueDepth, pathIndex: i)
                        let el = uniquePath[i]
                        if el.featureIndex >= 0 && el.featureIndex < numFeatures {
                            phi[el.featureIndex] += w * (el.oneFraction - el.zeroFraction) * val
                        }
                    }
                }
                return
            }

            let splitFeature = node.featureIndex
            guard splitFeature >= 0 && splitFeature < numFeatures else {
                // Invalid/unmapped split feature: marginalize both branches without extending the conditioned feature set.
                let snapshot = Array(uniquePath[0...uniqueDepth])
                if wL > 0.0 {
                    let hotVal = (uniqueDepth == 0) ? 1.0 : uniquePath[uniqueDepth].oneFraction
                    let coldVal = (uniqueDepth == 0) ? 1.0 : uniquePath[uniqueDepth].zeroFraction
                    _ = (hotVal, coldVal)
                    // Copy parent fraction neutrally by unwinding current synthetic node and re-applying at subtree leaves via scale.
                    var leftDepth = uniqueDepth
                    if leftDepth > 0 {
                        Self.unwindPath(&uniquePath, uniqueDepth: leftDepth, pathIndex: leftDepth)
                        leftDepth -= 1
                    }
                    recurse(
                        nodeIndex: node.leftChild,
                        uniqueDepth: max(0, leftDepth),
                        parentZeroFraction: parentZeroFraction,
                        parentOneFraction: parentOneFraction,
                        parentFeatureIndex: parentFeatureIndex,
                        scale: scale * (wL / totalWeight)
                    )
                    for k in 0...uniqueDepth { uniquePath[k] = snapshot[k] }
                }
                if wR > 0.0 {
                    var rightDepth = uniqueDepth
                    if rightDepth > 0 {
                        Self.unwindPath(&uniquePath, uniqueDepth: rightDepth, pathIndex: rightDepth)
                        rightDepth -= 1
                    }
                    recurse(
                        nodeIndex: node.rightChild,
                        uniqueDepth: max(0, rightDepth),
                        parentZeroFraction: parentZeroFraction,
                        parentOneFraction: parentOneFraction,
                        parentFeatureIndex: parentFeatureIndex,
                        scale: scale * (wR / totalWeight)
                    )
                    for k in 0...uniqueDepth { uniquePath[k] = snapshot[k] }
                }
                return
            }

            let wentLeft = instance[splitFeature] <= node.threshold
            let hotChild = wentLeft ? node.leftChild : node.rightChild
            let coldChild = wentLeft ? node.rightChild : node.leftChild
            let hotWeight = wentLeft ? wL : wR
            let coldWeight = wentLeft ? wR : wL

            var incomingZeroFraction = 1.0
            var incomingOneFraction = 1.0
            var nextDepth = uniqueDepth

            if uniqueDepth >= 1 {
                for pathIdx in 1...uniqueDepth where uniquePath[pathIdx].featureIndex == splitFeature {
                    incomingZeroFraction = uniquePath[pathIdx].zeroFraction
                    incomingOneFraction = uniquePath[pathIdx].oneFraction
                    Self.unwindPath(&uniquePath, uniqueDepth: nextDepth, pathIndex: pathIdx)
                    nextDepth -= 1
                    break
                }
            }

            let snapshot = Array(uniquePath[0...nextDepth])
            if hotWeight > 0.0 {
                recurse(
                    nodeIndex: hotChild,
                    uniqueDepth: nextDepth + 1,
                    parentZeroFraction: incomingZeroFraction * (hotWeight / totalWeight),
                    parentOneFraction: incomingOneFraction,
                    parentFeatureIndex: splitFeature,
                    scale: scale
                )
            }
            if coldWeight > 0.0 {
                for k in 0...nextDepth { uniquePath[k] = snapshot[k] }
                recurse(
                    nodeIndex: coldChild,
                    uniqueDepth: nextDepth + 1,
                    parentZeroFraction: incomingZeroFraction * (coldWeight / totalWeight),
                    parentOneFraction: 0.0,
                    parentFeatureIndex: splitFeature,
                    scale: scale
                )
            }
        }

        recurse(
            nodeIndex: 0,
            uniqueDepth: 0,
            parentZeroFraction: 1.0,
            parentOneFraction: 1.0,
            parentFeatureIndex: -1,
            scale: 1.0
        )

        return TreeSHAPExplanation(values: phi, baseValue: baseValue, prediction: prediction)
    }

    /// Computes average exact TreeSHAP attributions for an ensemble of trees (e.g. Random Forest).
    /// - Parameters:
    ///   - trees: Array of trees, where each tree is `[FlatTreeNode]`.
    ///   - instance: Feature vector of the instance to explain.
    ///   - numFeatures: Total number of features.
    /// - Returns: Average Shapley attributions across the ensemble.
    public func explain(trees: [[FlatTreeNode]], instance: [Double], numFeatures: Int) -> [Double] {
        return explainDetailed(trees: trees, instance: instance, numFeatures: numFeatures).values
    }

    /// Computes exact TreeSHAP attributions and detailed decomposition for an ensemble of trees.
    public func explainDetailed(trees: [[FlatTreeNode]], instance: [Double], numFeatures: Int) -> TreeSHAPExplanation {
        return explainDetailed(trees: trees, instance: instance, numFeatures: numFeatures) { (node: FlatTreeNode) -> Double in
            node.value
        }
    }

    private func explainDetailed(
        trees: [[FlatTreeNode]],
        instance: [Double],
        numFeatures: Int,
        leafValue: (FlatTreeNode) -> Double
    ) -> TreeSHAPExplanation {
        guard !trees.isEmpty else {
            return TreeSHAPExplanation(
                values: [Double](repeating: 0.0, count: max(0, numFeatures)),
                baseValue: 0.0,
                prediction: 0.0
            )
        }

        var totalPhi = [Double](repeating: 0.0, count: numFeatures)
        var totalBase = 0.0
        var totalPred = 0.0
        var evaluatedTrees = 0

        for tree in trees {
            if Task.isCancelled { break }
            let explanation = explainDetailed(tree: tree, instance: instance, numFeatures: numFeatures, leafValue: leafValue)
            for i in 0..<numFeatures {
                totalPhi[i] += explanation.values[i]
            }
            totalBase += explanation.baseValue
            totalPred += explanation.prediction
            evaluatedTrees += 1
        }

        guard evaluatedTrees > 0 else {
            return TreeSHAPExplanation(
                values: [Double](repeating: 0.0, count: max(0, numFeatures)),
                baseValue: 0.0,
                prediction: 0.0
            )
        }

        let n = Double(evaluatedTrees)
        let averagedPhi = totalPhi.map { (v: Double) -> Double in v / n }
        return TreeSHAPExplanation(
            values: averagedPhi,
            baseValue: totalBase / n,
            prediction: totalPred / n
        )
    }

    // MARK: - Integration with SwiftML Tree Models

    /// Computes scalar TreeSHAP attributions for a `DecisionTreeClassifier` using `FlatTreeNode.value`.
    ///
    /// Preserves scalar label-code semantics; for calibrated per-class probability explanations, use
    /// ``explainClassDetailed(decisionTree:instance:classIndex:)`` or
    /// ``explainAllClassesDetailed(decisionTree:instance:)``.
    /// - Parameters:
    ///   - decisionTree: Fitted `DecisionTreeClassifier` instance.
    ///   - instance: Feature vector of the instance to explain.
    /// - Returns: Shapley attributions for the scalar predicted class label.
    public func explain(decisionTree: DecisionTreeClassifier, instance: [Double]) async -> [Double] {
        let nodes = await decisionTree.flatNodes
        return explain(tree: nodes, instance: instance, numFeatures: instance.count)
    }

    /// Computes TreeSHAP for a `DecisionTreeRegressor`.
    /// - Parameters:
    ///   - decisionTree: Fitted `DecisionTreeRegressor` instance.
    ///   - instance: Feature vector of the instance to explain.
    /// - Returns: Shapley attributions for the predicted continuous target.
    public func explain(decisionTree: DecisionTreeRegressor, instance: [Double]) async -> [Double] {
        let nodes = await decisionTree.flatNodes
        return explain(tree: nodes, instance: instance, numFeatures: instance.count)
    }

    /// Computes scalar TreeSHAP attributions for a `RandomForestClassifier` using averaged `FlatTreeNode.value`.
    ///
    /// Preserves scalar label-code semantics; for per-class probability explanations under
    /// `ForestProbabilityMode`, use ``explainClassDetailed(randomForest:instance:classIndex:probabilityMode:)``
    /// or ``explainAllClassesDetailed(randomForest:instance:probabilityMode:)``.
    /// - Parameters:
    ///   - randomForest: Fitted `RandomForestClassifier` instance.
    ///   - instance: Feature vector of the instance to explain.
    /// - Returns: Average Shapley attributions for the scalar predicted class code across trees.
    public func explain(randomForest: RandomForestClassifier, instance: [Double]) async -> [Double] {
        let flatTrees = await randomForest.flatTrees
        return explain(trees: flatTrees, instance: instance, numFeatures: instance.count)
    }

    /// Computes TreeSHAP for a `RandomForestRegressor`.
    /// - Parameters:
    ///   - randomForest: Fitted `RandomForestRegressor` instance.
    ///   - instance: Feature vector of the instance to explain.
    /// - Returns: Average Shapley attributions for the predicted continuous target across trees.
    public func explain(randomForest: RandomForestRegressor, instance: [Double]) async -> [Double] {
        let flatTrees = await randomForest.flatTrees
        return explain(trees: flatTrees, instance: instance, numFeatures: instance.count)
    }

    // MARK: - Gradient Boosted Decision Trees (G-035)

    private func explainDetailedGBDT(
        trees: [[FlatTreeNode]],
        initialPrediction: Double,
        learningRate: Double,
        instance: [Double],
        numFeatures: Int
    ) -> TreeSHAPExplanation {
        guard !trees.isEmpty else {
            return TreeSHAPExplanation(
                values: [Double](repeating: 0.0, count: max(0, instance.count)),
                baseValue: 0.0,
                prediction: 0.0
            )
        }
        guard numFeatures > 0,
              instance.count == numFeatures,
              instance.allSatisfy({ (val: Double) -> Bool in !val.isNaN && !val.isInfinite }) else {
            return TreeSHAPExplanation(
                values: [Double](repeating: 0.0, count: max(0, numFeatures)),
                baseValue: 0.0,
                prediction: 0.0
            )
        }

        var sumPhi = [Double](repeating: 0.0, count: numFeatures)
        var sumBase = 0.0
        var sumPred = 0.0

        for tree in trees {
            if Task.isCancelled { break }
            let exp = explainDetailed(tree: tree, instance: instance, numFeatures: numFeatures)
            for i in 0..<numFeatures {
                sumPhi[i] += exp.values[i]
            }
            sumBase += exp.baseValue
            sumPred += exp.prediction
        }

        let scaledPhi = sumPhi.map { (v: Double) -> Double in learningRate * v }
        return TreeSHAPExplanation(
            values: scaledPhi,
            baseValue: initialPrediction + learningRate * sumBase,
            prediction: initialPrediction + learningRate * sumPred
        )
    }

    /// Computes detailed additive TreeSHAP attributions for a `GradientBoostedTreesRegressor`.
    ///
    /// Aggregates per-tree attributions scaled by `learningRate` and anchors the baseline with `initialPrediction`:
    /// \(\phi_i = \eta \sum_{m=1}^{T} \phi_i(T_m, x)\),
    /// \(\text{baseValue} = f_0 + \eta \sum_{m=1}^{T} \mathbb{E}[T_m(X)]\), and
    /// \(\text{prediction} = f_0 + \eta \sum_{m=1}^{T} T_m(x)\).
    /// - Parameters:
    ///   - gbdt: Fitted `GradientBoostedTreesRegressor` instance.
    ///   - instance: Feature vector of the instance to explain.
    /// - Returns: A ``TreeSHAPExplanation`` matching the GBDT additive prediction decomposition.
    public func explainDetailed(gbdt: GradientBoostedTreesRegressor, instance: [Double]) async -> TreeSHAPExplanation {
        let trees = await gbdt.getEnsembleTrees()
        let initialPrediction = await gbdt.getInitialPrediction()
        let modelNumFeatures = await gbdt.getNumFeatures()
        let learningRate = await gbdt.learningRate
        let numFeatures = modelNumFeatures > 0 ? modelNumFeatures : instance.count
        return explainDetailedGBDT(
            trees: trees,
            initialPrediction: initialPrediction,
            learningRate: learningRate,
            instance: instance,
            numFeatures: numFeatures
        )
    }

    /// Computes additive TreeSHAP feature attributions for a `GradientBoostedTreesRegressor`.
    /// - Parameters:
    ///   - gbdt: Fitted `GradientBoostedTreesRegressor` instance.
    ///   - instance: Feature vector of the instance to explain.
    /// - Returns: Shapley attributions \(\phi_i = \eta \sum_{m=1}^{T} \phi_i(T_m, x)\) for each feature.
    public func explain(gbdt: GradientBoostedTreesRegressor, instance: [Double]) async -> [Double] {
        return await explainDetailed(gbdt: gbdt, instance: instance).values
    }

    /// Computes additive TreeSHAP feature attributions concurrently for a batch of instances with a `GradientBoostedTreesRegressor`.
    /// - Parameters:
    ///   - gbdt: Fitted `GradientBoostedTreesRegressor` instance.
    ///   - instances: Batch of feature vectors to explain.
    /// - Returns: Array of Shapley attribution vectors, one per input instance.
    public func explainBatch(gbdt: GradientBoostedTreesRegressor, instances: [[Double]]) async -> [[Double]] {
        guard let first = instances.first else { return [] }
        let trees = await gbdt.getEnsembleTrees()
        let initialPrediction = await gbdt.getInitialPrediction()
        let modelNumFeatures = await gbdt.getNumFeatures()
        let learningRate = await gbdt.learningRate
        let numFeatures = modelNumFeatures > 0 ? modelNumFeatures : first.count

        guard !trees.isEmpty else {
            return [[Double]](repeating: [Double](repeating: 0.0, count: numFeatures), count: instances.count)
        }

        var results = [[Double]](repeating: [], count: instances.count)
        if instances.count <= 4 {
            for (idx, instance) in instances.enumerated() {
                results[idx] = explainDetailedGBDT(
                    trees: trees,
                    initialPrediction: initialPrediction,
                    learningRate: learningRate,
                    instance: instance,
                    numFeatures: numFeatures
                ).values
            }
            return results
        }

        await withTaskGroup(of: (Int, [Double]).self) { group in
            for (idx, instance) in instances.enumerated() {
                group.addTask {
                    let phi = self.explainDetailedGBDT(
                        trees: trees,
                        initialPrediction: initialPrediction,
                        learningRate: learningRate,
                        instance: instance,
                        numFeatures: numFeatures
                    ).values
                    return (idx, phi)
                }
            }
            for await (idx, phi) in group {
                results[idx] = phi
            }
        }
        return results
    }

    // MARK: - Per-Class Probability TreeSHAP (G-036)

    private static func decisionTreeClassLeafExtractor(
        classes: [Double],
        classIndex: Int
    ) -> @Sendable (FlatTreeNode) -> Double {
        let targetClass = classes[classIndex]
        return { (node: FlatTreeNode) -> Double in
            if let dist = node.classDistribution, classIndex < dist.count {
                return dist[classIndex]
            }
            return node.value == targetClass ? 1.0 : 0.0
        }
    }

    private static func randomForestClassLeafExtractor(
        classes: [Double],
        classToIndex: [Double: Int],
        classIndex: Int,
        probabilityMode: ForestProbabilityMode
    ) -> @Sendable (FlatTreeNode) -> Double {
        let numClasses = classes.count
        return { (node: FlatTreeNode) -> Double in
            switch probabilityMode {
            case .softLeafDistribution:
                if let dist = node.classDistribution, dist.count == numClasses {
                    return dist[classIndex]
                }
                if let idx = classToIndex[node.value], idx < numClasses {
                    return idx == classIndex ? 1.0 : 0.0
                }
                return Int(node.value) == classIndex ? 1.0 : 0.0
            case .hardVote:
                if let idx = classToIndex[node.value], idx < numClasses {
                    return idx == classIndex ? 1.0 : 0.0
                }
                return Int(node.value) == classIndex ? 1.0 : 0.0
            }
        }
    }

    /// Computes per-class probability TreeSHAP explanations across all classes for a `DecisionTreeClassifier`.
    ///
    /// Class order matches `decisionTree.classes`. Each class explanation decomposes `predictProbability([instance])[0][c]`
    /// using leaf `classDistribution[c]` (with one-hot fallback on `node.value` for legacy serialized trees).
    /// - Parameters:
    ///   - decisionTree: Fitted `DecisionTreeClassifier` instance.
    ///   - instance: Feature vector of the instance to explain.
    /// - Returns: Array of ``TreeSHAPExplanation`` values, one per class in `decisionTree.classes`.
    public func explainAllClassesDetailed(
        decisionTree: DecisionTreeClassifier,
        instance: [Double]
    ) async -> [TreeSHAPExplanation] {
        let nodes = await decisionTree.flatNodes
        let classes = await decisionTree.classes
        guard !nodes.isEmpty, !classes.isEmpty else { return [] }

        var explanations: [TreeSHAPExplanation] = []
        explanations.reserveCapacity(classes.count)
        for c in 0..<classes.count {
            let extractor = Self.decisionTreeClassLeafExtractor(classes: classes, classIndex: c)
            explanations.append(
                explainDetailed(tree: nodes, instance: instance, numFeatures: instance.count, leafValue: extractor)
            )
        }
        return explanations
    }

    /// Computes the per-class probability TreeSHAP explanation for a single target class on a `DecisionTreeClassifier`.
    /// - Parameters:
    ///   - decisionTree: Fitted `DecisionTreeClassifier` instance.
    ///   - instance: Feature vector of the instance to explain.
    ///   - classIndex: Zero-based index into `decisionTree.classes`.
    /// - Throws: `SwiftMLError.modelNotFitted` if not fitted, or `SwiftMLError.indexOutOfRange` if `classIndex` is out of bounds.
    /// - Returns: A ``TreeSHAPExplanation`` decomposing `predictProbability([instance])[0][classIndex]`.
    public func explainClassDetailed(
        decisionTree: DecisionTreeClassifier,
        instance: [Double],
        classIndex: Int
    ) async throws -> TreeSHAPExplanation {
        let nodes = await decisionTree.flatNodes
        let classes = await decisionTree.classes
        guard !nodes.isEmpty, !classes.isEmpty else { throw SwiftMLError.modelNotFitted }
        guard classIndex >= 0 && classIndex < classes.count else {
            throw SwiftMLError.indexOutOfRange(index: classIndex, count: classes.count)
        }
        let extractor = Self.decisionTreeClassLeafExtractor(classes: classes, classIndex: classIndex)
        return explainDetailed(tree: nodes, instance: instance, numFeatures: instance.count, leafValue: extractor)
    }

    /// Computes per-class probability TreeSHAP attributions concurrently for a batch of instances on a `DecisionTreeClassifier`.
    /// - Parameters:
    ///   - decisionTree: Fitted `DecisionTreeClassifier` instance.
    ///   - instances: Batch of feature vectors to explain.
    ///   - classIndex: Zero-based index into `decisionTree.classes`.
    /// - Throws: `SwiftMLError.modelNotFitted` if not fitted, or `SwiftMLError.indexOutOfRange` if `classIndex` is out of bounds.
    /// - Returns: Array of Shapley attribution vectors for `classIndex`, one per instance.
    public func explainBatchClass(
        decisionTree: DecisionTreeClassifier,
        instances: [[Double]],
        classIndex: Int
    ) async throws -> [[Double]] {
        let nodes = await decisionTree.flatNodes
        let classes = await decisionTree.classes
        guard !nodes.isEmpty, !classes.isEmpty else { throw SwiftMLError.modelNotFitted }
        guard classIndex >= 0 && classIndex < classes.count else {
            throw SwiftMLError.indexOutOfRange(index: classIndex, count: classes.count)
        }
        guard let first = instances.first else { return [] }
        let extractor = Self.decisionTreeClassLeafExtractor(classes: classes, classIndex: classIndex)
        return await explainBatch(trees: [nodes], instances: instances, numFeatures: first.count, leafValue: extractor)
    }

    /// Computes per-class probability TreeSHAP explanations across all classes for a `RandomForestClassifier`.
    ///
    /// Class order matches `randomForest.classes`. Each class explanation decomposes
    /// `predictProbability([instance], mode: probabilityMode)[0][c]`.
    /// - Parameters:
    ///   - randomForest: Fitted `RandomForestClassifier` instance.
    ///   - instance: Feature vector of the instance to explain.
    ///   - probabilityMode: Probability aggregation strategy matching `RandomForestClassifier.predictProbability(features:mode:)` (default `.hardVote`).
    /// - Returns: Array of ``TreeSHAPExplanation`` values, one per class in `randomForest.classes`.
    public func explainAllClassesDetailed(
        randomForest: RandomForestClassifier,
        instance: [Double],
        probabilityMode: ForestProbabilityMode = .hardVote
    ) async -> [TreeSHAPExplanation] {
        let trees = await randomForest.flatTrees
        let rawClasses = await randomForest.classes
        let numClasses = await randomForest.numClasses
        let effectiveClasses: [Double]
        if !rawClasses.isEmpty {
            effectiveClasses = rawClasses
        } else if numClasses > 0 {
            effectiveClasses = (0..<numClasses).map { (i: Int) -> Double in Double(i) }
        } else {
            effectiveClasses = []
        }
        guard !trees.isEmpty, !effectiveClasses.isEmpty else { return [] }

        var classToIndex = [Double: Int]()
        for (idx, c) in effectiveClasses.enumerated() {
            classToIndex[c] = idx
        }

        var explanations: [TreeSHAPExplanation] = []
        explanations.reserveCapacity(effectiveClasses.count)
        for c in 0..<effectiveClasses.count {
            let extractor = Self.randomForestClassLeafExtractor(
                classes: effectiveClasses,
                classToIndex: classToIndex,
                classIndex: c,
                probabilityMode: probabilityMode
            )
            explanations.append(
                explainDetailed(trees: trees, instance: instance, numFeatures: instance.count, leafValue: extractor)
            )
        }
        return explanations
    }

    /// Computes the per-class probability TreeSHAP explanation for a single target class on a `RandomForestClassifier`.
    /// - Parameters:
    ///   - randomForest: Fitted `RandomForestClassifier` instance.
    ///   - instance: Feature vector of the instance to explain.
    ///   - classIndex: Zero-based index into `randomForest.classes`.
    ///   - probabilityMode: Probability aggregation strategy matching `RandomForestClassifier.predictProbability(features:mode:)` (default `.hardVote`).
    /// - Throws: `SwiftMLError.modelNotFitted` if not fitted, or `SwiftMLError.indexOutOfRange` if `classIndex` is out of bounds.
    /// - Returns: A ``TreeSHAPExplanation`` decomposing `predictProbability([instance], mode: probabilityMode)[0][classIndex]`.
    public func explainClassDetailed(
        randomForest: RandomForestClassifier,
        instance: [Double],
        classIndex: Int,
        probabilityMode: ForestProbabilityMode = .hardVote
    ) async throws -> TreeSHAPExplanation {
        let trees = await randomForest.flatTrees
        let rawClasses = await randomForest.classes
        let numClasses = await randomForest.numClasses
        let effectiveClasses: [Double]
        if !rawClasses.isEmpty {
            effectiveClasses = rawClasses
        } else if numClasses > 0 {
            effectiveClasses = (0..<numClasses).map { (i: Int) -> Double in Double(i) }
        } else {
            effectiveClasses = []
        }
        guard !trees.isEmpty, !effectiveClasses.isEmpty else { throw SwiftMLError.modelNotFitted }
        guard classIndex >= 0 && classIndex < effectiveClasses.count else {
            throw SwiftMLError.indexOutOfRange(index: classIndex, count: effectiveClasses.count)
        }

        var classToIndex = [Double: Int]()
        for (idx, c) in effectiveClasses.enumerated() {
            classToIndex[c] = idx
        }

        let extractor = Self.randomForestClassLeafExtractor(
            classes: effectiveClasses,
            classToIndex: classToIndex,
            classIndex: classIndex,
            probabilityMode: probabilityMode
        )
        return explainDetailed(trees: trees, instance: instance, numFeatures: instance.count, leafValue: extractor)
    }

    /// Computes per-class probability TreeSHAP attributions concurrently for a batch of instances on a `RandomForestClassifier`.
    /// - Parameters:
    ///   - randomForest: Fitted `RandomForestClassifier` instance.
    ///   - instances: Batch of feature vectors to explain.
    ///   - classIndex: Zero-based index into `randomForest.classes`.
    ///   - probabilityMode: Probability aggregation strategy matching `RandomForestClassifier.predictProbability(features:mode:)` (default `.hardVote`).
    /// - Throws: `SwiftMLError.modelNotFitted` if not fitted, or `SwiftMLError.indexOutOfRange` if `classIndex` is out of bounds.
    /// - Returns: Array of Shapley attribution vectors for `classIndex`, one per instance.
    public func explainBatchClass(
        randomForest: RandomForestClassifier,
        instances: [[Double]],
        classIndex: Int,
        probabilityMode: ForestProbabilityMode = .hardVote
    ) async throws -> [[Double]] {
        let trees = await randomForest.flatTrees
        let rawClasses = await randomForest.classes
        let numClasses = await randomForest.numClasses
        let effectiveClasses: [Double]
        if !rawClasses.isEmpty {
            effectiveClasses = rawClasses
        } else if numClasses > 0 {
            effectiveClasses = (0..<numClasses).map { (i: Int) -> Double in Double(i) }
        } else {
            effectiveClasses = []
        }
        guard !trees.isEmpty, !effectiveClasses.isEmpty else { throw SwiftMLError.modelNotFitted }
        guard classIndex >= 0 && classIndex < effectiveClasses.count else {
            throw SwiftMLError.indexOutOfRange(index: classIndex, count: effectiveClasses.count)
        }
        guard let first = instances.first else { return [] }

        var classToIndex = [Double: Int]()
        for (idx, c) in effectiveClasses.enumerated() {
            classToIndex[c] = idx
        }

        let extractor = Self.randomForestClassLeafExtractor(
            classes: effectiveClasses,
            classToIndex: classToIndex,
            classIndex: classIndex,
            probabilityMode: probabilityMode
        )
        return await explainBatch(trees: trees, instances: instances, numFeatures: first.count, leafValue: extractor)
    }

    // MARK: - Concurrent Batch TreeSHAP

    /// Computes exact path-dependent TreeSHAP attributions concurrently for a batch of input instances across CPU cores.
    public func explainBatch(
        trees: [[FlatTreeNode]],
        instances: [[Double]],
        numFeatures: Int
    ) async -> [[Double]] {
        return await explainBatch(trees: trees, instances: instances, numFeatures: numFeatures) { (node: FlatTreeNode) -> Double in
            node.value
        }
    }

    private func explainBatch(
        trees: [[FlatTreeNode]],
        instances: [[Double]],
        numFeatures: Int,
        leafValue: @escaping @Sendable (FlatTreeNode) -> Double
    ) async -> [[Double]] {
        guard !instances.isEmpty else { return [] }
        guard !trees.isEmpty else {
            return [[Double]](repeating: [Double](repeating: 0.0, count: numFeatures), count: instances.count)
        }

        let zeroRow = [Double](repeating: 0.0, count: numFeatures)
        var results = [[Double]](repeating: zeroRow, count: instances.count)

        if instances.count <= 4 {
            for (idx, instance) in instances.enumerated() {
                if Task.isCancelled { break }
                results[idx] = explainDetailed(trees: trees, instance: instance, numFeatures: numFeatures, leafValue: leafValue).values
            }
            return results
        }

        await withTaskGroup(of: (Int, [Double]).self) { group in
            for (idx, instance) in instances.enumerated() {
                if Task.isCancelled { break }
                group.addTask {
                    guard !Task.isCancelled else { return (idx, zeroRow) }
                    let phi = self.explainDetailed(trees: trees, instance: instance, numFeatures: numFeatures, leafValue: leafValue).values
                    return (idx, phi)
                }
            }
            for await (idx, phi) in group {
                results[idx] = phi
            }
        }

        return results
    }

    /// Computes TreeSHAP feature attributions concurrently for a batch of instances with a `DecisionTreeClassifier`.
    public func explainBatch(
        decisionTree: DecisionTreeClassifier,
        instances: [[Double]]
    ) async -> [[Double]] {
        guard let first = instances.first else { return [] }
        let nodes = await decisionTree.flatNodes
        return await explainBatch(trees: [nodes], instances: instances, numFeatures: first.count)
    }

    /// Computes TreeSHAP feature attributions concurrently for a batch of instances with a `DecisionTreeRegressor`.
    public func explainBatch(
        decisionTree: DecisionTreeRegressor,
        instances: [[Double]]
    ) async -> [[Double]] {
        guard let first = instances.first else { return [] }
        let nodes = await decisionTree.flatNodes
        return await explainBatch(trees: [nodes], instances: instances, numFeatures: first.count)
    }

    /// Computes TreeSHAP feature attributions concurrently for a batch of instances with a `RandomForestClassifier`.
    public func explainBatch(
        randomForest: RandomForestClassifier,
        instances: [[Double]]
    ) async -> [[Double]] {
        guard let first = instances.first else { return [] }
        let flatTrees = await randomForest.flatTrees
        return await explainBatch(trees: flatTrees, instances: instances, numFeatures: first.count)
    }

    /// Computes TreeSHAP feature attributions concurrently for a batch of instances with a `RandomForestRegressor`.
    public func explainBatch(
        randomForest: RandomForestRegressor,
        instances: [[Double]]
    ) async -> [[Double]] {
        guard let first = instances.first else { return [] }
        let flatTrees = await randomForest.flatTrees
        return await explainBatch(trees: flatTrees, instances: instances, numFeatures: first.count)
    }

    // MARK: - Blackbox Model Fallback (KernelSHAP Delegation)

    /// Explains predictions of any model by calculating Shapley values for each instance against background data via KernelSHAP.
    public func explain(
        model: @escaping @Sendable ([Double]) async -> Double,
        features: [[Double]],
        background: [[Double]]? = nil,
        numCoalitions: Int = 100
    ) async -> [[Double]] {
        guard !features.isEmpty else { return [] }
        let bg = background ?? features
        let kernelSHAP = KernelSHAP()

        var results: [[Double]] = []
        results.reserveCapacity(features.count)

        for instance in features {
            let shapValues = await kernelSHAP.explain(
                model: model,
                instance: instance,
                background: bg,
                numCoalitions: numCoalitions
            )
            results.append(shapValues)
        }
        return results
    }
}

// MARK: - Deterministic PRNG for Permutation Feature Importance

private struct SeededRNG: RandomNumberGenerator {
    private var state: UInt64
    init(seed: UInt64) {
        self.state = seed == 0 ? 0x853c49e6748fea9b : seed
    }
    mutating func next() -> UInt64 {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return state
    }
}

/// Permutation Feature Importance calculator.
public struct PermutationImportance: Sendable {
    /// Creates a new instance.
    public init() {}

    /// Computes feature importance by measuring decrease in model performance (MSE) when each feature column is shuffled.
    ///
    /// Preserves full unclipped differences (retaining negative importance indications) and supports reproducible seeded permutations.
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    ///   - targets: 1D array of ground-truth target values of length `N`.
    ///   - repeats: Number of shuffle repetitions to average over (default: 3).
    ///   - randomSeed: Optional PRNG seed for deterministic reproducible evaluations (default: 42).
    ///   - predict: Inference closure mapping feature vectors to predictions.
    /// - Returns: Dictionary mapping `"feature_\(c)"` to unclipped change in MSE (`avgShuffledMSE - baselineMSE`).
    public func computeImportance(
        features: [[Double]],
        targets: [Double],
        repeats: Int = 3,
        randomSeed: Int? = 42,
        predict: @escaping @Sendable ([[Double]]) async throws -> [Double]
    ) async throws -> [String: Double] {
        guard !features.isEmpty, features.count == targets.count else { return [:] }
        let numRows = features.count
        let numCols = features[0].count
        guard numCols > 0 else { return [:] }

        // Validate matrix rectangularity and data finiteness
        guard features.allSatisfy({ $0.count == numCols && $0.allSatisfy({ !$0.isNaN && !$0.isInfinite }) }),
              targets.allSatisfy({ !$0.isNaN && !$0.isInfinite }) else {
            return [:]
        }

        let baselinePreds = try await predict(features)
        guard baselinePreds.count == numRows,
              baselinePreds.allSatisfy({ !$0.isNaN && !$0.isInfinite }) else {
            return [:]
        }

        let baselineMSE = zip(baselinePreds, targets).reduce(0.0) { $0 + pow($1.0 - $1.1, 2) } / Double(numRows)

        let safeRepeats = max(1, repeats)
        var rng = SeededRNG(seed: UInt64(bitPattern: Int64(randomSeed ?? 42)))

        var result: [String: Double] = [:]
        for c in 0..<numCols {
            var shuffledMSETotal = 0.0
            for _ in 0..<safeRepeats {
                var shuffled = features
                var perm: [Int]
                if randomSeed != nil {
                    perm = Array(0..<numRows).shuffled(using: &rng)
                } else {
                    perm = Array(0..<numRows).shuffled()
                }

                if numRows > 1 && perm == Array(0..<numRows) {
                    perm.swapAt(0, 1)
                }
                for i in 0..<numRows {
                    shuffled[i][c] = features[perm[i]][c]
                }
                let shuffledPreds = try await predict(shuffled)
                guard shuffledPreds.count == numRows else { return [:] }
                let mse = zip(shuffledPreds, targets).reduce(0.0) { $0 + pow($1.0 - $1.1, 2) } / Double(numRows)
                shuffledMSETotal += mse
            }
            let avgShuffledMSE = shuffledMSETotal / Double(safeRepeats)
            // Preserve raw difference without clipping to zero
            result["feature_\(c)"] = avgShuffledMSE - baselineMSE
        }
        return result
    }
}

/// Partial Dependence Plot (PDP) and Individual Conditional Expectation (ICE) calculator.
public struct PartialDependencePlot: Sendable {
    /// Creates a new instance.
    public init() {}

    /// Calculates PDP grid values for a specified feature index by replacing feature column values with grid points.
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    ///   - featureIndex: Zero-based column index of the target feature.
    ///   - gridPoints: Number of evaluation points or grid resolution across feature range (must be >= 2).
    ///   - predict: Inference closure mapping feature vectors to predictions.
    /// - Returns: The computed `(grid: [Double], values: [Double])` result tuple.
    public func calculatePDP(
        features: [[Double]],
        featureIndex: Int,
        gridPoints: Int = 10,
        predict: @escaping @Sendable ([[Double]]) async throws -> [Double]
    ) async throws -> (grid: [Double], values: [Double]) {
        // Strict validation of inputs, rectangularity, and gridPoints >= 2
        guard !features.isEmpty,
              gridPoints >= 2,
              featureIndex >= 0,
              features.allSatisfy({ $0.count > featureIndex && $0.allSatisfy({ !$0.isNaN && !$0.isInfinite }) }) else {
            return (grid: [], values: [])
        }

        let colValues = features.map { $0[featureIndex] }
        guard let minVal = colValues.min(), let maxVal = colValues.max(),
              !minVal.isNaN, !maxVal.isNaN else {
            return (grid: [], values: [])
        }

        let step = (maxVal > minVal) ? (maxVal - minVal) / Double(gridPoints - 1) : 0.0
        let grid = (0..<gridPoints).map { minVal + Double($0) * step }

        var pdpValues: [Double] = []
        pdpValues.reserveCapacity(gridPoints)

        for val in grid {
            var modifiedFeatures = features
            for r in 0..<features.count {
                modifiedFeatures[r][featureIndex] = val
            }
            let preds = try await predict(modifiedFeatures)
            // Ensure returned predictions match row count and contain valid numbers
            guard preds.count == features.count,
                  preds.allSatisfy({ !$0.isNaN && !$0.isInfinite }) else {
                return (grid: [], values: [])
            }
            let meanPred = preds.reduce(0.0, +) / Double(preds.count)
            pdpValues.append(meanPred)
        }

        return (grid: grid, values: pdpValues)
    }
}

