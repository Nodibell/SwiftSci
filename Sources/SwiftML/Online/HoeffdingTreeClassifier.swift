import Foundation
import SwiftDataFrame

/// Impurity criterion used by ``HoeffdingTreeClassifier`` to score candidate numeric splits.
public struct HoeffdingSplitCriterion: Sendable, Codable, Equatable, Hashable {
    /// Stable criterion identifier string.
    public let rawValue: String

    /// Creates a split criterion identifier.
    ///
    /// - Parameter rawValue: Stable identifier string.
    public init(rawValue: String) {
        self.rawValue = rawValue
    }

    /// Gini impurity (`R = 1`).
    public static let gini = HoeffdingSplitCriterion(rawValue: "gini")

    /// Shannon entropy in bits (`R = log2(max(2, numClasses))`).
    public static let entropy = HoeffdingSplitCriterion(rawValue: "entropy")
}

/// Incremental Very Fast Decision Tree (VFDT) classifier using Gaussian per-feature sufficient
/// statistics, Hoeffding split bounds, and tie-breaking threshold `tau`.
///
/// Persists its topology as `[FlatTreeNode]` alongside compact leaf sufficient statistics and
/// validates deserialized trees through ``validateFlatTree(_:numFeatures:integerLeaves:context:)``
/// and ``validatedPersistedClasses(classes:numClasses:context:)``.
public struct HoeffdingTreeClassifier: IncrementalFittable, Persistable, Sendable, Equatable {
    /// A single labeled classification observation.
    public typealias Observation = OnlineClassificationObservation

    private static let modelKind = "hoeffding_tree_classifier_v1"

    private struct GaussianStat: Codable, Sendable, Equatable {
        var count: Int = 0
        var mean: Double = 0.0
        var m2: Double = 0.0
        var minVal: Double = .infinity
        var maxVal: Double = -.infinity

        mutating func update(_ x: Double) {
            count += 1
            if x < minVal { minVal = x }
            if x > maxVal { maxVal = x }
            let delta = x - mean
            mean += delta / Double(count)
            let delta2 = x - mean
            m2 = max(0.0, m2 + delta * delta2)
        }

        func cdf(_ threshold: Double) -> Double {
            guard count > 0 else { return 0.0 }
            let variance = count > 1 ? m2 / Double(count - 1) : 0.0
            let sd = variance.squareRoot()
            if sd < 1e-12 {
                return mean <= threshold ? 1.0 : 0.0
            }
            let z = (threshold - mean) / (sd * 2.0.squareRoot())
            return 0.5 * (1.0 + erf(z))
        }
    }

    private struct LeafState: Codable, Sendable, Equatable {
        var depth: Int
        var totalSamples: Int = 0
        var samplesSinceLastSplitCheck: Int = 0
        var classCounts: [Int: Int] = [:]
        var featureStats: [[Int: GaussianStat]] // [featureIndex][classLabel]
    }

    private struct TreeNodeRecord: Codable, Sendable, Equatable {
        var isLeaf: Bool
        var featureIndex: Int
        var threshold: Double
        var leftChild: Int
        var rightChild: Int
        var leafIndex: Int
        var majorityClass: Int
        var totalSamples: Int
        var impurityGain: Double
    }

    private struct PersistedPayload: Codable, Sendable {
        let delta: Double
        let tieThreshold: Double
        let gracePeriod: Int
        let maxDepth: Int
        let maxNodes: Int
        let criterion: HoeffdingSplitCriterion
        let splitCandidates: Int
        let classes: [Int]
        let flatNodes: [FlatTreeNode]
        let leafIndices: [Int]
        let leaves: [LeafState]
    }

    /// Hoeffding bound confidence parameter in `(0, 1)`.
    public let delta: Double

    /// Tie-breaking threshold `tau` in `(0, 1)` allowing splits when `epsilon < tau`.
    public let tieThreshold: Double

    /// Minimum samples observed at a leaf between split evaluations (`>= 1`).
    public let gracePeriod: Int

    /// Maximum tree depth (`>= 1`).
    public let maxDepth: Int

    /// Hard upper bound on total node count to protect mobile memory (`>= 1`).
    public let maxNodes: Int

    /// Impurity criterion used to score splits.
    public let criterion: HoeffdingSplitCriterion

    /// Number of candidate thresholds evaluated per numeric feature (`>= 1`).
    public let splitCandidates: Int

    /// Number of input features (`0` until locked on first observation when initialized dynamically).
    public private(set) var featureCount: Int

    /// Total observations successfully incorporated.
    public private(set) var observationCount: Int

    /// Sorted list of distinct class labels observed so far.
    public private(set) var classes: [Int]

    private var nodes: [TreeNodeRecord]
    private var leaves: [LeafState]

    /// Total number of nodes (internal splits + leaves) currently in the tree.
    public var nodeCount: Int { nodes.count }

    /// Total number of active leaf nodes currently in the tree.
    public var leafCount: Int { nodes.filter(\.isLeaf).count }

    /// Maximum depth reached by any active leaf node.
    public var maxObservedDepth: Int {
        leaves.map(\.depth).max() ?? 0
    }

    /// Creates a ``HoeffdingTreeClassifier`` with validated hyperparameters.
    ///
    /// - Parameters:
    ///   - featureCount: Optional fixed feature width (`nil` locks on first observation).
    ///   - delta: Hoeffding bound confidence in `(0, 1)` (default: `1e-7`).
    ///   - tieThreshold: Tie-breaking threshold `tau` in `(0, 1)` (default: `0.05`).
    ///   - gracePeriod: Samples between split checks at each leaf (`>= 1`, default: `200`).
    ///   - maxDepth: Maximum tree depth (`>= 1`, default: `16`).
    ///   - maxNodes: Maximum total nodes (`>= 1`, default: `4_096`).
    ///   - criterion: Split impurity criterion (default: ``HoeffdingSplitCriterion/gini``).
    ///   - splitCandidates: Candidate numeric thresholds per feature (`>= 1`, default: `10`).
    /// - Throws: ``SwiftMLError/invalidParameter(_:)`` if any parameter is invalid or non-finite.
    public init(
        featureCount: Int? = nil,
        delta: Double = 1e-7,
        tieThreshold: Double = 0.05,
        gracePeriod: Int = 200,
        maxDepth: Int = 16,
        maxNodes: Int = 4_096,
        criterion: HoeffdingSplitCriterion = .gini,
        splitCandidates: Int = 10
    ) throws {
        try Self.validateParameters(
            featureCount: featureCount,
            delta: delta,
            tieThreshold: tieThreshold,
            gracePeriod: gracePeriod,
            maxDepth: maxDepth,
            maxNodes: maxNodes,
            criterion: criterion,
            splitCandidates: splitCandidates
        )
        self.featureCount = featureCount ?? 0
        self.delta = delta
        self.tieThreshold = tieThreshold
        self.gracePeriod = gracePeriod
        self.maxDepth = maxDepth
        self.maxNodes = maxNodes
        self.criterion = criterion
        self.splitCandidates = splitCandidates
        self.observationCount = 0
        self.classes = []
        self.nodes = []
        self.leaves = []
    }

    private static func validateParameters(
        featureCount: Int?,
        delta: Double,
        tieThreshold: Double,
        gracePeriod: Int,
        maxDepth: Int,
        maxNodes: Int,
        criterion: HoeffdingSplitCriterion,
        splitCandidates: Int
    ) throws {
        if let featureCount, featureCount <= 0 {
            throw SwiftMLError.invalidParameter("HoeffdingTreeClassifier featureCount must be > 0, got \(featureCount)")
        }
        guard delta.isFinite, delta > 0.0, delta < 1.0 else {
            throw SwiftMLError.invalidParameter("HoeffdingTreeClassifier delta must be finite and in (0, 1)")
        }
        guard tieThreshold.isFinite, tieThreshold > 0.0, tieThreshold < 1.0 else {
            throw SwiftMLError.invalidParameter("HoeffdingTreeClassifier tieThreshold must be finite and in (0, 1)")
        }
        guard gracePeriod >= 1 else {
            throw SwiftMLError.invalidParameter("HoeffdingTreeClassifier gracePeriod must be >= 1")
        }
        guard maxDepth >= 1 else {
            throw SwiftMLError.invalidParameter("HoeffdingTreeClassifier maxDepth must be >= 1")
        }
        guard maxNodes >= 1 else {
            throw SwiftMLError.invalidParameter("HoeffdingTreeClassifier maxNodes must be >= 1")
        }
        guard criterion.rawValue == "gini" || criterion.rawValue == "entropy" else {
            throw SwiftMLError.invalidParameter("HoeffdingTreeClassifier unsupported criterion '\(criterion.rawValue)'")
        }
        guard splitCandidates >= 1 else {
            throw SwiftMLError.invalidParameter("HoeffdingTreeClassifier splitCandidates must be >= 1")
        }
    }

    private init(validatedEnvelope envelope: OnlineModelStateEnvelope<PersistedPayload>) throws {
        let p = envelope.payload
        let fCount = envelope.featureCount
        let obsCount = envelope.observationCount
        try Self.validateParameters(
            featureCount: fCount == 0 ? nil : fCount,
            delta: p.delta,
            tieThreshold: p.tieThreshold,
            gracePeriod: p.gracePeriod,
            maxDepth: p.maxDepth,
            maxNodes: p.maxNodes,
            criterion: p.criterion,
            splitCandidates: p.splitCandidates
        )
        let doubleClasses = p.classes.map(Double.init)
        _ = try validatedPersistedClasses(
            classes: doubleClasses,
            numClasses: p.classes.count,
            context: "HoeffdingTreeClassifier"
        )

        if obsCount == 0 {
            guard p.flatNodes.isEmpty, p.leaves.isEmpty, p.leafIndices.isEmpty else {
                throw SwiftMLError.invalidParameter(
                    "HoeffdingTreeClassifier: persisted state with observationCount 0 must be empty"
                )
            }
            self.nodes = []
            self.leaves = []
        } else {
            guard fCount > 0 else {
                throw SwiftMLError.invalidParameter(
                    "HoeffdingTreeClassifier: persisted featureCount must be > 0 when observationCount > 0"
                )
            }
            guard p.flatNodes.count <= p.maxNodes else {
                throw SwiftMLError.invalidParameter(
                    "HoeffdingTreeClassifier: persisted node count \(p.flatNodes.count) exceeds maxNodes \(p.maxNodes)"
                )
            }
            try validateFlatTree(
                p.flatNodes,
                numFeatures: fCount,
                integerLeaves: true,
                context: "HoeffdingTreeClassifier"
            )
            guard p.leafIndices.count == p.flatNodes.count else {
                throw SwiftMLError.invalidParameter(
                    "HoeffdingTreeClassifier: leafIndices length must match flatNodes count"
                )
            }
            for leaf in p.leaves {
                guard leaf.depth >= 0, leaf.depth <= p.maxDepth, leaf.totalSamples >= 0,
                      leaf.samplesSinceLastSplitCheck >= 0, leaf.featureStats.count == fCount else {
                    throw SwiftMLError.invalidParameter("HoeffdingTreeClassifier: invalid persisted leaf metadata")
                }
                guard leaf.classCounts.values.allSatisfy({ $0 >= 0 }) else {
                    throw SwiftMLError.invalidParameter("HoeffdingTreeClassifier: persisted class counts must be >= 0")
                }
                for perClass in leaf.featureStats {
                    for stat in perClass.values {
                        guard stat.count >= 0, stat.mean.isFinite, stat.m2.isFinite, stat.m2 >= 0.0 else {
                            throw SwiftMLError.invalidParameter(
                                "HoeffdingTreeClassifier: invalid persisted Gaussian sufficient statistic"
                            )
                        }
                        if stat.count > 0 {
                            guard stat.minVal.isFinite, stat.maxVal.isFinite, stat.minVal <= stat.maxVal else {
                                throw SwiftMLError.invalidParameter(
                                    "HoeffdingTreeClassifier: invalid persisted min/max range in Gaussian statistic"
                                )
                            }
                        }
                    }
                }
            }
            var reconstructedNodes: [TreeNodeRecord] = []
            reconstructedNodes.reserveCapacity(p.flatNodes.count)
            for (idx, fn) in p.flatNodes.enumerated() {
                let lIdx = p.leafIndices[idx]
                if fn.isLeaf {
                    guard lIdx >= 0, lIdx < p.leaves.count else {
                        throw SwiftMLError.invalidParameter(
                            "HoeffdingTreeClassifier: leaf node \(idx) references out-of-bounds leafIndex \(lIdx)"
                        )
                    }
                }
                reconstructedNodes.append(TreeNodeRecord(
                    isLeaf: fn.isLeaf,
                    featureIndex: fn.featureIndex,
                    threshold: fn.threshold,
                    leftChild: fn.leftChild,
                    rightChild: fn.rightChild,
                    leafIndex: lIdx,
                    majorityClass: Int(fn.value),
                    totalSamples: max(0, Int(fn.cover ?? 0.0)),
                    impurityGain: fn.impurityGain.isFinite ? fn.impurityGain : 0.0
                ))
            }
            self.nodes = reconstructedNodes
            self.leaves = p.leaves
        }

        self.featureCount = fCount
        self.observationCount = obsCount
        self.delta = p.delta
        self.tieThreshold = p.tieThreshold
        self.gracePeriod = p.gracePeriod
        self.maxDepth = p.maxDepth
        self.maxNodes = p.maxNodes
        self.criterion = p.criterion
        self.splitCandidates = p.splitCandidates
        self.classes = p.classes.sorted()
    }

    /// Incorporates one labeled classification observation transactionally.
    ///
    /// - Parameter observation: Feature vector and integer class label.
    /// - Throws: ``SwiftMLError/emptyInput``, ``SwiftMLError/dimensionMismatch(expected:got:)``,
    ///   ``SwiftMLError/invalidInput(_:)``, or ``SwiftMLError/resourceLimitExceeded(resource:detail:)``
    ///   without mutating state.
    public mutating func update(_ observation: OnlineClassificationObservation) throws {
        guard !observation.features.isEmpty else {
            throw SwiftMLError.emptyInput
        }
        guard observation.features.allSatisfy(\.isFinite) else {
            throw SwiftMLError.invalidInput("HoeffdingTreeClassifier observation features must be finite")
        }
        if featureCount > 0, observation.features.count != featureCount {
            throw SwiftMLError.dimensionMismatch(expected: featureCount, got: observation.features.count)
        }
        let (nextObsCount, overflow) = observationCount.addingReportingOverflow(1)
        guard !overflow else {
            throw SwiftMLError.resourceLimitExceeded(
                resource: .inputSize,
                detail: "HoeffdingTreeClassifier observationCount overflowed Int"
            )
        }

        if observationCount == 0 {
            let fCount = observation.features.count
            self.featureCount = fCount
            let rootLeaf = LeafState(
                depth: 0,
                featureStats: Array(repeating: [:], count: fCount)
            )
            self.leaves = [rootLeaf]
            self.nodes = [TreeNodeRecord(
                isLeaf: true,
                featureIndex: -1,
                threshold: 0.0,
                leftChild: -1,
                rightChild: -1,
                leafIndex: 0,
                majorityClass: observation.label,
                totalSamples: 0,
                impurityGain: 0.0
            )]
        }

        if !classes.contains(observation.label) {
            classes.append(observation.label)
            classes.sort()
        }

        let nodeIdx = routeToLeaf(observation.features)
        let leafIdx = nodes[nodeIdx].leafIndex
        nodes[nodeIdx].totalSamples += 1
        leaves[leafIdx].totalSamples += 1
        leaves[leafIdx].samplesSinceLastSplitCheck += 1
        leaves[leafIdx].classCounts[observation.label, default: 0] += 1
        nodes[nodeIdx].majorityClass = Self.majorityLabel(in: leaves[leafIdx].classCounts)

        for j in 0..<featureCount {
            var stat = leaves[leafIdx].featureStats[j][observation.label] ?? GaussianStat()
            stat.update(observation.features[j])
            leaves[leafIdx].featureStats[j][observation.label] = stat
        }

        observationCount = nextObsCount

        if leaves[leafIdx].depth < maxDepth,
           nodes.count + 2 <= maxNodes,
           leaves[leafIdx].classCounts.count >= 2,
           leaves[leafIdx].samplesSinceLastSplitCheck >= gracePeriod {
            leaves[leafIdx].samplesSinceLastSplitCheck = 0
            attemptSplit(nodeIndex: nodeIdx, leafIndex: leafIdx)
        }
    }

    /// Predicts the most likely class label for a single feature vector.
    ///
    /// - Parameter features: Feature vector matching ``featureCount``.
    /// - Returns: Predicted integer class label.
    /// - Throws: ``SwiftMLError/modelNotFitted``, ``SwiftMLError/dimensionMismatch(expected:got:)``,
    ///   or ``SwiftMLError/invalidInput(_:)``.
    public func predict(_ features: [Double]) throws -> Int {
        guard observationCount > 0, !nodes.isEmpty else {
            throw SwiftMLError.modelNotFitted
        }
        guard features.count == featureCount else {
            throw SwiftMLError.dimensionMismatch(expected: featureCount, got: features.count)
        }
        guard features.allSatisfy(\.isFinite) else {
            throw SwiftMLError.invalidInput("HoeffdingTreeClassifier predict input must be finite")
        }
        let leafNodeIdx = routeToLeaf(features)
        return nodes[leafNodeIdx].majorityClass
    }

    /// Predicts class labels for a batch of feature rows.
    ///
    /// - Parameter matrix: Row-major feature matrix.
    /// - Returns: Predicted class labels.
    /// - Throws: Same errors as ``predict(_:)-7f82c``.
    public func predict(_ matrix: [[Double]]) throws -> [Int] {
        guard observationCount > 0 else {
            throw SwiftMLError.modelNotFitted
        }
        return try matrix.map { try predict($0) }
    }

    /// Returns empirical class probabilities at the leaf reached by `features`.
    ///
    /// - Parameter features: Feature vector matching ``featureCount``.
    /// - Returns: Dictionary mapping each observed class label at the leaf to its probability.
    /// - Throws: Same errors as ``predict(_:)-7f82c``.
    public func predictProba(_ features: [Double]) throws -> [Int: Double] {
        guard observationCount > 0, !nodes.isEmpty else {
            throw SwiftMLError.modelNotFitted
        }
        guard features.count == featureCount else {
            throw SwiftMLError.dimensionMismatch(expected: featureCount, got: features.count)
        }
        guard features.allSatisfy(\.isFinite) else {
            throw SwiftMLError.invalidInput("HoeffdingTreeClassifier predictProba input must be finite")
        }
        let leaf = leaves[nodes[routeToLeaf(features)].leafIndex]
        let total = Double(max(1, leaf.totalSamples))
        var result: [Int: Double] = [:]
        for (cls, count) in leaf.classCounts {
            result[cls] = Double(count) / total
        }
        return result
    }

    /// Exports the current tree topology as a flat array of ``FlatTreeNode`` values.
    ///
    /// - Returns: Flat node array compatible with ``validateFlatTree(_:numFeatures:integerLeaves:context:)``.
    public func exportFlatTree() -> [FlatTreeNode] {
        nodes.map { node in
            let distribution: [Double]?
            if node.isLeaf, node.leafIndex >= 0, node.leafIndex < leaves.count {
                let leaf = leaves[node.leafIndex]
                let denom = Double(max(1, leaf.totalSamples))
                distribution = classes.map { Double(leaf.classCounts[$0] ?? 0) / denom }
            } else {
                distribution = nil
            }
            return FlatTreeNode(
                featureIndex: node.isLeaf ? -1 : node.featureIndex,
                threshold: node.isLeaf ? 0.0 : node.threshold,
                leftChild: node.isLeaf ? -1 : node.leftChild,
                rightChild: node.isLeaf ? -1 : node.rightChild,
                value: Double(node.majorityClass),
                isLeaf: node.isLeaf,
                impurityGain: node.impurityGain,
                classDistribution: distribution,
                cover: Double(node.totalSamples)
            )
        }
    }

    private func routeToLeaf(_ features: [Double]) -> Int {
        var idx = 0
        while !nodes[idx].isLeaf {
            let n = nodes[idx]
            idx = features[n.featureIndex] <= n.threshold ? n.leftChild : n.rightChild
        }
        return idx
    }

    private mutating func attemptSplit(nodeIndex: Int, leafIndex: Int) {
        let leaf = leaves[leafIndex]
        let parentImpurity = impurity(counts: leaf.classCounts)
        guard parentImpurity > 0.0 else { return }

        var bestFeature = -1
        var bestThreshold = 0.0
        var bestGain = -Double.infinity
        var secondBestGain = -Double.infinity
        var bestLeftCounts: [Int: Int] = [:]
        var bestRightCounts: [Int: Int] = [:]

        for f in 0..<featureCount {
            let perClass = leaf.featureStats[f]
            var globalMin = Double.infinity
            var globalMax = -Double.infinity
            for stat in perClass.values where stat.count > 0 {
                if stat.minVal < globalMin { globalMin = stat.minVal }
                if stat.maxVal > globalMax { globalMax = stat.maxVal }
            }
            guard globalMin.isFinite, globalMax.isFinite, globalMax > globalMin else { continue }

            var featBestGain = -Double.infinity
            var featBestThreshold = 0.0
            var featLeft: [Int: Int] = [:]
            var featRight: [Int: Int] = [:]

            for s in 1...splitCandidates {
                let frac = Double(s) / Double(splitCandidates + 1)
                let threshold = globalMin + frac * (globalMax - globalMin)
                var leftCounts: [Int: Int] = [:]
                var rightCounts: [Int: Int] = [:]
                var leftTotal = 0.0
                var rightTotal = 0.0

                for (cls, clsTotal) in leaf.classCounts {
                    let pLeft = perClass[cls]?.cdf(threshold) ?? 0.5
                    let lEst = Double(clsTotal) * pLeft
                    let rEst = Double(clsTotal) - lEst
                    leftTotal += lEst
                    rightTotal += rEst
                    leftCounts[cls] = Int(lEst.rounded())
                    rightCounts[cls] = Int(rEst.rounded())
                }
                guard leftTotal >= 1.0, rightTotal >= 1.0 else { continue }
                let total = leftTotal + rightTotal
                let weightedChildImpurity =
                    (leftTotal / total) * impurity(counts: leftCounts) +
                    (rightTotal / total) * impurity(counts: rightCounts)
                let gain = parentImpurity - weightedChildImpurity
                if gain > featBestGain {
                    featBestGain = gain
                    featBestThreshold = threshold
                    featLeft = leftCounts
                    featRight = rightCounts
                }
            }

            if featBestGain > bestGain {
                secondBestGain = bestGain
                bestGain = featBestGain
                bestFeature = f
                bestThreshold = featBestThreshold
                bestLeftCounts = featLeft
                bestRightCounts = featRight
            } else if featBestGain > secondBestGain {
                secondBestGain = featBestGain
            }
        }

        guard bestFeature >= 0, bestGain > 0.0 else { return }

        let rangeR: Double = criterion.rawValue == "entropy" ? log2(Double(max(2, classes.count))) : 1.0
        let epsilon = ((rangeR * rangeR * log(1.0 / delta)) / (2.0 * Double(max(1, leaf.totalSamples)))).squareRoot()
        let margin = secondBestGain.isFinite ? (bestGain - secondBestGain) : bestGain
        let shouldSplit = (margin > epsilon) || (epsilon < tieThreshold && bestGain > 0.0)
        guard shouldSplit else { return }

        let leftMajor = bestLeftCounts.isEmpty ? nodes[nodeIndex].majorityClass : Self.majorityLabel(in: bestLeftCounts)
        let rightMajor = bestRightCounts.isEmpty ? nodes[nodeIndex].majorityClass : Self.majorityLabel(in: bestRightCounts)

        let leftLeafIdx = leaves.count
        let rightLeafIdx = leaves.count + 1
        let childDepth = leaf.depth + 1
        leaves.append(LeafState(depth: childDepth, featureStats: Array(repeating: [:], count: featureCount)))
        leaves.append(LeafState(depth: childDepth, featureStats: Array(repeating: [:], count: featureCount)))

        let leftNodeIdx = nodes.count
        let rightNodeIdx = nodes.count + 1
        nodes.append(TreeNodeRecord(
            isLeaf: true,
            featureIndex: -1,
            threshold: 0.0,
            leftChild: -1,
            rightChild: -1,
            leafIndex: leftLeafIdx,
            majorityClass: leftMajor,
            totalSamples: 0,
            impurityGain: 0.0
        ))
        nodes.append(TreeNodeRecord(
            isLeaf: true,
            featureIndex: -1,
            threshold: 0.0,
            leftChild: -1,
            rightChild: -1,
            leafIndex: rightLeafIdx,
            majorityClass: rightMajor,
            totalSamples: 0,
            impurityGain: 0.0
        ))

        nodes[nodeIndex].isLeaf = false
        nodes[nodeIndex].featureIndex = bestFeature
        nodes[nodeIndex].threshold = bestThreshold
        nodes[nodeIndex].leftChild = leftNodeIdx
        nodes[nodeIndex].rightChild = rightNodeIdx
        nodes[nodeIndex].impurityGain = bestGain
    }

    private func impurity(counts: [Int: Int]) -> Double {
        let total = Double(counts.values.reduce(0, +))
        guard total > 0.0 else { return 0.0 }
        if criterion.rawValue == "entropy" {
            var ent = 0.0
            for c in counts.values where c > 0 {
                let p = Double(c) / total
                ent -= p * log2(p)
            }
            return ent
        } else {
            var sumSq = 0.0
            for c in counts.values where c > 0 {
                let p = Double(c) / total
                sumSq += p * p
            }
            return max(0.0, 1.0 - sumSq)
        }
    }

    private static func majorityLabel(in counts: [Int: Int]) -> Int {
        guard let best = counts.max(by: { lhs, rhs in
            lhs.value == rhs.value ? lhs.key > rhs.key : lhs.value < rhs.value
        }) else {
            return 0
        }
        return best.key
    }

    package func encodeEnvelopeData() throws -> Data {
        let envelope = OnlineModelStateEnvelope(
            modelKind: Self.modelKind,
            featureCount: featureCount,
            observationCount: observationCount,
            payload: PersistedPayload(
                delta: delta,
                tieThreshold: tieThreshold,
                gracePeriod: gracePeriod,
                maxDepth: maxDepth,
                maxNodes: maxNodes,
                criterion: criterion,
                splitCandidates: splitCandidates,
                classes: classes,
                flatNodes: exportFlatTree(),
                leafIndices: nodes.map(\.leafIndex),
                leaves: leaves
            )
        )
        return try OnlineModelStateEnvelope.encodeData(envelope)
    }

    package static func decodeEnvelopeData(_ data: Data) throws -> HoeffdingTreeClassifier {
        let envelope = try OnlineModelStateEnvelope<PersistedPayload>.decodeData(
            data,
            expectedModelKind: Self.modelKind
        )
        return try HoeffdingTreeClassifier(validatedEnvelope: envelope)
    }

    /// Saves this tree's versioned state envelope atomically to `url`.
    ///
    /// - Parameter url: Destination file URL.
    /// - Throws: Encoding or I/O errors.
    public func save(to url: URL) async throws {
        let envelope = OnlineModelStateEnvelope(
            modelKind: Self.modelKind,
            featureCount: featureCount,
            observationCount: observationCount,
            payload: PersistedPayload(
                delta: delta,
                tieThreshold: tieThreshold,
                gracePeriod: gracePeriod,
                maxDepth: maxDepth,
                maxNodes: maxNodes,
                criterion: criterion,
                splitCandidates: splitCandidates,
                classes: classes,
                flatNodes: exportFlatTree(),
                leafIndices: nodes.map(\.leafIndex),
                leaves: leaves
            )
        )
        try OnlineModelStateEnvelope.save(envelope, to: url)
    }

    /// Loads and validates a ``HoeffdingTreeClassifier`` from `url`.
    ///
    /// Validates tree topology via ``validateFlatTree(_:numFeatures:integerLeaves:context:)``
    /// to reject cyclic, out-of-bounds, or non-finite checkpoints.
    ///
    /// - Parameter url: Source file URL written by ``save(to:)``.
    /// - Returns: Validated classifier ready to predict and continue learning.
    /// - Throws: ``SwiftMLError/unsupportedFormat(_:)`` or ``SwiftMLError/invalidParameter(_:)``.
    public static func load(from url: URL) async throws -> HoeffdingTreeClassifier {
        let envelope = try OnlineModelStateEnvelope<PersistedPayload>.load(
            from: url,
            expectedModelKind: Self.modelKind
        )
        return try HoeffdingTreeClassifier(validatedEnvelope: envelope)
    }
}
