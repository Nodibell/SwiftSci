import Foundation

// MARK: - GBDT Loss Functions

/// Loss functions available for Gradient Boosted Decision Tree optimization.
public struct GBDTLoss: Sendable, Equatable, Hashable, Codable {
    fileprivate enum Kind: String, Sendable, Equatable, Hashable, Codable {
        case squaredError
        case absoluteError
        case quantile
    }

    fileprivate let kind: Kind

    /// Quantile level in `(0, 1)` for ``quantile(alpha:)``, `nil` otherwise.
    public let alpha: Double?

    private init(kind: Kind, alpha: Double?) {
        self.kind = kind
        self.alpha = alpha
    }

    /// Squared error loss ($L_2$) for conditional mean regression.
    public static let squaredError = GBDTLoss(kind: .squaredError, alpha: nil)
    /// Absolute error loss ($L_1$) for conditional median regression.
    public static let absoluteError = GBDTLoss(kind: .absoluteError, alpha: nil)
    /// Pinball loss for conditional quantile regression at quantile $\alpha \in (0, 1)$.
    public static func quantile(alpha: Double) -> GBDTLoss {
        GBDTLoss(kind: .quantile, alpha: alpha)
    }

    private enum CodingKeys: String, CodingKey {
        case kind
        case alpha
    }

    private enum LegacyCodingKeys: String, CodingKey {
        case squaredError
        case absoluteError
        case quantile
    }

    private enum LegacyQuantileKeys: String, CodingKey {
        case alpha
    }

    /// Encodes the loss function configuration using `"kind"` and optional `"alpha"`.
    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(kind, forKey: .kind)
        try container.encodeIfPresent(alpha, forKey: .alpha)
    }

    /// Decodes a loss function from either the `"kind"`/`"alpha"` object format or the legacy 3.x synthesized enum JSON format.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        if container.contains(.kind) {
            let decodedKind = try container.decode(Kind.self, forKey: .kind)
            if decodedKind == .quantile {
                let decodedAlpha = try container.decode(Double.self, forKey: .alpha)
                self.kind = .quantile
                self.alpha = decodedAlpha
            } else {
                self.kind = decodedKind
                self.alpha = try container.decodeIfPresent(Double.self, forKey: .alpha)
            }
            return
        }

        let legacyContainer = try decoder.container(keyedBy: LegacyCodingKeys.self)
        if legacyContainer.contains(.squaredError) {
            _ = try legacyContainer.nestedContainer(keyedBy: LegacyQuantileKeys.self, forKey: .squaredError)
            self.kind = .squaredError
            self.alpha = nil
        } else if legacyContainer.contains(.absoluteError) {
            _ = try legacyContainer.nestedContainer(keyedBy: LegacyQuantileKeys.self, forKey: .absoluteError)
            self.kind = .absoluteError
            self.alpha = nil
        } else if legacyContainer.contains(.quantile) {
            let quantileContainer = try legacyContainer.nestedContainer(keyedBy: LegacyQuantileKeys.self, forKey: .quantile)
            let decodedAlpha = try quantileContainer.decode(Double.self, forKey: .alpha)
            self.kind = .quantile
            self.alpha = decodedAlpha
        } else {
            throw DecodingError.dataCorrupted(
                DecodingError.Context(
                    codingPath: decoder.codingPath,
                    debugDescription: "Invalid GBDTLoss representation"
                )
            )
        }
    }
}

// MARK: - Gradient Boosted Decision Trees (Regressor)

/// A native Swift GBDT Regressor using Flat Arrays (DOD).
/// Sequentially trains shallow regression trees on the residuals (pseudo-gradients) of the previous ensemble.
/// Supports mean squared error, absolute median error, and pinball quantile loss.
public actor GradientBoostedTreesRegressor: RegressorEstimator {
    /// The number of boosting estimators.
    public let nEstimators: Int
    /// The shrinkage learning rate.
    public let learningRate: Double
    /// The maximum tree depth.
    public let maxDepth: Int
    /// The minimum samples required to split an internal node.
    public let minSamplesSplit: Int
    /// The loss function utilized during boosting.
    public let loss: GBDTLoss
    
    // Forest stored as an array of flat tree node arrays (Data-Oriented Design)
    private var trees: [[FlatTreeNode]] = []
    private var initialPrediction: Double = 0.0
    private var numFeatures: Int = 0
    
    /// Creates a new instance.
    /// - Parameters:
    ///   - nEstimators: The number of boosting iterations.
    ///   - learningRate: The shrinkage parameter applied to each tree update.
    ///   - maxDepth: The maximum depth of individual regression trees.
    ///   - minSamplesSplit: The minimum number of samples to split a node.
    ///   - loss: The loss function to minimize (`.squaredError`, `.absoluteError`, or `.quantile(alpha:)`).
    /// - Throws: An error if hyperparameter values are invalid.
    public init(
        nEstimators: Int = 100,
        learningRate: Double = 0.1,
        maxDepth: Int = 3,
        minSamplesSplit: Int = 2,
        loss: GBDTLoss = .squaredError
    ) throws {
        guard nEstimators > 0 else { throw SwiftMLError.invalidParameter("nEstimators must be > 0") }
        guard learningRate > 0 && learningRate.isFinite else {
            throw SwiftMLError.invalidParameter("learningRate must be finite and > 0")
        }
        guard maxDepth > 0 else { throw SwiftMLError.invalidParameter("maxDepth must be > 0") }
        guard minSamplesSplit >= 2 else { throw SwiftMLError.invalidParameter("minSamplesSplit must be >= 2") }
        if loss.kind == .quantile {
            guard let alpha = loss.alpha, alpha > 0.0 && alpha < 1.0 && alpha.isFinite else {
                throw SwiftMLError.invalidParameter("quantile alpha must be finite and between 0 and 1 (exclusive)")
            }
        }
        self.nEstimators = nEstimators
        self.learningRate = learningRate
        self.maxDepth = maxDepth
        self.minSamplesSplit = minSamplesSplit
        self.loss = loss
    }

    /// Creates a new restored `GradientBoostedTreesRegressor` instance from trained state.
    /// - Parameters:
    ///   - nEstimators: The number of boosting iterations configured.
    ///   - learningRate: The shrinkage parameter applied to each tree update.
    ///   - maxDepth: The maximum depth of individual regression trees.
    ///   - minSamplesSplit: The minimum number of samples to split a node.
    ///   - loss: The loss function utilized during training.
    ///   - trees: The fitted ensemble of flat regression trees.
    ///   - initialPrediction: The base prediction offset before boosting updates.
    ///   - numFeatures: The number of input features observed during training.
    /// - Throws: `SwiftMLError` if hyperparameter values or state invariants are invalid.
    public init(
        nEstimators: Int,
        learningRate: Double,
        maxDepth: Int,
        minSamplesSplit: Int = 2,
        loss: GBDTLoss = .squaredError,
        trees: [[FlatTreeNode]],
        initialPrediction: Double,
        numFeatures: Int
    ) throws {
        guard nEstimators > 0 else { throw SwiftMLError.invalidParameter("nEstimators must be > 0") }
        guard learningRate > 0 && learningRate.isFinite else {
            throw SwiftMLError.invalidParameter("learningRate must be finite and > 0")
        }
        guard maxDepth > 0 else { throw SwiftMLError.invalidParameter("maxDepth must be > 0") }
        guard minSamplesSplit >= 2 else { throw SwiftMLError.invalidParameter("minSamplesSplit must be >= 2") }
        if loss.kind == .quantile {
            guard let alpha = loss.alpha, alpha > 0.0 && alpha < 1.0 && alpha.isFinite else {
                throw SwiftMLError.invalidParameter("quantile alpha must be finite and between 0 and 1 (exclusive)")
            }
        }
        guard initialPrediction.isFinite else {
            throw SwiftMLError.containsNaN
        }
        guard numFeatures >= 0 else {
            throw SwiftMLError.invalidParameter("numFeatures must be >= 0")
        }
        self.nEstimators = nEstimators
        self.learningRate = learningRate
        self.maxDepth = maxDepth
        self.minSamplesSplit = minSamplesSplit
        self.loss = loss
        self.trees = trees
        self.initialPrediction = initialPrediction
        self.numFeatures = numFeatures
    }

    /// Returns the fitted model state for serialization.
    /// - Returns: A `GradientBoostedTreesModelState` snapshot containing hyperparameters, base prediction, and trees.
    public func getModelState() -> GradientBoostedTreesModelState {
        return GradientBoostedTreesModelState(
            nEstimators: nEstimators,
            learningRate: learningRate,
            maxDepth: maxDepth,
            minSamplesSplit: minSamplesSplit,
            loss: loss,
            trees: trees,
            initialPrediction: initialPrediction,
            numFeatures: numFeatures
        )
    }

    /// Returns the fitted decision trees in the ensemble.
    /// - Returns: An array of flat tree node arrays.
    public func getEnsembleTrees() -> [[FlatTreeNode]] {
        return trees
    }
    
    /// Returns the base prediction offset before boosting updates.
    /// - Returns: The initial base prediction value.
    public func getInitialPrediction() -> Double {
        return initialPrediction
    }
    
    /// Returns the number of features the model was fitted with.
    /// - Returns: An integer representing feature dimensionality.
    public func getNumFeatures() -> Int {
        return numFeatures
    }
    
    /// Fits the GBDT model on the provided features and targets.
    /// - Parameters:
    ///   - features: 2D feature matrix of shape `[N, P]`.
    ///   - targets: 1D continuous target values.
    /// - Throws: `SwiftMLError` if inputs are invalid or dimension mismatch occurs.
    public func fit(features: [[Double]], targets: [Double]) async throws {
        try await fit(features: features, targets: targets, validationFeatures: nil, validationTargets: nil, earlyStopping: nil)
    }

    /// Fits the GBDT model with optional validation monitoring and early stopping.
    ///
    /// - Parameters:
    ///   - features: 2D feature matrix of shape `[N, P]`.
    ///   - targets: 1D target continuous values.
    ///   - validationFeatures: Optional validation features matrix.
    ///   - validationTargets: Optional validation targets array.
    ///   - earlyStopping: Optional `EarlyStopping` callback.
    /// - Throws: `SwiftMLError` if inputs are invalid.
    ///
    /// ## Thread Safety
    /// Thread-safe via actor isolation.
    public func fit(
        features: [[Double]],
        targets: [Double],
        validationFeatures: [[Double]]? = nil,
        validationTargets: [Double]? = nil,
        earlyStopping: EarlyStopping? = nil
    ) async throws {
        guard !features.isEmpty, !targets.isEmpty else { throw SwiftMLError.emptyInput }
        guard !features[0].isEmpty else { throw SwiftMLError.emptyInput }
        guard features.count == targets.count else {
            throw SwiftMLError.dimensionMismatch(expected: features.count, got: targets.count)
        }
        let p = features[0].count
        for row in features {
            guard row.count == p else {
                throw SwiftMLError.dimensionMismatch(expected: p, got: row.count)
            }
            guard row.allSatisfy(\.isFinite) else {
                throw SwiftMLError.containsNaN
            }
        }
        guard targets.allSatisfy(\.isFinite) else {
            throw SwiftMLError.containsNaN
        }

        if (validationFeatures != nil && validationTargets == nil) || (validationFeatures == nil && validationTargets != nil) {
            throw SwiftMLError.invalidParameter("Both validationFeatures and validationTargets must be provided together")
        }

        if let valX = validationFeatures, let valY = validationTargets {
            guard !valX.isEmpty, !valY.isEmpty else { throw SwiftMLError.emptyInput }
            guard valX.count == valY.count else {
                throw SwiftMLError.dimensionMismatch(expected: valX.count, got: valY.count)
            }
            for row in valX {
                guard row.count == p else {
                    throw SwiftMLError.dimensionMismatch(expected: p, got: row.count)
                }
                guard row.allSatisfy(\.isFinite) else {
                    throw SwiftMLError.containsNaN
                }
            }
            guard valY.allSatisfy(\.isFinite) else {
                throw SwiftMLError.containsNaN
            }
        }
        
        let n = features.count
        let newInitialPrediction: Double
        switch loss.kind {
        case .squaredError:
            newInitialPrediction = targets.mean()
        case .absoluteError:
            let sorted = targets.sorted()
            newInitialPrediction = GradientBoostedTreesRegressor.computeQuantile(sorted: sorted, alpha: 0.5)
        case .quantile:
            let sorted = targets.sorted()
            newInitialPrediction = GradientBoostedTreesRegressor.computeQuantile(sorted: sorted, alpha: loss.alpha!)
        }
        
        var currentPredictions = [Double](repeating: newInitialPrediction, count: n)
        var trainedTrees = [[FlatTreeNode]]()
        trainedTrees.reserveCapacity(nEstimators)
        
        let presorted = createPresortedIndices(X: features)
        var es = earlyStopping
        var bestTrees: [[FlatTreeNode]]? = nil
        var valPredictions: [Double] = (validationFeatures != nil) ? [Double](repeating: newInitialPrediction, count: validationFeatures!.count) : []
        
        for treeIdx in 0..<nEstimators {
            let rawResiduals = zip(targets, currentPredictions).map { $0 - $1 }
            let pseudoResiduals: [Double]

            switch loss.kind {
            case .squaredError:
                pseudoResiduals = rawResiduals
            case .absoluteError:
                pseudoResiduals = rawResiduals.map { $0 >= 0 ? 1.0 : -1.0 }
            case .quantile:
                let alpha = loss.alpha!
                pseudoResiduals = rawResiduals.map { $0 >= 0 ? alpha : (alpha - 1.0) }
            }
            
            var nodes = [FlatTreeNode]()
            _ = GradientBoostedTreesRegressor.buildTree(
                X: features,
                y: pseudoResiduals,
                indices: Array(0..<n),
                presortedIndices: presorted,
                depth: 0,
                maxDepth: maxDepth,
                minSamplesSplit: minSamplesSplit,
                nodes: &nodes
            )

            switch loss.kind {
            case .squaredError:
                break
            case .absoluteError:
                GradientBoostedTreesRegressor.updateLeafQuantileValues(
                    nodes: &nodes,
                    features: features,
                    residuals: rawResiduals,
                    alpha: 0.5
                )
            case .quantile:
                GradientBoostedTreesRegressor.updateLeafQuantileValues(
                    nodes: &nodes,
                    features: features,
                    residuals: rawResiduals,
                    alpha: loss.alpha!
                )
            }

            trainedTrees.append(nodes)
            
            let lr = learningRate
            for i in 0..<n {
                let treePred = GradientBoostedTreesRegressor.predictSample(features[i], nodes: nodes)
                currentPredictions[i] += lr * treePred
            }

            if var tracker = es, let valX = validationFeatures, let valY = validationTargets, !valX.isEmpty {
                var valLoss = 0.0
                for vi in 0..<valX.count {
                    valPredictions[vi] += lr * GradientBoostedTreesRegressor.predictSample(valX[vi], nodes: nodes)
                    let diff = valY[vi] - valPredictions[vi]
                    switch loss.kind {
                    case .squaredError:
                        valLoss += diff * diff
                    case .absoluteError:
                        valLoss += abs(diff)
                    case .quantile:
                        let alpha = loss.alpha!
                        valLoss += diff >= 0 ? alpha * diff : (alpha - 1.0) * diff
                    }
                }
                valLoss /= Double(valX.count)
                let (shouldStop, isBest) = tracker.step(currentScore: valLoss, epoch: treeIdx)
                if isBest {
                    bestTrees = trainedTrees
                }
                es = tracker
                if shouldStop {
                    if tracker.restoreBestWeights, let best = bestTrees {
                        trainedTrees = best
                    }
                    break
                }
            }
        }
        
        // Commit all fitted state atomically only after training completes successfully.
        self.numFeatures = p
        self.initialPrediction = newInitialPrediction
        self.trees = trainedTrees
    }
    
    /// Returns predictions for the given feature matrix.
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    /// - Throws: `SwiftMLError` if feature-target dimensions mismatch, inputs are empty, or optimization fails.
    /// - Returns: Array of predicted continuous targets for input observations.
    public func predict(features: [[Double]]) async throws -> [Double] {
        guard !trees.isEmpty else { throw SwiftMLError.notFitted }
        guard !features.isEmpty else { return [] }
        for row in features {
            guard row.count == numFeatures else {
                throw SwiftMLError.dimensionMismatch(expected: numFeatures, got: row.count)
            }
            guard row.allSatisfy(\.isFinite) else {
                throw SwiftMLError.containsNaN
            }
        }
        
        let lr = learningRate
        let base = initialPrediction
        let count = features.count
        
        if count >= 1000 {
            var results = [Double](repeating: base, count: count)
            let localTrees = trees
            results.withUnsafeMutableBufferPointer { buf in
                guard let basePtr = buf.baseAddress else { return }
                // SAFETY: concurrentPerform workers write only to disjoint index i before returning.
                struct UnsafeSendablePtr: @unchecked Sendable {
                    let ptr: UnsafeMutablePointer<Double>
                }
                let sendablePtr = UnsafeSendablePtr(ptr: basePtr)
                DispatchQueue.concurrentPerform(iterations: count) { i in
                    let sample = features[i]
                    var pred = base
                    for treeNodes in localTrees {
                        pred += lr * GradientBoostedTreesRegressor.predictSample(sample, nodes: treeNodes)
                    }
                    sendablePtr.ptr[i] = pred
                }
            }
            return results
        } else {
            return features.map { sample in
                var pred = base
                for treeNodes in trees {
                    pred += lr * GradientBoostedTreesRegressor.predictSample(sample, nodes: treeNodes)
                }
                return pred
            }
        }
    }
    
    // MARK: Private Helpers

    private static func computeQuantile(sorted: [Double], alpha: Double) -> Double {
        guard !sorted.isEmpty else { return 0.0 }
        if sorted.count == 1 { return sorted[0] }
        let index = Double(sorted.count - 1) * alpha
        let lo = Int(index.rounded(.down))
        let hi = min(lo + 1, sorted.count - 1)
        let frac = index - Double(lo)
        return (1.0 - frac) * sorted[lo] + frac * sorted[hi]
    }
    
    private static func updateLeafQuantileValues(
        nodes: inout [FlatTreeNode],
        features: [[Double]],
        residuals: [Double],
        alpha: Double
    ) {
        guard !nodes.isEmpty else { return }
        var leafResiduals: [Int: [Double]] = [:]
        for (i, x) in features.enumerated() {
            var curr = 0
            while !nodes[curr].isLeaf {
                let node = nodes[curr]
                if x[node.featureIndex] <= node.threshold {
                    curr = node.leftChild
                } else {
                    curr = node.rightChild
                }
            }
            leafResiduals[curr, default: []].append(residuals[i])
        }

        for (leafIdx, resList) in leafResiduals {
            guard !resList.isEmpty else { continue }
            let sorted = resList.sorted()
            let qVal = computeQuantile(sorted: sorted, alpha: alpha)
            let old = nodes[leafIdx]
            nodes[leafIdx] = FlatTreeNode(
                featureIndex: old.featureIndex,
                threshold: old.threshold,
                leftChild: old.leftChild,
                rightChild: old.rightChild,
                value: qVal,
                isLeaf: true,
                impurityGain: old.impurityGain,
                classDistribution: old.classDistribution,
                cover: old.cover
            )
        }
    }

    private static func buildTree(
        X: [[Double]],
        y: [Double],
        indices: [Int],
        presortedIndices: [[Int]],
        depth: Int,
        maxDepth: Int,
        minSamplesSplit: Int,
        nodes: inout [FlatTreeNode]
    ) -> Int {
        let values = indices.map { (idx: Int) -> Double in y[idx] }
        let mean = values.mean()
        let cover = Double(indices.count)
        
        if depth >= maxDepth || indices.count < minSamplesSplit {
            let leaf = FlatTreeNode(featureIndex: -1, threshold: 0, leftChild: -1, rightChild: -1, value: mean, isLeaf: true, cover: cover)
            nodes.append(leaf)
            return nodes.count - 1
        }
        
        guard let split = bestSplit(X: X, y: y, indices: indices, presortedIndices: presortedIndices, criterion: .mse, maxFeatures: nil) else {
            let leaf = FlatTreeNode(featureIndex: -1, threshold: 0, leftChild: -1, rightChild: -1, value: mean, isLeaf: true, cover: cover)
            nodes.append(leaf)
            return nodes.count - 1
        }
        
        let currentIndex = nodes.count
        nodes.append(FlatTreeNode(featureIndex: -1, threshold: 0, leftChild: -1, rightChild: -1, value: 0, isLeaf: false))
        
        let left = buildTree(X: X, y: y, indices: split.leftIndices, presortedIndices: presortedIndices, depth: depth + 1,
                             maxDepth: maxDepth, minSamplesSplit: minSamplesSplit, nodes: &nodes)
        let right = buildTree(X: X, y: y, indices: split.rightIndices, presortedIndices: presortedIndices, depth: depth + 1,
                              maxDepth: maxDepth, minSamplesSplit: minSamplesSplit, nodes: &nodes)
        
        nodes[currentIndex] = FlatTreeNode(featureIndex: split.featureIndex, threshold: split.threshold, leftChild: left, rightChild: right, value: mean, isLeaf: false, cover: cover)
        return currentIndex
    }
    
    private static func predictSample(_ x: [Double], nodes: [FlatTreeNode]) -> Double {
        guard !nodes.isEmpty else { return 0 }
        var curr = 0
        while !nodes[curr].isLeaf {
            let node = nodes[curr]
            if x[node.featureIndex] <= node.threshold {
                curr = node.leftChild
            } else {
                curr = node.rightChild
            }
        }
        return nodes[curr].value
    }
}
