import Foundation

/// Largest number of class labels accepted when restoring a persisted classifier.
internal let maxPersistedClassCount = 1 << 20

/// Validates a persisted flat tree so `predict` can never index out of bounds, loop forever, or trap on a cast.
///
/// Trees built by SwiftML append a split node before its children, so every child index is strictly greater than its
/// parent index; requiring that also rules out cycles.
/// - Parameters:
///   - nodes: The flat node array of one tree.
///   - numFeatures: Number of input features the model was fitted with (must be positive).
///   - integerLeaves: Whether leaf values are class labels that are later converted with `Int(_:)`.
///   - context: Model name used in error messages.
/// - Throws: `SwiftMLError.invalidParameter` when the structure is malformed.
internal func validateFlatTree(
    _ nodes: [FlatTreeNode],
    numFeatures: Int,
    integerLeaves: Bool = false,
    context: String
) throws {
    guard numFeatures > 0 else {
        throw SwiftMLError.invalidParameter("\(context): persisted numFeatures must be > 0, got \(numFeatures)")
    }
    guard !nodes.isEmpty else {
        throw SwiftMLError.invalidParameter("\(context): persisted tree has no nodes")
    }
    let count = nodes.count
    for (index, node) in nodes.enumerated() {
        guard node.value.isFinite else {
            throw SwiftMLError.invalidParameter("\(context): node \(index) has a non-finite value")
        }
        if node.isLeaf {
            if integerLeaves {
                guard node.value >= Double(Int.min), node.value < Double(Int.max) else {
                    throw SwiftMLError.invalidParameter("\(context): leaf \(index) class label \(node.value) is out of Int range")
                }
            }
            continue
        }
        guard (0..<numFeatures).contains(node.featureIndex) else {
            throw SwiftMLError.invalidParameter(
                "\(context): node \(index) feature index \(node.featureIndex) is outside 0..<\(numFeatures)")
        }
        guard node.threshold.isFinite else {
            throw SwiftMLError.invalidParameter("\(context): node \(index) has a non-finite threshold")
        }
        guard node.leftChild > index, node.leftChild < count, node.rightChild > index, node.rightChild < count else {
            throw SwiftMLError.invalidParameter(
                "\(context): node \(index) child indices (\(node.leftChild), \(node.rightChild)) must be in \(index + 1)..<\(count)")
        }
    }
}

/// Validates every tree of a persisted forest or boosted ensemble.
/// - Parameters:
///   - trees: Flat node arrays, one per tree (must be non-empty).
///   - numFeatures: Number of input features the model was fitted with.
///   - integerLeaves: Whether leaf values are class labels.
///   - context: Model name used in error messages.
/// - Throws: `SwiftMLError.invalidParameter` when any tree is malformed.
internal func validateFlatForest(
    _ trees: [[FlatTreeNode]],
    numFeatures: Int,
    integerLeaves: Bool = false,
    context: String
) throws {
    guard !trees.isEmpty else {
        throw SwiftMLError.invalidParameter("\(context): persisted ensemble has no trees")
    }
    for tree in trees {
        try validateFlatTree(tree, numFeatures: numFeatures, integerLeaves: integerLeaves, context: context)
    }
}

/// Validates the class labels and class count of a persisted classifier state.
/// - Parameters:
///   - classes: Persisted class labels, if any.
///   - numClasses: Persisted class count, if any.
///   - context: Model name used in error messages.
/// - Returns: The resolved class labels.
/// - Throws: `SwiftMLError.invalidParameter` when labels are non-finite, out of `Int` range, or the count is invalid.
internal func validatedPersistedClasses(classes: [Double]?, numClasses: Int?, context: String) throws -> [Double] {
    if let numClasses {
        guard numClasses >= 0, numClasses <= maxPersistedClassCount else {
            throw SwiftMLError.invalidParameter("\(context): persisted numClasses \(numClasses) is out of range")
        }
    }
    let resolved = classes ?? (0..<(numClasses ?? 0)).map(Double.init)
    guard resolved.count <= maxPersistedClassCount else {
        throw SwiftMLError.invalidParameter("\(context): persisted class count is too large")
    }
    guard resolved.allSatisfy({ $0.isFinite && $0 >= Double(Int.min) && $0 < Double(Int.max) }) else {
        throw SwiftMLError.invalidParameter("\(context): persisted class labels must be finite and within Int range")
    }
    return resolved
}

/// Whether a class label can be converted with `Int(_:)` without trapping.
/// - Parameter label: Class label stored as `Double`.
/// - Returns: `true` when the label is finite and within `Int` range.
internal func isIntRepresentableLabel(_ label: Double) -> Bool {
    label.isFinite && label >= Double(Int.min) && label < Double(Int.max)
}

/// Validates that every class label can be converted with `Int(_:)` without trapping.
/// - Parameters:
///   - labels: Training targets or persisted class labels.
///   - context: Model name used in error messages.
/// - Throws: `SwiftMLError.invalidInput` when a label is non-finite or outside `Int` range.
internal func requireIntRepresentableLabels(_ labels: [Double], context: String) throws {
    guard labels.allSatisfy(isIntRepresentableLabel) else {
        throw SwiftMLError.invalidInput("\(context): class labels must be finite and within Int range")
    }
}

/// Numerically stable softmax that never returns NaN probabilities.
///
/// `+infinity` logits share the probability mass equally (one-hot for a single overflow); NaN or all-`-infinity` logits
/// fall back to a uniform distribution.
/// - Parameter logits: Raw class scores.
/// - Returns: Probabilities that sum to 1.
internal func stableSoftmax(_ logits: [Double]) -> [Double] {
    guard !logits.isEmpty else { return [] }
    let uniform = [Double](repeating: 1.0 / Double(logits.count), count: logits.count)
    guard !logits.contains(where: \.isNaN), let maxLogit = logits.max(), maxLogit != -.infinity else { return uniform }
    if maxLogit == .infinity {
        let infiniteCount = Double(logits.filter { $0 == .infinity }.count)
        return logits.map { $0 == .infinity ? 1.0 / infiniteCount : 0.0 }
    }
    let exps = logits.map { exp($0 - maxLogit) }
    let sumExp = exps.reduce(0.0, +)
    guard sumExp.isFinite, sumExp > 0 else { return uniform }
    return exps.map { $0 / sumExp }
}

/// Validates the persisted weights and bias of a linear model.
/// - Parameters:
///   - weights: Coefficient vector (must be non-empty and finite).
///   - bias: Intercept (must be finite).
///   - context: Model name used in error messages.
/// - Throws: `SwiftMLError.invalidParameter` when weights or bias are invalid.
internal func validateLinearState(weights: [Double], bias: Double, context: String) throws {
    guard !weights.isEmpty, weights.allSatisfy(\.isFinite), bias.isFinite else {
        throw SwiftMLError.invalidParameter("\(context): persisted state must have non-empty finite weights and a finite bias")
    }
}
