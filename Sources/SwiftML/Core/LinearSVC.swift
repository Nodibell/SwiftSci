import Foundation
#if canImport(MLX)
import MLX
#endif
import SwiftPreprocessing

/// Linear Support Vector Classifier (LinearSVC) with L2 regularization and Hinge / Squared Hinge Loss.
/// Runs on the CPU everywhere, and on the GPU through MLX where MLX is linked.
///
/// `LinearSVC` is a binary classifier. `fit` treats every target greater than `0.5` as the positive class and
/// every other target as negative, `predict` returns `0` or `1`, and `predictProbability` returns `[P(0), P(1)]`.
/// Multiclass targets are accepted without an error but are collapsed to two classes; use
/// ``LinearSVCOneVsRest`` or ``OneVsRestClassifier`` for more than two classes.
public actor LinearSVC: ClassifierEstimator {
    #if canImport(MLX)
    /// The learned weights as an MLX column vector, for MLX callers.
    public private(set) var weights: MLXArray?
    /// The learned bias as an MLX array, for MLX callers.
    public private(set) var bias: MLXArray?
    #endif
    
    /// Regularization parameter C (inverse regularization strength).
    public let C: Double
    /// The requested execution device.
    public let requestedDevice: ExecutionDevice
    /// The resolved execution device.
    public private(set) var resolvedDevice: ExecutionDevice?
    
    private var cpuWeights: [Double]?
    private var cpuBias: Double?
    
    /// Creates a new LinearSVC classifier instance.
    /// - Parameters:
    ///   - C: Regularization parameter (default: 1.0).
    ///   - device: The execution device (.auto, .gpu, or .cpu).
    public init(C: Double = 1.0, device: ExecutionDevice = .auto) {
        self.C = max(1e-5, C)
        self.requestedDevice = device
    }
    
    /// Creates a restored LinearSVC instance with weights and bias.
    public init(C: Double = 1.0, weights: [Double], bias: Double, device: ExecutionDevice = .auto) {
        self.C = max(1e-5, C)
        self.requestedDevice = device
        self.cpuWeights = weights
        self.cpuBias = bias
    }
    
    /// Returns trained weights and bias.
    /// - Returns: Named tuple containing learned feature weights and model intercept bias.
    public func getWeightsAndBias() -> (weights: [Double]?, bias: Double?) {
        return (cpuWeights, cpuBias)
    }
    
    /// Fits the LinearSVC classifier (ClassifierEstimator protocol).
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    ///   - targets: 1D array of ground-truth target values of length `N`.
    /// - Throws: `SwiftMLError` if feature-target dimensions mismatch, inputs are empty, or optimization fails.
    public func fit(features: [[Double]], targets: [Double]) async throws {
        try await fit(features: features, targets: targets, learningRate: 0.1, epochs: 800)
    }
    
    /// Fits the LinearSVC model with custom learning rate and epochs.
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    ///   - targets: 1D array of ground-truth target values of length `N`.
    ///   - lr: Learning rate step size scaling factor for optimization updates.
    ///   - epochs: Total number of optimization training epochs.
    /// - Throws: `SwiftMLError` if feature-target dimensions mismatch, inputs are empty, targets have more than two
    ///   distinct values (use ``OneVsRestClassifier`` for multiclass), or optimization fails.
    public func fit(
        features: [[Double]],
        targets: [Double],
        learningRate lr: Float = 0.1,
        epochs: Int = 800
    ) async throws {
        guard lr.isFinite && lr > 0 else {
            throw SwiftMLError.invalidParameter("LinearSVC learningRate must be finite and > 0, got \(lr)")
        }
        guard !features.isEmpty else {
            throw SwiftMLError.emptyInput
        }
        guard features.count == targets.count else {
            throw SwiftMLError.invalidInput("Features count (\(features.count)) != targets count (\(targets.count))")
        }
        guard targets.allSatisfy(\.isFinite) else {
            throw SwiftMLError.invalidInput("LinearSVC targets must be finite")
        }
        let classCount = Set(targets).count
        guard classCount <= 2 else {
            throw SwiftMLError.invalidInput(
                "LinearSVC is binary: targets must have at most two distinct values, got \(classCount). "
                + "For more than two classes use OneVsRestClassifier.")
        }
        
        let numFeatures = features[0].count
        guard numFeatures > 0 else {
            throw SwiftMLError.invalidInput("Feature dimension must be > 0")
        }
        for row in features {
            guard row.count == numFeatures else {
                throw SwiftMLError.dimensionMismatch(expected: numFeatures, got: row.count)
            }
            guard row.allSatisfy(\.isFinite) else {
                throw SwiftMLError.invalidInput("LinearSVC features must be finite")
            }
        }
        try Task.checkCancellation()
        
        let router = HardwareRouter.shared
        let deviceToUse = await router.resolveDevice(
            for: "LinearSVC",
            sampleCount: features.count,
            featureCount: numFeatures,
            requestedDevice: requestedDevice
        )
        var effectiveDevice = deviceToUse
        
        #if canImport(MLX)
        // Float32 cannot represent features above ~3.4e38: such inputs train on the CPU in Double precision (R5-ML-9).
        let fitsFloat32 = features.allSatisfy { row in row.allSatisfy { abs($0) <= Double(Float.greatestFiniteMagnitude) } }
        if deviceToUse == .gpu && fitsFloat32 {
            let flatDouble = features.flatMap { $0 }
            let reg = 1.0 / (C * Double(features.count))
            // Same curvature-bounded step as the CPU path so unscaled features do not diverge on the GPU either.
            let curvature = 2 * Self.largestGramEigenvalue(flatDouble, rows: features.count, columns: numFeatures) + reg
            let baseLr = Double(lr) * curvature >= 2 ? 1 / curvature : Double(lr)
            let flatX = flatDouble.map { Float($0) }
            let X = MLXArray(flatX).reshaped([features.count, numFeatures])
            
            // Map 0/1 targets to -1/+1 for SVM Hinge loss
            let svmTargets = targets.map { $0 > 0.5 ? Float(1.0) : Float(-1.0) }
            let y = MLXArray(svmTargets).reshaped([targets.count, 1])
            
            try fitGPU(X: X, y: y, learningRate: Float(baseLr), epochs: epochs)
        } else {
            effectiveDevice = .cpu
            try fitCPU(features: features, targets: targets, learningRate: Double(lr), epochs: epochs)
        }
        #else
        effectiveDevice = .cpu
        try fitCPU(features: features, targets: targets, learningRate: Double(lr), epochs: epochs)
        #endif
        // Commit the resolved device only after training succeeded (R5-ML-5).
        self.resolvedDevice = effectiveDevice
    }
    
    // MARK: - GPU Backend (MLX Metal)
    #if canImport(MLX)

    private func fitGPU(
        X: MLXArray,
        y: MLXArray,
        learningRate lr: Float,
        epochs: Int
    ) throws {
        let shape = X.shape
        let numSamples = shape[0]
        let numFeatures = shape[1]
        
        var w = MLXArray.zeros([numFeatures, 1])
        var b = MLXArray.zeros([1])
        
        let regWeight = Float(1.0 / (C * Double(numSamples)))
        
        func lossFn(params: [MLXArray]) -> [MLXArray] {
            let w = params[0]
            let b = params[1]
            let margin = 1.0 - y * (matmul(X, w) + b)
            let hingeLoss = mean(maximum(margin, 0.0) * maximum(margin, 0.0))
            let l2Loss = 0.5 * regWeight * sum(w * w)
            return [hingeLoss + l2Loss]
        }
        
        let gradFn = valueAndGrad(lossFn, argumentNumbers: [0, 1])
        
        for epoch in 0..<max(0, epochs) {
            try Task.checkCancellation()
            let currentLr = lr / (1 + 0.001 * Float(epoch + 1))
            let (_, grads) = gradFn([w, b])
            w = w - currentLr * grads[0]
            b = b - currentLr * grads[1]
            // Evaluate periodically so the lazy graph does not grow across all epochs.
            if epoch % 50 == 49 { eval(w, b) }
        }
        
        eval(w, b)
        let wArray = w.asArray(Float.self)
        let bArray = b.asArray(Float.self)
        
        if wArray.contains(where: { $0.isNaN || $0.isInfinite }) ||
           bArray.contains(where: { $0.isNaN || $0.isInfinite }) {
            throw SwiftMLError.trainingFailed("Gradient descent diverged in LinearSVC. Try a lower learning rate.")
        }
        
        self.weights = w
        self.bias = b
        self.cpuWeights = wArray.map { Double($0) }
        self.cpuBias = Double(b.item(Float.self))
    }
    #endif
    
    // MARK: - CPU Backend

    /// Upper estimate of the largest eigenvalue of `[X 1]ᵀ[X 1] / n` (the bias column included) by power iteration,
    /// padded by 10 % because power iteration approaches the eigenvalue from below.
    static func largestGramEigenvalue(_ flatX: [Double], rows: Int, columns: Int) -> Double {
        guard rows > 0 else { return 0 }
        let width = columns + 1
        var v = [Double](repeating: 1 / Double(width).squareRoot(), count: width)
        var estimate = 0.0
        for _ in 0..<64 {
            var next = [Double](repeating: 0, count: width)
            for i in 0..<rows {
                var dot = v[columns]
                for j in 0..<columns { dot += flatX[i * columns + j] * v[j] }
                for j in 0..<columns { next[j] += dot * flatX[i * columns + j] }
                next[columns] += dot
            }
            let norm = next.reduce(0) { $0 + $1 * $1 }.squareRoot()
            guard norm > 0, norm.isFinite else { return norm.isFinite ? 0 : .infinity }
            estimate = norm / Double(rows)
            v = next.map { $0 / norm }
        }
        return estimate * 1.1
    }
    
    private func fitCPU(
        features: [[Double]],
        targets: [Double],
        learningRate lr: Double,
        epochs: Int
    ) throws {
        let numSamples = features.count
        let numFeatures = features[0].count

        var flatX = [Double](repeating: 0.0, count: numSamples * numFeatures)
        for i in 0..<numSamples {
            let row = features[i]
            guard row.count == numFeatures else {
                throw SwiftMLError.dimensionMismatch(expected: numFeatures, got: row.count)
            }
            for j in 0..<numFeatures {
                flatX[i * numFeatures + j] = row[j]
            }
        }
        let yArr: [Double] = targets.map { $0 > 0.5 ? 1.0 : -1.0 }

        var w = [Double](repeating: 0.0, count: numFeatures)
        var b = 0.0
        let reg = 1.0 / (C * Double(numSamples))
        // The squared hinge has curvature up to L = 2 λmax([X 1]ᵀ[X 1] / n) + reg. A step of 2/L or more makes
        // gradient descent diverge (unscaled features reached inf/NaN weights), so such a step falls back to 1/L.
        // Steps that were already stable are unchanged.
        let curvature = 2 * Self.largestGramEigenvalue(flatX, rows: numSamples, columns: numFeatures) + reg
        let baseLr = lr * curvature >= 2 ? 1 / curvature : lr

        try flatX.withUnsafeBufferPointer { xBuf in
            let xPtr = xBuf.baseAddress!
            for epoch in 0..<max(0, epochs) {
                try Task.checkCancellation()
                let currentLr = baseLr / (1.0 + 0.001 * Double(epoch + 1))
                var gradW = [Double](repeating: 0.0, count: numFeatures)
                var gradB = 0.0

                for i in 0..<numSamples {
                    let y_i = yArr[i]
                    let rowOffset = i * numFeatures
                    var margin = b
                    for j in 0..<numFeatures {
                        margin += w[j] * xPtr[rowOffset + j]
                    }

                    let lossVal = 1.0 - y_i * margin
                    if lossVal > 0.0 {
                        let factor = -2.0 * lossVal * y_i / Double(numSamples)
                        for j in 0..<numFeatures {
                            gradW[j] += factor * xPtr[rowOffset + j]
                        }
                        gradB += factor
                    }
                }

                var maxGrad = abs(gradB)
                for j in 0..<numFeatures {
                    gradW[j] += reg * w[j]
                    maxGrad = max(maxGrad, abs(gradW[j]))
                    w[j] -= currentLr * gradW[j]
                }
                b -= currentLr * gradB
                if maxGrad < 1e-5 { break }
            }
        }

        guard w.allSatisfy(\.isFinite), b.isFinite else {
            throw SwiftMLError.trainingFailed("Gradient descent diverged in LinearSVC. Try a lower learning rate.")
        }
        self.cpuWeights = w
        self.cpuBias = b
        #if canImport(MLX)
        self.weights = MLXArray(w.map { Float($0) }).reshaped([numFeatures, 1])
        self.bias = MLXArray([Float(b)])
        #endif
    }
    
    /// Predicts binary class labels (0 or 1) for feature matrix.
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    /// - Throws: `SwiftMLError` if feature-target dimensions mismatch, inputs are empty, or optimization fails.
    /// - Returns: Array of predicted discrete class labels for input observations.
    public func predict(features: [[Double]]) async throws -> [Int] {
        let decisionValues = try decisionFunction(features: features)
        return decisionValues.map { $0 >= 0.0 ? 1 : 0 }
    }
    
    /// Computes raw SVM decision function values (w^T x + b).
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    /// - Throws: `SwiftMLError` if feature-target dimensions mismatch, inputs are empty, or optimization fails.
    /// - Returns: Array of computed numeric values.
    public func decisionFunction(features: [[Double]]) throws -> [Double] {
        guard !features.isEmpty else { return [] }
        
        if resolvedDevice == .cpu || cpuWeights != nil, let w = cpuWeights, let b = cpuBias {
            let numFeatures = w.count
            return try features.map { row in
                guard row.count == numFeatures else {
                    throw SwiftMLError.dimensionMismatch(expected: numFeatures, got: row.count)
                }
                var score = b
                for j in 0..<numFeatures {
                    score += w[j] * row[j]
                }
                return score
            }
        }
        
        #if canImport(MLX)
        guard let w = weights, let b = bias else {
            throw SwiftMLError.modelNotFitted
        }
        
        let numFeatures = w.shape[0]
        for row in features {
            guard row.count == numFeatures else {
                throw SwiftMLError.dimensionMismatch(expected: numFeatures, got: row.count)
            }
        }
        let flatX = features.flatMap { $0.map { Float($0) } }
        let X = MLXArray(flatX).reshaped([features.count, numFeatures])
        let scores = matmul(X, w) + b
        eval(scores)
        return scores.asArray(Float.self).map { Double($0) }
        #else
        throw SwiftMLError.modelNotFitted
        #endif
    }
    
    /// Predicts probabilities using sigmoid calibration over decision values.
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    /// - Throws: `SwiftMLError` if feature-target dimensions mismatch, inputs are empty, or optimization fails.
    /// - Returns: Rows `[P(0), P(1)]` of shape `[N, 2]`, from a sigmoid of the decision value (not calibrated).
    public func predictProbability(features: [[Double]]) async throws -> [[Double]] {
        let scores = try decisionFunction(features: features)
        return scores.map { score in
            let prob1 = sigmoid(score)
            return [1.0 - prob1, prob1]
        }

    }
}
