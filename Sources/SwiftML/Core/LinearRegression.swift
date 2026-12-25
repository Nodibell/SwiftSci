import Foundation
import Accelerate
#if canImport(MLX)
import MLX
#endif
import SwiftPreprocessing

private protocol RegressionFeatures {
    var count: Int { get }
    var width: Int { get }
    subscript(_ row: Int, _ column: Int) -> Double { get }
}

private struct RegressionRows: RegressionFeatures {
    let values: [[Double]]
    var count: Int { values.count }
    var width: Int { values.first?.count ?? 0 }
    subscript(_ row: Int, _ column: Int) -> Double { values[row][column] }
}

private struct RegressionColumns: RegressionFeatures {
    let batch: PreparedNumericBatch
    var count: Int { batch.rowCount }
    var width: Int { batch.columnCount }
    subscript(_ row: Int, _ column: Int) -> Double { batch.columns[column].values[row] }
}

private struct OLSAccumulator {
    private(set) var high: Double
    private(set) var low = 0.0
    var value: Double { high + low }

    init(_ value: Double = 0) { high = value }

    mutating func add(_ value: Double) {
        let sum = high + value
        let recovered = sum - high
        let error = (high - (sum - recovered)) + (value - recovered) + low
        high = sum + error
        low = error - (high - sum)
    }

    mutating func addProduct(_ left: Double, _ right: Double) {
        let product = left * right
        add(product)
        add((-product).addingProduct(left, right))
    }
}

/// Solver type used by LinearRegression.
public enum LinearRegressionSolver: String, Sendable, Codable {
    case analyticalOLS = "analytical_ols"
    case gradientDescent = "gradient_descent"
}

/// Ordinary least squares linear regression.
///
/// Every fit first solves the problem exactly with LAPACK (`dgels`) in Double precision, whichever device was
/// requested, because the closed-form solution is both faster and more accurate than iterating. Gradient descent is
/// used only when that is impossible (fewer rows than columns plus one, or a failed solve): on the GPU when the
/// resolved device is `.gpu` and MLX is linked, otherwise on the CPU. ``resolvedDevice`` and ``solverUsed`` report
/// what ran.
public actor LinearRegression: RegressorEstimator {
    #if canImport(MLX)
    /// The learned weights as an MLX column vector, for MLX callers.
    public private(set) var weights: MLXArray?
    /// The learned bias as an MLX array, for MLX callers.
    public private(set) var bias: MLXArray?
    #endif
    
    /// The requested device.
    public let requestedDevice: ExecutionDevice
    /// The resolved device.
    public private(set) var resolvedDevice: ExecutionDevice?
    
    /// The solver used to fit the model.
    public private(set) var solverUsed: LinearRegressionSolver?
    /// Reason for falling back from analytical OLS to gradient descent, if applicable.
    public private(set) var fallbackReason: String?

    private var cpuWeights: [Double]?
    private var cpuBias: Double?
    private var preparedFeatureNames: [String]?
    
    /// Creates a new instance.
    /// - Parameters:
    ///   - device: The device.
    public init(device: ExecutionDevice = .auto) {
        self.requestedDevice = device
    }

    /// Creates a new instance.
    /// - Parameters:
    ///   - weights: The weights.
    ///   - bias: The bias.
    ///   - device: The device.
    public init(weights: [Double], bias: Double, device: ExecutionDevice = .auto) {
        self.requestedDevice = device
        self.cpuWeights = weights
        self.cpuBias = bias
        #if canImport(MLX)
        // Supplied Double parameters need no training workload for automatic routing.
        self.resolvedDevice = (device == .auto || device == .cpu) ? .cpu : .gpu
        self.weights = MLXArray(weights.map { Float($0) }).reshaped([weights.count, 1])
        self.bias = MLXArray([Float(bias)])
        #else
        self.resolvedDevice = .cpu
        #endif
    }

    /// Get weights and bias.
    /// - Returns: A `(weights: [Double]?, bias: Double?)` result.
    public func getWeightsAndBias() -> (weights: [Double]?, bias: Double?) {
        return (cpuWeights, cpuBias)
    }
    
    /// Fits the regressor model on the provided features and targets (RegressorEstimator protocol).
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    ///   - targets: 1D array of ground-truth target values of length `N`.
    /// - Throws: `SwiftMLError` if feature-target dimensions mismatch, inputs are empty, or optimization fails.
    public func fit(features: [[Double]], targets: [Double]) async throws {
        try await fit(features: features, targets: targets, learningRate: 0.01, epochs: 1000)
    }
    
    /// Fits the linear regression model to the features X and target values y (Sendable interface).
    ///
    /// Zero-feature rows (`[[], []]`) are supported as an intercept-only model whose bias matches the target mean.
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    ///   - targets: 1D array of ground-truth target values of length `N`.
    ///   - lr: Learning rate step size scaling factor for optimization updates.
    ///   - epochs: Total number of optimization training epochs.
    /// - Throws: `SwiftMLError` if feature-target dimensions mismatch, inputs are empty, or optimization fails.
    public func fit(
        features: [[Double]],
        targets: [Double],
        learningRate lr: Float = 0.01,
        epochs: Int = 1000
    ) async throws {
        guard !features.isEmpty, !targets.isEmpty else { throw SwiftMLError.emptyInput }
        let width = features[0].count
        guard features.count == targets.count,
              features.allSatisfy({ $0.count == width }) else {
            throw SwiftMLError.invalidParameter("Invalid regression shape")
        }
        guard lr.isFinite, lr > 0 else {
            throw SwiftMLError.invalidParameter("Learning rate must be finite and positive")
        }
        guard epochs > 0 else {
            throw SwiftMLError.invalidParameter("Epochs must be positive")
        }
        for row in features {
            for val in row {
                if val.isNaN { throw SwiftMLError.containsNaN }
                if val.isInfinite { throw SwiftMLError.containsInfinity }
            }
        }
        for t in targets {
            if t.isNaN { throw SwiftMLError.containsNaN }
            if t.isInfinite { throw SwiftMLError.containsInfinity }
        }
        try await fitValidated(features: RegressionRows(values: features), targets: targets, learningRate: lr, epochs: epochs)
        preparedFeatureNames = nil
    }

    /// Fits compact columns without constructing nested rows. CPU refinement and fallback
    /// use the same numerical implementation as the row-array interface.
    ///
    /// Unlike the row-array interface (which allows 0-feature intercept-only rows `[[], []]`),
    /// prepared batches require at least one named feature column and throw ``SwiftMLError/emptyInput``
    /// when `columnCount == 0`.
    public func fit(features: PreparedNumericBatch, targets: [Double]) async throws {
        guard features.rowCount > 0, features.columnCount > 0 else { throw SwiftMLError.emptyInput }
        try features.requireFinite()
        guard Set(features.columnNames).count == features.columnCount,
              features.rowCount == targets.count, targets.allSatisfy(\.isFinite) else {
            throw SwiftMLError.invalidParameter("Prepared regression requires unique names and aligned finite targets")
        }
        try await fitValidated(features: RegressionColumns(batch: features), targets: targets, learningRate: 0.01, epochs: 1000)
        preparedFeatureNames = features.columnNames
    }

    private func fitValidated<F: RegressionFeatures>(features: F, targets: [Double], learningRate: Float, epochs: Int) async throws {
        guard learningRate.isFinite, learningRate > 0 else {
            throw SwiftMLError.invalidParameter("Learning rate must be finite and positive")
        }
        guard epochs > 0 else {
            throw SwiftMLError.invalidParameter("Epochs must be positive")
        }
        let numSamples = features.count, numFeatures = features.width
        guard numSamples <= Int32.max, numFeatures < Int32.max,
              !numSamples.multipliedReportingOverflow(by: numFeatures + 1).overflow else {
            throw SwiftMLError.resourceLimitExceeded(resource: .backendWorkspace, detail: "Regression dimensions exceed the LAPACK solver limits")
        }
        let device = await HardwareRouter.shared.resolveDevice(for: "LinearRegression", sampleCount: numSamples,
            featureCount: numFeatures, requestedDevice: requestedDevice)
        // Audit A-085: the exact solution first, on every device. Gradient descent on the GPU stopped short of it.
        let previousDevice = resolvedDevice
        let previousFallbackReason = fallbackReason
        let analyticalFailure: String
        do {
            try fitCPUAnalytical(features: features, targets: targets)
            resolvedDevice = .cpu
            return
        } catch {
            analyticalFailure = "\(error)"
        }
        // Device and fallback diagnostics are committed only after the fallback training succeeds (R5-ML-5).
        do {
            fallbackReason = analyticalFailure
            resolvedDevice = device
            #if canImport(MLX)
            switch device {
            case .cpu:
                try fitCPUGradientDescent(features: features, targets: targets, learningRate: Double(learningRate), epochs: epochs)
            case .gpu, .ane, .auto:
                try Device.withDefaultDevice(.gpu) {
                    if numFeatures == 0 {
                        let X = MLXArray([Float]()).reshaped([numSamples, 0])
                        let y = MLXArray(targets.map { Float($0) })
                        try fitGPU(X: X, y: y, learningRate: learningRate, epochs: epochs)
                        return
                    }
                    try ScopedGPURead.withMatrix(rows:numSamples,columns:numFeatures,value: { features[$0,$1] }) { X in
                        let y = MLXArray(targets.map { Float($0) })
                        try fitGPU(X: X, y: y, learningRate: learningRate, epochs: epochs)
                    }
                }
            }
            #else
            resolvedDevice = .cpu
            try fitCPUGradientDescent(features: features, targets: targets, learningRate: Double(learningRate), epochs: epochs)
            #endif
        } catch {
            resolvedDevice = previousDevice
            fallbackReason = previousFallbackReason
            throw error
        }
    }

    // MARK: - CPU Backend (LAPACK OLS & Fallback GD)

    /// Analytical OLS linear regression solver using LAPACK dgels_.
    private func fitCPUAnalytical<F: RegressionFeatures>(features: F, targets: [Double]) throws {
        let numSamples = features.count
        let numFeatures = features.width
        let cols = numFeatures + 1
        let rows = numSamples

        guard rows >= cols else {
            throw SwiftMLError.trainingFailed("OLS requires numSamples >= numFeatures + 1.")
        }

        var trans = Int8(78) // 'N'
        var r = Int32(rows)
        var c = Int32(cols)
        var nrhs = Int32(1)
        var ldb = Int32(max(rows, cols))
        var info = Int32(0)

        // Column-major matrix A (features + 1.0 bias column)
        var AColMajor = [Double](repeating: 0.0, count: rows * cols)
        for row in 0..<rows {
            for col in 0..<numFeatures {
                AColMajor[col * rows + row] = features[row,col]
            }
            AColMajor[numFeatures * rows + row] = 1.0
        }

        var bVec = [Double](repeating: 0.0, count: Int(ldb))
        for i in 0..<rows {
            bVec[i] = targets[i]
        }

        var lwork = Int32(-1)
        var workQuery = [Double](repeating: 0.0, count: 1)
        var lda = r
        dgels_(&trans, &r, &c, &nrhs, &AColMajor, &lda, &bVec, &ldb, &workQuery, &lwork, &info)

        guard info == 0 else {
            throw SwiftMLError.trainingFailed("LAPACK dgels_ workspace query failed.")
        }

        lwork = Int32(workQuery[0])
        var work = [Double](repeating: 0.0, count: Int(lwork))
        dgels_(&trans, &r, &c, &nrhs, &AColMajor, &lda, &bVec, &ldb, &work, &lwork, &info)

        guard info == 0 else {
            throw SwiftMLError.trainingFailed("LAPACK dgels_ solve failed with info = \(info)")
        }

        var solution = Array(bVec.prefix(cols))
        let columnScales = (0..<cols).map { column in
            column == numFeatures ? 1.0 : (0..<rows).reduce(0.0) { max($0, abs(features[$1,column])) }
        }
        func gradient(at parameters: [Double]) -> [Double] {
            var sums = Array(repeating: OLSAccumulator(), count: cols)
            for row in 0..<rows {
                var residual = OLSAccumulator(targets[row])
                for column in 0..<numFeatures {
                    residual.addProduct(-features[row,column], parameters[column])
                }
                residual.add(-parameters[numFeatures])
                for column in 0..<cols {
                    let value = column == numFeatures ? 1.0 : features[row,column]
                    sums[column].addProduct(value, residual.high)
                    sums[column].addProduct(value, residual.low)
                }
            }
            return sums.map { $0.value }
        }
        func gradientNorm(_ values: [Double]) -> Double {
            zip(values, columnScales).reduce(0.0) {
                max($0, abs($1.0) / max($1.1, Double.leastNormalMagnitude))
            }
        }

        // Refine least-squares stationarity using R from dgels, without forming AᵀA.
        // Product roundoff must survive the residual and gradient sums when noise is large.
        var residualGradient = gradient(at: solution)
        for _ in 0..<3 {
            guard residualGradient.allSatisfy(\.isFinite), gradientNorm(residualGradient) > 0 else { break }
            var correction = residualGradient
            for i in 0..<cols {
                var sum = OLSAccumulator(correction[i])
                for j in 0..<i { sum.addProduct(-AColMajor[i * rows + j], correction[j]) }
                correction[i] = sum.value / AColMajor[i * rows + i]
            }
            for i in (0..<cols).reversed() {
                var sum = OLSAccumulator(correction[i])
                for j in (i + 1)..<cols { sum.addProduct(-AColMajor[j * rows + i], correction[j]) }
                correction[i] = sum.value / AColMajor[i * rows + i]
            }
            let candidate = zip(solution, correction).map(+)
            guard candidate.allSatisfy(\.isFinite), candidate != solution else { break }
            let candidateGradient = gradient(at: candidate)
            guard candidateGradient.allSatisfy(\.isFinite),
                  gradientNorm(candidateGradient) < gradientNorm(residualGradient) else { break }
            solution = candidate
            residualGradient = candidateGradient
        }
        let w = Array(solution.prefix(numFeatures))
        let b = solution[numFeatures]

        if b.isNaN || b.isInfinite || w.contains(where: { $0.isNaN || $0.isInfinite }) {
            throw SwiftMLError.trainingFailed("OLS solution contains NaN or Infinity.")
        }

        self.cpuWeights = w
        self.cpuBias = b
        #if canImport(MLX)
        // Sync to MLXArray variables for public API compatibility
        self.weights = MLXArray(w.map { Float($0) }).reshaped([numFeatures, 1])
        self.bias = MLXArray([Float(b)])
        #endif
        self.solverUsed = .analyticalOLS
        self.fallbackReason = nil
    }

    /// Explicit Gradient Descent CPU backend.
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    ///   - targets: 1D array of ground-truth target values of length `N`.
    ///   - lr: Learning rate step size scaling factor for optimization updates.
    ///   - epochs: Total number of optimization training epochs.
    /// - Throws: `SwiftMLError` if feature-target dimensions mismatch, inputs are empty, or optimization fails.
    public func fitCPUGradientDescent(features: [[Double]], targets: [Double], learningRate lr: Double = 0.01, epochs: Int = 1000) throws {
        guard !features.isEmpty, !targets.isEmpty else { throw SwiftMLError.emptyInput }
        let width = features[0].count
        guard features.count == targets.count,
              features.allSatisfy({ $0.count == width }) else {
            throw SwiftMLError.invalidParameter("Invalid regression shape")
        }
        guard lr.isFinite, lr > 0 else {
            throw SwiftMLError.invalidParameter("Learning rate must be finite and positive")
        }
        guard epochs > 0 else {
            throw SwiftMLError.invalidParameter("Epochs must be positive")
        }
        for row in features {
            for val in row {
                if val.isNaN { throw SwiftMLError.containsNaN }
                if val.isInfinite { throw SwiftMLError.containsInfinity }
            }
        }
        for t in targets {
            if t.isNaN { throw SwiftMLError.containsNaN }
            if t.isInfinite { throw SwiftMLError.containsInfinity }
        }
        try fitCPUGradientDescent(features: RegressionRows(values: features), targets: targets, learningRate: lr, epochs: epochs)
        preparedFeatureNames = nil
    }

    private func fitCPUGradientDescent<F: RegressionFeatures>(features: F, targets: [Double], learningRate lr: Double, epochs: Int) throws {
        guard lr.isFinite, lr > 0 else {
            throw SwiftMLError.invalidParameter("Learning rate must be finite and positive")
        }
        guard epochs > 0 else {
            throw SwiftMLError.invalidParameter("Epochs must be positive")
        }
        let numSamples = features.count
        let numFeatures = features.width
        
        var w = [Double](repeating: 0.0, count: numFeatures)
        var b = 0.0
        
        for _ in 0..<epochs {
            try Task.checkCancellation()
            var predictions = [Double](repeating: 0.0, count: numSamples)
            for i in 0..<numSamples {
                var sum = 0.0
                for j in 0..<numFeatures {
                    sum += features[i,j] * w[j]
                }
                predictions[i] = sum + b
            }
            
            var gradW = [Double](repeating: 0.0, count: numFeatures)
            var gradB = 0.0
            
            for i in 0..<numSamples {
                let diff = predictions[i] - targets[i]
                gradB += diff
                for j in 0..<numFeatures {
                    gradW[j] += diff * features[i,j]
                }
            }
            
            let factor = 2.0 / Double(numSamples)
            gradB *= factor
            for j in 0..<numFeatures {
                gradW[j] *= factor
            }
            
            // Check for NaN or Inf to early terminate
            if gradB.isNaN || gradB.isInfinite || gradW.contains(where: { $0.isNaN || $0.isInfinite }) {
                throw SwiftMLError.trainingFailed("Gradient descent diverged: weights or bias contains NaN or Infinity. Try a lower learning rate.")
            }
            
            // Weights updates
            for j in 0..<numFeatures {
                w[j] -= lr * gradW[j]
            }
            b -= lr * gradB
        }
        
        guard b.isFinite, w.allSatisfy(\.isFinite) else {
            throw SwiftMLError.trainingFailed("Gradient descent diverged: weights or bias overflowed to NaN or Infinity. Try a lower learning rate.")
        }
        
        self.cpuWeights = w
        self.cpuBias = b
        #if canImport(MLX)
        // Sync to MLXArray variables for public API compatibility
        self.weights = MLXArray(w.map { Float($0) }).reshaped([numFeatures, 1])
        self.bias = MLXArray([Float(b)])
        #endif
        self.solverUsed = .gradientDescent
    }
    
    // MARK: - GPU Backend (MLX)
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
        
        let yShape = y.shape
        let yReshaped: MLXArray
        if yShape.count == 1 {
            yReshaped = y.reshaped([numSamples, 1])
        } else {
            yReshaped = y
        }
        
        var w = MLXArray.zeros([numFeatures, 1])
        var b = MLXArray.zeros([1])
        
        func lossFn(params: [MLXArray]) -> [MLXArray] {
            let w = params[0]
            let b = params[1]
            let predictions = matmul(X, w) + b
            return [Losses.meanSquaredError(predictions: predictions, targets: yReshaped)]
        }
        
        let gradFn = valueAndGrad(lossFn, argumentNumbers: [0, 1])
        
        for _ in 0..<epochs {
            try Task.checkCancellation()
            let (_, grads) = gradFn([w, b])
            w = w - lr * grads[0]
            b = b - lr * grads[1]
            
            eval(w, b)
            
            let wArray = w.asArray(Float.self)
            let bArray = b.asArray(Float.self)
            if wArray.contains(where: { $0.isNaN || $0.isInfinite }) ||
               bArray.contains(where: { $0.isNaN || $0.isInfinite }) {
                throw SwiftMLError.trainingFailed("Gradient descent diverged: weights or bias contains NaN or Infinity. Try a lower learning rate.")
            }
        }
        
        self.weights = w
        self.bias = b
        
        // Sync to CPU variables
        self.cpuWeights = w.asArray(Float.self).map { Double($0) }
        self.cpuBias = Double(b.item(Float.self))
        self.solverUsed = .gradientDescent
    }
    #endif
    
    /// Predicts target values for the given features matrix (Sendable interface).
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    /// - Throws: `SwiftMLError` if feature-target dimensions mismatch, inputs are empty, or optimization fails.
    /// - Returns: Array of predicted continuous targets for input observations.
    public func predict(features: [[Double]]) throws -> [Double] {
        guard !features.isEmpty else { return [] }
        let width = features[0].count
        guard features.allSatisfy({ $0.count == width }) else {
            throw SwiftMLError.invalidParameter("Invalid prediction shape")
        }
        return try predictValidated(features: RegressionRows(values: features))
    }

    /// Predicts directly from compact columns, preserving the existing arithmetic order.
    public func predict(features: PreparedNumericBatch) async throws -> [Double] {
        if let preparedFeatureNames, preparedFeatureNames != features.columnNames {
            throw SwiftMLError.invalidParameter("Prediction feature names or order differ from training")
        }
        try features.requireFinite()
        guard features.rowCount > 0 else { return [] }
        #if canImport(MLX)
        if resolvedDevice == .gpu && features.columnCount > 0 {
            guard let weights = cpuWeights, cpuBias != nil else { throw SwiftMLError.modelNotFitted }
            guard features.columnCount == weights.count else {
                throw SwiftMLError.dimensionMismatch(expected: weights.count, got: features.columnCount)
            }
            return try ScopedGPURead.withMatrix(batch: features) { input in
                try predict(X: input).asArray(Float.self).map { Double($0) }
            }
        }
        #endif
        return try predictValidated(features: RegressionColumns(batch: features))
    }

    private func predictValidated<F: RegressionFeatures>(features: F) throws -> [Double] {
        guard let w = cpuWeights, let b = cpuBias else { throw SwiftMLError.modelNotFitted }
        guard features.width == w.count else { throw SwiftMLError.dimensionMismatch(expected: w.count, got: features.width) }
        #if canImport(MLX)
        if resolvedDevice != .cpu {
            if features.width == 0 {
                return try predict(X: MLXArray([Float]()).reshaped([features.count, 0])).asArray(Float.self).map { Double($0) }
            }
            return try ScopedGPURead.withMatrix(rows:features.count,columns:features.width,value: { features[$0,$1] }) { X in
                try predict(X: X).asArray(Float.self).map { Double($0) }
            }
        }
        #endif
        return (0..<features.count).map { row in
            var sum = 0.0
            for j in w.indices { sum += features[row,j] * w[j] }
            return sum + b
        }
    }

    #if canImport(MLX)

    /// Predicts targets for the given feature matrix X (MLX interface).
    /// - Parameters:
    ///   - X: 2D MLXArray or matrix representing input feature observations.
    /// - Throws: `SwiftMLError` if feature-target dimensions mismatch, inputs are empty, or optimization fails.
    /// - Returns: Hardware-accelerated `MLXArray` tensor output.
    public func predict(X: MLXArray) throws -> MLXArray {
        guard let weights = self.weights, let bias = self.bias else {
            throw SwiftMLError.modelNotFitted
        }
        guard X.size > 0 else { throw SwiftMLError.emptyInput }
        
        let shape = X.shape
        guard shape.count == 2 else {
            throw SwiftMLError.dimensionMismatch(expected: 2, got: shape.count)
        }
        
        let numFeatures = weights.shape[0]
        guard shape[1] == numFeatures else {
            throw SwiftMLError.dimensionMismatch(expected: numFeatures, got: shape[1])
        }
        
        return matmul(X, weights) + bias
    }
    #endif
    
    /// Returns the learned weights as a standard Sendable Double array.
    /// - Returns: Array of learned model parameters, or `nil` if the estimator is not yet fitted.
    public func getWeights() -> [Double]? {
        cpuWeights
    }
    
    /// Returns the learned bias as a standard Sendable Double array.
    /// - Returns: Computed scalar value, or `nil` if the model or parameter is uninitialized.
    public func getBias() -> Double? {
        cpuBias
    }
}
