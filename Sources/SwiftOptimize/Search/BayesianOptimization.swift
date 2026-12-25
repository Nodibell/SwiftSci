import Foundation

// MARK: - AcquisitionFunction

/// Acquisition function used by Bayesian optimization to rank unevaluated candidate hyperparameters.
public struct AcquisitionFunction: Sendable, Equatable, Hashable, CustomStringConvertible {
    internal enum Kind: Sendable, Equatable, Hashable {
        case expectedImprovement(xi: Double)
        case upperConfidenceBound(kappa: Double)
    }

    internal let kind: Kind

    /// Stable string identifier for the acquisition function kind.
    public var rawValue: String {
        switch kind {
        case .expectedImprovement:
            return "expectedImprovement"
        case .upperConfidenceBound:
            return "upperConfidenceBound"
        }
    }

    /// Human-readable representation of the acquisition function and its exploration parameter.
    public var description: String {
        switch kind {
        case .expectedImprovement(let xi):
            return "expectedImprovement(xi: \(xi))"
        case .upperConfidenceBound(let kappa):
            return "upperConfidenceBound(kappa: \(kappa))"
        }
    }

    internal init(kind: Kind) {
        self.kind = kind
    }

    /// Expected Improvement acquisition function with default exploration margin `xi = 0.01`.
    public static let expectedImprovement = AcquisitionFunction.expectedImprovement(xi: 0.01)

    /// Expected Improvement acquisition function with explicit exploration margin `xi`.
    /// - Parameter xi: Non-negative exploration margin encouraging sampling above the incumbent (default: `0.01`).
    /// - Returns: Configured Expected Improvement ``AcquisitionFunction``.
    public static func expectedImprovement(xi: Double = 0.01) -> AcquisitionFunction {
        AcquisitionFunction(kind: .expectedImprovement(xi: xi))
    }

    /// Upper Confidence Bound acquisition function with default exploration weight `kappa = 2.0`.
    public static let upperConfidenceBound = AcquisitionFunction.upperConfidenceBound(kappa: 2.0)

    /// Upper Confidence Bound acquisition function with explicit exploration weight `kappa`.
    /// - Parameter kappa: Non-negative weight scaling posterior standard deviation (default: `2.0`).
    /// - Returns: Configured Upper Confidence Bound ``AcquisitionFunction``.
    public static func upperConfidenceBound(kappa: Double = 2.0) -> AcquisitionFunction {
        AcquisitionFunction(kind: .upperConfidenceBound(kappa: kappa))
    }

    /// Validates that the acquisition exploration hyperparameter is finite and non-negative.
    internal func validate() throws {
        switch kind {
        case .expectedImprovement(let xi):
            guard xi.isFinite, xi >= 0.0 else {
                throw ValidationError.invalidParameter(
                    "AcquisitionFunction.expectedImprovement xi must be finite and >= 0, got \(xi)."
                )
            }
        case .upperConfidenceBound(let kappa):
            guard kappa.isFinite, kappa >= 0.0 else {
                throw ValidationError.invalidParameter(
                    "AcquisitionFunction.upperConfidenceBound kappa must be finite and >= 0, got \(kappa)."
                )
            }
        }
    }

    /// Evaluates the acquisition utility for a GP posterior prediction `(mean, std)` given `bestObserved`.
    internal func score(mean: Double, std: Double, bestObserved: Double) -> Double {
        switch kind {
        case .expectedImprovement(let xi):
            guard std > 1e-12 else { return 0.0 }
            let improvement = mean - bestObserved - xi
            let z = improvement / std
            let pdf = Self.standardNormalPDF(z)
            let cdf = Self.standardNormalCDF(z)
            return max(0.0, improvement * cdf + std * pdf)
        case .upperConfidenceBound(let kappa):
            return mean + kappa * max(0.0, std)
        }
    }

    /// Standard normal probability density function `phi(z)`.
    internal static func standardNormalPDF(_ z: Double) -> Double {
        exp(-0.5 * z * z) / sqrt(2.0 * .pi)
    }

    /// Standard normal cumulative distribution function `Phi(z)` computed via `erfc`.
    internal static func standardNormalCDF(_ z: Double) -> Double {
        0.5 * erfc(-z / sqrt(2.0))
    }
}

// MARK: - UnitCubeEncoder

/// Maps ``ParameterPoint`` values in a ``ParameterSpace`` onto `[0, 1]^d` feature vectors.
internal struct UnitCubeEncoder: Sendable {
    let space: ParameterSpace
    let encodedDimension: Int

    init(space: ParameterSpace) {
        self.space = space
        var dim = 0
        for entry in space.dimensions {
            switch entry.dimension {
            case .int, .double, .logDouble:
                dim += 1
            case .categorical(let values):
                dim += values.count
            }
        }
        self.encodedDimension = dim
    }

    func encode(_ point: ParameterPoint) -> [Double] {
        var vector: [Double] = []
        vector.reserveCapacity(encodedDimension)
        for entry in space.dimensions {
            switch entry.dimension {
            case .int(let lower, let upper, _):
                if lower == upper {
                    vector.append(0.5)
                } else {
                    let raw = Double(point.int(entry.name) ?? lower)
                    let t = (raw - Double(lower)) / Double(upper - lower)
                    vector.append(min(1.0, max(0.0, t)))
                }
            case .double(let lower, let upper, _):
                if lower == upper {
                    vector.append(0.5)
                } else {
                    let raw = point.double(entry.name) ?? lower
                    let t = (raw - lower) / (upper - lower)
                    vector.append(min(1.0, max(0.0, t)))
                }
            case .logDouble(let lower, let upper, _):
                if lower == upper {
                    vector.append(0.5)
                } else {
                    let raw = max(lower, point.double(entry.name) ?? lower)
                    let t = (log(raw) - log(lower)) / (log(upper) - log(lower))
                    vector.append(min(1.0, max(0.0, t)))
                }
            case .categorical(let choices):
                let assigned = point[entry.name]
                for choice in choices {
                    vector.append(assigned == choice ? 1.0 : 0.0)
                }
            }
        }
        return vector
    }
}

// MARK: - GaussianProcessSurrogate

/// Matérn-5/2 Gaussian Process regression surrogate with Cholesky solve and automatic jitter escalation.
internal struct GaussianProcessSurrogate: Sendable {
    private static let jitterSchedule: [Double] = [1e-6, 1e-4, 1e-2, 1e-1]

    let lengthScale: Double
    let signalVariance: Double

    private var trainX: [[Double]] = []
    private var choleskyL: [[Double]] = []
    private var alpha: [Double] = []
    private var yMean: Double = 0.0
    private var yScale: Double = 1.0

    init(lengthScale: Double? = nil, signalVariance: Double = 1.0, dimension: Int = 1) {
        if let lengthScale, lengthScale > 0, lengthScale.isFinite {
            self.lengthScale = lengthScale
        } else {
            self.lengthScale = max(0.15, 0.25 * sqrt(Double(max(1, dimension))))
        }
        self.signalVariance = max(1e-6, signalVariance)
    }

    mutating func fit(observations x: [[Double]], targets y: [Double]) throws {
        guard !x.isEmpty, x.count == y.count else {
            throw ValidationError.invalidParameter("GP surrogate requires non-empty matched observations and targets.")
        }
        let dim = x[0].count
        guard x.allSatisfy({ $0.count == dim }) else {
            throw ValidationError.invalidParameter("GP surrogate observation dimensions must match.")
        }

        let n = x.count
        guard y.allSatisfy(\.isFinite) else {
            throw ValidationError.invalidParameter("GP surrogate targets must be finite.")
        }
        let maxAbs = y.reduce(0.0) { max($0, abs($1)) }
        let mean: Double
        let scale: Double
        let yNorm: [Double]
        if maxAbs > 0.0 {
            let yScaled = y.map { $0 / maxAbs }
            let meanScaled = yScaled.reduce(0.0, +) / Double(n)
            let varScaled = yScaled.reduce(0.0) { $0 + ($1 - meanScaled) * ($1 - meanScaled) } / Double(n)
            let stdScaled = sqrt(varScaled)
            let candidateMean = meanScaled * maxAbs
            let candidateScale = stdScaled * maxAbs
            mean = candidateMean.isFinite ? candidateMean : 0.0
            if stdScaled > 1e-12 && candidateScale.isFinite && candidateScale > 0.0 {
                scale = candidateScale
                yNorm = yScaled.map { ($0 - meanScaled) / stdScaled }
            } else {
                scale = 1.0
                yNorm = yScaled.map { ($0 - meanScaled) * maxAbs }
            }
        } else {
            mean = 0.0
            scale = 1.0
            yNorm = Array(repeating: 0.0, count: n)
        }
        guard yNorm.allSatisfy(\.isFinite) else {
            throw ValidationError.invalidParameter("GP surrogate target normalization produced non-finite values.")
        }

        var kernelMatrix = Array(repeating: Array(repeating: 0.0, count: n), count: n)
        for i in 0..<n {
            kernelMatrix[i][i] = signalVariance
            for j in 0..<i {
                let k = matern52(x[i], x[j])
                kernelMatrix[i][j] = k
                kernelMatrix[j][i] = k
            }
        }

        var decomposedL: [[Double]]?
        for jitter in Self.jitterSchedule {
            if let lMatrix = Self.choleskyDecompose(kernelMatrix, jitter: jitter) {
                decomposedL = lMatrix
                break
            }
        }
        guard let lowerL = decomposedL else {
            throw ValidationError.invalidParameter("GP surrogate Cholesky decomposition failed.")
        }

        let z = Self.forwardSubstitute(lower: lowerL, rhs: yNorm)
        let solvedAlpha = Self.backwardSubstituteTranspose(lower: lowerL, rhs: z)

        self.trainX = x
        self.choleskyL = lowerL
        self.alpha = solvedAlpha
        self.yMean = mean
        self.yScale = scale
    }

    func predict(point: [Double]) -> (mean: Double, std: Double) {
        guard !trainX.isEmpty else {
            return (mean: 0.0, std: sqrt(signalVariance))
        }
        let n = trainX.count
        var kStar = [Double](repeating: 0.0, count: n)
        var muNorm = 0.0
        for i in 0..<n {
            let k = matern52(trainX[i], point)
            kStar[i] = k
            muNorm += k * alpha[i]
        }

        let v = Self.forwardSubstitute(lower: choleskyL, rhs: kStar)
        let vSq = v.reduce(0.0) { $0 + $1 * $1 }
        let varNorm = max(0.0, signalVariance - vSq)
        return (
            mean: yMean + yScale * muNorm,
            std: yScale * sqrt(varNorm)
        )
    }

    private func matern52(_ a: [Double], _ b: [Double]) -> Double {
        var sqDist = 0.0
        for i in 0..<a.count {
            let d = a[i] - b[i]
            sqDist += d * d
        }
        if sqDist <= 0.0 {
            return signalVariance
        }
        let r = sqrt(sqDist) / lengthScale
        let sqrt5R = sqrt(5.0) * r
        return signalVariance * (1.0 + sqrt5R + (5.0 / 3.0) * r * r) * exp(-sqrt5R)
    }

    private static func choleskyDecompose(_ matrix: [[Double]], jitter: Double) -> [[Double]]? {
        let n = matrix.count
        var lower = Array(repeating: Array(repeating: 0.0, count: n), count: n)
        for i in 0..<n {
            for j in 0...i {
                var sum = matrix[i][j] + (i == j ? jitter : 0.0)
                for k in 0..<j {
                    sum -= lower[i][k] * lower[j][k]
                }
                if i == j {
                    guard sum > 0.0, sum.isFinite else { return nil }
                    lower[i][j] = sqrt(sum)
                } else {
                    lower[i][j] = sum / lower[j][j]
                }
            }
        }
        return lower
    }

    private static func forwardSubstitute(lower: [[Double]], rhs: [Double]) -> [Double] {
        let n = rhs.count
        var x = [Double](repeating: 0.0, count: n)
        for i in 0..<n {
            var sum = rhs[i]
            for k in 0..<i {
                sum -= lower[i][k] * x[k]
            }
            x[i] = sum / lower[i][i]
        }
        return x
    }

    private static func backwardSubstituteTranspose(lower: [[Double]], rhs: [Double]) -> [Double] {
        let n = rhs.count
        var x = [Double](repeating: 0.0, count: n)
        for i in stride(from: n - 1, through: 0, by: -1) {
            var sum = rhs[i]
            for k in (i + 1)..<n {
                sum -= lower[k][i] * x[k]
            }
            x[i] = sum / lower[i][i]
        }
        return x
    }
}

// MARK: - HyperparameterSearch + Bayesian Optimization

extension HyperparameterSearch {

    private static let bayesianCandidatePoolSize = 256

    /// Runs deterministic Gaussian Process Bayesian optimization over `space`.
    ///
    /// Performs `min(initialRandomTrials, effectiveMaxTrials)` deterministic warm-start trials, then
    /// iteratively fits a Matérn-5/2 Gaussian Process surrogate on standardized observations, scores a
    /// deterministic SplitMix64 candidate pool with `acquisition`, and evaluates the highest-utility point.
    ///
    /// - Parameters:
    ///   - space: Validated hyperparameter space.
    ///   - iterations: Total trial budget requested before applying `budget.maxTrials` (must be `>= 1`).
    ///   - initialRandomTrials: Number of deterministic warm-start random trials (must be `>= 1`, default: `5`).
    ///   - acquisition: Acquisition function ranking candidate points (default: `.expectedImprovement`).
    ///   - seed: 64-bit PRNG seed for deterministic warm-up and candidate pool sampling (default: `42`).
    ///   - budget: Trial, duration, concurrency, and thermal budget.
    ///   - evaluator: Async closure returning per-fold evaluation scores (higher is better) for a candidate point.
    /// - Returns: ``HyperparameterSearchResult`` sorted best-first with deterministic `trialIndex` tie-breaking.
    /// - Throws: ``ValidationError/invalidParameter(_:)`` for invalid spaces, counts, acquisition, budgets,
    ///   or empty/non-finite scores; `CancellationError` if cancelled before any trial completes; or errors thrown by `evaluator`.
    public static func bayesianSearch(
        space: ParameterSpace,
        iterations: Int = 20,
        initialRandomTrials: Int = 5,
        acquisition: AcquisitionFunction = .expectedImprovement,
        seed: UInt64 = 42,
        budget: SearchBudget = SearchBudget(),
        evaluator: @Sendable @escaping (ParameterPoint) async throws -> [Double]
    ) async throws -> HyperparameterSearchResult {
        try Task.checkCancellation()
        try space.validate()
        guard iterations >= 1 else {
            throw ValidationError.invalidParameter("iterations must be >= 1, got \(iterations).")
        }
        guard initialRandomTrials >= 1 else {
            throw ValidationError.invalidParameter("initialRandomTrials must be >= 1, got \(initialRandomTrials).")
        }
        try validateBudget(budget)
        try acquisition.validate()

        let clock = ContinuousClock()
        let startInstant = clock.now
        let deadline: ContinuousClock.Instant? = budget.maxDuration.map { startInstant.advanced(by: $0) }

        let effectiveMaxTrials = budget.maxTrials.map { min($0, iterations) } ?? iterations
        let warmupCount = min(initialRandomTrials, effectiveMaxTrials)
        let warmupPoints = try space.samplePoints(count: warmupCount, seed: seed)

        let warmupSummary = try await executeTrials(
            trialCount: warmupCount,
            totalRequested: warmupCount,
            budget: budget,
            indexOffset: 0,
            deadline: deadline
        ) { index in
            let point = warmupPoints[index]
            let scores = try await evaluator(point)
            return (foldScores: scores, payload: point)
        }

        var completed: [HyperparameterTrialResult] = warmupSummary.trials.map { item in
            HyperparameterTrialResult(
                trialIndex: item.trialIndex,
                point: item.payload,
                meanScore: item.meanScore,
                stdScore: item.stdScore,
                foldScores: item.foldScores,
                durationSeconds: item.durationSeconds
            )
        }

        let encoder = UnitCubeEncoder(space: space)
        var evaluatedSet: Set<ParameterPoint> = []
        var encodedX: [[Double]] = []
        var observedY: [Double] = []
        evaluatedSet.reserveCapacity(effectiveMaxTrials)
        encodedX.reserveCapacity(effectiveMaxTrials)
        observedY.reserveCapacity(effectiveMaxTrials)

        for trial in completed.sorted(by: { $0.trialIndex < $1.trialIndex }) {
            evaluatedSet.insert(trial.point)
            encodedX.append(encoder.encode(trial.point))
            observedY.append(trial.meanScore)
        }

        var sawCancellation = warmupSummary.terminationReason == .cancelled || Task.isCancelled
        var hitTimeLimit = warmupSummary.terminationReason == .timeLimitReached

        if !sawCancellation && !hitTimeLimit && completed.count < effectiveMaxTrials {
            var poolRng = SplitMix64(seed: seed ^ 0xA24B_AED4_963E_E407)
            var surrogate = GaussianProcessSurrogate(dimension: encoder.encodedDimension)

            for trialIndex in warmupCount..<effectiveMaxTrials {
                if Task.isCancelled {
                    sawCancellation = true
                    break
                }
                if let deadline, clock.now >= deadline {
                    hitTimeLimit = true
                    break
                }

                try surrogate.fit(observations: encodedX, targets: observedY)

                var pool: [ParameterPoint] = []
                pool.reserveCapacity(Self.bayesianCandidatePoolSize)
                for _ in 0..<Self.bayesianCandidatePoolSize {
                    pool.append(Self.sampleSinglePoint(from: space, using: &poolRng))
                }
                let unseen = pool.filter { !evaluatedSet.contains($0) }
                let candidates = unseen.isEmpty ? pool : unseen

                let bestObserved = observedY.max() ?? 0.0
                var chosenPoint = candidates[0]
                var bestAcq = -Double.infinity
                for candidate in candidates {
                    let encoded = encoder.encode(candidate)
                    let prediction = surrogate.predict(point: encoded)
                    let acqValue = acquisition.score(
                        mean: prediction.mean,
                        std: prediction.std,
                        bestObserved: bestObserved
                    )
                    if acqValue > bestAcq {
                        bestAcq = acqValue
                        chosenPoint = candidate
                    }
                }

                let trialStart = clock.now
                do {
                    let scores = try await evaluator(chosenPoint)
                    guard !scores.isEmpty else {
                        throw ValidationError.invalidParameter("Trial \(trialIndex) returned empty foldScores.")
                    }
                    guard scores.allSatisfy(\.isFinite) else {
                        throw ValidationError.invalidParameter("Trial \(trialIndex) returned non-finite fold score.")
                    }
                    let mean = scores.reduce(0.0, +) / Double(scores.count)
                    let variance = scores.reduce(0.0) { $0 + ($1 - mean) * ($1 - mean) } / Double(scores.count)
                    let duration = seconds(from: trialStart.duration(to: clock.now))
                    let result = HyperparameterTrialResult(
                        trialIndex: trialIndex,
                        point: chosenPoint,
                        meanScore: mean,
                        stdScore: sqrt(variance),
                        foldScores: scores,
                        durationSeconds: duration
                    )
                    completed.append(result)
                    evaluatedSet.insert(chosenPoint)
                    encodedX.append(encoder.encode(chosenPoint))
                    observedY.append(mean)
                } catch is CancellationError {
                    sawCancellation = true
                    break
                }

                if Task.isCancelled {
                    sawCancellation = true
                    break
                }
                if let deadline, clock.now >= deadline {
                    hitTimeLimit = true
                    break
                }
            }
        }

        if completed.isEmpty {
            if sawCancellation || Task.isCancelled {
                throw CancellationError()
            }
            throw ValidationError.invalidParameter("No hyperparameter trials completed.")
        }

        completed.sort { lhs, rhs in
            if lhs.meanScore != rhs.meanScore {
                return lhs.meanScore > rhs.meanScore
            }
            return lhs.trialIndex < rhs.trialIndex
        }

        let terminationReason: SearchTerminationReason
        if sawCancellation || Task.isCancelled {
            terminationReason = .cancelled
        } else if hitTimeLimit {
            terminationReason = .timeLimitReached
        } else if completed.count < iterations {
            terminationReason = .trialLimitReached
        } else {
            terminationReason = .completed
        }

        let totalElapsed = seconds(from: startInstant.duration(to: clock.now))
        return HyperparameterSearchResult(
            bestPoint: completed[0].point,
            bestScore: completed[0].meanScore,
            trials: completed,
            terminationReason: terminationReason,
            elapsedSeconds: totalElapsed
        )
    }

    private static func sampleSinglePoint(from space: ParameterSpace, using rng: inout SplitMix64) -> ParameterPoint {
        if space.dimensions.isEmpty {
            return ParameterPoint(values: [:])
        }
        var values: [String: ParameterValue] = [:]
        values.reserveCapacity(space.dimensions.count)
        for entry in space.dimensions {
            values[entry.name] = entry.dimension.sample(using: &rng)
        }
        return ParameterPoint(values: values)
    }
}
