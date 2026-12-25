import Foundation
import SwiftDataFrame
import SwiftStats


/// Growth trend type for Prophet-style decomposition.
public enum GrowthType: String, Sendable, Codable {
    case linear
    case logistic
}

/// Prophet-style Piecewise Linear & Logistic Trend Decomposition model.
public actor PiecewiseTrendDecomposition {
    /// Growth trend model variant (`.linear` or `.logistic`).
    public let growth: GrowthType
    /// Maximum number of automatic trend changepoints.
    public let nChangepoints: Int
    /// Carrying capacity upper bound for logistic growth.
    public let capacity: Double

    private var changepointIndices: [Int] = []
    private var baseGrowth: Double = 0.0
    private var baseOffset: Double = 0.0
    private var deltaSlopes: [Double] = []
    private var isFitted: Bool = false
    private var seriesLength: Int = 0

    private struct PersistedState: Codable, Sendable {
        let formatVersion: Int
        let growth: GrowthType
        let nChangepoints: Int
        let capacity: Double
        let changepointIndices: [Int]
        let baseGrowth: Double
        let baseOffset: Double
        let deltaSlopes: [Double]
        let seriesLength: Int
    }

    private init(persistedState state: PersistedState) throws {
        try ForecastPersistence.validateFormatVersion(state.formatVersion, modelName: "PiecewiseTrendDecomposition")
        guard state.nChangepoints >= 1,
              state.seriesLength >= 4,
              state.changepointIndices.count == state.deltaSlopes.count else {
            throw ForecastError.invalidParameter("PiecewiseTrendDecomposition persisted state has inconsistent dimensions.")
        }
        try ForecastValidation.ensureFinite(state.capacity)
        if state.growth == .logistic {
            guard state.capacity > 0.0 else {
                throw ForecastError.invalidParameter("PiecewiseTrendDecomposition persisted logistic capacity must be > 0, got \(state.capacity).")
            }
        }
        try ForecastValidation.ensureFinite(state.baseGrowth)
        try ForecastValidation.ensureFinite(state.baseOffset)
        try ForecastValidation.ensureFinite(state.deltaSlopes)

        self.growth = state.growth
        self.nChangepoints = state.nChangepoints
        self.capacity = state.capacity
        self.changepointIndices = state.changepointIndices
        self.baseGrowth = state.baseGrowth
        self.baseOffset = state.baseOffset
        self.deltaSlopes = state.deltaSlopes
        self.seriesLength = state.seriesLength
        self.isFitted = true
    }

    /// Initializes a Prophet-style piecewise trend decomposition model.
    /// - Parameters:
    ///   - growth: Growth curve specification (`.linear` or `.logistic`). Defaults to `.linear`.
    ///   - nChangepoints: Target number of automatic trend break points. Defaults to 5.
    ///   - capacity: Maximum ceiling capacity for logistic growth curves. Defaults to 1.0.
    public init(
        growth: GrowthType = .linear,
        nChangepoints: Int = 5,
        capacity: Double = 1.0
    ) {
        self.growth = growth
        self.nChangepoints = max(1, nChangepoints)
        self.capacity = capacity
    }

    /// Fits piecewise linear/logistic trend on the given time series.
    /// - Parameters:
    ///   - series: 1D temporal time-series observations array.
    /// - Throws: `ForecastError` if series length is insufficient, values contain NaNs, or model is unfitted.
    public func fit(series: [Double]) async throws {
        guard series.count >= 4 else {
            throw ForecastError.insufficientLength(minimum: 4, got: series.count)
        }
        try ForecastValidation.ensureFinite(series)
        if growth == .logistic {
            guard capacity.isFinite && capacity > 0 else {
                throw ForecastError.invalidParameter("Logistic growth capacity must be finite and > 0, got \(capacity)")
            }
        }
        
        let n = series.count
        // Uniformly distribute candidate changepoints across 80% of series length
        let maxIndex = Int(Double(n) * 0.8)
        let step = max(1, maxIndex / (nChangepoints + 1))
        let localChangepoints = (1...nChangepoints).map { i in min(maxIndex, i * step) }

        // Initial linear fit for baseline slope and intercept in index units
        let tValues = (0..<n).map { Double($0) }
        let meanT = Double(n - 1) / 2.0
        let meanY = series.reduce(0.0, +) / Double(n)

        var num = 0.0
        var den = 0.0
        for i in 0..<n {
            num += (tValues[i] - meanT) * (series[i] - meanY)
            den += (tValues[i] - meanT) * (tValues[i] - meanT)
        }

        let localBaseGrowth = den != 0 ? num / den : 0.0
        let localBaseOffset = meanY - localBaseGrowth * meanT

        // Compute slope adjustments (deltas) at each changepoint
        var deltas = [Double](repeating: 0.0, count: localChangepoints.count)
        var currentSlope = localBaseGrowth

        for (idx, cp) in localChangepoints.enumerated() {
            let leftStart = max(0, cp - step)
            let rightEnd = min(n - 1, cp + step)
            if rightEnd > leftStart {
                let localSlope = (series[rightEnd] - series[leftStart]) / Double(rightEnd - leftStart)
                deltas[idx] = (localSlope - currentSlope) * 0.5
                currentSlope = localSlope
            }
        }

        self.seriesLength = n
        self.changepointIndices = localChangepoints
        self.baseGrowth = localBaseGrowth
        self.baseOffset = localBaseOffset
        self.deltaSlopes = deltas
        self.isFitted = true
    }

    /// Generates predicted trend components for `steps` future points.
    /// - Parameters:
    ///   - steps: Number of discrete steps or iterations to perform.
    /// - Throws: `ForecastError` if series length is insufficient, values contain NaNs, or model is unfitted.
    /// - Returns: Array of predicted continuous targets for input observations.
    public func predict(steps: Int) async throws -> [Double] {
        guard isFitted else {
            throw ForecastError.notFitted
        }
        guard steps > 0 else { return [] }

        var predictions: [Double] = []
        predictions.reserveCapacity(steps)

        for h in 1...steps {
            let t = Double(seriesLength - 1 + h)
            var currentGrowth = baseGrowth
            var currentOffset = baseOffset

            for (idx, cp) in changepointIndices.enumerated() {
                if t >= Double(cp) {
                    currentGrowth += deltaSlopes[idx]
                    // Prophet continuity offset adjustment: gamma_j = -cp * delta_j
                    currentOffset += -Double(cp) * deltaSlopes[idx]
                }
            }

            let trendVal: Double
            if growth == .linear {
                trendVal = currentOffset + currentGrowth * t
            } else {
                // Logistic growth bounded by capacity; guard non-positive baseGrowth against blow-up.
                let midpoint = baseGrowth > 1e-6 ? (-baseOffset / baseGrowth) : Double(seriesLength - 1) / 2.0
                let exponent = max(-500.0, min(500.0, -currentGrowth * (t - midpoint)))
                trendVal = capacity / (1.0 + exp(exponent))
            }

            predictions.append(trendVal)
        }

        return predictions
    }
}

extension PiecewiseTrendDecomposition: Fittable, Persistable {
    /// Fits the piecewise trend decomposition model to a 1D time series (`Fittable` conformance).
    /// - Parameter input: 1D temporal time-series observations array.
    /// - Throws: `ForecastError` if series length is insufficient or fitting fails.
    public func fit(_ input: [Double]) async throws {
        try await fit(series: input)
    }

    /// Saves the full fitted `PiecewiseTrendDecomposition` parameters and changepoint slopes to `url`.
    /// - Parameter url: Destination file URL.
    /// - Throws: `ForecastError.notFitted` if the model has not been fitted, or an I/O / encoding error.
    public func save(to url: URL) async throws {
        guard isFitted else { throw ForecastError.notFitted }
        let state = PersistedState(
            formatVersion: ForecastPersistence.currentFormatVersion,
            growth: growth,
            nChangepoints: nChangepoints,
            capacity: capacity,
            changepointIndices: changepointIndices,
            baseGrowth: baseGrowth,
            baseOffset: baseOffset,
            deltaSlopes: deltaSlopes,
            seriesLength: seriesLength
        )
        try ForecastPersistence.save(state, to: url)
    }

    /// Loads a previously saved `PiecewiseTrendDecomposition` from `url` without retraining.
    /// - Parameter url: Source file URL written by ``save(to:)``.
    /// - Returns: A restored `PiecewiseTrendDecomposition` ready for prediction.
    /// - Throws: An error if reading, decoding, or state validation fails.
    public static func load(from url: URL) async throws -> PiecewiseTrendDecomposition {
        let state = try ForecastPersistence.load(PersistedState.self, from: url)
        return try PiecewiseTrendDecomposition(persistedState: state)
    }
}
