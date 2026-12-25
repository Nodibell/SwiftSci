import Foundation
import Accelerate
#if canImport(MLX)
import MLX
#endif
import SwiftDataFrame
import SwiftPreprocessing

// SAFETY: Wraps a mutable buffer base pointer where concurrentPerform workers write disjoint indices before joining.
private struct SendablePointer<T>: @unchecked Sendable {
    let pointer: UnsafeMutablePointer<T>
}

// SAFETY: Wraps a read-only buffer pointer scoped to a single joined concurrentPerform call.
private struct SendableBufferPointer<T>: @unchecked Sendable {
    let pointer: UnsafeBufferPointer<T>
}

/// K-Means clustering with CPU (vDSP) and GPU (MLX) backends via hardware routing.
///
/// Runs on the CPU everywhere, and on the GPU through MLX where MLX is linked.
public actor KMeans {
    /// The n clusters.
    public let nClusters: Int
    /// The max iterations.
    public let maxIterations: Int
    /// The tolerance.
    public let tolerance: Float
    /// The requested device.
    public let requestedDevice: ExecutionDevice

    /// Device actually used for the last `fit` (after `.auto` resolution).
    public private(set) var resolvedDevice: ExecutionDevice?

    #if canImport(MLX)
    /// Centroids of the last GPU fit as an MLX array `[nClusters, nFeatures]`; `nil` after a CPU fit.
    /// Use ``getCentroids()`` for the centroids of either backend.
    public private(set) var centroids: MLXArray?

    /// Whether ``centroids`` holds a GPU fit (`MLXArray` is not `Sendable`, so tests read this instead).
    var hasGPUCentroids: Bool { centroids != nil }
    #endif

    /// CPU-side centroid matrix (source of truth after a CPU fit).
    private var cpuCentroids: [[Double]]?

    /// The seed for random number generation.
    public let seed: Int

    /// Alias for `seed`, providing Scikit-Learn compatible naming.
    public var randomState: Int { seed }

    private struct PersistedState: Codable, Sendable {
        let formatVersion: Int
        let nClusters: Int
        let maxIterations: Int
        let tolerance: Float
        let seed: Int
        let requestedDevice: ExecutionDevice
        let resolvedDevice: ExecutionDevice?
        let centroids: [[Double]]
    }

    private init(persistedState state: PersistedState) throws {
        try ClusterPersistence.validateFormatVersion(state.formatVersion, modelName: "KMeans")
        guard state.nClusters > 0 else {
            throw ClusterError.invalidParameter("nClusters must be greater than 0.")
        }
        guard state.maxIterations > 0 else {
            throw ClusterError.invalidParameter("maxIterations must be greater than 0.")
        }
        guard state.tolerance.isFinite, state.tolerance >= 0 else {
            throw ClusterError.invalidParameter("KMeans persisted tolerance must be finite and non-negative.")
        }
        guard state.centroids.count == state.nClusters else {
            throw ClusterError.invalidParameter("KMeans persisted centroid count does not match nClusters.")
        }
        _ = try Self.validateFiniteRectangular(state.centroids)

        self.nClusters = state.nClusters
        self.maxIterations = state.maxIterations
        self.tolerance = state.tolerance
        self.seed = state.seed
        self.requestedDevice = state.requestedDevice
        self.resolvedDevice = state.resolvedDevice
        self.cpuCentroids = state.centroids
    }

    /// Creates a new K-Means clustering model.
    /// - Parameters:
    ///   - nClusters: The number of clusters to form as well as the number of centroids to generate.
    ///   - maxIterations: Maximum number of iterations of the k-means algorithm for a single run.
    ///   - tolerance: Relative tolerance with regards to Frobenius norm of cluster differences.
    ///   - seed: The integer seed for pseudo-random centroid initialization.
    ///   - randomState: Optional random state overriding `seed` for Scikit-Learn compatibility.
    ///   - device: Hardware device execution preference (.cpu, .gpu, or .auto).
    /// - Throws: `ClusterError.invalidParameter` if parameters are out of valid ranges.
    public init(
        nClusters: Int,
        maxIterations: Int = 300,
        tolerance: Double = 1e-4,
        seed: Int = 42,
        randomState: Int? = nil,
        device: ExecutionDevice = .auto
    ) throws {
        guard nClusters > 0 else {
            throw ClusterError.invalidParameter("nClusters must be greater than 0.")
        }
        guard maxIterations > 0 else {
            throw ClusterError.invalidParameter("maxIterations must be greater than 0.")
        }
        guard tolerance.isFinite, tolerance >= 0, Float(tolerance).isFinite else {
            throw ClusterError.invalidParameter("tolerance must be finite, non-negative, and representable as Float.")
        }
        self.nClusters = nClusters
        self.maxIterations = maxIterations
        self.tolerance = Float(tolerance)
        self.seed = randomState ?? seed
        self.requestedDevice = device
    }

    private static func validateFiniteRectangular(
        _ features: [[Double]],
        expectedFeatures: Int? = nil
    ) throws -> Int {
        let numFeatures = features[0].count
        guard numFeatures > 0 else {
            throw ClusterError.emptyInput
        }
        if let expectedFeatures, numFeatures != expectedFeatures {
            throw ClusterError.dimensionMismatch(expected: expectedFeatures, got: numFeatures)
        }
        for row in features {
            guard row.count == numFeatures else {
                throw ClusterError.dimensionMismatch(expected: numFeatures, got: row.count)
            }
            for value in row where !value.isFinite {
                throw ClusterError.invalidParameter("K-Means features must be finite (found NaN or infinity).")
            }
        }
        return numFeatures
    }

    /// Fits K-Means on the input dataset (Sendable interface).
    /// - Parameters:
    ///   - features: 2D array of input feature vectors of shape `[N, P]`.
    /// - Throws: `SwiftMLError` or `ClusterError` if sample count is insufficient, rows are ragged, values are non-finite, or cluster parameters are invalid.
    public func fit(features: [[Double]]) async throws {
        guard !features.isEmpty else {
            throw ClusterError.emptyInput
        }

        let numSamples = features.count
        let numFeatures = try Self.validateFiniteRectangular(features)
        guard nClusters <= numSamples else {
            throw ClusterError.invalidParameter(
                "nClusters (\(nClusters)) cannot be greater than the number of samples (\(numSamples))."
            )
        }

        let device = await HardwareRouter.shared.resolveDevice(
            for: "KMeans",
            sampleCount: numSamples,
            featureCount: numFeatures,
            requestedDevice: requestedDevice
        )
        resolvedDevice = device

        #if canImport(MLX)
        switch device {
        case .cpu:
            try fitCPU(features: features)
            self.centroids = nil
        case .gpu, .ane, .auto:
            var flatFloats = [Float]()
            flatFloats.reserveCapacity(numSamples * numFeatures)
            for row in features {
                for v in row {
                    let fv = Float(v)
                    guard fv.isFinite else {
                        throw ClusterError.invalidParameter("K-Means GPU input exceeds Float32 finite range.")
                    }
                    flatFloats.append(fv)
                }
            }
            let X = MLXArray(flatFloats)
                .reshaped([numSamples, numFeatures])
            let initCents = kmeansPlusPlusInitCPU(features: features, nClusters: nClusters, seed: seed)
            let initCentsArray = MLXArray(initCents.flatMap { $0.map { Float($0) } })
                .reshaped([nClusters, numFeatures])
            let maxIters = self.maxIterations
            let tol = self.tolerance
            let cents = Device.withDefaultDevice(.gpu) {
                Self.runFitGPU(X: X, initialCentroids: initCentsArray, maxIterations: maxIters, tolerance: Float(tol))
            }
            self.centroids = cents
            cpuCentroids = nil
            cpuCentroids = getCentroids()
        }
        #else
        // Without MLX the router resolves every request to the CPU.
        try fitCPU(features: features)
        #endif
    }

    #if canImport(MLX)
    /// Fits K-Means on an MLX tensor (forces GPU path after setting MLX device).
    /// - Parameters:
    ///   - X: 2D MLXArray or matrix representing input feature observations.
    /// - Throws: `SwiftMLError` or `ClusterError` if sample count is insufficient or cluster parameters are invalid.
    public func fit(X: MLXArray) async throws {
        guard X.size > 0 else { throw ClusterError.emptyInput }
        let shape = X.shape
        guard shape.count == 2 else {
            throw ClusterError.dimensionMismatch(expected: 2, got: shape.count)
        }
        guard nClusters <= shape[0] else {
            throw ClusterError.invalidParameter(
                "nClusters (\(nClusters)) cannot be greater than the number of samples (\(shape[0]))."
            )
        }

        let device = await HardwareRouter.shared.resolveDevice(
            for: "KMeans",
            sampleCount: shape[0],
            featureCount: shape[1],
            requestedDevice: requestedDevice == .auto ? .gpu : requestedDevice
        )
        resolvedDevice = device == .cpu ? .gpu : device  // MLXArray input → GPU path
        let flat = X.asArray(Float.self)
        let numSamples = shape[0]
        let numFeatures = shape[1]
        guard numSamples > 0, numFeatures > 0 else {
            throw ClusterError.emptyInput
        }
        var features = [[Double]]()
        features.reserveCapacity(numSamples)
        for i in 0..<numSamples {
            var row = [Double]()
            row.reserveCapacity(numFeatures)
            for j in 0..<numFeatures {
                let value = Double(flat[i * numFeatures + j])
                guard value.isFinite else {
                    throw ClusterError.invalidParameter("K-Means features must be finite (found NaN or infinity).")
                }
                row.append(value)
            }
            features.append(row)
        }
        let initCents = kmeansPlusPlusInitCPU(features: features, nClusters: nClusters, seed: seed)
        let initCentsArray = MLXArray(initCents.flatMap { $0.map { Float($0) } })
            .reshaped([nClusters, numFeatures])
        let maxIters = self.maxIterations
        let tol = self.tolerance
        let cents = Device.withDefaultDevice(.gpu) {
            Self.runFitGPU(X: X, initialCentroids: initCentsArray, maxIterations: maxIters, tolerance: Float(tol))
        }
        self.centroids = cents
        cpuCentroids = nil
        cpuCentroids = getCentroids()
    }
    #endif

    /// Predicts cluster indices for each sample row.
    /// - Parameters:
    ///   - features: 2D array of finite input feature vectors of shape `[N, P]`.
    /// - Throws: `ClusterError.fittingRequired` if unfitted, `ClusterError.dimensionMismatch` on ragged rows or wrong column count, or `ClusterError.invalidParameter` on non-finite values.
    /// - Returns: Predicted zero-based cluster index for each input row.
    public func predict(features: [[Double]]) throws -> [Int] {
        guard !features.isEmpty else { return [] }
        #if canImport(MLX)
        guard cpuCentroids != nil || self.centroids != nil else {
            throw ClusterError.fittingRequired
        }
        let expectedCols = cpuCentroids?.first?.count ?? self.centroids?.shape[1]
        #else
        guard cpuCentroids != nil else { throw ClusterError.fittingRequired }
        let expectedCols = cpuCentroids?.first?.count
        #endif
        let numFeatures = try Self.validateFiniteRectangular(features, expectedFeatures: expectedCols)
        #if canImport(MLX)
        if let cpuCentroids, resolvedDevice == .cpu || self.centroids == nil {
            return predictCPU(features: features, centroids: cpuCentroids)
        }
        let numSamples = features.count
        let X = MLXArray(features.flatMap { $0.map { Float($0) } })
            .reshaped([numSamples, numFeatures])
        let labels = try predict(X: X)
        return labels.asArray(Int32.self).map { Int($0) }
        #else
        guard let cpuCentroids else { throw ClusterError.fittingRequired }
        _ = numFeatures
        return predictCPU(features: features, centroids: cpuCentroids)
        #endif
    }

    #if canImport(MLX)

    /// Predict.
    /// - Parameters:
    ///   - X: The x.
    /// - Throws: An error if the operation fails.
    /// - Returns: A `MLXArray` result.
    public func predict(X: MLXArray) throws -> MLXArray {
        let centroids: MLXArray
        if let gpuCentroids = self.centroids {
            centroids = gpuCentroids
        } else if let cpuCentroids, !cpuCentroids.isEmpty, !cpuCentroids[0].isEmpty {
            centroids = MLXArray(cpuCentroids.flatMap { $0.map { Float($0) } })
                .reshaped([cpuCentroids.count, cpuCentroids[0].count])
        } else {
            throw ClusterError.fittingRequired
        }
        guard X.size > 0 else { throw ClusterError.emptyInput }
        let shape = X.shape
        guard shape.count == 2 else {
            throw ClusterError.dimensionMismatch(expected: 2, got: shape.count)
        }
        let numFeatures = centroids.shape[1]
        guard shape[1] == numFeatures else {
            throw ClusterError.dimensionMismatch(expected: numFeatures, got: shape[1])
        }

        let diff = X.expandedDimensions(axes: [1]) - centroids.expandedDimensions(axes: [0])
        let dists = sqrt((diff * diff).sum(axis: -1))
        return argMin(dists, axis: -1)
    }
    #endif

    /// Get centroids.
    /// - Returns: A `[[Double]]?` result.
    public func getCentroids() -> [[Double]]? {
        if let cpuCentroids { return cpuCentroids }
        #if canImport(MLX)
        guard let centroids = centroids else { return nil }
        let flatArray = centroids.asArray(Float.self)
        let numClusters = centroids.shape[0]
        let numFeatures = centroids.shape[1]
        var result = [[Double]]()
        result.reserveCapacity(numClusters)
        for i in 0..<numClusters {
            var row = [Double]()
            row.reserveCapacity(numFeatures)
            for j in 0..<numFeatures {
                row.append(Double(flatArray[i * numFeatures + j]))
            }
            result.append(row)
        }
        return result
        #else
        return nil
        #endif
    }

    // MARK: – GPU (MLX)

    #if canImport(MLX)

    private static func runFitGPU(X: MLXArray, initialCentroids: MLXArray, maxIterations: Int, tolerance: Float) -> MLXArray {
        let nClusters = initialCentroids.shape[0]
        var currentCentroids = initialCentroids

        for _ in 0..<maxIterations {
            let diff = X.expandedDimensions(axes: [1]) - currentCentroids.expandedDimensions(axes: [0])
            let dists = sqrt((diff * diff).sum(axis: -1))
            let labels = argMin(dists, axis: -1)

            var updatedCentroids = [MLXArray]()
            updatedCentroids.reserveCapacity(nClusters)
            for k in 0..<nClusters {
                let mask = equal(labels, MLXArray(k))
                let count = mask.sum().item(Int.self)
                if count > 0 {
                    let sumPoints = (X * mask.expandedDimensions(axes: [1])).sum(axis: 0)
                    updatedCentroids.append(sumPoints / Float(count))
                } else {
                    updatedCentroids.append(currentCentroids[k])
                }
            }

            let newCentroids = stacked(updatedCentroids)
            let diffCentroids = newCentroids - currentCentroids
            let distChange = sqrt((diffCentroids * diffCentroids).sum()).item(Float.self)
            currentCentroids = newCentroids
            eval(currentCentroids)
            if distChange < tolerance { break }
        }

        return currentCentroids
    }
    #endif

    // MARK: – CPU (vDSP)

    private func fitCPU(features: [[Double]]) throws {
        let n = features.count
        let m = features[0].count

        // Flatten [[Double]] → [Double] row-major to eliminate per-row heap dereferences
        var flat = [Double](repeating: 0.0, count: n * m)
        for i in 0..<n {
            for j in 0..<m {
                flat[i * m + j] = features[i][j]
            }
        }

        var centroidsLocal = kmeansPlusPlusInitCPU(features: features, nClusters: nClusters, seed: seed)
        var labels = [Int](repeating: 0, count: n)
        let tol = Double(tolerance)

        for _ in 0..<maxIterations {
            // Assign labels using flat buffer — no per-row pointer dereference
            let cents = centroidsLocal
            let chunkSize = 512
            let numChunks = (n + chunkSize - 1) / chunkSize
            labels.withUnsafeMutableBufferPointer { buf in
                guard let base = buf.baseAddress else { return }
                let sendableBase = SendablePointer(pointer: base)
                flat.withUnsafeBufferPointer { flatBuf in
                    let sendableFlat = SendableBufferPointer(pointer: flatBuf)
                    DispatchQueue.concurrentPerform(iterations: numChunks) { chunkIdx in
                        let start = chunkIdx * chunkSize
                        let end = min(start + chunkSize, n)
                        for i in start..<end {
                            let row = UnsafeBufferPointer(start: sendableFlat.pointer.baseAddress! + i * m, count: m)
                            sendableBase.pointer[i] = Self.nearestCentroidFlat(row: row, centroids: cents)
                        }
                    }
                }
            }

            // Update centroids using vDSP
            var sums = Array(repeating: [Double](repeating: 0, count: m), count: nClusters)
            var counts = [Int](repeating: 0, count: nClusters)
            for i in 0..<n {
                let k = labels[i]
                counts[k] += 1
                flat.withUnsafeBufferPointer { flatBuf in
                    vDSP_vaddD(flatBuf.baseAddress! + i * m, 1, sums[k], 1, &sums[k], 1, vDSP_Length(m))
                }
            }

            var newCentroids = centroidsLocal
            var maxShift = 0.0
            for k in 0..<nClusters {
                guard counts[k] > 0 else { continue }
                var updated = [Double](repeating: 0, count: m)
                var inv = 1.0 / Double(counts[k])
                vDSP_vsmulD(sums[k], 1, &inv, &updated, 1, vDSP_Length(m))
                maxShift = max(maxShift, Self.distanceSquared(centroidsLocal[k], updated).squareRoot())
                newCentroids[k] = updated
            }

            centroidsLocal = newCentroids
            if maxShift < tol { break }
        }

        cpuCentroids = centroidsLocal
    }

    private func predictCPU(features: [[Double]], centroids: [[Double]]) -> [Int] {
        let n = features.count
        let m = features[0].count

        var flat = [Double](repeating: 0.0, count: n * m)
        for i in 0..<n {
            for j in 0..<m {
                flat[i * m + j] = features[i][j]
            }
        }

        var labels = [Int](repeating: 0, count: n)
        let chunkSize = 512
        let numChunks = (n + chunkSize - 1) / chunkSize
        labels.withUnsafeMutableBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            let sendableBase = SendablePointer(pointer: base)
            flat.withUnsafeBufferPointer { flatBuf in
                let sendableFlat = SendableBufferPointer(pointer: flatBuf)
                DispatchQueue.concurrentPerform(iterations: numChunks) { chunkIdx in
                    let start = chunkIdx * chunkSize
                    let end = min(start + chunkSize, n)
                    for i in start..<end {
                        let row = UnsafeBufferPointer(start: sendableFlat.pointer.baseAddress! + i * m, count: m)
                        sendableBase.pointer[i] = Self.nearestCentroidFlat(row: row, centroids: centroids)
                    }
                }
            }
        }
        return labels
    }

    private static func nearestCentroidFlat(row: UnsafeBufferPointer<Double>, centroids: [[Double]]) -> Int {
        var best = 0
        var bestDist = Double.greatestFiniteMagnitude
        for (k, c) in centroids.enumerated() {
            let d = distanceSquaredFlat(row: row, centroid: c)
            if d < bestDist {
                bestDist = d
                best = k
            }
        }
        return best
    }

    private static func nearestCentroid(point: [Double], centroids: [[Double]]) -> Int {
        var best = 0
        var bestDist = Double.greatestFiniteMagnitude
        for (k, c) in centroids.enumerated() {
            let d = distanceSquared(point, c)
            if d < bestDist {
                bestDist = d
                best = k
            }
        }
        return best
    }

    /// Squared Euclidean distance computed as a direct sum of squared component differences, which is
    /// non-negative for finite inputs; `max(0, ·)` is defensive sanitation, not a fix for cancellation.
    /// `max(0.0, .nan)` evaluates to `0.0`, which is why `fit(features:)` rejects non-finite values up front.
    private static func distanceSquaredFlat(row: UnsafeBufferPointer<Double>, centroid: [Double]) -> Double {
        let count = centroid.count
        if count == 4 {
            let d0 = row[0] - centroid[0]
            let d1 = row[1] - centroid[1]
            let d2 = row[2] - centroid[2]
            let d3 = row[3] - centroid[3]
            return max(0.0, d0*d0 + d1*d1 + d2*d2 + d3*d3)
        }
        if count <= 16 {
            var sum = 0.0
            for i in 0..<count {
                let diff = row[i] - centroid[i]
                sum += diff * diff
            }
            return max(0.0, sum)
        }
        var dist = 0.0
        vDSP_distancesqD(row.baseAddress!, 1, centroid, 1, &dist, vDSP_Length(count))
        return max(0.0, dist)
    }

    private static func distanceSquared(_ a: [Double], _ b: [Double]) -> Double {
        let count = a.count
        if count == 4 {
            let d0 = a[0] - b[0]
            let d1 = a[1] - b[1]
            let d2 = a[2] - b[2]
            let d3 = a[3] - b[3]
            return max(0.0, d0*d0 + d1*d1 + d2*d2 + d3*d3)
        }
        if count <= 16 {
            var sum = 0.0
            for i in 0..<count {
                let diff = a[i] - b[i]
                sum += diff * diff
            }
            return max(0.0, sum)
        }
        var dist = 0.0
        vDSP_distancesqD(a, 1, b, 1, &dist, vDSP_Length(count))
        return max(0.0, dist)
    }

    /// Samples initial centroids using the KMeans++ algorithm.
    private func kmeansPlusPlusInitCPU(features: [[Double]], nClusters: Int, seed: Int) -> [[Double]] {
        let n = features.count
        var rng = SeededRandom(seed: seed)
        var sampledCentroids = [[Double]]()
        sampledCentroids.reserveCapacity(nClusters)

        // 1. Uniform random first centroid
        let firstIdx = rng.nextInt(upperBound: n)
        sampledCentroids.append(features[firstIdx])

        // 2. Sample remaining centroids with probability proportional to D(x)^2
        var dSquared = [Double](repeating: .infinity, count: n)

        for _ in 1..<nClusters {
            var totalDist = 0.0
            let lastCentroid = sampledCentroids.last!

            for i in 0..<n {
                let dist = Self.distanceSquared(features[i], lastCentroid)
                dSquared[i] = min(dSquared[i], dist)
                totalDist += dSquared[i]
            }

            if totalDist <= 0 {
                let fallbackIdx = rng.nextInt(upperBound: n)
                sampledCentroids.append(features[fallbackIdx])
                continue
            }

            let target = rng.nextDouble() * totalDist
            var cumulative = 0.0
            var chosenIdx = n - 1

            for i in 0..<n {
                cumulative += dSquared[i]
                if cumulative >= target {
                    chosenIdx = i
                    break
                }
            }
            sampledCentroids.append(features[chosenIdx])
        }

        return sampledCentroids
    }
}

extension KMeans: Fittable, Persistable {
    /// Fits K-Means on a 2D feature matrix (`Fittable` conformance).
    /// - Parameter input: 2D array of input feature vectors of shape `[N, P]`.
    /// - Throws: `ClusterError` if validation or fitting fails.
    public func fit(_ input: [[Double]]) async throws {
        try await fit(features: input)
    }

    /// Saves the K-Means configuration and portable CPU `[[Double]]` centroids to `url`.
    ///
    /// When fitted on GPU, centroids are extracted from `MLXArray` to `[[Double]]` so the
    /// saved checkpoint loads cleanly on both CPU-only and GPU-enabled platforms.
    /// - Parameter url: Destination file URL.
    /// - Throws: `ClusterError.fittingRequired` if unfitted, or an I/O / encoding error.
    public func save(to url: URL) async throws {
        guard let centroids = getCentroids(), !centroids.isEmpty else {
            throw ClusterError.fittingRequired
        }
        let state = PersistedState(
            formatVersion: ClusterPersistence.currentFormatVersion,
            nClusters: nClusters,
            maxIterations: maxIterations,
            tolerance: tolerance,
            seed: seed,
            requestedDevice: requestedDevice,
            resolvedDevice: resolvedDevice,
            centroids: centroids
        )
        try ClusterPersistence.save(state, to: url)
    }

    /// Loads a previously saved `KMeans` model and its centroids from `url`.
    /// - Parameter url: Source file URL written by ``save(to:)``.
    /// - Returns: A restored `KMeans` ready for prediction without retraining.
    /// - Throws: An error if reading, decoding, or state validation fails.
    public static func load(from url: URL) async throws -> KMeans {
        let state = try ClusterPersistence.load(PersistedState.self, from: url)
        return try KMeans(persistedState: state)
    }
}
