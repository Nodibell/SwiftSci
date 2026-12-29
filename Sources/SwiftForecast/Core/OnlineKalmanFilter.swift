import Foundation
import SwiftDataFrame

/// Value-type streaming linear Kalman filter conforming to ``IncrementalFittable`` and ``Persistable``.
///
/// Mirrors the Joseph-stabilized predict-and-update equations of ``KalmanFilter`` without actor
/// hop overhead for tight loops or composition inside ``DriftAwareLearner`` and `AdaptationSession`.
/// Deserialization validates full matrix symmetry and positive semidefiniteness via Cholesky
/// factorization on `Q`, `R`, `P`, and `P0` (rejecting indefinite positive-diagonal matrices).
public struct OnlineKalmanFilter: IncrementalFittable, Persistable, Sendable, Equatable {
    /// A single dense measurement vector of length ``observationSize``.
    public typealias Observation = [Double]

    private static let modelKind = "online_kalman_filter_v1"

    private struct PersistedPayload: Codable, Sendable, Equatable {
        let stateSize: Int
        let observationSize: Int
        let F: [Double]
        let H: [Double]
        let Q: [Double]
        let R: [Double]
        let x: [Double]
        let P: [Double]
        let x0: [Double]
        let P0: [Double]
    }

    /// Dimension of the hidden state vector.
    public let stateSize: Int

    /// Dimension of each measurement observation vector.
    public let observationSize: Int

    /// Total number of measurements successfully incorporated.
    public private(set) var observationCount: Int

    private let F: [Double]
    private let H: [Double]
    private let Q: [Double]
    private let R: [Double]
    private var x: [Double]
    private var P: [Double]
    private let x0: [Double]
    private let P0: [Double]

    /// Current filtered state estimate `(mean, covariance)`.
    public var currentState: KalmanState {
        KalmanState(mean: x, covariance: Self.unflatten(P, rows: stateSize, cols: stateSize))
    }

    /// Creates a validated ``OnlineKalmanFilter``.
    ///
    /// - Parameters:
    ///   - transitionMatrix: State transition matrix `F` (`stateSize × stateSize`).
    ///   - observationMatrix: Observation matrix `H` (`observationSize × stateSize`).
    ///   - processNoise: Symmetric PSD process noise covariance `Q` (`stateSize × stateSize`).
    ///   - measurementNoise: Symmetric PSD measurement noise covariance `R` (`observationSize × observationSize`).
    ///   - initialMean: Initial state mean vector `x0` (length `stateSize`).
    ///   - initialCovariance: Symmetric PSD initial covariance `P0` (`stateSize × stateSize`).
    /// - Throws: ``SwiftMLError/invalidParameter(_:)`` if dimensions, finiteness, symmetry, or PSD checks fail.
    public init(
        transitionMatrix: [[Double]],
        observationMatrix: [[Double]],
        processNoise: [[Double]],
        measurementNoise: [[Double]],
        initialMean: [Double],
        initialCovariance: [[Double]]
    ) throws {
        let n = initialMean.count
        let m = observationMatrix.count
        guard n > 0 else {
            throw SwiftMLError.invalidParameter("OnlineKalmanFilter stateSize must be > 0")
        }
        guard m > 0 else {
            throw SwiftMLError.invalidParameter("OnlineKalmanFilter observationSize must be > 0")
        }
        let flatF = try Self.flattenValidated(transitionMatrix, rows: n, cols: n, name: "F")
        let flatH = try Self.flattenValidated(observationMatrix, rows: m, cols: n, name: "H")
        let flatQ = try Self.flattenValidated(processNoise, rows: n, cols: n, name: "Q")
        let flatR = try Self.flattenValidated(measurementNoise, rows: m, cols: m, name: "R")
        let flatP0 = try Self.flattenValidated(initialCovariance, rows: n, cols: n, name: "P0")
        guard initialMean.allSatisfy(\.isFinite) else {
            throw SwiftMLError.invalidParameter("OnlineKalmanFilter initialMean must be finite")
        }
        guard Self.isSymmetricPSD(flatQ, size: n) else {
            throw SwiftMLError.invalidParameter("OnlineKalmanFilter Q must be symmetric and positive semidefinite")
        }
        guard Self.isSymmetricPSD(flatR, size: m) else {
            throw SwiftMLError.invalidParameter("OnlineKalmanFilter R must be symmetric and positive semidefinite")
        }
        guard Self.isSymmetricPSD(flatP0, size: n) else {
            throw SwiftMLError.invalidParameter("OnlineKalmanFilter P0 must be symmetric and positive semidefinite")
        }

        self.stateSize = n
        self.observationSize = m
        self.observationCount = 0
        self.F = flatF
        self.H = flatH
        self.Q = flatQ
        self.R = flatR
        self.x = initialMean
        self.P = flatP0
        self.x0 = initialMean
        self.P0 = flatP0
    }

    private init(validatedEnvelope envelope: OnlineModelStateEnvelope<PersistedPayload>) throws {
        let p = envelope.payload
        let n = p.stateSize
        let m = p.observationSize
        guard n > 0, m > 0 else {
            throw SwiftMLError.invalidParameter("OnlineKalmanFilter persisted stateSize/observationSize must be > 0")
        }
        let (nn, nnOv) = n.multipliedReportingOverflow(by: n)
        let (mn, mnOv) = m.multipliedReportingOverflow(by: n)
        let (mm, mmOv) = m.multipliedReportingOverflow(by: m)
        guard !nnOv, !mnOv, !mmOv,
              p.F.count == nn, p.H.count == mn, p.Q.count == nn, p.R.count == mm,
              p.x.count == n, p.P.count == nn, p.x0.count == n, p.P0.count == nn else {
            throw SwiftMLError.invalidParameter("OnlineKalmanFilter persisted matrix/vector dimensions do not match")
        }
        guard p.F.allSatisfy(\.isFinite), p.H.allSatisfy(\.isFinite),
              p.x.allSatisfy(\.isFinite), p.x0.allSatisfy(\.isFinite) else {
            throw SwiftMLError.invalidParameter("OnlineKalmanFilter persisted matrices/vectors must be finite")
        }
        guard Self.isSymmetricPSD(p.Q, size: n),
              Self.isSymmetricPSD(p.R, size: m),
              Self.isSymmetricPSD(p.P, size: n),
              Self.isSymmetricPSD(p.P0, size: n) else {
            throw SwiftMLError.invalidParameter(
                "OnlineKalmanFilter persisted covariance matrices (Q, R, P, P0) must be finite, symmetric, and positive semidefinite"
            )
        }

        self.stateSize = n
        self.observationSize = m
        self.observationCount = envelope.observationCount
        self.F = p.F
        self.H = p.H
        self.Q = p.Q
        self.R = p.R
        self.x = p.x
        self.P = p.P
        self.x0 = p.x0
        self.P0 = p.P0
    }

    /// Pre-configured 1D constant-velocity Kalman filter matching ``KalmanFilter/oneDimensional(processNoise:measurementNoise:)``.
    ///
    /// - Parameters:
    ///   - processNoise: Non-negative finite process noise variance.
    ///   - measurementNoise: Non-negative finite measurement noise variance.
    ///   - initialPosition: Initial position estimate (default: `0.0`).
    ///   - initialVelocity: Initial velocity estimate (default: `0.0`).
    ///   - initialVariance: Positive initial diagonal covariance (default: `10.0`).
    /// - Returns: Configured ``OnlineKalmanFilter``.
    /// - Throws: ``SwiftMLError/invalidParameter(_:)`` if parameters are invalid.
    public static func oneDimensional(
        processNoise: Double,
        measurementNoise: Double,
        initialPosition: Double = 0.0,
        initialVelocity: Double = 0.0,
        initialVariance: Double = 10.0
    ) throws -> OnlineKalmanFilter {
        guard processNoise.isFinite, processNoise >= 0.0 else {
            throw SwiftMLError.invalidParameter("processNoise must be finite and >= 0, got \(processNoise)")
        }
        guard measurementNoise.isFinite, measurementNoise >= 0.0 else {
            throw SwiftMLError.invalidParameter("measurementNoise must be finite and >= 0, got \(measurementNoise)")
        }
        guard initialPosition.isFinite, initialVelocity.isFinite, initialVariance.isFinite, initialVariance > 0.0 else {
            throw SwiftMLError.invalidParameter("Initial state parameters must be finite with initialVariance > 0")
        }
        return try OnlineKalmanFilter(
            transitionMatrix: [[1.0, 1.0], [0.0, 1.0]],
            observationMatrix: [[1.0, 0.0]],
            processNoise: [[processNoise, 0.0], [0.0, processNoise]],
            measurementNoise: [[measurementNoise]],
            initialMean: [initialPosition, initialVelocity],
            initialCovariance: [[initialVariance, 0.0], [0.0, initialVariance]]
        )
    }

    /// Returns a non-mutating one-step lookahead state prediction `(F * x, F * P * F^T + Q)`.
    ///
    /// - Returns: Predicted ``KalmanState`` without altering ``currentState``.
    /// - Throws: ``SwiftMLError/trainingFailed(_:)`` if prediction becomes non-finite.
    public func predictNextState() throws -> KalmanState {
        let n = stateSize
        let xPred = Self.matVecMul(F, rows: n, cols: n, vec: x)
        let ft = Self.transpose(F, rows: n, cols: n)
        let fp = Self.matMul(F, rA: n, cA: n, P, rB: n, cB: n)
        let fpft = Self.matMul(fp, rA: n, cA: n, ft, rB: n, cB: n)
        let pPred = Self.symmetrize(Self.add(fpft, Q), size: n)
        guard xPred.allSatisfy(\.isFinite), pPred.allSatisfy(\.isFinite) else {
            throw SwiftMLError.trainingFailed("OnlineKalmanFilter prediction became non-finite")
        }
        return KalmanState(mean: xPred, covariance: Self.unflatten(pPred, rows: n, cols: n))
    }

    /// Incorporates a single measurement vector transactionally using the Joseph-form covariance update.
    ///
    /// - Parameter observation: Finite measurement vector matching ``observationSize``.
    /// - Throws: ``SwiftMLError/dimensionMismatch(expected:got:)``, ``SwiftMLError/invalidInput(_:)``,
    ///   ``SwiftMLError/singularMatrix``, ``SwiftMLError/trainingFailed(_:)``, or
    ///   ``SwiftMLError/resourceLimitExceeded(resource:detail:)`` without mutating state.
    public mutating func update(_ observation: [Double]) throws {
        guard observation.count == observationSize else {
            throw SwiftMLError.dimensionMismatch(expected: observationSize, got: observation.count)
        }
        guard observation.allSatisfy(\.isFinite) else {
            throw SwiftMLError.invalidInput("OnlineKalmanFilter observation must contain only finite values")
        }
        let (nextCount, overflow) = observationCount.addingReportingOverflow(1)
        guard !overflow else {
            throw SwiftMLError.resourceLimitExceeded(
                resource: .inputSize,
                detail: "OnlineKalmanFilter observationCount overflowed Int"
            )
        }

        let n = stateSize
        let m = observationSize
        let ft = Self.transpose(F, rows: n, cols: n)
        let ht = Self.transpose(H, rows: m, cols: n)
        let eye = Self.identity(n)

        // 1. Predict
        let xPred = Self.matVecMul(F, rows: n, cols: n, vec: x)
        let fp = Self.matMul(F, rA: n, cA: n, P, rB: n, cB: n)
        let fpft = Self.matMul(fp, rA: n, cA: n, ft, rB: n, cB: n)
        let pPred = Self.add(fpft, Q)

        // 2. Innovation
        let hxPred = Self.matVecMul(H, rows: m, cols: n, vec: xPred)
        let y = Self.sub(observation, hxPred)
        let hp = Self.matMul(H, rA: m, cA: n, pPred, rB: n, cB: n)
        let hpht = Self.matMul(hp, rA: m, cA: n, ht, rB: n, cB: m)
        let s = Self.symmetrize(Self.add(hpht, R), size: m)
        let sInv = try Self.invertMatrix(s, size: m)

        // 3. Gain & state update
        let pPredHT = Self.matMul(pPred, rA: n, cA: n, ht, rB: n, cB: m)
        let k = Self.matMul(pPredHT, rA: n, cA: m, sInv, rB: m, cB: m)
        let nextX = Self.add(xPred, Self.matVecMul(k, rows: n, cols: m, vec: y))

        // 4. Joseph-form covariance update
        let kh = Self.matMul(k, rA: n, cA: m, H, rB: m, cB: n)
        let iMinusKH = Self.sub(eye, kh)
        let iMinusKHT = Self.transpose(iMinusKH, rows: n, cols: n)
        let t1 = Self.matMul(Self.matMul(iMinusKH, rA: n, cA: n, pPred, rB: n, cB: n), rA: n, cA: n, iMinusKHT, rB: n, cB: n)
        let kt = Self.transpose(k, rows: n, cols: m)
        let t2 = Self.matMul(Self.matMul(k, rA: n, cA: m, R, rB: m, cB: m), rA: n, cA: m, kt, rB: m, cB: n)
        let nextP = Self.symmetrize(Self.add(t1, t2), size: n)

        guard nextX.allSatisfy(\.isFinite), nextP.allSatisfy(\.isFinite) else {
            throw SwiftMLError.trainingFailed("OnlineKalmanFilter update produced non-finite state")
        }

        self.x = nextX
        self.P = nextP
        self.observationCount = nextCount
    }

    /// Saves this filter's versioned state envelope atomically to `url`.
    ///
    /// - Parameter url: Destination file URL.
    /// - Throws: Encoding or I/O errors.
    public func save(to url: URL) async throws {
        let envelope = OnlineModelStateEnvelope(
            modelKind: Self.modelKind,
            featureCount: observationSize,
            observationCount: observationCount,
            payload: PersistedPayload(
                stateSize: stateSize,
                observationSize: observationSize,
                F: F, H: H, Q: Q, R: R,
                x: x, P: P, x0: x0, P0: P0
            )
        )
        try OnlineModelStateEnvelope.save(envelope, to: url)
    }

    /// Loads and validates an ``OnlineKalmanFilter`` from `url`.
    ///
    /// Rejects non-symmetric or non-PSD covariance matrices via Cholesky factorization.
    ///
    /// - Parameter url: Source file URL written by ``save(to:)``.
    /// - Returns: Validated filter ready to continue streaming updates.
    /// - Throws: ``SwiftMLError/unsupportedFormat(_:)`` or ``SwiftMLError/invalidParameter(_:)``.
    public static func load(from url: URL) async throws -> OnlineKalmanFilter {
        let envelope = try OnlineModelStateEnvelope<PersistedPayload>.load(
            from: url,
            expectedModelKind: Self.modelKind
        )
        return try OnlineKalmanFilter(validatedEnvelope: envelope)
    }

    // MARK: - Linear Algebra Helpers

    private static func flattenValidated(_ matrix: [[Double]], rows: Int, cols: Int, name: String) throws -> [Double] {
        guard matrix.count == rows, matrix.allSatisfy({ $0.count == cols }) else {
            throw SwiftMLError.invalidParameter("OnlineKalmanFilter \(name) must have shape \(rows)×\(cols)")
        }
        var flat: [Double] = []
        flat.reserveCapacity(rows * cols)
        for row in matrix {
            guard row.allSatisfy(\.isFinite) else {
                throw SwiftMLError.invalidParameter("OnlineKalmanFilter \(name) must contain only finite values")
            }
            flat.append(contentsOf: row)
        }
        return flat
    }

    private static func unflatten(_ flat: [Double], rows: Int, cols: Int) -> [[Double]] {
        (0..<rows).map { r in Array(flat[(r * cols)..<((r + 1) * cols)]) }
    }

    private static func identity(_ n: Int) -> [Double] {
        var eye = [Double](repeating: 0.0, count: n * n)
        for i in 0..<n { eye[i * n + i] = 1.0 }
        return eye
    }

    private static func add(_ a: [Double], _ b: [Double]) -> [Double] {
        zip(a, b).map(+)
    }

    private static func sub(_ a: [Double], _ b: [Double]) -> [Double] {
        zip(a, b).map(-)
    }

    private static func transpose(_ a: [Double], rows: Int, cols: Int) -> [Double] {
        var out = [Double](repeating: 0.0, count: rows * cols)
        for r in 0..<rows {
            for c in 0..<cols {
                out[c * rows + r] = a[r * cols + c]
            }
        }
        return out
    }

    private static func matVecMul(_ a: [Double], rows: Int, cols: Int, vec: [Double]) -> [Double] {
        var out = [Double](repeating: 0.0, count: rows)
        for r in 0..<rows {
            var sum = 0.0
            for c in 0..<cols { sum += a[r * cols + c] * vec[c] }
            out[r] = sum
        }
        return out
    }

    private static func matMul(_ a: [Double], rA: Int, cA: Int, _ b: [Double], rB: Int, cB: Int) -> [Double] {
        var out = [Double](repeating: 0.0, count: rA * cB)
        for i in 0..<rA {
            for j in 0..<cB {
                var sum = 0.0
                for k in 0..<cA { sum += a[i * cA + k] * b[k * cB + j] }
                out[i * cB + j] = sum
            }
        }
        return out
    }

    private static func symmetrize(_ a: [Double], size n: Int) -> [Double] {
        var out = a
        for i in 0..<n {
            for j in (i + 1)..<n {
                let sym = 0.5 * (a[i * n + j] + a[j * n + i])
                out[i * n + j] = sym
                out[j * n + i] = sym
            }
        }
        return out
    }

    private static func invertMatrix(_ matrix: [Double], size n: Int) throws -> [Double] {
        var aug = [Double](repeating: 0.0, count: n * 2 * n)
        for i in 0..<n {
            for j in 0..<n {
                aug[i * 2 * n + j] = matrix[i * n + j]
            }
            aug[i * 2 * n + n + i] = 1.0
        }
        for col in 0..<n {
            var pivotRow = col
            var maxAbs = abs(aug[col * 2 * n + col])
            for r in (col + 1)..<n {
                let v = abs(aug[r * 2 * n + col])
                if v > maxAbs { maxAbs = v; pivotRow = r }
            }
            guard maxAbs.isFinite, maxAbs > 1e-15 else {
                throw SwiftMLError.singularMatrix
            }
            if pivotRow != col {
                for c in 0..<(2 * n) {
                    aug.swapAt(col * 2 * n + c, pivotRow * 2 * n + c)
                }
            }
            let pivot = aug[col * 2 * n + col]
            for c in 0..<(2 * n) { aug[col * 2 * n + c] /= pivot }
            for r in 0..<n where r != col {
                let factor = aug[r * 2 * n + col]
                if factor != 0.0 {
                    for c in 0..<(2 * n) {
                        aug[r * 2 * n + c] -= factor * aug[col * 2 * n + c]
                    }
                }
            }
        }
        var inv = [Double](repeating: 0.0, count: n * n)
        for i in 0..<n {
            for j in 0..<n {
                inv[i * n + j] = aug[i * 2 * n + n + j]
            }
        }
        return inv
    }

    private static func isSymmetricPSD(_ matrix: [Double], size n: Int, tolerance: Double = 1e-9) -> Bool {
        guard matrix.count == n * n, matrix.allSatisfy(\.isFinite) else { return false }
        for i in 0..<n {
            for j in (i + 1)..<n {
                let a = matrix[i * n + j]
                let b = matrix[j * n + i]
                let scale = 1.0 + max(abs(a), abs(b))
                if abs(a - b) > tolerance * scale { return false }
            }
        }
        var lower = [Double](repeating: 0.0, count: n * n)
        for i in 0..<n {
            for j in 0...i {
                var sum = 0.5 * (matrix[i * n + j] + matrix[j * n + i])
                for k in 0..<j { sum -= lower[i * n + k] * lower[j * n + k] }
                guard sum.isFinite else { return false }
                if i == j {
                    guard sum >= -1e-12 else { return false }
                    lower[i * n + j] = max(0.0, sum).squareRoot()
                } else {
                    let diag = lower[j * n + j]
                    if diag == 0.0 {
                        guard abs(sum) <= 1e-12 else { return false }
                        lower[i * n + j] = 0.0
                    } else {
                        lower[i * n + j] = sum / diag
                    }
                }
            }
        }
        return true
    }
}
