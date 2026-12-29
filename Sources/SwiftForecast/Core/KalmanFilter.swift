import Foundation
import Accelerate
import SwiftDataFrame

// MARK: - KalmanFilter (3.5 Flat Buffer Optimization)
//
// All internal state matrices (F, H, Q, R, P) and temporary variables
// are stored as contiguous row-major [Double] arrays.
// Operations use BLAS (forecast_dgemm, forecast_dgemv), vDSP, and LAPACK (dgesv)
// directly on flat pointers, eliminating [[Double]] heap fragmentation and flatMap copies.

/// Linear Kalman Filter state estimation actor for 1D/multivariate tracking.
public actor KalmanFilter {
    /// The dimension of the state vector.
    public let stateSize: Int

    /// The dimension of the measurement observation vector.
    public let observationSize: Int

    // Row-major flat matrix buffers
    private var F: [Double] = [] // State transition matrix (stateSize x stateSize)
    private var H: [Double] = [] // Observation matrix (observationSize x stateSize)
    private var Q: [Double] = [] // Process noise covariance (stateSize x stateSize)
    private var R: [Double] = [] // Measurement noise covariance (observationSize x observationSize)

    private var x: [Double] = [] // State estimate mean vector (stateSize)
    private var P: [Double] = [] // State estimate covariance (stateSize x stateSize)
    private var x0: [Double] = [] // Initial state mean vector (stateSize)
    private var P0: [Double] = [] // Initial state covariance (stateSize x stateSize)
    private var isInitialized = false

    private struct PersistedState: Codable, Sendable {
        let formatVersion: Int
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
        let isInitialized: Bool
    }

    private init(persistedState state: PersistedState) throws {
        try ForecastPersistence.validateFormatVersion(state.formatVersion, modelName: "KalmanFilter")
        guard state.stateSize > 0 else {
            throw ForecastError.invalidParameter("KalmanFilter stateSize must be > 0, got \(state.stateSize)")
        }
        guard state.observationSize > 0 else {
            throw ForecastError.invalidParameter("KalmanFilter observationSize must be > 0, got \(state.observationSize)")
        }
        guard state.isInitialized else {
            throw ForecastError.notFitted
        }
        let n = state.stateSize
        let m = state.observationSize
        let (nn, nnOverflow) = n.multipliedReportingOverflow(by: n)
        let (mn, mnOverflow) = m.multipliedReportingOverflow(by: n)
        let (mm, mmOverflow) = m.multipliedReportingOverflow(by: m)
        guard !nnOverflow, !mnOverflow, !mmOverflow,
              state.F.count == nn,
              state.H.count == mn,
              state.Q.count == nn,
              state.R.count == mm,
              state.x.count == n,
              state.P.count == nn,
              state.x0.count == n,
              state.P0.count == nn else {
            throw ForecastError.invalidParameter("KalmanFilter persisted matrix or vector dimensions do not match stateSize/observationSize.")
        }
        try ForecastValidation.ensureFinite(state.F)
        try ForecastValidation.ensureFinite(state.H)
        try ForecastValidation.ensureFinite(state.Q)
        try ForecastValidation.ensureFinite(state.R)
        try ForecastValidation.ensureFinite(state.x)
        try ForecastValidation.ensureFinite(state.P)
        try ForecastValidation.ensureFinite(state.x0)
        try ForecastValidation.ensureFinite(state.P0)
        for i in 0..<n {
            guard state.Q[i * n + i] >= 0.0,
                  state.P[i * n + i] >= 0.0,
                  state.P0[i * n + i] >= 0.0 else {
                throw ForecastError.invalidParameter("KalmanFilter persisted covariance matrix diagonals must be non-negative.")
            }
        }
        for i in 0..<m {
            guard state.R[i * m + i] >= 0.0 else {
                throw ForecastError.invalidParameter("KalmanFilter persisted measurement covariance matrix diagonal must be non-negative.")
            }
        }

        self.stateSize = n
        self.observationSize = m
        self.F = state.F
        self.H = state.H
        self.Q = state.Q
        self.R = state.R
        self.x = state.x
        self.P = state.P
        self.x0 = state.x0
        self.P0 = state.P0
        self.isInitialized = true
    }

    /// Creates a new KalmanFilter instance.
    /// - Parameters:
    ///   - stateSize: Dimension of the state vector.
    ///   - observationSize: Dimension of the observation vector.
    /// - Throws: `ForecastError.invalidParameter` if dimensions <= 0.
    public init(stateSize: Int, observationSize: Int) throws {
        guard stateSize > 0 else {
            throw ForecastError.invalidParameter("KalmanFilter stateSize must be > 0, got \(stateSize)")
        }
        guard observationSize > 0 else {
            throw ForecastError.invalidParameter("KalmanFilter observationSize must be > 0, got \(observationSize)")
        }
        self.stateSize = stateSize
        self.observationSize = observationSize
    }

    /// Sets the state transition matrix F (stateSize x stateSize).
    /// - Parameters:
    ///   - matrix: 2D numerical matrix of values.
    /// - Throws: `ForecastError` if series length is insufficient, values contain NaNs, or model is unfitted.
    public func setTransitionMatrix(_ matrix: [[Double]]) throws {
        try validateMatrixDimensions(matrix, expectedRows: stateSize, expectedCols: stateSize)
        self.F = flatten(matrix)
    }

    /// Sets the observation matrix H (observationSize x stateSize).
    /// - Parameters:
    ///   - matrix: 2D numerical matrix of values.
    /// - Throws: `ForecastError` if series length is insufficient, values contain NaNs, or model is unfitted.
    public func setObservationMatrix(_ matrix: [[Double]]) throws {
        try validateMatrixDimensions(matrix, expectedRows: observationSize, expectedCols: stateSize)
        self.H = flatten(matrix)
    }

    /// Sets the process noise covariance matrix Q (stateSize x stateSize).
    /// - Parameters:
    ///   - matrix: 2D numerical matrix of values.
    /// - Throws: `ForecastError` if series length is insufficient, values contain NaNs, or model is unfitted.
    public func setProcessNoise(_ matrix: [[Double]]) throws {
        try validateCovarianceMatrix(matrix, size: stateSize)
        self.Q = flatten(matrix)
    }

    /// Sets the measurement noise covariance matrix R (observationSize x observationSize).
    /// - Parameters:
    ///   - matrix: 2D numerical matrix of values.
    /// - Throws: `ForecastError` if series length is insufficient, values contain NaNs, or model is unfitted.
    public func setMeasurementNoise(_ matrix: [[Double]]) throws {
        try validateCovarianceMatrix(matrix, size: observationSize)
        self.R = flatten(matrix)
    }

    /// Sets the initial state mean vector and covariance matrix.
    /// - Parameters:
    ///   - mean: Mean vector or scalar.
    ///   - covariance: Covariance matrix structure.
    /// - Throws: `ForecastError` if series length is insufficient, values contain NaNs, or model is unfitted.
    public func setInitialState(mean: [Double], covariance: [[Double]]) throws {
        guard mean.count == stateSize else {
            throw ForecastError.matrixDimensionMismatch(
                expectedRows: stateSize, expectedCols: 1,
                gotRows: mean.count, gotCols: 1
            )
        }
        if mean.contains(where: { $0.isNaN }) { throw ForecastError.containsNaN }
        if mean.contains(where: { $0.isInfinite }) { throw ForecastError.containsInfinity }
        try validateCovarianceMatrix(covariance, size: stateSize)
        self.x0 = mean
        self.P0 = flatten(covariance)
        self.x = mean
        self.P = self.P0
        self.isInitialized = true
    }

    /// Runs Kalman Filter forward over a sequence of observation vectors.
    ///
    /// ## Numerical Robustness
    /// If innovation covariance matrix $S_k = H P_{k|k-1} H^T + R$ becomes singular or ill-conditioned
    /// (for instance, in noise-free sensor regimes or redundant measurements), the inversion automatically falls back to
    /// computing the Moore-Penrose pseudo-inverse via Singular Value Decomposition (SVD), preventing unexpected singular
    /// matrix crashes.
    ///
    /// - Parameter observations: An array of $m$-dimensional observation vectors.
    /// - Returns: An array of filtered ``KalmanState`` estimates for each time step.
    /// - Throws: `ForecastError.matrixDimensionMismatch` if observation dimension does not match `observationSize`.
    public func filter(observations: [[Double]]) throws -> [KalmanState] {
        try checkInitialization()

        let n = stateSize
        let m = observationSize
        var states: [KalmanState] = []
        states.reserveCapacity(observations.count)

        let FT = transposeFlat(F, rows: n, cols: n)
        let HT = transposeFlat(H, rows: m, cols: n)
        let I = identityFlat(n)

        var curX = self.x
        var curP = self.P

        for z in observations {
            guard z.count == m else {
                throw ForecastError.matrixDimensionMismatch(
                    expectedRows: m, expectedCols: 1,
                    gotRows: z.count, gotCols: 1
                )
            }
            if z.contains(where: { $0.isNaN }) { throw ForecastError.containsNaN }
            if z.contains(where: { $0.isInfinite }) { throw ForecastError.containsInfinity }

            // 1. Predict
            // xPred = F * x
            let xPred = matVecMulFlat(F, rows: n, cols: n, vec: curX)
            // PPred = F * P * F^T + Q
            let FP = matMulFlat(F, rA: n, cA: n, curP, rB: n, cB: n)
            let FPFT = matMulFlat(FP, rA: n, cA: n, FT, rB: n, cB: n)
            let PPred = vecAddFlat(FPFT, Q)

            // 2. Innovation
            // y = z - H * xPred
            let HxPred = matVecMulFlat(H, rows: m, cols: n, vec: xPred)
            let y = vecSubFlat(z, HxPred)

            // Innovation covariance S = H * PPred * H^T + R
            let HP = matMulFlat(H, rA: m, cA: n, PPred, rB: n, cB: n)
            let HPHT = matMulFlat(HP, rA: m, cA: n, HT, rB: n, cB: m)
            let S = vecAddFlat(HPHT, R)

            // SInv
            let SInv = try matInverseFlat(S, n: m)

            // Kalman gain K = PPred * H^T * SInv (n x m)
            let PPredHT = matMulFlat(PPred, rA: n, cA: n, HT, rB: n, cB: m)
            let K = matMulFlat(PPredHT, rA: n, cA: m, SInv, rB: m, cB: m)

            // Updated state: x = xPred + K * y
            let Ky = matVecMulFlat(K, rows: n, cols: m, vec: y)
            curX = vecAddFlat(xPred, Ky)

            // Updated covariance (Joseph form): P = (I - K*H) * PPred * (I - K*H)^T + K * R * K^T
            let KH = matMulFlat(K, rA: n, cA: m, H, rB: m, cB: n)
            let IMinusKH = vecSubFlat(I, KH)
            let IMinusKHT = transposeFlat(IMinusKH, rows: n, cols: n)
            let term1_temp = matMulFlat(IMinusKH, rA: n, cA: n, PPred, rB: n, cB: n)
            let term1 = matMulFlat(term1_temp, rA: n, cA: n, IMinusKHT, rB: n, cB: n)

            let KR = matMulFlat(K, rA: n, cA: m, R, rB: m, cB: m)
            let KT = transposeFlat(K, rows: n, cols: m)
            let term2 = matMulFlat(KR, rA: n, cA: m, KT, rB: m, cB: n)

            curP = vecAddFlat(term1, term2)

            states.append(KalmanState(mean: curX, covariance: unflatten(curP, rows: n, cols: n)))
        }

        self.x = curX
        self.P = curP

        return states
    }

    /// RTS (Rauch-Tung-Striebel) smoother.
    /// - Parameters:
    ///   - observations: Array of sequential measurement observations.
    /// - Throws: `ForecastError` if series length is insufficient, values contain NaNs, or model is unfitted.
    /// - Returns: Updated state estimate or Kalman filtered series.
    public func smooth(observations: [[Double]]) throws -> [KalmanState] {
        try checkInitialization()

        let nObs = observations.count
        guard nObs > 0 else { return [] }

        let n = stateSize
        let m = observationSize
        let FT = transposeFlat(F, rows: n, cols: n)
        let HT = transposeFlat(H, rows: m, cols: n)
        let I = identityFlat(n)

        // Forward pass starting from initial conditions (H-11)
        var curX = self.x0
        var curP = self.P0

        var xFilt: [[Double]] = []
        var PFilt: [[Double]] = []
        var xPred: [[Double]] = []
        var PPred: [[Double]] = []

        xFilt.reserveCapacity(nObs)
        PFilt.reserveCapacity(nObs)
        xPred.reserveCapacity(nObs)
        PPred.reserveCapacity(nObs)

        for z in observations {
            // H-12: Observation dimension validation
            guard z.count == m else {
                throw ForecastError.matrixDimensionMismatch(
                    expectedRows: m, expectedCols: 1,
                    gotRows: z.count, gotCols: 1
                )
            }
            if z.contains(where: { $0.isNaN }) { throw ForecastError.containsNaN }
            if z.contains(where: { $0.isInfinite }) { throw ForecastError.containsInfinity }

            let xp = matVecMulFlat(F, rows: n, cols: n, vec: curX)
            let FP = matMulFlat(F, rA: n, cA: n, curP, rB: n, cB: n)
            let FPFT = matMulFlat(FP, rA: n, cA: n, FT, rB: n, cB: n)
            let Pp = vecAddFlat(FPFT, Q)

            xPred.append(xp)
            PPred.append(Pp)

            let Hxp = matVecMulFlat(H, rows: m, cols: n, vec: xp)
            let y = vecSubFlat(z, Hxp)
            let HP = matMulFlat(H, rA: m, cA: n, Pp, rB: n, cB: n)
            let HPHT = matMulFlat(HP, rA: m, cA: n, HT, rB: n, cB: m)
            let S = vecAddFlat(HPHT, R)
            let SInv = try matInverseFlat(S, n: m)
            let PHT = matMulFlat(Pp, rA: n, cA: n, HT, rB: n, cB: m)
            let K = matMulFlat(PHT, rA: n, cA: m, SInv, rB: m, cB: m)

            let Ky = matVecMulFlat(K, rows: n, cols: m, vec: y)
            curX = vecAddFlat(xp, Ky)

            let KH = matMulFlat(K, rA: n, cA: m, H, rB: m, cB: n)
            let IMinusKH = vecSubFlat(I, KH)
            let IMinusKHT = transposeFlat(IMinusKH, rows: n, cols: n)
            let term1_temp = matMulFlat(IMinusKH, rA: n, cA: n, Pp, rB: n, cB: n)
            let term1 = matMulFlat(term1_temp, rA: n, cA: n, IMinusKHT, rB: n, cB: n)
            let KR = matMulFlat(K, rA: n, cA: m, R, rB: m, cB: m)
            let KT = transposeFlat(K, rows: n, cols: m)
            let term2 = matMulFlat(KR, rA: n, cA: m, KT, rB: m, cB: n)
            curP = vecAddFlat(term1, term2)

            xFilt.append(curX)
            PFilt.append(curP)
        }

        // Backward pass
        var xSmooth = xFilt
        var PSmooth = PFilt

        for t in (0..<(nObs - 1)).reversed() {
            let PpNextInv = try matInverseFlat(PPred[t + 1], n: n)
            let PFT = matMulFlat(PFilt[t], rA: n, cA: n, FT, rB: n, cB: n)
            let C = matMulFlat(PFT, rA: n, cA: n, PpNextInv, rB: n, cB: n)
            let CT = transposeFlat(C, rows: n, cols: n)

            let dx = vecSubFlat(xSmooth[t + 1], xPred[t + 1])
            let Cdx = matVecMulFlat(C, rows: n, cols: n, vec: dx)
            xSmooth[t] = vecAddFlat(xFilt[t], Cdx)

            let dP = vecSubFlat(PSmooth[t + 1], PPred[t + 1])
            let CdP = matMulFlat(C, rA: n, cA: n, dP, rB: n, cB: n)
            let CdPCT = matMulFlat(CdP, rA: n, cA: n, CT, rB: n, cB: n)
            PSmooth[t] = vecAddFlat(PFilt[t], CdPCT)
        }

        return (0..<nObs).map {
            KalmanState(mean: xSmooth[$0], covariance: unflatten(PSmooth[$0], rows: n, cols: n))
        }
    }

    /// Predict one step ahead.
    /// - Throws: `ForecastError` if series length is insufficient, values contain NaNs, or model is unfitted.
    /// - Returns: Updated state estimate or Kalman filtered series.
    public func predict() throws -> KalmanState {
        try checkInitialization()
        let n = stateSize
        let FT = transposeFlat(F, rows: n, cols: n)
        let xp = matVecMulFlat(F, rows: n, cols: n, vec: x)
        let FP = matMulFlat(F, rA: n, cA: n, P, rB: n, cB: n)
        let FPFT = matMulFlat(FP, rA: n, cA: n, FT, rB: n, cB: n)
        let Pp = vecAddFlat(FPFT, Q)
        return KalmanState(mean: xp, covariance: unflatten(Pp, rows: n, cols: n))
    }

    // MARK: - Private matrix math helpers (Flat buffer implementations)

    private func checkInitialization() throws {
        guard isInitialized else { throw ForecastError.notFitted }
        guard !F.isEmpty, !H.isEmpty, !Q.isEmpty, !R.isEmpty else {
            throw ForecastError.notFitted
        }
    }

    private func validateMatrixDimensions(_ mat: [[Double]], expectedRows: Int, expectedCols: Int) throws {
        guard mat.count == expectedRows else {
            throw ForecastError.matrixDimensionMismatch(
                expectedRows: expectedRows, expectedCols: expectedCols,
                gotRows: mat.count, gotCols: mat.first?.count ?? 0
            )
        }
        for row in mat {
            guard row.count == expectedCols else {
                throw ForecastError.matrixDimensionMismatch(
                    expectedRows: expectedRows, expectedCols: expectedCols,
                    gotRows: mat.count, gotCols: row.count
                )
            }
            if row.contains(where: { $0.isNaN }) {
                throw ForecastError.containsNaN
            }
            if row.contains(where: { $0.isInfinite }) {
                throw ForecastError.containsInfinity
            }
        }
    }

    private func validateCovarianceMatrix(_ matrix: [[Double]], size: Int) throws {
        try validateMatrixDimensions(matrix, expectedRows: size, expectedCols: size)
        for i in 0..<size {
            guard matrix[i][i] >= 0.0 else {
                throw ForecastError.invalidParameter("Covariance diagonal elements must be non-negative, got \(matrix[i][i]) at (\(i), \(i))")
            }
            for j in (i + 1)..<size {
                let diff = abs(matrix[i][j] - matrix[j][i])
                let scale = max(abs(matrix[i][j]), abs(matrix[j][i]), 1.0)
                guard diff <= 1e-6 * scale else {
                    throw ForecastError.invalidParameter("Covariance matrix must be symmetric, mismatch between (\(i), \(j))=\(matrix[i][j]) and (\(j), \(i))=\(matrix[j][i])")
                }
            }
        }
    }

    private func flatten(_ matrix: [[Double]]) -> [Double] {
        var flat = [Double]()
        let r = matrix.count
        let c = matrix.first?.count ?? 0
        flat.reserveCapacity(r * c)
        for row in matrix {
            flat.append(contentsOf: row)
        }
        return flat
    }

    private func unflatten(_ flat: [Double], rows: Int, cols: Int) -> [[Double]] {
        var result = [[Double]]()
        result.reserveCapacity(rows)
        for r in 0..<rows {
            let start = r * cols
            result.append(Array(flat[start..<(start + cols)]))
        }
        return result
    }

    private func matMulFlat(_ A: [Double], rA: Int, cA: Int, _ B: [Double], rB: Int, cB: Int) -> [Double] {
        var C = [Double](repeating: 0.0, count: rA * cB)
        forecast_dgemm(
            CblasRowMajor, CblasNoTrans, CblasNoTrans,
            rA, cB, cA,
            1.0, A, cA,
            B, cB,
            0.0, &C, cB
        )
        return C
    }

    private func matVecMulFlat(_ A: [Double], rows: Int, cols: Int, vec: [Double]) -> [Double] {
        var result = [Double](repeating: 0.0, count: rows)
        forecast_dgemv(
            CblasRowMajor, CblasNoTrans,
            rows, cols,
            1.0, A, cols,
            vec, 1,
            0.0, &result, 1
        )
        return result
    }

    private func transposeFlat(_ A: [Double], rows: Int, cols: Int) -> [Double] {
        var result = [Double](repeating: 0.0, count: rows * cols)
        for r in 0..<rows {
            for c in 0..<cols {
                result[c * rows + r] = A[r * cols + c]
            }
        }
        return result
    }

    private func vecAddFlat(_ a: [Double], _ b: [Double]) -> [Double] {
        var result = [Double](repeating: 0.0, count: a.count)
        vDSP.add(a, b, result: &result)
        return result
    }

    private func vecSubFlat(_ a: [Double], _ b: [Double]) -> [Double] {
        var result = [Double](repeating: 0.0, count: a.count)
        vDSP.subtract(a, b, result: &result)
        return result
    }

    private func identityFlat(_ size: Int) -> [Double] {
        var mat = [Double](repeating: 0.0, count: size * size)
        for i in 0..<size {
            mat[i * size + i] = 1.0
        }
        return mat
    }

    private func matInverseFlat(_ A: [Double], n: Int) throws -> [Double] {
        var AColMajor = [Double](repeating: 0.0, count: n * n)
        for r in 0..<n {
            for c in 0..<n {
                AColMajor[c * n + r] = A[r * n + c]
            }
        }

        var ipiv = [LAPACKInteger](repeating: 0, count: n)
        var identity = [Double](repeating: 0.0, count: n * n)
        for i in 0..<n {
            identity[i * n + i] = 1.0
        }

        var dimN = LAPACKInteger(n)
        var dimN2 = dimN
        var lda = dimN
        var ldb = dimN
        var info = LAPACKInteger(0)
        dgesv_wrapper(&dimN, &dimN2, &AColMajor, &lda, &ipiv, &identity, &ldb, &info)
        if info == 0 {
            var result = [Double](repeating: 0.0, count: n * n)
            for r in 0..<n {
                for c in 0..<n {
                    result[r * n + c] = identity[c * n + r]
                }
            }
            return result
        }

        // Fallback: Moore-Penrose pseudo-inverse via SVD (for singular or ill-conditioned covariance matrices)
        return try pseudoInverseFlat(A, n: n)
    }

    /// Computes the Moore-Penrose pseudo-inverse of an n x n matrix using SVD.
    ///
    /// ## Numerical Stability
    /// When innovation covariance matrices S = H*P*H^T + R are singular or ill-conditioned (e.g. noise-free sensors),
    /// this function ensures bounded Kalman gain computation without throwing unrecoverable singular matrix errors.
    internal func pseudoInverseFlat(_ A: [Double], n: Int, rcond: Double = 1e-15) throws -> [Double] {
        var AColMajor = [Double](repeating: 0.0, count: n * n)
        for r in 0..<n {
            for c in 0..<n {
                AColMajor[c * n + r] = A[r * n + c]
            }
        }

        var jobu = Int8(UnicodeScalar("A").value)
        var jobvt = Int8(UnicodeScalar("A").value)
        var m = LAPACKInteger(n)
        var nDim = LAPACKInteger(n)
        var lda = m
        var ldu = m
        var ldvt = nDim
        var s = [Double](repeating: 0.0, count: n)
        var u = [Double](repeating: 0.0, count: n * n)
        var vt = [Double](repeating: 0.0, count: n * n)
        var workQuery = 0.0
        var lwork: LAPACKInteger = -1
        var info: LAPACKInteger = 0

        dgesvd_wrapper(&jobu, &jobvt, &m, &nDim, &AColMajor, &lda, &s, &u, &ldu, &vt, &ldvt, &workQuery, &lwork, &info)
        guard info == 0 else { throw ForecastError.singularMatrix }

        lwork = max(1, LAPACKInteger(workQuery))
        var work = [Double](repeating: 0.0, count: Int(lwork))
        dgesvd_wrapper(&jobu, &jobvt, &m, &nDim, &AColMajor, &lda, &s, &u, &ldu, &vt, &ldvt, &work, &lwork, &info)
        guard info == 0 else { throw ForecastError.singularMatrix }

        let maxS = s[0]
        let threshold = max(maxS * rcond, 1e-15)
        var sInv = [Double](repeating: 0.0, count: n)
        for k in 0..<n {
            if s[k] > threshold {
                sInv[k] = 1.0 / s[k]
            }
        }

        var result = [Double](repeating: 0.0, count: n * n)
        for r in 0..<n {
            for c in 0..<n {
                var sum = 0.0
                for k in 0..<n {
                    if sInv[k] != 0.0 {
                        sum += vt[r * n + k] * sInv[k] * u[k * n + c]
                    }
                }
                result[r * n + c] = sum
            }
        }
        return result
    }
}


extension KalmanFilter {
    /// Convenience wrapper for incorporating a single measurement observation.
    ///
    /// - Parameter observation: Single measurement vector of length ``observationSize``.
    /// - Returns: Updated ``KalmanState`` after incorporating `observation`.
    /// - Throws: `ForecastError` if uninitialized, dimensions mismatch, or values are non-finite.
    public func step(observation: [Double]) throws -> KalmanState {
        try filter(observations: [observation])[0]
    }

    /// Pre-configured 1D constant-velocity model.
    /// - Parameters:
    ///   - processNoise: Process noise covariance scalar or matrix.
    ///   - measurementNoise: Measurement noise covariance scalar or matrix.
    /// - Throws: `ForecastError` if series length is insufficient, values contain NaNs, or model is unfitted.
    /// - Returns: Updated state estimate or Kalman filtered series.
    public static func oneDimensional(
        processNoise: Double,
        measurementNoise: Double
    ) async throws -> KalmanFilter {
        guard !processNoise.isNaN && !processNoise.isInfinite && processNoise >= 0.0 else {
            throw ForecastError.invalidParameter("processNoise must be finite and non-negative, got \(processNoise)")
        }
        guard !measurementNoise.isNaN && !measurementNoise.isInfinite && measurementNoise >= 0.0 else {
            throw ForecastError.invalidParameter("measurementNoise must be finite and non-negative, got \(measurementNoise)")
        }
        let kf = try KalmanFilter(stateSize: 2, observationSize: 1)

        try await kf.setTransitionMatrix([
            [1.0, 1.0],
            [0.0, 1.0]
        ])

        try await kf.setObservationMatrix([
            [1.0, 0.0]
        ])

        try await kf.setProcessNoise([
            [processNoise, 0.0],
            [0.0, processNoise]
        ])

        try await kf.setMeasurementNoise([
            [measurementNoise]
        ])

        try await kf.setInitialState(
            mean: [0.0, 0.0],
            covariance: [
                [10.0, 0.0],
                [0.0, 10.0]
            ]
        )

        return kf
    }
}

extension KalmanFilter: Persistable {
    /// Saves the full initialized `KalmanFilter` configuration and current running state (`x`, `P`, `x0`, `P0`, `F`, `H`, `Q`, `R`) to `url`.
    /// - Parameter url: Destination file URL.
    /// - Throws: `ForecastError.notFitted` if the filter has not been fully initialized, or an I/O / encoding error.
    public func save(to url: URL) async throws {
        try checkInitialization()
        let state = PersistedState(
            formatVersion: ForecastPersistence.currentFormatVersion,
            stateSize: stateSize,
            observationSize: observationSize,
            F: F,
            H: H,
            Q: Q,
            R: R,
            x: x,
            P: P,
            x0: x0,
            P0: P0,
            isInitialized: isInitialized
        )
        try ForecastPersistence.save(state, to: url)
    }

    /// Loads a previously saved `KalmanFilter` and restores both its initial conditions and current running filter state.
    /// - Parameter url: Source file URL written by ``save(to:)``.
    /// - Returns: A restored `KalmanFilter` ready to continue filtering or predict without resetting.
    /// - Throws: An error if reading, decoding, or state validation fails.
    public static func load(from url: URL) async throws -> KalmanFilter {
        let state = try ForecastPersistence.load(PersistedState.self, from: url)
        return try KalmanFilter(persistedState: state)
    }
}
