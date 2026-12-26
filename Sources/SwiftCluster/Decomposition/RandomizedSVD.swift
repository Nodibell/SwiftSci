import Foundation
import Accelerate

/// Randomized Singular Value Decomposition using the Halko et al. (2011) algorithm.
///
/// Computes an approximate rank-k SVD of an M×N matrix A:
///   A ≈ U * diag(S) * Vᵀ
///
/// where U is M×k orthonormal, S is k-vector of singular values, Vᵀ is k×N.
///
/// ## Complexity
/// Range sketch + power iterations + projection run in \(O(M \cdot N \cdot l \cdot (q + 1))\) floating-point work
/// (with QR on an \(M \times l\) sketch and exact SVD on an \(l \times N\) core matrix, where \(l = \min(\min(M, N), k + p)\)),
/// dramatically faster than full `dgesdd_` \(O(M \cdot N \cdot \min(M, N))\) when \(k \ll \min(M, N)\).
///
/// ## Algorithm (Halko 2011)
/// 1. Draw random Gaussian matrix \(\Omega \in \mathbb{R}^{N \times l}\) where \(l = \min(\min(M, N), k + p)\).
/// 2. Compute range sketch \(Y = A \cdot \Omega\) via BLAS `dgemm` with \(q\) subspace power iterations.
/// 3. Orthonormalize \(Y\) via thin QR (`dgeqrf` + `dorgqr`).
/// 4. Project \(B = Q^T \cdot A\) (small \(l \times N\) matrix).
/// 5. Compute small exact SVD of \(B\) with `dgesdd_`.
/// 6. Back-project left singular vectors: \(U = Q \cdot \tilde{U}\).
///
/// ## Accuracy
/// Probabilistic error follows Halko, Martinsson, & Tropp (2011) bounds governed by singular-value decay,
/// oversampling `nOversamples` (`p`), and power iterations `nPowerIter` (`q`); this is not an unconditional
/// deterministic \(1 + \varepsilon\) guarantee for flat or slow-decay spectra.
///
/// ## Reference
/// Halko N., Martinsson P.G., Tropp J.A. (2011). Finding Structure with Randomness:
/// Probabilistic Algorithms for Constructing Approximate Matrix Decompositions.
/// SIAM Review 53(2):217–288.
public enum RandomizedSVD {

    /// Result of a Randomized SVD decomposition.
    public struct Result {
        /// Left singular vectors, shape [M, k].
        public let U: [[Double]]
        /// Singular values, shape [k] (descending).
        public let S: [Double]
        /// Right singular vectors (transposed), shape [k, N].
        public let Vt: [[Double]]
    }

    /// Computes an approximate rank-k SVD of matrix X (row-major, M rows × N cols).
    ///
    /// - Parameters:
    ///   - X: Input matrix, shape [M, N], row-major.
    ///   - k: Number of singular values/vectors to compute (`nComponents`).
    ///   - p: Extra random sketch columns (`nOversamples`, default `10`) for probabilistic accuracy; clamped so `k + p <= min(M, N)`.
    ///   - q: Number of subspace power iterations (`nPowerIter`, default `2`) to tighten spectral approximation on slower-decaying spectra.
    ///   - seed: Seed for deterministic random sketch (default `42`).
    /// - Returns: `RandomizedSVD.Result` with U [M×k], S [k], Vt [k×N].
    /// - Throws: `SwiftMLError`, `ClusterError`, or `RandomizedSVDError` if dimensions or parameters are invalid.
    public static func compute(
        X: [[Double]],
        nComponents k: Int,
        nOversamples p: Int = 10,
        nPowerIter q: Int = 2,
        seed: UInt64 = 42
    ) throws -> Result {
        guard !X.isEmpty, !X[0].isEmpty else {
            throw RandomizedSVDError.invalidDimensions(rows: X.count, cols: X.first?.count ?? 0)
        }
        let rows = X.count, columns = X[0].count
        guard X.allSatisfy({ $0.count == columns }) else {
            throw RandomizedSVDError.invalidDimensions(rows: rows, cols: columns)
        }
        var values = [Double](repeating: 0, count: rows * columns)
        for row in 0..<rows {
            for column in 0..<columns { values[column * rows + row] = X[row][column] }
        }
        return try compute(columnMajor: values, rows: rows, columns: columns, nComponents: k,
                           nOversamples: p, nPowerIter: q, seed: seed, computeLeftVectors: true)
    }

    // PCA needs only right vectors; public compute still returns complete U, S and Vt.
    static func compute(columnMajor A: [Double], rows M: Int, columns N: Int,
                        nComponents k: Int, nOversamples p: Int = 10,
                        nPowerIter q: Int = 2, seed: UInt64 = 42,
                        computeLeftVectors: Bool) throws -> Result {
        let (count, overflow) = M.multipliedReportingOverflow(by: N)
        guard M > 0, N > 0, M <= Int32.max, N <= Int32.max, !overflow, A.count == count else {
            throw RandomizedSVDError.invalidDimensions(rows: M, cols: N)
        }
        guard k > 0, k <= min(M, N) else {
            throw RandomizedSVDError.invalidComponents(k: k, minDim: min(M, N))
        }
        let (sketch, sketchOverflow) = k.addingReportingOverflow(p)
        guard p >= 0, q >= 0, !sketchOverflow else {
            throw ClusterError.invalidParameter("Randomized SVD requires nonnegative oversampling and power iterations.")
        }
        let l = min(sketch, min(M, N))

        // --- Step 1: Random Gaussian sketch Ω ∈ ℝ^{N×l} (column-major) ---
        let omega = randomGaussian(count: N * l, seed: seed)

        // --- Step 2: Y = A·Ω  →  shape [M×l] (column-major) ---
        // dgemm: C = alpha*A*B + beta*C
        // A is M×N colmaj, Omega is N×l colmaj → Y is M×l colmaj
        var Y = [Double](repeating: 0.0, count: M * l)
        let mInt = Int32(M), nInt = Int32(l), kInt = Int32(N)
        let alpha = 1.0, beta = 0.0
        let ldA = Int32(M), ldOm = Int32(N), ldY = Int32(M)
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    mInt, nInt, kInt,
                    alpha, A, ldA,
                    omega, ldOm,
                    beta, &Y, ldY)

        // --- Power iterations: Y = (A·Aᵀ)^q · Y for better spectral decay ---
        for _ in 0..<q {
            // Z = Aᵀ·Y  → shape [N×l]
            var Z = [Double](repeating: 0.0, count: N * l)
            let mZ = Int32(N), nZ = Int32(l), kZ = Int32(M)
            let ldAT = Int32(M), ldZ = Int32(N)
            cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                        mZ, nZ, kZ,
                        alpha, A, ldAT,
                        Y, ldY,
                        beta, &Z, ldZ)
            // Y = A·Z  → back to [M×l]
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                        mInt, nInt, kInt,
                        alpha, A, ldA,
                        Z, ldZ,
                        beta, &Y, ldY)
        }

        // --- Step 3: QR decompose Y → Q [M×l], R [l×l] ---
        var tau = [Double](repeating: 0.0, count: l)
        var infoInt = Int32(0)
        var mLap = Int32(M), nLap = Int32(l), ldLap = Int32(M)
        var lwork = Int32(-1)
        var workQ = [Double](repeating: 0.0, count: 1)
        dgeqrf_(&mLap, &nLap, &Y, &ldLap, &tau, &workQ, &lwork, &infoInt)
        guard infoInt == 0 else { throw ClusterError.svdFailed(info: infoInt) }
        guard let workspace = Int32(exactly: workQ[0]), workspace > 0 else {
            throw ClusterError.resourceLimitExceeded(resource: .backendWorkspace, detail: "Randomized SVD QR workspace exceeds the LAPACK limits")
        }
        lwork = workspace
        var work = [Double](repeating: 0.0, count: Int(lwork))
        dgeqrf_(&mLap, &nLap, &Y, &ldLap, &tau, &work, &lwork, &infoInt)

        guard infoInt == 0 else { throw ClusterError.svdFailed(info: infoInt) }

        // Extract Q from Y (in-place Householder reflectors)
        var nQ = Int32(l)
        lwork = -1
        var workQR = [Double](repeating: 0.0, count: 1)
        dorgqr_(&mLap, &nQ, &nQ, &Y, &ldLap, &tau, &workQR, &lwork, &infoInt)
        guard infoInt == 0, let qrWorkspace = Int32(exactly: workQR[0]), qrWorkspace > 0 else {
            throw ClusterError.invalidParameter("Randomized SVD Q workspace is invalid.")
        }
        lwork = qrWorkspace
        var workQ2 = [Double](repeating: 0.0, count: Int(lwork))
        dorgqr_(&mLap, &nQ, &nQ, &Y, &ldLap, &tau, &workQ2, &lwork, &infoInt)
        guard infoInt == 0 else { throw ClusterError.svdFailed(info: infoInt) }
        let Q = Y  // Q is now M×l column-major

        // --- Step 4: B = Qᵀ·A  → shape [l×N] ---
        var B = [Double](repeating: 0.0, count: l * N)
        let mB = Int32(l), nB = Int32(N), kB = Int32(M)
        let ldQ = Int32(M), ldB = Int32(l)
        cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                    mB, nB, kB,
                    alpha, Q, ldQ,
                    A, ldA,
                    beta, &B, ldB)

        // --- Step 5: Small exact SVD of B [l×N] ---
        var jobz: Int8 = 83  // 'S'
        var mSVD = Int32(l), nSVD = Int32(N)
        var ldB2 = Int32(l)
        let minDim = min(l, N)
        var sVals = [Double](repeating: 0.0, count: minDim)
        var uMat = [Double](repeating: 0.0, count: l * minDim)
        var vtMat = [Double](repeating: 0.0, count: minDim * N)
        var ldU = Int32(l), ldVt = Int32(minDim)
        var iwork = [Int32](repeating: 0, count: 8 * minDim)
        lwork = -1
        var workSVD = [Double](repeating: 0.0, count: 1)
        dgesdd_(&jobz, &mSVD, &nSVD, &B, &ldB2,
                &sVals, &uMat, &ldU, &vtMat, &ldVt,
                &workSVD, &lwork, &iwork, &infoInt)
        guard infoInt == 0 else { throw ClusterError.svdFailed(info: infoInt) }
        guard let svdWorkspace = Int32(exactly: workSVD[0]), svdWorkspace > 0 else {
            throw ClusterError.resourceLimitExceeded(resource: .backendWorkspace, detail: "Randomized SVD workspace exceeds the LAPACK limits")
        }
        lwork = svdWorkspace
        var workFull = [Double](repeating: 0.0, count: Int(lwork))
        dgesdd_(&jobz, &mSVD, &nSVD, &B, &ldB2,
                &sVals, &uMat, &ldU, &vtMat, &ldVt,
                &workFull, &lwork, &iwork, &infoInt)

        guard infoInt == 0 else { throw ClusterError.svdFailed(info: infoInt) }
        var uRows = [[Double]]()
        if computeLeftVectors {
            var Ufull = [Double](repeating: 0.0, count: M * minDim)
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                        Int32(M), Int32(minDim), Int32(l),
                        alpha, Q, ldQ, uMat, ldU, beta, &Ufull, Int32(M))
            uRows.reserveCapacity(M)
            for r in 0..<M {
                var row = [Double](repeating: 0.0, count: k)
                for c in 0..<k { row[c] = Ufull[c * M + r] }
                uRows.append(row)
            }
        }

        let sTop = Array(sVals.prefix(k))

        var vtRows = [[Double]]()
        vtRows.reserveCapacity(k)
        for r in 0..<k {
            var row = [Double](repeating: 0.0, count: N)
            for c in 0..<N { row[c] = vtMat[c * minDim + r] }
            vtRows.append(row)
        }

        var uOpt: [[Double]]? = computeLeftVectors ? uRows : nil
        svdFlip(u: &uOpt, vt: &vtRows, uBasedDecision: false)

        return Result(U: uOpt ?? uRows, S: sTop, Vt: vtRows)
    }

    // MARK: – Sign Flipping (Deterministic SVD)

    /// Adjusts the columns of `u` and the rows of `vt` such that the largest absolute value
    /// in each row of `vt` (or column of `u`) is positive, matching `sklearn.utils.extmath.svd_flip`.
    ///
    /// This sign correction ensures deterministic outputs from SVD and PCA across different
    /// LAPACK/BLAS implementations and hardware backends.
    ///
    /// - Parameters:
    ///   - u: Inout optional left singular vectors matrix of shape `[M, K]`.
    ///   - vt: Inout right singular vectors transposed matrix of shape `[K, N]`.
    ///   - uBasedDecision: If `true`, the largest absolute value in each column of `u` determines the sign.
    ///     If `false` (default for PCA / Scikit-Learn convention), the largest absolute value in each row of `vt` determines the sign.
    public static func svdFlip(
        u: inout [[Double]]?,
        vt: inout [[Double]],
        uBasedDecision: Bool = false
    ) {
        if uBasedDecision {
            guard let uMatrix = u, !uMatrix.isEmpty else { return }
            let M = uMatrix.count
            let K = uMatrix[0].count
            for k in 0..<K {
                var maxVal = 0.0
                var maxSign = 1.0
                for r in 0..<M {
                    let val = uMatrix[r][k]
                    let absVal = abs(val)
                    if absVal > maxVal {
                        maxVal = absVal
                        maxSign = val < 0.0 ? -1.0 : 1.0
                    }
                }
                if maxSign < 0.0 {
                    for r in 0..<M {
                        u![r][k] = -u![r][k]
                    }
                    if k < vt.count {
                        for c in 0..<vt[k].count {
                            vt[k][c] = -vt[k][c]
                        }
                    }
                }
            }
        } else {
            let K = vt.count
            for k in 0..<K {
                guard !vt[k].isEmpty else { continue }
                var maxVal = 0.0
                var maxSign = 1.0
                for c in 0..<vt[k].count {
                    let val = vt[k][c]
                    let absVal = abs(val)
                    if absVal > maxVal {
                        maxVal = absVal
                        maxSign = val < 0.0 ? -1.0 : 1.0
                    }
                }
                if maxSign < 0.0 {
                    for c in 0..<vt[k].count {
                        vt[k][c] = -vt[k][c]
                    }
                    if var uMatrix = u, !uMatrix.isEmpty {
                        let M = uMatrix.count
                        for r in 0..<M {
                            if k < uMatrix[r].count {
                                uMatrix[r][k] = -uMatrix[r][k]
                            }
                        }
                        u = uMatrix
                    }
                }
            }
        }
    }

    // MARK: – Private Helpers

    /// Generates a pseudo-random Gaussian vector using Box-Muller transform and a simple LCG.
    private static func randomGaussian(count: Int, seed: UInt64) -> [Double] {
        var state = seed &+ 0x9E3779B97F4A7C15
        var result = [Double](repeating: 0.0, count: count)
        var i = 0
        while i < count - 1 {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            let u1 = Double(state >> 32) / Double(UInt32.max)
            state = state &* 6364136223846793005 &+ 1442695040888963407
            let u2 = Double(state >> 32) / Double(UInt32.max)
            let r = (-2.0 * log(max(u1, 1e-10))).squareRoot()
            let theta = 2.0 * Double.pi * u2
            result[i]     = r * cos(theta)
            result[i + 1] = r * sin(theta)
            i += 2
        }
        if i < count {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            result[i] = Double(state >> 32) / Double(UInt32.max) - 0.5
        }
        return result
    }
}

// MARK: - Error

/// Errors that can occur during Randomized SVD computation.
public enum RandomizedSVDError: Error {
    /// Raised when target rank k exceeds matrix bounds.
    case invalidComponents(k: Int, minDim: Int)
    /// Raised when matrix has zero rows or zero columns.
    case invalidDimensions(rows: Int, cols: Int)
}
