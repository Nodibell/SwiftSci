import Accelerate
import Foundation
#if canImport(MLX)
import MLX
#endif
import SwiftDataFrame
import SwiftPreprocessing

protocol PCANumericInput: Sendable {
    var rowCount: Int { get }
    var columnCount: Int { get }
    subscript(row: Int, column: Int) -> Double { get }
}

struct PCARows: PCANumericInput {
    let values: [[Double]]
    var rowCount: Int { values.count }
    var columnCount: Int { values[0].count }
    subscript(row: Int, column: Int) -> Double { values[row][column] }
}

struct PCAColumns: PCANumericInput {
    let batch: PreparedNumericBatch
    var rowCount: Int { batch.rowCount }
    var columnCount: Int { batch.columnCount }
    subscript(row: Int, column: Int) -> Double { batch.columns[column].values[row] }
}

extension PreparedNumericMatrix: PCANumericInput {}

struct PCAFitResult: Sendable {
    let mean: [Double]
    let components: [[Double]]
    let variance: [Double]
    let totalVariance: Double
}

enum PCAComputation {
    static func fit<Input: PCANumericInput>(_ input: Input, components k: Int,
                                            solver: SVDSolver, device: ExecutionDevice) throws -> PCAFitResult {
        #if canImport(MLX)
        if device != .cpu {
            for row in 0..<input.rowCount {
                for column in 0..<input.columnCount where !Float(input[row, column]).isFinite {
                    throw ClusterError.invalidParameter("PCA GPU input overflows Float.")
                }
            }
            return try Device.withDefaultDevice(.gpu) {
                try ScopedGPURead.withMatrix(rows: input.rowCount, columns: input.columnCount,
                                             value: { input[$0, $1] }) { array in
                    try fitGPU(array, rows: input.rowCount, components: k)
                }
            }
        }
        #endif
        let randomized: Bool
        switch solver {
        case .full: randomized = false
        case .randomized: randomized = true
        case .auto: randomized = Double(k) < 0.8 * Double(min(input.rowCount, input.columnCount))
        }
        var means = [Double](repeating: 0, count: input.columnCount)
        for row in 0..<input.rowCount {
            for column in 0..<input.columnCount { means[column] += input[row, column] }
        }
        if randomized {
            var inverse = 1.0 / Double(input.rowCount)
            vDSP_vsmulD(means, 1, &inverse, &means, 1, vDSP_Length(means.count))
        } else {
            for column in means.indices { means[column] /= Double(input.rowCount) }
        }
        var centered = [Double](repeating: 0, count: input.rowCount * input.columnCount)
        var sumSquares = 0.0
        for row in 0..<input.rowCount {
            var rowSquares = 0.0
            for column in 0..<input.columnCount {
                let value = input[row, column] - means[column]
                guard value.isFinite else { throw ClusterError.invalidParameter("PCA centering overflowed.") }
                centered[column * input.rowCount + row] = value
                if randomized { rowSquares += value * value }
            }
            if randomized { sumSquares += rowSquares }
        }
        let singular: [Double]
        var vectors: [[Double]]
        let total: Double
        if randomized {
            let result = try RandomizedSVD.compute(columnMajor: centered, rows: input.rowCount,
                                                   columns: input.columnCount, nComponents: k,
                                                   computeLeftVectors: false)
            singular = result.S
            vectors = result.Vt
            total = sumSquares
        } else {
            (singular, vectors) = try fullSVD(&centered, rows: input.rowCount, columns: input.columnCount, components: k)
            total = singular.reduce(0) { $0 + $1 * $1 }
        }
        var unused: [[Double]]? = nil
        RandomizedSVD.svdFlip(u: &unused, vt: &vectors, uBasedDecision: false)
        let scale = 1.0 / Double(max(1, input.rowCount - 1))
        // Preserve division on full SVD and reciprocal multiplication on randomized SVD.
        let variance = singular.prefix(k).map { randomized ? $0 * $0 * scale : ($0 * $0) / Double(max(1, input.rowCount - 1)) }
        let totalVariance = randomized ? total * scale : total / Double(max(1, input.rowCount - 1))
        return PCAFitResult(mean: means, components: vectors, variance: variance, totalVariance: totalVariance)
    }

    static func score<Input: PCANumericInput>(_ input: Input, row: Int, component: Int,
                                              fitted: PCAFitResult) -> Double {
        var sum = 0.0
        for column in fitted.mean.indices {
            sum += (input[row, column] - fitted.mean[column]) * fitted.components[component][column]
        }
        return sum
    }

    private static func fullSVD(_ values: inout [Double], rows: Int, columns: Int,
                                components k: Int) throws -> ([Double], [[Double]]) {
        let layout = try PCAFullSVDLayout(rows: rows, columns: columns)
        var job: Int8 = 83
        var m = layout.rows, n = layout.columns, lda = m, ldu = m
        let rank = layout.rank
        var ldvt = min(m, n), info: Int32 = 0, lwork: Int32 = -1
        var singular = [Double](repeating: 0, count: rank)
        var u = [Double](repeating: 0, count: layout.leftCount)
        var vt = [Double](repeating: 0, count: layout.rightCount)
        var iwork = [Int32](repeating: 0, count: layout.integerWorkspaceCount)
        var query = [Double](repeating: 0, count: 1)
        dgesdd_(&job, &m, &n, &values, &lda, &singular, &u, &ldu, &vt, &ldvt, &query, &lwork, &iwork, &info)
        guard info == 0 else { throw ClusterError.svdFailed(info: info) }
        guard let workspace = Int32(exactly: query[0]), workspace > 0 else {
            throw ClusterError.resourceLimitExceeded(resource: .backendWorkspace, detail: "PCA SVD workspace exceeds the LAPACK limits")
        }
        lwork = workspace
        var work = [Double](repeating: 0, count: Int(lwork))
        dgesdd_(&job, &m, &n, &values, &lda, &singular, &u, &ldu, &vt, &ldvt, &work, &lwork, &iwork, &info)
        guard info == 0 else { throw ClusterError.svdFailed(info: info) }
        let vectors = (0..<k).map { component in
            (0..<columns).map { column in vt[column * rank + component] }
        }
        return (singular, vectors)
    }

    #if canImport(MLX)
    /// GPU fit through the covariance matrix: the GPU forms `XᵀX` (p × p) from the centered input, and LAPACK
    /// eigen-decomposes it in Double on the CPU.
    ///
    /// It replaced a full SVD on MLX's CPU stream, which also formed the n × n `U`: slower than the CPU path at every
    /// size, and at 20,000 rows on an iPhone the GPU command buffer waiting on it tripped iOS's GPU watchdog, which
    /// ends the app.
    private static func fitGPU(_ input: MLXArray, rows: Int, components k: Int) throws -> PCAFitResult {
        let means = input.mean(axis: 0)
        let centered = input - means
        let gram = matmul(centered.transposed(), centered)
        eval(means, gram)
        let mean = means.asArray(Float.self).map(Double.init)
        let p = gram.shape[0]
        var matrix = gram.asArray(Float.self).map(Double.init)   // symmetric, so row- and column-major agree
        let (eigenvalues, eigenvectors) = try symmetricEigen(&matrix, size: p)
        // Ascending → descending; rounding can leave tiny negative eigenvalues.
        let order = Array((0..<p).reversed())
        var components = order.prefix(k).map { index in
            (0..<p).map { column in eigenvectors[index * p + column] }
        }
        var unused: [[Double]]? = nil
        RandomizedSVD.svdFlip(u: &unused, vt: &components, uBasedDecision: false)
        let divisor = Double(max(1, rows - 1))
        let trace = (0..<p).reduce(0.0) { $0 + matrix[$1 * p + $1] }
        return PCAFitResult(mean: mean, components: components,
                            variance: order.prefix(k).map { max(0, eigenvalues[$0]) / divisor },
                            totalVariance: max(0, trace) / divisor)
    }

    /// Eigenvalues (ascending) and eigenvectors (eigenvector `i` at `[i * size ..< (i + 1) * size]`) of a symmetric
    /// matrix, with LAPACK's `dsyevd`. `values` holds the matrix on entry; its diagonal is restored on return.
    private static func symmetricEigen(_ values: inout [Double], size: Int) throws -> ([Double], [Double]) {
        let diagonal = (0..<size).map { values[$0 * size + $0] }
        var a = values
        var jobz: Int8 = 86, uplo: Int8 = 85   // "V", "U"
        var n = __LAPACK_int(size), lda = __LAPACK_int(size), info: __LAPACK_int = 0
        var w = [Double](repeating: 0, count: size)
        var lwork: __LAPACK_int = -1, liwork: __LAPACK_int = -1
        var workQuery = [Double](repeating: 0, count: 1), iworkQuery = [__LAPACK_int](repeating: 0, count: 1)
        dsyevd_(&jobz, &uplo, &n, &a, &lda, &w, &workQuery, &lwork, &iworkQuery, &liwork, &info)
        guard info == 0 else { throw ClusterError.svdFailed(info: Int32(info)) }
        lwork = __LAPACK_int(workQuery[0]); liwork = iworkQuery[0]
        var work = [Double](repeating: 0, count: Int(lwork)), iwork = [__LAPACK_int](repeating: 0, count: Int(liwork))
        dsyevd_(&jobz, &uplo, &n, &a, &lda, &w, &work, &lwork, &iwork, &liwork, &info)
        guard info == 0 else { throw ClusterError.svdFailed(info: Int32(info)) }
        for i in 0..<size { values[i * size + i] = diagonal[i] }
        return (w, a)   // column-major: eigenvector i is column i, i.e. a[i * size ..< (i + 1) * size]
    }
    #endif
}
