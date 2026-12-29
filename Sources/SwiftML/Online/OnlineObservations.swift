import Foundation

/// A single labeled observation for online regression models.
public struct OnlineRegressionObservation: Sendable, Codable, Equatable {
    /// Dense input feature vector.
    public let features: [Double]

    /// Scalar target value.
    public let target: Double

    /// Creates a regression observation.
    ///
    /// - Parameters:
    ///   - features: Dense input feature vector.
    ///   - target: Scalar ground-truth target value.
    public init(features: [Double], target: Double) {
        self.features = features
        self.target = target
    }
}

/// A single labeled observation for online classification models.
public struct OnlineClassificationObservation: Sendable, Codable, Equatable {
    /// Dense input feature vector.
    public let features: [Double]

    /// Discrete class label.
    public let label: Int

    /// Creates a classification observation.
    ///
    /// - Parameters:
    ///   - features: Dense input feature vector.
    ///   - label: Discrete ground-truth class label.
    public init(features: [Double], label: Int) {
        self.features = features
        self.label = label
    }
}

/// Shared pure-Swift symmetry and Cholesky positive-(semi)definiteness validators for row-major square matrices.
internal enum OnlineMatrixValidation {
    /// Checks whether a row-major `n × n` matrix contains only finite values and is symmetric within tolerance.
    static func isSymmetric(_ matrix: [Double], size n: Int, tolerance: Double = 1e-9) -> Bool {
        guard n > 0 else { return false }
        let (expected, overflow) = n.multipliedReportingOverflow(by: n)
        guard !overflow, matrix.count == expected else { return false }
        guard matrix.allSatisfy(\.isFinite) else { return false }
        for i in 0..<n {
            for j in (i + 1)..<n {
                let a = matrix[i * n + j]
                let b = matrix[j * n + i]
                let scale = 1.0 + max(abs(a), abs(b))
                if abs(a - b) > tolerance * scale {
                    return false
                }
            }
        }
        return true
    }

    /// Checks whether a row-major symmetric `n × n` matrix is positive definite (or positive semidefinite) via Cholesky factorization.
    ///
    /// - Parameters:
    ///   - matrix: Row-major square matrix buffer.
    ///   - n: Matrix dimension.
    ///   - strict: When `true`, requires strictly positive Cholesky pivots (`> 0`).
    ///     When `false`, allows zero pivots up to `-tolerance` (PSD).
    ///   - tolerance: Allowed rounding tolerance for PSD checks.
    /// - Returns: `true` if the matrix passes symmetry and Cholesky pivot checks.
    static func isPositiveDefinite(
        _ matrix: [Double],
        size n: Int,
        strict: Bool = true,
        tolerance: Double = 1e-12
    ) -> Bool {
        guard isSymmetric(matrix, size: n) else { return false }
        var lower = [Double](repeating: 0.0, count: n * n)
        for i in 0..<n {
            for j in 0...i {
                var sum = 0.5 * (matrix[i * n + j] + matrix[j * n + i])
                for k in 0..<j {
                    sum -= lower[i * n + k] * lower[j * n + k]
                }
                guard sum.isFinite else { return false }
                if i == j {
                    if strict {
                        guard sum > 0.0 else { return false }
                        lower[i * n + j] = sum.squareRoot()
                    } else {
                        guard sum >= -tolerance else { return false }
                        lower[i * n + j] = max(0.0, sum).squareRoot()
                    }
                } else {
                    let diag = lower[j * n + j]
                    if diag == 0.0 {
                        guard abs(sum) <= tolerance else { return false }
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
