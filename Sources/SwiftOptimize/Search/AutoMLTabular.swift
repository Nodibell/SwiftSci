import Foundation
import SwiftDataFrame
import SwiftML

// MARK: - AutoMLDataProfile

/// Summary profile of a tabular ``DataFrame`` produced before AutoML training.
public struct AutoMLDataProfile: Sendable, Equatable {
    /// Total number of rows in the profiled ``DataFrame``.
    public let rowCount: Int
    /// Ordered list of numeric feature column names selected for training.
    public let featureColumns: [String]
    /// Name of the supervised target column.
    public let targetColumn: String
    /// Task type inferred from `targetColumn` (`.classification` or `.regression`).
    public let inferredTaskType: AutoMLTaskType
    /// Per-column count of missing (`nil` or `NaN`) entries across ``featureColumns`` for columns with missing values.
    public let missingValueCounts: [String: Int]
    /// Feature columns whose non-missing values have zero variance (at most one distinct finite value).
    public let constantColumns: [String]
    /// Potential target-leakage findings reported by ``TargetLeakageDetector``.
    public let leakageWarnings: [LeakageViolation]

    /// Creates a tabular data profile.
    /// - Parameters:
    ///   - rowCount: Number of rows in the dataset.
    ///   - featureColumns: Selected numeric feature column names.
    ///   - targetColumn: Target column name.
    ///   - inferredTaskType: Inferred supervised task type.
    ///   - missingValueCounts: Missing-value counts keyed by feature column name.
    ///   - constantColumns: Names of constant-valued feature columns.
    ///   - leakageWarnings: Target-leakage violations detected by ``TargetLeakageDetector``.
    public init(
        rowCount: Int,
        featureColumns: [String],
        targetColumn: String,
        inferredTaskType: AutoMLTaskType,
        missingValueCounts: [String: Int],
        constantColumns: [String],
        leakageWarnings: [LeakageViolation]
    ) {
        self.rowCount = rowCount
        self.featureColumns = featureColumns
        self.targetColumn = targetColumn
        self.inferredTaskType = inferredTaskType
        self.missingValueCounts = missingValueCounts
        self.constantColumns = constantColumns
        self.leakageWarnings = leakageWarnings
    }
}

// MARK: - AutoML + Tabular DataFrame

extension AutoML {

    /// Profiles a tabular ``DataFrame``, inspecting numeric feature columns, missing values, constant columns,
    /// inferred supervised task type, and ``TargetLeakageDetector`` warnings.
    /// - Parameters:
    ///   - dataFrame: Input tabular dataset.
    ///   - targetColumn: Name of the numeric target column.
    ///   - featureColumns: Optional explicit subset of feature column names. When `nil`, all numeric and boolean
    ///     columns other than `targetColumn` are selected in DataFrame column order.
    /// - Returns: An ``AutoMLDataProfile`` summarizing schema, missingness, constants, task type, and leakage warnings.
    /// - Throws: ``SwiftMLError/columnNotFound(_:)`` if `targetColumn` or any requested feature column is missing,
    ///   or ``AutoMLError`` if the dataset is empty, has non-numeric columns, missing target entries, or ambiguous target cardinality.
    public static func profile(
        dataFrame: DataFrame,
        targetColumn: String,
        featureColumns: [String]? = nil
    ) throws -> AutoMLDataProfile {
        let extracted = try extractTabularDataset(
            dataFrame: dataFrame,
            targetColumn: targetColumn,
            featureColumns: featureColumns,
            taskType: .auto,
            checkLeakage: true
        )
        return extracted.profile
    }

    /// Profiles `dataFrame`, records ``lastDataProfile``, and runs leak-free cross-validated AutoML search.
    ///
    /// Missing (`nil` / `NaN`) feature values and unscaled numeric columns are handled inside each CV fold via
    /// ``AutoMLPreprocessingConfiguration`` (with `"imputer"` and `"scaler"` dimensions included in search strategies)
    /// so no validation-fold statistics leak into training folds.
    /// - Parameters:
    ///   - dataFrame: Input tabular dataset.
    ///   - targetColumn: Name of the numeric target column.
    ///   - featureColumns: Optional explicit list of feature columns; defaults to all numeric/boolean columns excluding `targetColumn`.
    ///   - checkLeakage: When `true` (default), runs ``TargetLeakageDetector`` and stores any violations in ``lastDataProfile``.
    /// - Returns: Pooled out-of-fold ``EvaluationReport`` of the winning model configuration.
    /// - Throws: ``SwiftMLError`` or ``AutoMLError`` on invalid input, or `CancellationError` on task cancellation.
    public func fit(
        dataFrame: DataFrame,
        targetColumn: String,
        featureColumns: [String]? = nil,
        checkLeakage: Bool = true
    ) async throws -> EvaluationReport {
        let extracted = try Self.extractTabularDataset(
            dataFrame: dataFrame,
            targetColumn: targetColumn,
            featureColumns: featureColumns,
            taskType: taskType,
            checkLeakage: checkLeakage
        )
        return try await fitInternal(
            features: extracted.features,
            targets: extracted.targets,
            forcePreprocessingSearch: true,
            dataProfile: extracted.profile
        )
    }

    /// Refits the winning AutoML configuration on the full `dataFrame`, wrapping its fitted preprocessing pipeline
    /// and estimator inside ``ClassificationPipeline`` or ``RegressionPipeline``.
    /// - Parameters:
    ///   - dataFrame: Training ``DataFrame`` containing feature columns and `targetColumn`.
    ///   - targetColumn: Name of the numeric target column.
    ///   - featureColumns: Optional explicit feature columns. When `nil`, reuses the feature columns recorded in
    ///     ``lastDataProfile`` if `targetColumn` matches, or auto-selects numeric/boolean columns.
    /// - Returns: An ``AutoMLFittedModel`` that automatically imputes and scales raw features during inference.
    /// - Throws: ``AutoMLError`` if ``fit(dataFrame:targetColumn:featureColumns:checkLeakage:)`` has not been called
    ///   or if refitting fails.
    @discardableResult
    public func refitBestModel(
        dataFrame: DataFrame,
        targetColumn: String,
        featureColumns: [String]? = nil
    ) async throws -> AutoMLFittedModel {
        let resolvedColumns: [String]?
        if let featureColumns {
            resolvedColumns = featureColumns
        } else if let profile = lastDataProfile, profile.targetColumn == targetColumn {
            resolvedColumns = profile.featureColumns
        } else {
            resolvedColumns = nil
        }
        let extracted = try Self.extractTabularDataset(
            dataFrame: dataFrame,
            targetColumn: targetColumn,
            featureColumns: resolvedColumns,
            taskType: resolvedTaskType ?? taskType,
            checkLeakage: false
        )
        return try await refitBestModelInternal(
            features: extracted.features,
            targets: extracted.targets,
            featureNames: extracted.profile.featureColumns
        )
    }

    // MARK: - Internal Extraction Helpers

    internal struct ExtractedTabularDataset {
        let features: [[Double]]
        let targets: [Double]
        let profile: AutoMLDataProfile
    }

    internal static func extractTabularDataset(
        dataFrame: DataFrame,
        targetColumn: String,
        featureColumns: [String]?,
        taskType: AutoMLTaskType,
        checkLeakage: Bool
    ) throws -> ExtractedTabularDataset {
        let rowCount = dataFrame.rowCount
        guard rowCount > 0 else {
            throw AutoMLError.invalidInput("DataFrame must not be empty.")
        }
        guard let targetAnyColumn = dataFrame[column: targetColumn] else {
            throw SwiftMLError.columnNotFound(targetColumn)
        }

        let targetExtracted = try extractNumericColumn(targetAnyColumn)
        if targetExtracted.missingCount > 0 || targetExtracted.values.contains(where: { !$0.isFinite }) {
            throw AutoMLError.invalidInput("Target column '\(targetColumn)' contains missing or non-finite values.")
        }
        let targets = targetExtracted.values

        let isClassification = try resolveTaskType(targets: targets, requestedTaskType: taskType)
        let inferredTaskType: AutoMLTaskType = isClassification ? .classification : .regression

        let selectedColumns: [any AnyColumn]
        if let requested = featureColumns {
            guard !requested.isEmpty else {
                throw AutoMLError.invalidInput("featureColumns must not be empty.")
            }
            if requested.contains(targetColumn) {
                throw AutoMLError.invalidInput("featureColumns must not include target column '\(targetColumn)'.")
            }
            if Set(requested).count != requested.count {
                throw AutoMLError.invalidInput("featureColumns must not contain duplicate column names.")
            }
            var cols: [any AnyColumn] = []
            cols.reserveCapacity(requested.count)
            for name in requested {
                guard let col = dataFrame[column: name] else {
                    throw SwiftMLError.columnNotFound(name)
                }
                guard col.dtype.isNumeric || col.dtype == .boolean else {
                    throw AutoMLError.invalidInput("Feature column '\(name)' has non-numeric type \(col.dtype).")
                }
                cols.append(col)
            }
            selectedColumns = cols
        } else {
            selectedColumns = dataFrame.columns.filter { col in
                col.name != targetColumn && (col.dtype.isNumeric || col.dtype == .boolean)
            }
            guard !selectedColumns.isEmpty else {
                throw AutoMLError.invalidInput("DataFrame contains no numeric feature columns.")
            }
        }

        let resolvedNames = selectedColumns.map(\.name)
        var missingCounts: [String: Int] = [:]
        var constantColumns: [String] = []
        var columnVectors: [[Double]] = []
        var imputedColumnVectors: [[Double]] = []
        columnVectors.reserveCapacity(selectedColumns.count)
        imputedColumnVectors.reserveCapacity(selectedColumns.count)

        for col in selectedColumns {
            let extracted = try extractNumericColumn(col)
            if extracted.missingCount > 0 {
                missingCounts[col.name] = extracted.missingCount
            }
            let finiteVals = extracted.values.filter(\.isFinite)
            if Set(finiteVals).count <= 1 {
                constantColumns.append(col.name)
            }
            columnVectors.append(extracted.values)
            if checkLeakage {
                if extracted.missingCount == 0 {
                    imputedColumnVectors.append(extracted.values)
                } else {
                    let fillValue = finiteVals.isEmpty ? 0.0 : finiteVals.reduce(0.0, +) / Double(finiteVals.count)
                    imputedColumnVectors.append(extracted.values.map { $0.isFinite ? $0 : fillValue })
                }
            }
        }

        let colCount = selectedColumns.count
        var features = [[Double]](repeating: [Double](repeating: 0.0, count: colCount), count: rowCount)
        for colIdx in 0..<colCount {
            let values = columnVectors[colIdx]
            for rowIdx in 0..<rowCount {
                features[rowIdx][colIdx] = values[rowIdx]
            }
        }

        let leakageWarnings: [LeakageViolation]
        if checkLeakage && rowCount >= 2 {
            var auditMatrix = [[Double]](repeating: [Double](repeating: 0.0, count: colCount), count: rowCount)
            for colIdx in 0..<colCount {
                let values = imputedColumnVectors[colIdx]
                for rowIdx in 0..<rowCount {
                    auditMatrix[rowIdx][colIdx] = values[rowIdx]
                }
            }
            let report = try TargetLeakageDetector.audit(
                features: auditMatrix,
                featureNames: resolvedNames,
                targets: targets
            )
            leakageWarnings = report.violations
        } else {
            leakageWarnings = []
        }

        let profile = AutoMLDataProfile(
            rowCount: rowCount,
            featureColumns: resolvedNames,
            targetColumn: targetColumn,
            inferredTaskType: inferredTaskType,
            missingValueCounts: missingCounts,
            constantColumns: constantColumns,
            leakageWarnings: leakageWarnings
        )
        return ExtractedTabularDataset(features: features, targets: targets, profile: profile)
    }

    private static func extractNumericColumn(_ column: any AnyColumn) throws -> (values: [Double], missingCount: Int) {
        let count = column.count
        var result = [Double](repeating: .nan, count: count)
        var missing = 0

        if let col = column as? TypedColumn<Double> {
            for i in 0..<count {
                if let val = col[i], val.isFinite {
                    result[i] = val
                } else {
                    result[i] = .nan
                    missing += 1
                }
            }
        } else if let col = column as? TypedColumn<Float> {
            for i in 0..<count {
                if let val = col[i], val.isFinite {
                    result[i] = Double(val)
                } else {
                    result[i] = .nan
                    missing += 1
                }
            }
        } else if let col = column as? TypedColumn<Int> {
            for i in 0..<count {
                if let val = col[i] {
                    result[i] = Double(val)
                } else {
                    result[i] = .nan
                    missing += 1
                }
            }
        } else if let col = column as? TypedColumn<Int64> {
            for i in 0..<count {
                if let val = col[i] {
                    result[i] = Double(val)
                } else {
                    result[i] = .nan
                    missing += 1
                }
            }
        } else if let col = column as? TypedColumn<Int32> {
            for i in 0..<count {
                if let val = col[i] {
                    result[i] = Double(val)
                } else {
                    result[i] = .nan
                    missing += 1
                }
            }
        } else if let col = column as? TypedColumn<Bool> {
            for i in 0..<count {
                if let val = col[i] {
                    result[i] = val ? 1.0 : 0.0
                } else {
                    result[i] = .nan
                    missing += 1
                }
            }
        } else {
            throw AutoMLError.invalidInput("Column '\(column.name)' has unsupported non-numeric type \(column.dtype).")
        }

        return (values: result, missingCount: missing)
    }
}
