import Foundation
import SwiftML

// MARK: - AutoMLScalerChoice

/// Feature scaling strategy evaluated during leak-free AutoML preprocessing search.
///
/// Implemented as an extensible struct rather than a closed `enum` so additional
/// scalers can be added in `4.x` minor releases without breaking client `switch` statements.
public struct AutoMLScalerChoice: Sendable, Equatable, Hashable, Codable, CustomStringConvertible {
    /// Stable string identifier for the scaler choice.
    public let rawValue: String

    /// Textual representation of the scaler choice.
    public var description: String { rawValue }

    internal init(rawValue: String) {
        self.rawValue = rawValue
    }

    /// Leaves feature values unscaled after imputation.
    public static let none = AutoMLScalerChoice(rawValue: "none")
    /// Standardizes each feature to zero mean and unit variance using ``StandardScaler``.
    public static let standard = AutoMLScalerChoice(rawValue: "standard")
    /// Rescales each feature to `[0, 1]` using ``MinMaxScaler``.
    public static let minMax = AutoMLScalerChoice(rawValue: "minMax")
    /// Centers and scales each feature using median and interquartile range via ``RobustScaler``.
    public static let robust = AutoMLScalerChoice(rawValue: "robust")

    /// Decodes a scaler choice from a single-value string representation.
    /// - Parameter decoder: Decoder containing the string identifier.
    /// - Throws: `DecodingError` if the encoded value is not a valid string.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = try container.decode(String.self)
        self.rawValue = raw
    }

    /// Encodes the scaler choice as its stable string identifier.
    /// - Parameter encoder: Target encoder.
    /// - Throws: `EncodingError` if encoding fails.
    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }

    internal static func resolve(_ rawValue: String) -> AutoMLScalerChoice {
        switch rawValue {
        case Self.standard.rawValue: return .standard
        case Self.minMax.rawValue: return .minMax
        case Self.robust.rawValue: return .robust
        default: return .none
        }
    }
}

// MARK: - AutoMLImputerChoice

/// Missing-value imputation strategy evaluated during leak-free AutoML preprocessing search.
///
/// Implemented as an extensible struct rather than a closed `enum` so additional
/// imputation strategies can be added in `4.x` minor releases without breaking client code.
public struct AutoMLImputerChoice: Sendable, Equatable, Hashable, Codable, CustomStringConvertible {
    /// Stable string identifier for the imputer choice.
    public let rawValue: String

    /// Textual representation of the imputer choice.
    public var description: String { rawValue }

    internal init(rawValue: String) {
        self.rawValue = rawValue
    }

    /// Replaces missing (`NaN`) entries with the training-fold column arithmetic mean.
    public static let mean = AutoMLImputerChoice(rawValue: "mean")
    /// Replaces missing (`NaN`) entries with the training-fold column median.
    public static let median = AutoMLImputerChoice(rawValue: "median")
    /// Replaces missing (`NaN`) entries with the most frequent training-fold column value.
    public static let mostFrequent = AutoMLImputerChoice(rawValue: "mostFrequent")

    /// Decodes an imputer choice from a single-value string representation.
    /// - Parameter decoder: Decoder containing the string identifier.
    /// - Throws: `DecodingError` if the encoded value is not a valid string.
    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        let raw = try container.decode(String.self)
        self.rawValue = raw
    }

    /// Encodes the imputer choice as its stable string identifier.
    /// - Parameter encoder: Target encoder.
    /// - Throws: `EncodingError` if encoding fails.
    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }

    internal var imputerStrategy: Imputer.Strategy {
        switch rawValue {
        case Self.median.rawValue: return .median
        case Self.mostFrequent.rawValue: return .mostFrequent
        default: return .mean
        }
    }

    internal static func resolve(_ rawValue: String) -> AutoMLImputerChoice {
        switch rawValue {
        case Self.median.rawValue: return .median
        case Self.mostFrequent.rawValue: return .mostFrequent
        default: return .mean
        }
    }
}

// MARK: - AutoMLPreprocessingConfiguration

/// Combined imputation and feature-scaling configuration evaluated inside AutoML CV folds.
public struct AutoMLPreprocessingConfiguration: Sendable, Equatable, Hashable, Codable, CustomStringConvertible {
    /// Missing-value imputation strategy applied before scaling.
    public let imputer: AutoMLImputerChoice
    /// Feature scaling strategy applied after imputation.
    public let scaler: AutoMLScalerChoice

    /// Concise human-readable description of the preprocessing configuration.
    public var description: String {
        "imputer: \(imputer.rawValue), scaler: \(scaler.rawValue)"
    }

    /// Creates a preprocessing configuration for AutoML fold evaluation and pipeline refitting.
    /// - Parameters:
    ///   - imputer: Imputation strategy for `NaN` values (default: `.mean`).
    ///   - scaler: Feature scaling strategy (default: `.none`).
    public init(imputer: AutoMLImputerChoice = .mean, scaler: AutoMLScalerChoice = .none) {
        self.imputer = imputer
        self.scaler = scaler
    }

    /// Builds fresh, unfitted ``PreprocessingTransformer`` stages in execution order (`Imputer`, then optional scaler).
    /// - Returns: Ordered array of unfitted preprocessing transformers.
    public func makeTransformers() -> [any PreprocessingTransformer] {
        var steps: [any PreprocessingTransformer] = [Imputer(strategy: imputer.imputerStrategy)]
        switch scaler {
        case .standard:
            steps.append(StandardScaler())
        case .minMax:
            steps.append(MinMaxScaler())
        case .robust:
            steps.append(RobustScaler())
        case .none:
            break
        default:
            break
        }
        return steps
    }

    /// Fits preprocessing transformers strictly on `trainFeatures` and applies the fitted transform to both
    /// `trainFeatures` and `validationFeatures`, guaranteeing zero validation leakage.
    /// - Parameters:
    ///   - configuration: Preprocessing configuration specifying imputer and scaler choices.
    ///   - trainFeatures: Training-fold feature matrix `[nTrain, p]`.
    ///   - validationFeatures: Validation-fold feature matrix `[nVal, p]`.
    /// - Returns: Transformed `(trainFeatures, validationFeatures, fittedTransformers)` tuple.
    /// - Throws: Any ``PreprocessingError`` or ``SwiftMLError`` raised during fitting or transformation.
    public static func fitAndTransformFold(
        configuration: AutoMLPreprocessingConfiguration,
        trainFeatures: [[Double]],
        validationFeatures: [[Double]]
    ) throws -> (trainFeatures: [[Double]], validationFeatures: [[Double]], fittedTransformers: [any PreprocessingTransformer]) {
        var transformers = configuration.makeTransformers()
        var currentTrain = trainFeatures
        var currentVal = validationFeatures
        for index in transformers.indices {
            currentTrain = try transformers[index].fitTransform(currentTrain)
            currentVal = try transformers[index].transform(currentVal)
        }
        return (trainFeatures: currentTrain, validationFeatures: currentVal, fittedTransformers: transformers)
    }

    /// Fits preprocessing transformers strictly on `features` and returns both the transformed matrix
    /// and the fitted transformer instances for wrapping inside a pipeline.
    internal static func fitAndTransformFull(
        configuration: AutoMLPreprocessingConfiguration,
        features: [[Double]]
    ) throws -> (features: [[Double]], fittedTransformers: [any PreprocessingTransformer]) {
        var transformers = configuration.makeTransformers()
        var current = features
        for index in transformers.indices {
            current = try transformers[index].fitTransform(current)
        }
        return (features: current, fittedTransformers: transformers)
    }

    internal static let imputerDimension: ParameterDimension = .categorical([
        .string(AutoMLImputerChoice.mean.rawValue),
        .string(AutoMLImputerChoice.median.rawValue),
        .string(AutoMLImputerChoice.mostFrequent.rawValue)
    ])

    internal static let scalerDimension: ParameterDimension = .categorical([
        .string(AutoMLScalerChoice.none.rawValue),
        .string(AutoMLScalerChoice.standard.rawValue),
        .string(AutoMLScalerChoice.minMax.rawValue),
        .string(AutoMLScalerChoice.robust.rawValue)
    ])

    internal static func from(point: ParameterPoint) -> AutoMLPreprocessingConfiguration {
        let imputer = AutoMLImputerChoice.resolve(point.string("imputer") ?? AutoMLImputerChoice.mean.rawValue)
        let scaler = AutoMLScalerChoice.resolve(point.string("scaler") ?? AutoMLScalerChoice.none.rawValue)
        return AutoMLPreprocessingConfiguration(imputer: imputer, scaler: scaler)
    }

    internal static func augmentedSpace(_ base: ParameterSpace) -> ParameterSpace {
        var entries = base.dimensions
        if !entries.contains(where: { $0.name == "imputer" }) {
            entries.append(ParameterSpace.NamedDimension(name: "imputer", dimension: imputerDimension))
        }
        if !entries.contains(where: { $0.name == "scaler" }) {
            entries.append(ParameterSpace.NamedDimension(name: "scaler", dimension: scalerDimension))
        }
        return ParameterSpace(entries)
    }

    internal static func augmentedPoint(
        _ base: ParameterPoint,
        configuration: AutoMLPreprocessingConfiguration = AutoMLPreprocessingConfiguration(imputer: .mean, scaler: .standard)
    ) -> ParameterPoint {
        var values = base.values
        if values["imputer"] == nil {
            values["imputer"] = .string(configuration.imputer.rawValue)
        }
        if values["scaler"] == nil {
            values["scaler"] = .string(configuration.scaler.rawValue)
        }
        return ParameterPoint(values: values)
    }
}
