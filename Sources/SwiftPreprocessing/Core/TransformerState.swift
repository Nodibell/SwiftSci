import Foundation

/// Serializable fitted state of a preprocessing transformer, used to persist pipelines.
///
/// Supported transformers: ``StandardScaler``, ``MinMaxScaler``, ``RobustScaler``, ``Imputer``, ``Normalizer``
/// and nested ``Pipeline`` values built from them. Other transformers throw
/// `PreprocessingError.unsupportedOperation` from ``init(_:)``.
public indirect enum TransformerState: Codable, Sendable, Equatable {
    /// Fitted ``StandardScaler``: `(x - mean) / std`.
    case standardScaler(mean: [Double], std: [Double])
    /// Fitted ``MinMaxScaler``.
    case minMaxScaler(rangeMin: Double, rangeMax: Double, dataMin: [Double], dataMax: [Double])
    /// Fitted ``RobustScaler``.
    case robustScaler(withCentering: Bool, withScaling: Bool, quantileLow: Double, quantileHigh: Double,
                      center: [Double], scale: [Double])
    /// Fitted ``Imputer``; `strategy` is `mean`, `median`, `mostFrequent` or `constant`.
    case imputer(strategy: String, constant: Double?, statistics: [Double])
    /// ``Normalizer`` (stateless); `norm` is `l1`, `l2` or `max`.
    case normalizer(norm: String)
    /// ``Pipeline`` of nested steps.
    case pipeline([TransformerState])

    /// Captures the fitted state of `transformer`.
    /// - Parameter transformer: A fitted supported transformer.
    /// - Throws: `PreprocessingError.fitNotCalled` for an unfitted transformer, or
    ///   `PreprocessingError.unsupportedOperation` for a transformer type without a serializable state.
    public init(_ transformer: any PreprocessingTransformer) throws {
        switch transformer {
        case let scaler as StandardScaler:
            guard let mean = scaler.mean, let std = scaler.std else { throw PreprocessingError.fitNotCalled }
            self = .standardScaler(mean: mean, std: std)
        case let scaler as MinMaxScaler:
            guard let dataMin = scaler.dataMin, let dataMax = scaler.dataMax else { throw PreprocessingError.fitNotCalled }
            self = .minMaxScaler(rangeMin: scaler.range.min, rangeMax: scaler.range.max, dataMin: dataMin, dataMax: dataMax)
        case let scaler as RobustScaler:
            guard let center = scaler.center, let scale = scaler.scale else { throw PreprocessingError.fitNotCalled }
            self = .robustScaler(withCentering: scaler.withCentering, withScaling: scaler.withScaling,
                                 quantileLow: scaler.quantileRange.0, quantileHigh: scaler.quantileRange.1,
                                 center: center, scale: scale)
        case let imputer as Imputer:
            guard let statistics = imputer.statistics else { throw PreprocessingError.fitNotCalled }
            switch imputer.strategy {
            case .mean: self = .imputer(strategy: "mean", constant: nil, statistics: statistics)
            case .median: self = .imputer(strategy: "median", constant: nil, statistics: statistics)
            case .mostFrequent: self = .imputer(strategy: "mostFrequent", constant: nil, statistics: statistics)
            case .constant(let value): self = .imputer(strategy: "constant", constant: value, statistics: statistics)
            }
        case let normalizer as Normalizer:
            switch normalizer.norm {
            case .l1: self = .normalizer(norm: "l1")
            case .l2: self = .normalizer(norm: "l2")
            case .max: self = .normalizer(norm: "max")
            }
        case let pipeline as Pipeline:
            self = .pipeline(try pipeline.steps.map { try TransformerState($0) })
        default:
            throw PreprocessingError.unsupportedOperation(
                "\(type(of: transformer)) cannot be persisted; supported: StandardScaler, MinMaxScaler, RobustScaler, "
                + "Imputer, Normalizer, Pipeline")
        }
    }

    /// Rebuilds the fitted transformer; it transforms without refitting.
    /// - Throws: `PreprocessingError.invalidParameter` for inconsistent values or unknown names.
    /// - Returns: The restored transformer.
    public func makeTransformer() throws -> any PreprocessingTransformer {
        switch self {
        case let .standardScaler(mean, std):
            return try StandardScaler(mean: mean, std: std)
        case let .minMaxScaler(rangeMin, rangeMax, dataMin, dataMax):
            return try MinMaxScaler(range: (rangeMin, rangeMax), dataMin: dataMin, dataMax: dataMax)
        case let .robustScaler(withCentering, withScaling, low, high, center, scale):
            return try RobustScaler(withCentering: withCentering, withScaling: withScaling, quantileRange: (low, high),
                                    center: center, scale: scale)
        case let .imputer(strategy, constant, statistics):
            let resolved: Imputer.Strategy
            switch (strategy, constant) {
            case ("mean", _): resolved = .mean
            case ("median", _): resolved = .median
            case ("mostFrequent", _): resolved = .mostFrequent
            case ("constant", let value?) where value.isFinite: resolved = .constant(value)
            default: throw PreprocessingError.invalidParameter("Unknown imputer strategy '\(strategy)'")
            }
            return try Imputer(strategy: resolved, statistics: statistics)
        case let .normalizer(norm):
            switch norm {
            case "l1": return Normalizer(norm: .l1)
            case "l2": return Normalizer(norm: .l2)
            case "max": return Normalizer(norm: .max)
            default: throw PreprocessingError.invalidParameter("Unknown normalizer norm '\(norm)'")
            }
        case let .pipeline(steps):
            return Pipeline(steps: try steps.map { try $0.makeTransformer() })
        }
    }
}
