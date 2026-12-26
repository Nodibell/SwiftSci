import Foundation
import SwiftDataFrame
import SwiftML

/// A versioned, self-describing file format for fitted `ClassificationPipeline` and `RegressionPipeline`
/// values: preprocessing steps (`TransformerState`) plus the final estimator (`EstimatorModelState`).
///
/// A restored pipeline predicts exactly like the original without refitting. Files are JSON; ``formatVersion``
/// is checked on load so later versions can migrate older files.
public struct PipelineArtifact: Codable, Sendable {
    /// Whether the pipeline ends in a classifier or a regressor.
    public enum Kind: String, Codable, Sendable {
        /// A `ClassificationPipeline`.
        case classification
        /// A `RegressionPipeline`.
        case regression
    }

    /// Format version written by this SwiftSci release.
    public static let currentFormatVersion = 1

    /// Format version of this artifact.
    public let formatVersion: Int
    /// Pipeline kind.
    public let kind: Kind
    /// Prepared-batch column names seen during fitting, or `nil` for row-array fits.
    public let featureNames: [String]?
    /// Fitted preprocessing steps, in order.
    public let steps: [TransformerState]
    /// Fitted final estimator.
    public let estimator: EstimatorModelState
    /// SwiftSci version that wrote the artifact.
    public let producer: String

    /// Captures a fitted classification pipeline.
    /// - Parameter pipeline: A fitted pipeline whose steps and classifier are persistable.
    /// - Throws: `PreprocessingError.fitNotCalled` or `PreprocessingError.unsupportedOperation` for a step, and
    ///   `SwiftMLError.notFitted` or `SwiftMLError.unsupportedOperation` for the estimator, naming the unsupported part.
    public init(classificationPipeline pipeline: ClassificationPipeline) async throws {
        self.formatVersion = Self.currentFormatVersion
        self.kind = .classification
        self.featureNames = pipeline.fittedFeatureNames
        self.steps = try pipeline.transformers.map { try TransformerState($0) }
        self.estimator = try await EstimatorModelState(classifier: pipeline.estimator)
        self.producer = Self.producerName
    }

    /// Captures a fitted regression pipeline.
    /// - Parameter pipeline: A fitted pipeline whose steps and regressor are persistable.
    /// - Throws: `PreprocessingError.fitNotCalled` or `PreprocessingError.unsupportedOperation` for a step, and
    ///   `SwiftMLError.notFitted` or `SwiftMLError.unsupportedOperation` for the estimator, naming the unsupported part.
    public init(regressionPipeline pipeline: RegressionPipeline) async throws {
        self.formatVersion = Self.currentFormatVersion
        self.kind = .regression
        self.featureNames = pipeline.preparedFeatureNames
        self.steps = try pipeline.transformers.map { try TransformerState($0) }
        self.estimator = try await EstimatorModelState(regressor: pipeline.estimator)
        self.producer = Self.producerName
    }

    /// Rebuilds the fitted classification pipeline.
    /// - Throws: `SwiftMLError.invalidInput` for a regression artifact, an unsupported format version, or
    ///   inconsistent states.
    /// - Returns: A pipeline that predicts without refitting.
    public func makeClassificationPipeline() throws -> ClassificationPipeline {
        try requireSupportedVersion()
        guard kind == .classification else { throw SwiftMLError.invalidInput("Artifact holds a regression pipeline") }
        return ClassificationPipeline(transformers: try steps.map { try $0.makeTransformer() },
                                      estimator: try estimator.makeClassifier(), fittedFeatureNames: featureNames)
    }

    /// Rebuilds the fitted regression pipeline.
    /// - Throws: `SwiftMLError.invalidInput` for a classification artifact, an unsupported format version, or
    ///   inconsistent states.
    /// - Returns: A pipeline that predicts without refitting.
    public func makeRegressionPipeline() throws -> RegressionPipeline {
        try requireSupportedVersion()
        guard kind == .regression else { throw SwiftMLError.invalidInput("Artifact holds a classification pipeline") }
        return RegressionPipeline(transformers: try steps.map { try $0.makeTransformer() },
                                  estimator: try estimator.makeRegressor(), fittedFeatureNames: featureNames)
    }

    /// Writes the artifact as JSON.
    /// - Parameter url: Destination file.
    /// - Throws: Encoding or I/O errors.
    public func write(to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(self)
        try SecurityScopedFileAccess.writeData(data, to: url, options: .atomic)
    }

    /// Reads an artifact written by ``write(to:)``.
    /// - Parameter url: Source file.
    /// - Throws: I/O or decoding errors, or `SwiftMLError.invalidInput` for an unsupported format version.
    /// - Returns: The decoded artifact.
    public static func read(from url: URL) throws -> PipelineArtifact {
        let data = try SecurityScopedFileAccess.readData(from: url)
        let artifact = try JSONDecoder().decode(PipelineArtifact.self, from: data)
        try artifact.requireSupportedVersion()
        return artifact
    }

    private func requireSupportedVersion() throws {
        guard (1...Self.currentFormatVersion).contains(formatVersion) else {
            throw SwiftMLError.invalidInput(
                "Pipeline artifact format \(formatVersion) is not supported (this SwiftSci reads 1...\(Self.currentFormatVersion))")
        }
    }

    private static let producerName = "SwiftSci 3.17.0"
}

extension ClassificationPipeline: Persistable {
    /// Saves the fitted pipeline as a versioned ``PipelineArtifact`` JSON file.
    /// - Parameter url: Destination file.
    /// - Throws: `PreprocessingError` or `SwiftMLError` for an unfitted or unsupported step or estimator, or I/O errors.
    public func save(to url: URL) async throws {
        try await PipelineArtifact(classificationPipeline: self).write(to: url)
    }

    /// Loads a pipeline saved with ``save(to:)``; it predicts without refitting.
    /// - Parameter url: Source file.
    /// - Throws: I/O or decoding errors, or `SwiftMLError.invalidInput` for a wrong kind or format version.
    /// - Returns: The restored pipeline.
    public static func load(from url: URL) throws -> ClassificationPipeline {
        try PipelineArtifact.read(from: url).makeClassificationPipeline()
    }
}

extension RegressionPipeline: Persistable {
    /// Saves the fitted pipeline as a versioned ``PipelineArtifact`` JSON file.
    /// - Parameter url: Destination file.
    /// - Throws: `PreprocessingError` or `SwiftMLError` for an unfitted or unsupported step or estimator, or I/O errors.
    public func save(to url: URL) async throws {
        try await PipelineArtifact(regressionPipeline: self).write(to: url)
    }

    /// Loads a pipeline saved with ``save(to:)``; it predicts without refitting.
    /// - Parameter url: Source file.
    /// - Throws: I/O or decoding errors, or `SwiftMLError.invalidInput` for a wrong kind or format version.
    /// - Returns: The restored pipeline.
    public static func load(from url: URL) throws -> RegressionPipeline {
        try PipelineArtifact.read(from: url).makeRegressionPipeline()
    }
}
