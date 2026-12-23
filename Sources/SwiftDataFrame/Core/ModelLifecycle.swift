import Foundation

/// A type whose parameters can be fitted or trained asynchronously from an input batch.
///
/// Value-type models (`struct`) satisfy `fit(_:)` with a `mutating` method; reference models
/// (`actor` or `@unchecked Sendable` classes) satisfy it with a non-mutating `async throws` method.
///
/// Supervised estimators (`ClassifierEstimator` and `RegressorEstimator` in `SwiftML`) refine
/// `Fittable` with `FitInput == PreparedSupervisedBatch`.
public protocol Fittable: Sendable {
    /// The training input type accepted by ``fit(_:)``.
    associatedtype FitInput: Sendable

    /// Fits or trains the model on the supplied input.
    ///
    /// - Parameter input: Training features, targets, or domain-specific dataset.
    /// - Throws: A domain error if validation, fitting, or optimization fails.
    mutating func fit(_ input: FitInput) async throws
}

/// A model that can persist its fitted state to a file URL and restore it into a fresh instance.
///
/// Implementations route all file I/O through `SecurityScopedFileAccess` so callers can pass
/// sandboxed URLs (from document pickers, `.fileImporter`, or `.fileExporter`) directly.
///
/// Conforming types must persist full fitted state—not only hyperparameters—so a restored
/// instance reproduces identical predictions without retraining. Synchronous `save(to:) throws`
/// and `load(from:) throws` implementations automatically satisfy these `async throws`
/// requirements.
public protocol Persistable: Sendable {
    /// Saves the fitted model state to `url`.
    ///
    /// - Parameter url: Destination file URL.
    /// - Throws: An error if the model is not fitted or serialization/I/O fails.
    func save(to url: URL) async throws

    /// Loads a previously saved model from `url`.
    ///
    /// - Parameter url: Source file URL written by ``save(to:)``.
    /// - Returns: A restored model instance ready for inference without retraining.
    /// - Throws: An error if reading, decoding, or state validation fails.
    static func load(from url: URL) async throws -> Self
}
