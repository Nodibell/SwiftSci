import Foundation

/// Errors specific to Computer Vision tasks.
public enum VisionError: Error, LocalizedError, Equatable, Sendable {
    case notImplemented(String)
    case invalidInput(String)
    case dimensionMismatch(String)

    /// The error description.
    public var errorDescription: String? {
        switch self {
        case .notImplemented(let msg):
            return "Vision feature not implemented: \(msg)"
        case .invalidInput(let msg):
            return "Invalid vision input: \(msg)"
        case .dimensionMismatch(let msg):
            return "Vision dimension mismatch: \(msg)"
        }
    }
}
