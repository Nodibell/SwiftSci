import Foundation

/// Simple image dataset container supporting array representation.
public struct ImageDataset: Sendable {
    /// The width.
    public let width: Int
    /// The height.
    public let height: Int
    /// The channels.
    public let channels: Int
    /// The data.
    public let data: [Double]

    /// Creates a new instance.
    /// - Parameters:
    ///   - width: The width.
    ///   - height: The height.
    ///   - channels: The channels.
    ///   - data: The data.
    public init(width: Int, height: Int, channels: Int, data: [Double]) {
        self.width = width
        self.height = height
        self.channels = channels
        self.data = data
    }
}
