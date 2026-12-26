import Foundation

/// Bounding box representation for object detection.
public struct BoundingBox: Sendable, Codable, Equatable {
    /// The x min.
    public let xMin: Double
    /// The y min.
    public let yMin: Double
    /// The x max.
    public let xMax: Double
    /// The y max.
    public let yMax: Double
    /// The confidence.
    public let confidence: Double
    /// The class label.
    public let classLabel: String

    /// Creates a new instance.
    /// - Parameters:
    ///   - xMin: The x min.
    ///   - yMin: The y min.
    ///   - xMax: The x max.
    ///   - yMax: The y max.
    ///   - confidence: The confidence.
    ///   - classLabel: The class label.
    public init(xMin: Double, yMin: Double, xMax: Double, yMax: Double, confidence: Double, classLabel: String) {
        self.xMin = xMin
        self.yMin = yMin
        self.xMax = xMax
        self.yMax = yMax
        self.confidence = confidence
        self.classLabel = classLabel
    }

    /// Computes Intersection over Union (IoU) with another bounding box.
    /// - Parameters:
    ///   - other: The candidate bounding box to compare against.
    /// - Returns: The intersection-over-union metric in range [0.0, 1.0].
    public func iou(with other: BoundingBox) -> Double {
        let interXMin = max(self.xMin, other.xMin)
        let interYMin = max(self.yMin, other.yMin)
        let interXMax = min(self.xMax, other.xMax)
        let interYMax = min(self.yMax, other.yMax)

        let interWidth = max(0.0, interXMax - interXMin)
        let interHeight = max(0.0, interYMax - interYMin)
        let interArea = interWidth * interHeight

        let areaA = max(0.0, self.xMax - self.xMin) * max(0.0, self.yMax - self.yMin)
        let areaB = max(0.0, other.xMax - other.xMin) * max(0.0, other.yMax - other.yMin)
        let unionArea = areaA + areaB - interArea

        guard unionArea > 0 else { return 0.0 }
        return interArea / unionArea
    }
}

/// Memory-efficient bounding box representation using hardware SIMD registers.
///
/// ## Zero-Heap Overhead
/// Replaces heap-allocated String class labels with integer `classId` and flat `SIMD4<Float>` coordinates,
/// eliminating ARC retain/release overhead across thousands of candidate detections during NMS.
///
/// ## Thread Safety
/// Conforms to `Sendable` as an immutable value type.
public struct BoundingBoxSIMD: Sendable, Equatable {
    /// Coordinates packed as (xMin, yMin, xMax, yMax).
    public var coords: SIMD4<Float>
    /// Confidence score in [0, 1].
    public var confidence: Float
    /// Integer class identifier.
    public var classId: Int32

    /// Minimum X coordinate.
    @inlinable public var xMin: Float { coords[0] }
    /// Minimum Y coordinate.
    @inlinable public var yMin: Float { coords[1] }
    /// Maximum X coordinate.
    @inlinable public var xMax: Float { coords[2] }
    /// Maximum Y coordinate.
    @inlinable public var yMax: Float { coords[3] }

    /// Area of the bounding box.
    @inlinable
    public var area: Float {
        max(0.0, coords[2] - coords[0]) * max(0.0, coords[3] - coords[1])
    }

    /// Creates a new bounding box using packed SIMD coordinates.
    /// - Parameters:
    ///   - coords: Packed vector of (xMin, yMin, xMax, yMax).
    ///   - confidence: Detection confidence score.
    ///   - classId: Class ID.
    public init(coords: SIMD4<Float>, confidence: Float, classId: Int32) {
        self.coords = coords
        self.confidence = confidence
        self.classId = classId
    }

    /// Creates a new bounding box using individual scalar coordinates.
    /// - Parameters:
    ///   - xMin: Minimum X coordinate.
    ///   - yMin: Minimum Y coordinate.
    ///   - xMax: Maximum X coordinate.
    ///   - yMax: Maximum Y coordinate.
    ///   - confidence: Detection confidence score.
    ///   - classId: Class ID.
    public init(xMin: Float, yMin: Float, xMax: Float, yMax: Float, confidence: Float, classId: Int32) {
        self.coords = SIMD4<Float>(xMin, yMin, xMax, yMax)
        self.confidence = confidence
        self.classId = classId
    }

    /// Computes Intersection-over-Union (IoU) with another SIMD bounding box.
    /// - Parameter other: The target bounding box to compare against.
    /// - Returns: The IoU ratio in [0, 1].
    @inlinable
    public func intersectionOverUnion(with other: BoundingBoxSIMD) -> Float {
        let interXMin = max(self.coords[0], other.coords[0])
        let interYMin = max(self.coords[1], other.coords[1])
        let interXMax = min(self.coords[2], other.coords[2])
        let interYMax = min(self.coords[3], other.coords[3])

        let interWidth = max(0.0, interXMax - interXMin)
        let interHeight = max(0.0, interYMax - interYMin)
        let interArea = interWidth * interHeight

        if interArea <= 0.0 { return 0.0 }

        let unionArea = self.area + other.area - interArea
        return unionArea > 0.0 ? interArea / unionArea : 0.0
    }
}
