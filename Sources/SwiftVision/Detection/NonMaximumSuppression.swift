import Foundation

/// Greedy non-maximum suppression: keeps the highest-scoring box and drops every box that
/// overlaps a kept one by more than an IoU threshold.
public enum NonMaximumSuppression: Sendable {

    /// Selects boxes to keep.
    ///
    /// Boxes are visited from the highest score down (ties keep their input order). A box is
    /// dropped when its IoU with an already kept box **of the same class** is greater than
    /// `iouThreshold`; without `classIDs` every box counts as one class.
    ///
    /// - Parameters:
    ///   - boxes: Corner boxes `(xMin, yMin, xMax, yMax)`.
    ///   - scores: One score per box.
    ///   - iouThreshold: Overlap above which a lower-scoring box is dropped.
    ///   - classIDs: Optional class per box, for per-class suppression.
    ///   - maxDetections: Optional cap on the number of kept boxes.
    /// - Returns: Indices of kept boxes, highest score first.
    public static func select(
        boxes: [SIMD4<Float>],
        scores: [Float],
        iouThreshold: Float,
        classIDs: [Int]? = nil,
        maxDetections: Int? = nil
    ) -> [Int] {
        precondition(boxes.count == scores.count, "NonMaximumSuppression: \(boxes.count) boxes but \(scores.count) scores")
        precondition(classIDs == nil || classIDs!.count == boxes.count,
                     "NonMaximumSuppression: classIDs must have one entry per box")
        let order = boxes.indices.sorted { scores[$0] > scores[$1] || (scores[$0] == scores[$1] && $0 < $1) }
        let limit = maxDetections ?? Int.max
        var kept: [Int] = []
        var keptByClass: [Int: [Int]] = [:]
        for index in order {
            guard kept.count < limit else { break }
            let classID = classIDs?[index] ?? 0
            let rivals = keptByClass[classID, default: []]
            if rivals.contains(where: { iou(boxes[$0], boxes[index]) > iouThreshold }) { continue }
            kept.append(index)
            keptByClass[classID, default: []].append(index)
        }
        return kept
    }

    /// Suppresses overlapping ``BoundingBox`` values.
    /// - Parameters:
    ///   - boxes: Candidate boxes.
    ///   - iouThreshold: Overlap above which a lower-confidence box is dropped.
    ///   - classAware: `true` suppresses only boxes with the same `classLabel`.
    /// - Returns: The kept boxes, highest confidence first.
    public static func apply(_ boxes: [BoundingBox], iouThreshold: Double, classAware: Bool = true) -> [BoundingBox] {
        var classIndex: [String: Int] = [:]
        let ids = classAware ? boxes.map { box -> Int in
            if let id = classIndex[box.classLabel] { return id }
            let id = classIndex.count
            classIndex[box.classLabel] = id
            return id
        } : nil
        let kept = select(
            boxes: boxes.map { SIMD4(Float($0.xMin), Float($0.yMin), Float($0.xMax), Float($0.yMax)) },
            scores: boxes.map { Float($0.confidence) },
            iouThreshold: Float(iouThreshold),
            classIDs: ids)
        return kept.map { boxes[$0] }
    }

    /// Intersection over union of two corner boxes; 0 when the union is empty.
    @inlinable
    public static func iou(_ a: SIMD4<Float>, _ b: SIMD4<Float>) -> Float {
        let areaA = max(a[2] - a[0], 0) * max(a[3] - a[1], 0)
        let areaB = max(b[2] - b[0], 0) * max(b[3] - b[1], 0)
        let width = max(min(a[2], b[2]) - max(a[0], b[0]), 0)
        let height = max(min(a[3], b[3]) - max(a[1], b[1]), 0)
        let intersection = width * height
        let union = areaA + areaB - intersection
        return union > 0 ? intersection / union : 0
    }
}
