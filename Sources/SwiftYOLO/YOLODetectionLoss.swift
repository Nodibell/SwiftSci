// SPDX-License-Identifier: AGPL-3.0-only
// Part of SwiftSci's YOLO implementation: a Swift/MLX port of Ultralytics YOLO
// (https://github.com/ultralytics/ultralytics, Copyright Ultralytics, AGPL-3.0).
// Unlike the rest of SwiftSci (MIT), this file is licensed under the GNU AGPL-3.0.
// See NOTICE and LICENSE-AGPL-3.0.

// SwiftYOLO runs on MLX; without it the module is empty.
#if canImport(MLX)
import Foundation
import MLX
import MLXNN
import SwiftVision

/// Loss weights of YOLOv8 detection training (Ultralytics `box`, `cls`, `dfl`).
public struct YOLODetectionLossGains: Sendable, Equatable, Codable {
    /// CIoU box loss gain.
    public var box: Double
    /// Classification (BCE) loss gain.
    public var classification: Double
    /// Distribution focal loss gain.
    public var distributionFocal: Double

    /// Creates loss gains; defaults are the Ultralytics values 7.5, 0.5 and 1.5.
    public init(box: Double = 7.5, classification: Double = 0.5, distributionFocal: Double = 1.5) {
        self.box = box
        self.classification = classification
        self.distributionFocal = distributionFocal
    }
}

/// Complete IoU of boxes in `xyxy` layout along the last axis (Ultralytics `bbox_iou(..., CIoU=True)`).
/// The aspect-ratio trade-off `alpha` is excluded from differentiation, as in Ultralytics.
func yoloCompleteIoU(_ b1: MLXArray, _ b2: MLXArray, eps: Float = 1e-7) -> MLXArray {
    let b1x1 = b1[.ellipsis, 0], b1y1 = b1[.ellipsis, 1], b1x2 = b1[.ellipsis, 2], b1y2 = b1[.ellipsis, 3]
    let b2x1 = b2[.ellipsis, 0], b2y1 = b2[.ellipsis, 1], b2x2 = b2[.ellipsis, 2], b2y2 = b2[.ellipsis, 3]
    let w1 = b1x2 - b1x1, h1 = b1y2 - b1y1 + eps
    let w2 = b2x2 - b2x1, h2 = b2y2 - b2y1 + eps
    let iw = clip(minimum(b1x2, b2x2) - maximum(b1x1, b2x1), min: 0)
    let ih = clip(minimum(b1y2, b2y2) - maximum(b1y1, b2y1), min: 0)
    let inter = iw * ih
    let union = w1 * h1 + w2 * h2 - inter + eps
    let iou = inter / union
    let cw = maximum(b1x2, b2x2) - minimum(b1x1, b2x1)
    let ch = maximum(b1y2, b2y2) - minimum(b1y1, b2y1)
    let c2 = cw * cw + ch * ch + eps
    let dx = b2x1 + b2x2 - b1x1 - b1x2, dy = b2y1 + b2y2 - b1y1 - b1y2
    let rho2 = (dx * dx + dy * dy) / 4
    let dv = atan(w2 / h2) - atan(w1 / h1)
    let v = Float(4 / (Double.pi * Double.pi)) * dv * dv
    let alpha = stopGradient(v / (1 - iou + v + eps))
    return iou - (rho2 / c2 + v * alpha)
}

/// Anchor centres (grid units) and strides for a square input, ordered P3, P4, P5 row-major like the head outputs.
func yoloAnchors(imageSize: Int, strides: [Int] = [8, 16, 32]) -> (points: MLXArray, strides: MLXArray) {
    var points: [Float] = [], strideValues: [Float] = []
    for stride in strides {
        let n = imageSize / stride
        for y in 0..<n {
            for x in 0..<n {
                points += [Float(x) + 0.5, Float(y) + 0.5]
                strideValues.append(Float(stride))
            }
        }
    }
    return (MLXArray(points, [strideValues.count, 2]), MLXArray(strideValues, [strideValues.count, 1]))
}

/// Ultralytics `v8DetectionLoss` with its `TaskAlignedAssigner` (top-k 10, α 0.5, β 6.0).
struct YOLODetectionLoss {
    let numClasses: Int
    let regMax: Int
    var gains = YOLODetectionLossGains()
    var topK = 10
    var alpha: Float = 0.5
    var beta: Float = 6.0
    /// Ground-truth sides smaller than this many pixels are enlarged for candidate selection (stride of P4).
    var minimumSide: Float = 16

    struct Output {
        /// Gain-weighted sum multiplied by the batch size (what is differentiated).
        let total: MLXArray
        let box: MLXArray
        let classification: MLXArray
        let distributionFocal: MLXArray
    }

    /// - Parameters:
    ///   - distributions: `[B, A, 4·regMax]` box distribution logits.
    ///   - logits: `[B, A, C]` class logits.
    ///   - anchors: `[A, 2]` anchor centres in grid units; `strides`: `[A, 1]`.
    ///   - gtLabels: `[B, G]` int32 classes; `gtBoxes`: `[B, G, 4]` pixel `xyxy`; `gtMask`: `[B, G]` 1 for real boxes.
    func callAsFunction(distributions: MLXArray, logits: MLXArray, anchors: MLXArray, strides: MLXArray,
                        gtLabels: MLXArray, gtBoxes: MLXArray, gtMask: MLXArray) -> Output {
        let b = logits.dim(0), a = logits.dim(1), c = numClasses, g = gtBoxes.dim(1), r = regMax
        let dist = distributions.reshaped(b, a, 4, r)
        let projection = MLXArray((0..<r).map(Float.init))
        let ltrb = (softmax(dist, axis: -1) * projection).sum(axis: -1)
        let predBoxes = concatenated([anchors - ltrb[.ellipsis, 0..<2], anchors + ltrb[.ellipsis, 2..<4]], axis: -1)

        // ---- Task-aligned assignment (no gradient) ----
        let scores = sigmoid(stopGradient(logits))
        let pixelBoxes = stopGradient(predBoxes) * strides
        let pixelAnchors = anchors * strides
        let mask = gtMask.reshaped(b, g, 1)

        // Candidates: anchor centres strictly inside the (minimum-side enlarged) ground truth.
        let gx1 = gtBoxes[.ellipsis, 0], gy1 = gtBoxes[.ellipsis, 1], gx2 = gtBoxes[.ellipsis, 2], gy2 = gtBoxes[.ellipsis, 3]
        let cx = (gx1 + gx2) / 2, cy = (gy1 + gy2) / 2
        let valid = gtMask .> 0
        let gw = which(logicalAnd(gx2 - gx1 .< minimumSide, valid), MLXArray(minimumSide), gx2 - gx1)
        let gh = which(logicalAnd(gy2 - gy1 .< minimumSide, valid), MLXArray(minimumSide), gy2 - gy1)
        let ax = pixelAnchors[0..., 0].reshaped(1, 1, a), ay = pixelAnchors[0..., 1].reshaped(1, 1, a)
        let eps: Float = 1e-9
        var inside = (ax - (cx - gw / 2).reshaped(b, g, 1)) .> eps
        inside = logicalAnd(inside, (ay - (cy - gh / 2).reshaped(b, g, 1)) .> eps)
        inside = logicalAnd(inside, ((cx + gw / 2).reshaped(b, g, 1) - ax) .> eps)
        inside = logicalAnd(inside, ((cy + gh / 2).reshaped(b, g, 1) - ay) .> eps)
        let inGt = inside.asType(.float32)
        let candidate = inGt * mask

        let labelIndex = MLX.broadcast(clip(gtLabels, min: 0, max: c - 1).asType(.int32).reshaped(b, g, 1), to: [b, g, a])
        let boxScores = takeAlong(scores.transposed(0, 2, 1), labelIndex, axis: 1)
        let overlaps = clip(yoloCompleteIoU(gtBoxes.reshaped(b, g, 1, 4), pixelBoxes.reshaped(b, 1, a, 4)), min: 0) * candidate
        let align = pow(boxScores, alpha) * pow(overlaps, beta) * candidate

        let k = min(topK, a)
        let top = argPartition(-align, kth: k - 1, axis: -1)[.ellipsis, ..<k]
        let topMask = putAlong(MLXArray.zeros([b, g, a]), top, values: MLXArray.ones([b, g, k]), axis: -1)
        var positive = topMask * inGt * mask

        // Anchors claimed by several ground truths keep the one with the highest overlap.
        let claimed = positive.sum(axis: 1).reshaped(b, 1, a)
        let best = argMax(overlaps, axis: 1).reshaped(b, 1, a)
        let isBest = (MLXArray(Int32(0)..<Int32(g)).reshaped(1, g, 1) .== best).asType(.float32)
        positive = which(claimed .> 1, isBest, positive)
        let targetIndex = argMax(positive, axis: 1)
        let foreground = positive.max(axis: 1)

        let targetLabels = takeAlong(gtLabels.asType(.int32), targetIndex, axis: 1)
        let targetBoxes = takeAlong(gtBoxes, MLX.broadcast(targetIndex.reshaped(b, a, 1), to: [b, a, 4]), axis: 1)
        let oneHot = (MLXArray(Int32(0)..<Int32(c)).reshaped(1, 1, c) .== targetLabels.reshaped(b, a, 1)).asType(.float32)

        let alignPositive = align * positive
        let maxAlign = alignPositive.max(axis: -1, keepDims: true)
        let maxOverlap = (overlaps * positive).max(axis: -1, keepDims: true)
        let normalized = (alignPositive * maxOverlap / (maxAlign + eps)).max(axis: 1).reshaped(b, a, 1)
        let targetScores = stopGradient(oneHot * foreground.reshaped(b, a, 1) * normalized)
        let fg = stopGradient(foreground)

        // ---- Losses ----
        let scoreSum = maximum(targetScores.sum(), MLXArray(Float(1)))
        let bce = maximum(logits, 0) - logits * targetScores + log1p(exp(-abs(logits)))
        let classLoss = bce.sum() / scoreSum

        let weight = targetScores.sum(axis: -1) * fg
        let gridTargets = stopGradient(targetBoxes / strides)
        let iou = yoloCompleteIoU(predBoxes, gridTargets)
        let boxLoss = (which(fg .> 0, 1 - iou, MLXArray(Float(0))) * weight).sum() / scoreSum

        let targetDistance = clip(concatenated([anchors - gridTargets[.ellipsis, 0..<2], gridTargets[.ellipsis, 2..<4] - anchors], axis: -1),
                                  min: 0, max: Float(r - 1) - 0.01)
        let left = floor(targetDistance)
        let leftWeight = left + 1 - targetDistance
        let logProbabilities = logSoftmax(dist, axis: -1)
        let leftIndex = left.asType(.int32).reshaped(b, a, 4, 1)
        let leftLog = takeAlong(logProbabilities, leftIndex, axis: -1).squeezed(axis: -1)
        let rightLog = takeAlong(logProbabilities, leftIndex + 1, axis: -1).squeezed(axis: -1)
        let dfl = -(leftLog * leftWeight + rightLog * (1 - leftWeight)).mean(axis: -1)
        let dflLoss = (dfl * weight).sum() / scoreSum

        let box = boxLoss * Float(gains.box)
        let cls = classLoss * Float(gains.classification)
        let dflWeighted = dflLoss * Float(gains.distributionFocal)
        return Output(total: (box + cls + dflWeighted) * Float(b), box: box, classification: cls,
                      distributionFocal: dflWeighted)
    }
}
#endif // canImport(MLX)
