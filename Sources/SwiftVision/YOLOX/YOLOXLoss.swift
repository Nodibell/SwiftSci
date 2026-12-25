// SPDX-License-Identifier: Apache-2.0
// Ported from YOLOX (Megvii), Apache-2.0: yolox/models/yolo_head.py (get_output_and_grid,
// get_losses, get_l1_target, get_assignments, get_geometry_constraint, simota_matching),
// yolox/models/losses.py (IOUloss) and yolox/utils/boxes.py (bboxes_iou)
// https://github.com/Megvii-BaseDetection/YOLOX/tree/6ddff4824372906469a7fae2dc3206c7aa4bbaee
// Copyright (c) Megvii Inc. All rights reserved.
// Changed for SwiftSci: translated from PyTorch to Swift/MLX; SimOTA assignment runs on the
// CPU in Swift (it needs no gradients); losses run in MLX.
// See NOTICE and LICENSE-APACHE-2.0.

import Foundation

/// One ground-truth object for YOLOX training, in network-input pixels.
public struct YOLOXTarget: Sendable, Equatable {
    /// Class index, `0 ..< numClasses`.
    public var classID: Int
    /// Box centre x.
    public var centerX: Float
    /// Box centre y.
    public var centerY: Float
    /// Box width.
    public var width: Float
    /// Box height.
    public var height: Float

    /// Creates a target from a centre and size in input pixels.
    public init(classID: Int, centerX: Float, centerY: Float, width: Float, height: Float) {
        self.classID = classID
        self.centerX = centerX
        self.centerY = centerY
        self.width = width
        self.height = height
    }
}

/// The anchor points of all pyramid levels: one per feature-map cell.
struct YOLOXGrid: Equatable {
    var xShifts: [Float] = []
    var yShifts: [Float] = []
    var strides: [Float] = []

    init(sizes: [(Int, Int)], strides levelStrides: [Int]) {
        for ((h, w), stride) in zip(sizes, levelStrides) {
            for y in 0..<h {
                for x in 0..<w {
                    xShifts.append(Float(x))
                    yShifts.append(Float(y))
                    strides.append(Float(stride))
                }
            }
        }
    }

    var count: Int { strides.count }
}

/// SimOTA's result for one image.
struct YOLOXAssignment: Equatable {
    /// Foreground flag for every anchor.
    var foreground: [Bool]
    /// Matched ground truth for each foreground anchor, in anchor order.
    var matchedTargets: [Int]
    /// IoU between each foreground prediction and its matched ground truth.
    var matchedIoUs: [Float]
}

enum SimOTA {
    /// `bboxes_iou(..., xyxy=False)`: IoU of centre-size boxes `[cx, cy, w, h]`.
    static func iou(_ a: SIMD4<Float>, _ b: SIMD4<Float>) -> Float {
        let tlx = max(a[0] - a[2] / 2, b[0] - b[2] / 2)
        let tly = max(a[1] - a[3] / 2, b[1] - b[3] / 2)
        let brx = min(a[0] + a[2] / 2, b[0] + b[2] / 2)
        let bry = min(a[1] + a[3] / 2, b[1] + b[3] / 2)
        let intersection = (tlx < brx && tly < bry) ? (brx - tlx) * (bry - tly) : 0
        return intersection / (a[2] * a[3] + b[2] * b[3] - intersection)
    }

    private static func sigmoid(_ x: Float) -> Float { 1 / (1 + exp(-x)) }

    /// `get_assignments` for one image.
    /// - Parameters:
    ///   - targets: Ground truth.
    ///   - boxes: Decoded predicted boxes `[cx, cy, w, h]` per anchor.
    ///   - classLogits: `anchors × numClasses` logits, row-major.
    ///   - objectLogits: One objectness logit per anchor.
    static func assign(targets: [YOLOXTarget], boxes: [SIMD4<Float>], classLogits: [Float],
                       objectLogits: [Float], numClasses: Int, grid: YOLOXGrid) -> YOLOXAssignment {
        let anchors = grid.count
        let gts = targets.map { SIMD4($0.centerX, $0.centerY, $0.width, $0.height) }

        // get_geometry_constraint: anchor centres within 1.5 strides of an object centre.
        var inCenters = [[Bool]](repeating: [Bool](repeating: false, count: anchors), count: targets.count)
        var candidates: [Int] = []
        for a in 0..<anchors {
            let stride = grid.strides[a]
            let cx = (grid.xShifts[a] + 0.5) * stride
            let cy = (grid.yShifts[a] + 0.5) * stride
            let radius = stride * 1.5
            var any = false
            for (g, gt) in gts.enumerated() {
                let deltas = [cx - (gt[0] - radius), (gt[0] + radius) - cx, cy - (gt[1] - radius), (gt[1] + radius) - cy]
                if deltas.min()! > 0 {
                    inCenters[g][a] = true
                    any = true
                }
            }
            if any { candidates.append(a) }
        }
        var foreground = [Bool](repeating: false, count: anchors)
        guard !candidates.isEmpty, !targets.isEmpty else {
            return YOLOXAssignment(foreground: foreground, matchedTargets: [], matchedIoUs: [])
        }

        // Pairwise IoU and cost over the candidate anchors.
        let n = candidates.count
        var ious = [[Float]](repeating: [Float](repeating: 0, count: n), count: targets.count)
        var cost = ious
        var scores = [[Float]](repeating: [], count: n)
        for (j, a) in candidates.enumerated() {
            let objectness = sigmoid(objectLogits[a])
            scores[j] = (0..<numClasses).map { c in
                (sigmoid(classLogits[a * numClasses + c]) * objectness).squareRoot()
            }
        }
        for (g, target) in targets.enumerated() {
            for (j, a) in candidates.enumerated() {
                let iou = iou(gts[g], boxes[a])
                ious[g][j] = iou
                // F.binary_cross_entropy, which clamps each log term at -100.
                var classCost: Float = 0
                for c in 0..<numClasses {
                    let p = scores[j][c]
                    classCost -= c == target.classID ? max(log(p), -100) : max(log(1 - p), -100)
                }
                cost[g][j] = classCost + 3 * -log(iou + 1e-8) + (inCenters[g][a] ? 0 : 1e6)
            }
        }

        // simota_matching.
        let candidateK = min(10, n)
        var matching = [[Bool]](repeating: [Bool](repeating: false, count: n), count: targets.count)
        for g in 0..<targets.count {
            let topIoUs = ious[g].sorted(by: >).prefix(candidateK)
            let dynamicK = max(Int(topIoUs.reduce(0, +)), 1)  // .int() truncates
            let order = (0..<n).sorted { cost[g][$0] < cost[g][$1] || (cost[g][$0] == cost[g][$1] && $0 < $1) }
            for j in order.prefix(dynamicK) { matching[g][j] = true }
        }
        var matchedTargets: [Int] = []
        var matchedIoUs: [Float] = []
        for (j, a) in candidates.enumerated() {
            let claimants = (0..<targets.count).filter { matching[$0][j] }
            guard !claimants.isEmpty else { continue }
            var owner = claimants[0]
            if claimants.count > 1 {
                // torch.min over all objects returns the first index of the minimum cost.
                owner = 0
                for g in 1..<targets.count where cost[g][j] < cost[owner][j] { owner = g }
            }
            foreground[a] = true
            matchedTargets.append(owner)
            matchedIoUs.append(ious[owner][j])
        }
        return YOLOXAssignment(foreground: foreground, matchedTargets: matchedTargets, matchedIoUs: matchedIoUs)
    }
}

#if canImport(MLX)
import MLX
import MLXNN

/// The YOLOX training loss for one batch, with its parts.
public struct YOLOXLossOutput {
    /// `5 × iou + objectness + classification + l1`, the value to differentiate.
    public let total: MLXArray
    /// The IoU loss `1 − IoU²` over foreground anchors, already multiplied by 5.
    public let iou: MLXArray
    /// Binary cross-entropy of objectness over all anchors.
    public let objectness: MLXArray
    /// Binary cross-entropy of class scores over foreground anchors, with IoU-weighted targets.
    public let classification: MLXArray
    /// L1 loss of the raw box offsets (0 unless ``YOLOXLoss/useL1`` is on).
    public let l1: MLXArray
    /// Foreground anchors in the batch.
    public let foregroundCount: Int
    /// Foreground anchors per ground-truth object.
    public let foregroundPerTarget: Double
}

/// The YOLOX training objective: SimOTA label assignment, then IoU, objectness,
/// classification and (late in training) L1 losses, each divided by the foreground count.
///
/// Put the model in training mode first (`model.train(true)`), so BatchNorm uses batch
/// statistics, and call it inside `valueAndGrad`.
///
/// ```swift
/// let loss = YOLOXLoss()
/// let step = valueAndGrad(model: model) { model, arrays in
///     [try! loss(model: model, images: arrays[0], targets: targets).total]
/// }
/// let (values, gradients) = step(model, [images])
/// ```
public struct YOLOXLoss: Sendable {
    /// Adds the L1 loss on raw offsets; YOLOX switches it on for the last 15 epochs.
    public var useL1: Bool

    /// Creates the loss.
    public init(useL1: Bool = false) {
        self.useL1 = useL1
    }

    /// Computes the loss of `model` on a batch.
    /// - Parameters:
    ///   - model: The network.
    ///   - images: NHWC BGR images, 0–255, sides multiples of 32.
    ///   - targets: Ground truth per image, in input pixels.
    /// - Throws: `VisionError.invalidInput` if the batch and targets disagree or a class is out of range.
    public func callAsFunction(model: YOLOXModel, images: MLXArray, targets: [[YOLOXTarget]]) throws -> YOLOXLossOutput {
        let features = model.pyramid(images)
        let (outputs, origin) = model.head.trainingOutputs(features)
        let grid = YOLOXGrid(sizes: features.map { ($0.dim(1), $0.dim(2)) }, strides: model.head.strides)
        return try losses(outputs: outputs, origin: origin, grid: grid, targets: targets,
                          numClasses: model.configuration.numClasses)
    }

    /// `get_losses` on head outputs: decoded boxes, then objectness and class logits.
    func losses(outputs: MLXArray, origin: MLXArray, grid: YOLOXGrid, targets: [[YOLOXTarget]],
                numClasses: Int) throws -> YOLOXLossOutput {
        let batch = outputs.dim(0)
        let anchors = outputs.dim(1)
        guard targets.count == batch else {
            throw VisionError.invalidInput("YOLOXLoss: \(targets.count) target lists for a batch of \(batch).")
        }
        guard targets.allSatisfy({ $0.allSatisfy { (0..<numClasses).contains($0.classID) } }) else {
            throw VisionError.invalidInput("YOLOXLoss: a target class is outside 0..<\(numClasses).")
        }

        let values = stopGradient(outputs).asType(.float32)
        eval(values)
        let flat = values.asArray(Float.self)
        let row = 5 + numClasses

        var foregroundIndices: [Int32] = []
        var regTargets: [Float] = []
        var clsTargets: [Float] = []
        var l1Targets: [Float] = []
        var objTargets = [Float](repeating: 0, count: batch * anchors)
        var targetCount = 0
        for b in 0..<batch {
            let imageTargets = targets[b]
            targetCount += imageTargets.count
            guard !imageTargets.isEmpty else { continue }
            let base = b * anchors * row
            let boxes = (0..<anchors).map { a in
                SIMD4(flat[base + a * row], flat[base + a * row + 1], flat[base + a * row + 2], flat[base + a * row + 3])
            }
            var classLogits = [Float](repeating: 0, count: anchors * numClasses)
            var objectLogits = [Float](repeating: 0, count: anchors)
            for a in 0..<anchors {
                objectLogits[a] = flat[base + a * row + 4]
                for c in 0..<numClasses { classLogits[a * numClasses + c] = flat[base + a * row + 5 + c] }
            }
            let assignment = SimOTA.assign(targets: imageTargets, boxes: boxes, classLogits: classLogits,
                                           objectLogits: objectLogits, numClasses: numClasses, grid: grid)
            var k = 0
            for a in 0..<anchors where assignment.foreground[a] {
                let target = imageTargets[assignment.matchedTargets[k]]
                foregroundIndices.append(Int32(b * anchors + a))
                objTargets[b * anchors + a] = 1
                regTargets += [target.centerX, target.centerY, target.width, target.height]
                for c in 0..<numClasses {
                    clsTargets.append(c == target.classID ? assignment.matchedIoUs[k] : 0)
                }
                let stride = grid.strides[a]
                // get_l1_target
                l1Targets += [target.centerX / stride - grid.xShifts[a], target.centerY / stride - grid.yShifts[a],
                              log(target.width / stride + 1e-8), log(target.height / stride + 1e-8)]
                k += 1
            }
        }

        let count = foregroundIndices.count
        let normalizer = Float(max(count, 1))
        let all = outputs.reshaped([batch * anchors, row])
        let objectness = binaryCrossEntropyWithLogits(all[0..., 4], MLXArray(objTargets)).sum() / normalizer

        var iouLoss = MLXArray(Float(0))
        var classification = MLXArray(Float(0))
        var l1 = MLXArray(Float(0))
        if count > 0 {
            let index = MLXArray(foregroundIndices)
            let foreground = all.take(index, axis: 0)
            iouLoss = Self.iouLoss(foreground[0..., 0..<4], MLXArray(regTargets, [count, 4])).sum() / normalizer
            classification = binaryCrossEntropyWithLogits(
                foreground[0..., 5...], MLXArray(clsTargets, [count, numClasses])).sum() / normalizer
            if useL1 {
                let raw = origin.reshaped([batch * anchors, 4]).take(index, axis: 0)
                l1 = abs(raw - MLXArray(l1Targets, [count, 4])).sum() / normalizer
            }
        }
        let weightedIoU = 5 * iouLoss
        return YOLOXLossOutput(
            total: weightedIoU + objectness + classification + l1,
            iou: weightedIoU, objectness: objectness, classification: classification, l1: l1,
            foregroundCount: count, foregroundPerTarget: Double(count) / Double(max(targetCount, 1)))
    }

    /// `IOUloss(loss_type="iou")`: `1 − IoU²` for centre-size boxes.
    static func iouLoss(_ pred: MLXArray, _ target: MLXArray) -> MLXArray {
        let pc = pred[0..., 0..<2], pw = pred[0..., 2..<4]
        let tc = target[0..., 0..<2], tw = target[0..., 2..<4]
        let tl = maximum(pc - pw / 2, tc - tw / 2)
        let br = minimum(pc + pw / 2, tc + tw / 2)
        let areaP = pw.product(axis: 1)
        let areaT = tw.product(axis: 1)
        let enclosed = (tl .< br).asType(.float32).product(axis: 1)
        let intersection = (br - tl).product(axis: 1) * enclosed
        let iou = intersection / (areaP + areaT - intersection + 1e-16)
        return 1 - iou * iou
    }

    /// `BCEWithLogitsLoss(reduction="none")`, in its numerically stable form.
    static func binaryCrossEntropyWithLogits(_ logits: MLXArray, _ targets: MLXArray) -> MLXArray {
        maximum(logits, 0) - logits * targets + log1p(exp(-abs(logits)))
    }

    private func binaryCrossEntropyWithLogits(_ logits: MLXArray, _ targets: MLXArray) -> MLXArray {
        Self.binaryCrossEntropyWithLogits(logits, targets)
    }
}

extension YOLOXHead {
    /// The training branch of `forward` with `get_output_and_grid`: per anchor, the decoded
    /// box `(cx, cy, w, h)` in input pixels, then the objectness and class **logits**; and
    /// the raw box offsets, for the L1 loss.
    func trainingOutputs(_ features: [MLXArray]) -> (outputs: MLXArray, origin: MLXArray) {
        var outputs: [MLXArray] = []
        var origins: [MLXArray] = []
        for (k, feature) in features.enumerated() {
            let x = stems[k](feature)
            let clsFeature = clsConvs[k].reduce(x) { $1($0) }
            let regFeature = regConvs[k].reduce(x) { $1($0) }
            let reg = regPreds[k](regFeature)
            let (b, h, w) = (reg.dim(0), reg.dim(1), reg.dim(2))
            let stride = Float(strides[k])
            let xs = broadcast(MLXArray(0..<w).asType(.float32).reshaped([1, w]), to: [h, w])
            let ys = broadcast(MLXArray(0..<h).asType(.float32).reshaped([h, 1]), to: [h, w])
            let grid = stacked([xs, ys], axis: -1).reshaped([1, h * w, 2])
            let raw = reg.reshaped([b, h * w, 4])
            let decoded = concatenated([(raw[0..., 0..., 0..<2] + grid) * stride,
                                        exp(raw[0..., 0..., 2..<4]) * stride], axis: -1)
            let obj = objPreds[k](regFeature).reshaped([b, h * w, 1])
            let cls = clsPreds[k](clsFeature).reshaped([b, h * w, numClasses])
            outputs.append(concatenated([decoded, obj, cls], axis: -1))
            origins.append(raw)
        }
        return (concatenated(outputs, axis: 1), concatenated(origins, axis: 1))
    }
}
#endif
