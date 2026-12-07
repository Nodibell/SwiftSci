// SPDX-License-Identifier: AGPL-3.0-only
// Part of SwiftSci's YOLO implementation: a Swift/MLX port of Ultralytics YOLO
// (https://github.com/ultralytics/ultralytics, Copyright Ultralytics, AGPL-3.0).
// Unlike the rest of SwiftSci (MIT), this file is licensed under the GNU AGPL-3.0.
// See NOTICE and LICENSE-AGPL-3.0.

// SwiftYOLO runs on MLX; without it the module is empty.
#if canImport(MLX)
import Foundation
import SwiftVision

/// Resampling that reproduces the reference Python pipelines YOLO weights were trained with, so SwiftSci inputs match
/// Ultralytics to within one 8-bit level.
///
/// Planes are row-major `Float` values in `[0, 1]`. When the input holds 8-bit data (every value a multiple of `1/255`,
/// as for decoded images), each pass rounds to the nearest `1/255` like the 8-bit libraries it mirrors; other inputs
/// are interpolated without rounding, so e.g. a constant plane keeps its exact value.
enum ImageResampling {

    /// OpenCV `cv2.resize(..., interpolation=INTER_LINEAR)`: two-tap bilinear sampling at
    /// `(dst + 0.5) × in / out − 0.5`, edge-clamped, without antialiasing (Ultralytics detection letterbox).
    static func resizeLinear(_ plane: [Float], width: Int, height: Int, toWidth newW: Int, toHeight newH: Int) -> [Float] {
        if width == newW && height == newH { return plane }
        func taps(_ inSize: Int, _ outSize: Int) -> [(Int, Int, Float)] {
            let scale = Double(inSize) / Double(outSize)
            return (0..<outSize).map { d in
                var s = (Double(d) + 0.5) * scale - 0.5
                var i0 = Int(s.rounded(.down))
                var frac = s - Double(i0)
                if i0 < 0 { i0 = 0; frac = 0; s = 0 }
                if i0 >= inSize - 1 { i0 = inSize - 1; frac = 0 }
                let i1 = min(i0 + 1, inSize - 1)
                return (i0, i1, Float(frac))
            }
        }
        let xs = taps(width, newW), ys = taps(height, newH)
        let quantize = isEightBit(plane) ? Self.quantize : { $0 }
        var out = [Float](repeating: 0, count: newW * newH)
        for (y, (y0, y1, fy)) in ys.enumerated() {
            for (x, (x0, x1, fx)) in xs.enumerated() {
                let top = plane[y0 * width + x0] * (1 - fx) + plane[y0 * width + x1] * fx
                let bottom = plane[y1 * width + x0] * (1 - fx) + plane[y1 * width + x1] * fx
                out[y * newW + x] = quantize(top * (1 - fy) + bottom * fy)
            }
        }
        return out
    }

    /// Pillow `Image.resize(..., BILINEAR)` (used by torchvision `Resize` on PIL images): separable triangle filter
    /// whose support widens with the downscale factor (antialiasing); horizontal pass first, each pass rounded to 8 bits.
    static func resizeAntialiasedBilinear(_ plane: [Float], width: Int, height: Int,
                                          toWidth newW: Int, toHeight newH: Int) -> [Float] {
        var current = plane
        var currentW = width
        let quantize = isEightBit(plane) ? Self.quantize : { $0 }
        if newW != width {
            let coefficients = pillowCoefficients(inSize: width, outSize: newW)
            var out = [Float](repeating: 0, count: newW * height)
            for y in 0..<height {
                for (x, (start, weights)) in coefficients.enumerated() {
                    var sum: Float = 0
                    for (k, w) in weights.enumerated() { sum += current[y * currentW + start + k] * w }
                    out[y * newW + x] = quantize(sum)
                }
            }
            current = out
            currentW = newW
        }
        if newH != height {
            let coefficients = pillowCoefficients(inSize: height, outSize: newH)
            var out = [Float](repeating: 0, count: currentW * newH)
            for (y, (start, weights)) in coefficients.enumerated() {
                for x in 0..<currentW {
                    var sum: Float = 0
                    for (k, w) in weights.enumerated() { sum += current[(start + k) * currentW + x] * w }
                    out[y * currentW + x] = quantize(sum)
                }
            }
            current = out
        }
        return current
    }

    /// Pillow `precompute_coeffs` for the bilinear (triangle, support 1) filter.
    private static func pillowCoefficients(inSize: Int, outSize: Int) -> [(start: Int, weights: [Float])] {
        let scale = Double(inSize) / Double(outSize)
        let filterScale = max(scale, 1)
        let support = 1.0 * filterScale
        return (0..<outSize).map { xx in
            let center = (Double(xx) + 0.5) * scale
            let xmin = max(Int(center - support + 0.5), 0)
            let xmax = min(Int(center + support + 0.5), inSize)
            var weights = (xmin..<xmax).map { x -> Double in
                let t = abs((Double(x) - center + 0.5) / filterScale)
                return t < 1 ? 1 - t : 0
            }
            let total = weights.reduce(0, +)
            if total > 0 { weights = weights.map { $0 / total } }
            return (xmin, weights.map(Float.init))
        }
    }

    /// Whether every value lies on the 8-bit grid `k / 255`.
    static func isEightBit(_ plane: [Float]) -> Bool {
        plane.allSatisfy { abs($0 * 255 - ($0 * 255).rounded()) < 1e-3 }
    }

    @inline(__always)
    private static func quantize(_ value: Float) -> Float {
        min(max((value * 255).rounded(), 0), 255) / 255
    }
}
#endif // canImport(MLX)
