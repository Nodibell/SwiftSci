// SPDX-License-Identifier: AGPL-3.0-only
// Part of SwiftSci's YOLO implementation: a Swift/MLX port of Ultralytics YOLO
// (https://github.com/ultralytics/ultralytics, Copyright Ultralytics, AGPL-3.0).
// Unlike the rest of SwiftSci (MIT), this file is licensed under the GNU AGPL-3.0.
// See NOTICE and LICENSE-AGPL-3.0.

// SwiftYOLO runs on MLX; without it the module is empty.
#if canImport(MLX)
import Foundation
import SwiftVision

/// Training augmentation for YOLO classification, following Ultralytics `classify_augmentations` with
/// `auto_augment=None`: random resized crop, flips, color jitter, then random erasing.
public struct YOLOClassificationAugmentation: Sendable, Equatable, Codable {
    /// Range of the crop area as a fraction of the image area (Ultralytics uses `(1 − scale, 1)` = `0.5...1`).
    public var cropScale: ClosedRange<Double>
    /// Range of the crop aspect ratio, sampled log-uniformly.
    public var cropAspectRatio: ClosedRange<Double>
    /// Probability of a horizontal flip (`fliplr`).
    public var horizontalFlip: Double
    /// Probability of a vertical flip (`flipud`).
    public var verticalFlip: Double
    /// Maximum hue shift as a fraction of the hue circle (`hsv_h`).
    public var hue: Double
    /// Maximum relative saturation change (`hsv_s`).
    public var saturation: Double
    /// Maximum relative brightness and contrast change (`hsv_v`).
    public var value: Double
    /// Probability of erasing a random rectangle (`erasing`).
    public var erasing: Double

    /// Creates augmentation settings; defaults are the Ultralytics classification defaults.
    public init(cropScale: ClosedRange<Double> = 0.5...1, cropAspectRatio: ClosedRange<Double> = 0.75...(4.0 / 3.0),
                horizontalFlip: Double = 0.5, verticalFlip: Double = 0, hue: Double = 0.015, saturation: Double = 0.7,
                value: Double = 0.4, erasing: Double = 0.4) {
        self.cropScale = cropScale
        self.cropAspectRatio = cropAspectRatio
        self.horizontalFlip = horizontalFlip
        self.verticalFlip = verticalFlip
        self.hue = hue
        self.saturation = saturation
        self.value = value
        self.erasing = erasing
    }

    /// No augmentation: training images get the same resize and center crop as validation.
    public static let none = YOLOClassificationAugmentation(cropScale: 1...1, cropAspectRatio: 1...1, horizontalFlip: 0,
                                                            hue: 0, saturation: 0, value: 0, erasing: 0)

    var isIdentity: Bool { self == .none }

    /// Returns an augmented `size × size` planar RGB image (`[3 · size · size]`, values in `[0, 1]`).
    func apply(_ image: ImageDataset, size: Int, random: inout YOLORandom) -> [Float] {
        if isIdentity { return YOLOClassificationPreprocessor(size: size).planes(image: image) }
        let w = image.width, h = image.height
        let (x0, y0, cw, ch) = cropBox(width: w, height: h, random: &random)
        var planes = YOLOClassificationPreprocessor.rgbPlanes(image)
        // Crop, then resize with Pillow's antialiased bilinear filter (torchvision RandomResizedCrop on PIL images).
        planes = planes.map { plane in
            var crop = [Float](repeating: 0, count: cw * ch)
            for y in 0..<ch {
                for x in 0..<cw { crop[y * cw + x] = plane[(y0 + y) * w + x0 + x] }
            }
            return ImageResampling.resizeAntialiasedBilinear(crop, width: cw, height: ch, toWidth: size, toHeight: size)
        }
        if random.chance(horizontalFlip) { planes = planes.map { Self.flipped($0, size: size, horizontal: true) } }
        if random.chance(verticalFlip) { planes = planes.map { Self.flipped($0, size: size, horizontal: false) } }
        colorJitter(&planes, random: &random)
        var output = planes.flatMap { $0 }
        if random.chance(erasing) { erase(&output, size: size, random: &random) }
        return output
    }

    /// torchvision `RandomResizedCrop.get_params`.
    func cropBox(width w: Int, height h: Int, random: inout YOLORandom) -> (Int, Int, Int, Int) {
        let area = Double(w * h)
        let logRatio = log(cropAspectRatio.lowerBound)...log(cropAspectRatio.upperBound)
        for _ in 0..<10 {
            let target = area * random.uniform(cropScale)
            let aspect = exp(random.uniform(logRatio))
            let cw = Int((target * aspect).squareRoot().rounded()), ch = Int((target / aspect).squareRoot().rounded())
            if cw > 0, cw <= w, ch > 0, ch <= h {
                let y = Int(random.next() % UInt64(h - ch + 1)), x = Int(random.next() % UInt64(w - cw + 1))
                return (x, y, cw, ch)
            }
        }
        let ratio = Double(w) / Double(h)
        var cw = w, ch = h
        if ratio < cropAspectRatio.lowerBound {
            ch = Int((Double(w) / cropAspectRatio.lowerBound).rounded())
        } else if ratio > cropAspectRatio.upperBound {
            cw = Int((Double(h) * cropAspectRatio.upperBound).rounded())
        }
        cw = min(max(cw, 1), w); ch = min(max(ch, 1), h)
        return ((w - cw) / 2, (h - ch) / 2, cw, ch)
    }

    /// torchvision `ColorJitter(brightness=v, contrast=v, saturation=s, hue=h)`: the four adjustments in random order,
    /// each rounded to 8 bits like the PIL operations it mirrors.
    func colorJitter(_ planes: inout [[Float]], random: inout YOLORandom) {
        var ops: [Int] = [0, 1, 2, 3]
        ops.shuffle(using: &random)
        let b = value > 0 ? random.uniform(max(0, 1 - value)...(1 + value)) : 1
        let c = value > 0 ? random.uniform(max(0, 1 - value)...(1 + value)) : 1
        let s = saturation > 0 ? random.uniform(max(0, 1 - saturation)...(1 + saturation)) : 1
        let hShift = hue > 0 ? random.uniform(-hue...hue) : 0
        guard planes.count == 3 else { return }
        let n = planes[0].count
        func blend(_ factor: Double, with other: (Int) -> Float) {
            let f = Float(factor)
            for ch in 0..<3 {
                for i in 0..<n { planes[ch][i] = Self.quantize(f * planes[ch][i] + (1 - f) * other(i)) }
            }
        }
        func gray(_ i: Int) -> Float { 0.299 * planes[0][i] + 0.587 * planes[1][i] + 0.114 * planes[2][i] }
        for op in ops {
            switch op {
            case 0 where b != 1:
                blend(b) { _ in 0 }
            case 1 where c != 1:
                let mean = (0..<n).reduce(Float(0)) { $0 + Self.quantize(gray($1)) } / Float(max(n, 1))
                let level = (mean * 255).rounded() / 255
                blend(c) { _ in level }
            case 2 where s != 1:
                let g = (0..<n).map { Self.quantize(gray($0)) }
                blend(s) { g[$0] }
            case 3 where hShift != 0:
                for i in 0..<n {
                    let (hh, ss, vv) = Self.hsv(planes[0][i], planes[1][i], planes[2][i])
                    var shifted = hh + Float(hShift)
                    shifted -= shifted.rounded(.down)
                    let (r, g, bb) = Self.rgb(shifted, ss, vv)
                    planes[0][i] = Self.quantize(r); planes[1][i] = Self.quantize(g); planes[2][i] = Self.quantize(bb)
                }
            default:
                break
            }
        }
    }

    /// torchvision `RandomErasing(scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0)` on the planar output.
    func erase(_ image: inout [Float], size: Int, random: inout YOLORandom) {
        let area = Double(size * size)
        let logRatio = log(0.3)...log(3.3)
        for _ in 0..<10 {
            let target = area * random.uniform(0.02...0.33)
            let aspect = exp(random.uniform(logRatio))
            let eh = Int((target * aspect).squareRoot().rounded()), ew = Int((target / aspect).squareRoot().rounded())
            guard eh < size, ew < size, eh > 0, ew > 0 else { continue }
            let top = Int(random.next() % UInt64(size - eh + 1)), left = Int(random.next() % UInt64(size - ew + 1))
            for ch in 0..<3 {
                for y in top..<(top + eh) {
                    for x in left..<(left + ew) { image[ch * size * size + y * size + x] = 0 }
                }
            }
            return
        }
    }

    static func flipped(_ plane: [Float], size: Int, horizontal: Bool) -> [Float] {
        var out = plane
        for y in 0..<size {
            for x in 0..<size {
                out[y * size + x] = horizontal ? plane[y * size + (size - 1 - x)] : plane[(size - 1 - y) * size + x]
            }
        }
        return out
    }

    @inline(__always)
    static func quantize(_ v: Float) -> Float { min(max((v * 255).rounded(), 0), 255) / 255 }

    static func hsv(_ r: Float, _ g: Float, _ b: Float) -> (Float, Float, Float) {
        let maxc = max(r, g, b), minc = min(r, g, b), delta = maxc - minc
        guard delta > 0 else { return (0, 0, maxc) }
        let s = delta / maxc
        var h: Float
        if maxc == r { h = (g - b) / delta } else if maxc == g { h = 2 + (b - r) / delta } else { h = 4 + (r - g) / delta }
        h /= 6
        if h < 0 { h += 1 }
        return (h, s, maxc)
    }

    static func rgb(_ h: Float, _ s: Float, _ v: Float) -> (Float, Float, Float) {
        guard s > 0 else { return (v, v, v) }
        let h6 = h * 6, i = Int(h6.rounded(.down)) % 6, f = h6 - h6.rounded(.down)
        let p = v * (1 - s), q = v * (1 - s * f), t = v * (1 - s * (1 - f))
        switch i {
        case 0: return (v, t, p)
        case 1: return (q, v, p)
        case 2: return (p, v, t)
        case 3: return (p, q, v)
        case 4: return (t, p, v)
        default: return (v, p, q)
        }
    }
}
#endif // canImport(MLX)
