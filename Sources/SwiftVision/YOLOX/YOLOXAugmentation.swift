// SPDX-License-Identifier: Apache-2.0
// Ported from YOLOX (Megvii), Apache-2.0: yolox/data/data_augment.py (augment_hsv,
// get_aug_params, get_affine_matrix, apply_affine_to_bboxes, random_affine, _mirror, preproc,
// TrainTransform), yolox/data/datasets/mosaicdetection.py (get_mosaic_coordinate,
// MosaicDetection.__getitem__, mixup) and yolox/utils/boxes.py (adjust_box_anns, xyxy2cxcywh)
// https://github.com/Megvii-BaseDetection/YOLOX/tree/6ddff4824372906469a7fae2dc3206c7aa4bbaee
// Copyright (c) Megvii Inc. All rights reserved.
// Changed for SwiftSci: translated from Python/NumPy/OpenCV to Swift. Warping and colour
// conversion follow OpenCV 5's formulas; resizing is bilinear in floating point, where OpenCV
// uses platform-specific fixed point, so pixels can differ by a grey level. Random draws go
// through YOLOXRandomSource in YOLOX's order, so a run can be replayed.
// See NOTICE and LICENSE-APACHE-2.0.

import Foundation

/// An 8-bit BGR image, rows of interleaved pixels (OpenCV's layout).
struct YOLOXImage: Equatable, Sendable {
    var width: Int
    var height: Int
    var pixels: [UInt8]

    init(width: Int, height: Int, pixels: [UInt8]) {
        precondition(pixels.count == width * height * 3, "YOLOXImage: pixel count does not match the size")
        self.width = width
        self.height = height
        self.pixels = pixels
    }

    /// A uniform image.
    init(width: Int, height: Int, fill: UInt8) {
        self.init(width: width, height: height, pixels: [UInt8](repeating: fill, count: width * height * 3))
    }
}

/// A box in pixel corners with its class, as YOLOX datasets return labels.
struct YOLOXLabel: Equatable, Sendable {
    var x1: Double
    var y1: Double
    var x2: Double
    var y2: Double
    var classID: Double
}

/// The random draws YOLOX's augmentation makes, one call per Python draw.
protocol YOLOXRandomSource {
    /// `random.random()`: uniform in `[0, 1)`.
    mutating func unit() -> Double
    /// `random.uniform(low, high)` (also each element of `np.random.uniform`).
    mutating func uniform(_ low: Double, _ high: Double) -> Double
    /// `random.randint(low, high)`, both ends included (also `np.random.randint(low, high + 1)`).
    mutating func integer(_ low: Int, _ high: Int) -> Int
}

/// A ``YOLOXRandomSource`` over any Swift random-number generator.
struct YOLOXGeneratorSource<Generator: RandomNumberGenerator>: YOLOXRandomSource {
    var generator: Generator

    mutating func unit() -> Double { Double.random(in: 0..<1, using: &generator) }
    mutating func uniform(_ low: Double, _ high: Double) -> Double { low + (high - low) * unit() }
    mutating func integer(_ low: Int, _ high: Int) -> Int { Int.random(in: low...high, using: &generator) }
}

/// YOLOX's training augmentation settings (`yolox_base.Exp` defaults).
struct YOLOXAugmentationSettings: Equatable, Sendable {
    var mosaicProbability = 1.0
    var mixupProbability = 1.0
    var hsvProbability = 1.0
    var flipProbability = 0.5
    var degrees = 10.0
    var translate = 0.1
    var mosaicScale: (Double, Double) = (0.1, 2)
    var enableMixup = true
    var mixupScale: (Double, Double) = (0.5, 1.5)
    var shear = 2.0
    /// `TrainTransform(max_labels=120)`, as `MosaicDetection` uses it.
    var maxLabels = 120

    static func == (a: Self, b: Self) -> Bool {
        a.mosaicProbability == b.mosaicProbability && a.mixupProbability == b.mixupProbability
            && a.hsvProbability == b.hsvProbability && a.flipProbability == b.flipProbability
            && a.degrees == b.degrees && a.translate == b.translate && a.mosaicScale == b.mosaicScale
            && a.enableMixup == b.enableMixup && a.mixupScale == b.mixupScale && a.shear == b.shear
            && a.maxLabels == b.maxLabels
    }
}

/// YOLOX's data augmentation for training.
enum YOLOXAugmentation {

    // MARK: Pixel operations

    /// `cv2.resize(..., INTER_LINEAR)` to `width` × `height`: bilinear with half-pixel centres
    /// and edge clamping, rounded to the nearest grey level.
    static func resize(_ image: YOLOXImage, width: Int, height: Int) -> YOLOXImage {
        if width == image.width && height == image.height { return image }
        func taps(_ source: Int, _ destination: Int) -> [(Int, Int, Float)] {
            let ratio = Double(source) / Double(destination)
            return (0..<destination).map { d in
                let position = (Double(d) + 0.5) * ratio - 0.5
                var i0 = Int(position.rounded(.down))
                var weight = position - Double(i0)
                if i0 < 0 { i0 = 0; weight = 0 }
                if i0 >= source - 1 { return (source - 1, source - 1, 0) }
                return (i0, i0 + 1, Float(weight))
            }
        }
        let xs = taps(image.width, width)
        let ys = taps(image.height, height)
        var output = [UInt8](repeating: 0, count: width * height * 3)
        image.pixels.withUnsafeBufferPointer { src in
            output.withUnsafeMutableBufferPointer { dst in
                for y in 0..<height {
                    let (y0, y1, wy) = ys[y]
                    for x in 0..<width {
                        let (x0, x1, wx) = xs[x]
                        for c in 0..<3 {
                            let a = Float(src[(y0 * image.width + x0) * 3 + c])
                            let b = Float(src[(y0 * image.width + x1) * 3 + c])
                            let d = Float(src[(y1 * image.width + x0) * 3 + c])
                            let e = Float(src[(y1 * image.width + x1) * 3 + c])
                            let value = (a * (1 - wx) + b * wx) * (1 - wy) + (d * (1 - wx) + e * wx) * wy
                            dst[(y * width + x) * 3 + c] = UInt8(min(max(value.rounded(), 0), 255))
                        }
                    }
                }
            }
        }
        return YOLOXImage(width: width, height: height, pixels: output)
    }

    /// Copies `source[sy1..<sy2, sx1..<sx2]` into `target` at `(tx, ty)`.
    static func paste(_ source: YOLOXImage, rows sy: Range<Int>, columns sx: Range<Int>,
                      into target: inout YOLOXImage, x tx: Int, y ty: Int) {
        guard !sy.isEmpty, !sx.isEmpty else { return }
        for (row, y) in sy.enumerated() {
            let from = (y * source.width + sx.lowerBound) * 3
            let to = ((ty + row) * target.width + tx) * 3
            target.pixels.replaceSubrange(to..<(to + sx.count * 3), with: source.pixels[from..<(from + sx.count * 3)])
        }
    }

    /// `image[:, ::-1]`.
    static func flipHorizontally(_ image: YOLOXImage) -> YOLOXImage {
        var output = image.pixels
        for y in 0..<image.height {
            for x in 0..<image.width {
                let from = (y * image.width + (image.width - 1 - x)) * 3
                let to = (y * image.width + x) * 3
                output[to] = image.pixels[from]
                output[to + 1] = image.pixels[from + 1]
                output[to + 2] = image.pixels[from + 2]
            }
        }
        return YOLOXImage(width: image.width, height: image.height, pixels: output)
    }

    /// `preproc` without the transpose: resize by `min(h / height, w / width)` into a grey
    /// (114) canvas at the top-left. Returns the canvas and the ratio.
    static func letterbox(_ image: YOLOXImage, width: Int, height: Int) -> (YOLOXImage, Double) {
        let r = min(Double(height) / Double(image.height), Double(width) / Double(image.width))
        let resized = resize(image, width: Int(Double(image.width) * r), height: Int(Double(image.height) * r))
        var canvas = YOLOXImage(width: width, height: height, fill: 114)
        paste(resized, rows: 0..<resized.height, columns: 0..<resized.width, into: &canvas, x: 0, y: 0)
        return (canvas, r)
    }

    // MARK: Colour

    private static let hsvShift = 12
    private static let saturationDivisors: [Int] = (0..<256).map {
        $0 == 0 ? 0 : Int((Double(255 << hsvShift) / Double($0)).rounded(.toNearestOrEven))
    }
    private static let hueDivisors: [Int] = (0..<256).map {
        $0 == 0 ? 0 : Int((Double(180 << hsvShift) / (6 * Double($0))).rounded(.toNearestOrEven))
    }

    /// `cv2.cvtColor(BGR2HSV)` for one 8-bit pixel: hue 0..<180, saturation and value 0...255.
    static func hsv(b: Int, g: Int, r: Int) -> (Int, Int, Int) {
        let v = max(b, g, r)
        let diff = v - min(b, g, r)
        let s = (diff * saturationDivisors[v] + (1 << (hsvShift - 1))) >> hsvShift
        var h: Int
        if v == r {
            h = g - b
        } else if v == g {
            h = b - r + 2 * diff
        } else {
            h = r - g + 4 * diff
        }
        h = (h * hueDivisors[diff] + (1 << (hsvShift - 1))) >> hsvShift
        if h < 0 { h += 180 }
        return (h, s, v)
    }

    /// `cv2.cvtColor(HSV2BGR)` for one 8-bit pixel.
    static func bgr(h: Int, s: Int, v: Int) -> (UInt8, UInt8, UInt8) {
        let value = Float(v) * (1 / 255)
        let saturation = Float(s) * (1 / 255)
        var b = value, g = value, r = value
        if saturation != 0 {
            var hue = Float(h) * (6 / 180)
            while hue < 0 { hue += 6 }
            while hue >= 6 { hue -= 6 }
            var sector = Int(hue.rounded(.down))
            hue -= Float(sector)
            if sector < 0 || sector >= 6 { sector = 0; hue = 0 }
            let tab = [value, value * (1 - saturation), value * (1 - saturation * hue),
                       value * (1 - saturation * (1 - hue))]
            let order = [[1, 3, 0], [1, 0, 2], [3, 0, 1], [0, 2, 1], [0, 1, 3], [2, 1, 0]][sector]
            (b, g, r) = (tab[order[0]], tab[order[1]], tab[order[2]])
        }
        // OpenCV's 8-bit path truncates here (checked against OpenCV 5.1: no pixel differs).
        func byte(_ x: Float) -> UInt8 { UInt8(min(max(x * 255, 0), 255)) }
        return (byte(b), byte(g), byte(r))
    }

    /// The gains `augment_hsv` draws: `uniform(-1, 1, 3) × [5, 30, 30] × randint(0, 2, 3)`,
    /// truncated to integers.
    static func hsvGains(hue: Double = 5, saturation: Double = 30, value: Double = 30,
                         using random: inout some YOLOXRandomSource) -> (Int, Int, Int) {
        let u = (0..<3).map { _ in random.uniform(-1, 1) }
        let keep = (0..<3).map { _ in random.integer(0, 1) }
        return (Int(u[0] * hue * Double(keep[0])), Int(u[1] * saturation * Double(keep[1])),
                Int(u[2] * value * Double(keep[2])))
    }

    /// `augment_hsv` with given gains: hue shifted modulo 180, saturation and value clipped.
    static func applyHSV(_ image: inout YOLOXImage, gains: (Int, Int, Int)) {
        for p in stride(from: 0, to: image.pixels.count, by: 3) {
            let (h, s, v) = hsv(b: Int(image.pixels[p]), g: Int(image.pixels[p + 1]), r: Int(image.pixels[p + 2]))
            let hue = ((h + gains.0) % 180 + 180) % 180
            let saturation = min(max(s + gains.1, 0), 255)
            let value = min(max(v + gains.2, 0), 255)
            (image.pixels[p], image.pixels[p + 1], image.pixels[p + 2]) = bgr(h: hue, s: saturation, v: value)
        }
    }

    // MARK: Geometry

    /// `get_aug_params` for a symmetric range around `center`.
    private static func parameter(_ value: Double, center: Double = 0, using random: inout some YOLOXRandomSource) -> Double {
        random.uniform(center - value, center + value)
    }

    /// `get_affine_matrix`: rotation and scale about the origin, shear, then translation.
    /// Returns the 2 × 3 matrix row by row.
    static func affineMatrix(width: Int, height: Int, degrees: Double, translate: Double,
                             scales: (Double, Double), shear: Double,
                             using random: inout some YOLOXRandomSource) -> [Double] {
        let angle = parameter(degrees, using: &random)
        let scale = random.uniform(scales.0, scales.1)
        // cv2.getRotationMatrix2D(center=(0, 0), angle, scale)
        let alpha = scale * cos(angle * .pi / 180)
        let beta = scale * sin(angle * .pi / 180)
        let r0 = [alpha, beta, 0.0]
        let r1 = [-beta, alpha, 0.0]
        let shearX = tan(parameter(shear, using: &random) * .pi / 180)
        let shearY = tan(parameter(shear, using: &random) * .pi / 180)
        var m = [r0[0] + shearY * r1[0], r0[1] + shearY * r1[1], 0,
                 r1[0] + shearX * r0[0], r1[1] + shearX * r0[1], 0]
        m[2] = parameter(translate, using: &random) * Double(width)
        m[5] = parameter(translate, using: &random) * Double(height)
        return m
    }

    /// `cv2.warpAffine(image, M, (width, height), borderValue=114)`: bilinear, with source
    /// pixels outside the image read as 114. OpenCV 5 computes this in floating point too;
    /// the fixture matches it exactly.
    static func warpAffine(_ image: YOLOXImage, matrix m: [Double], width: Int, height: Int) -> YOLOXImage {
        // Inverse of [[a, b, c], [d, e, f]].
        let det = m[0] * m[4] - m[1] * m[3]
        let inv = det != 0 ? 1 / det : 0
        let a = m[4] * inv, b = -m[1] * inv, d = -m[3] * inv, e = m[0] * inv
        let c = -a * m[2] - b * m[5], f = -d * m[2] - e * m[5]
        var output = [UInt8](repeating: 114, count: width * height * 3)
        let (sw, sh) = (image.width, image.height)
        image.pixels.withUnsafeBufferPointer { src in
            output.withUnsafeMutableBufferPointer { dst in
                for y in 0..<height {
                    for x in 0..<width {
                        let sx = a * Double(x) + b * Double(y) + c
                        let sy = d * Double(x) + e * Double(y) + f
                        let x0 = Int(sx.rounded(.down)), y0 = Int(sy.rounded(.down))
                        guard x0 >= -1, y0 >= -1, x0 < sw, y0 < sh else { continue }
                        let wx = sx - Double(x0), wy = sy - Double(y0)
                        for ch in 0..<3 {
                            func at(_ px: Int, _ py: Int) -> Double {
                                px >= 0 && py >= 0 && px < sw && py < sh ? Double(src[(py * sw + px) * 3 + ch]) : 114
                            }
                            let value = (at(x0, y0) * (1 - wx) + at(x0 + 1, y0) * wx) * (1 - wy)
                                + (at(x0, y0 + 1) * (1 - wx) + at(x0 + 1, y0 + 1) * wx) * wy
                            dst[(y * width + x) * 3 + ch] = UInt8(min(max(value.rounded(.toNearestOrEven), 0), 255))
                        }
                    }
                }
            }
        }
        return YOLOXImage(width: width, height: height, pixels: output)
    }

    /// `apply_affine_to_bboxes`: the box around the four transformed corners, clipped.
    static func affine(_ labels: [YOLOXLabel], matrix m: [Double], width: Int, height: Int) -> [YOLOXLabel] {
        labels.map { label in
            let corners = [(label.x1, label.y1), (label.x2, label.y2), (label.x1, label.y2), (label.x2, label.y1)]
            let xs = corners.map { m[0] * $0.0 + m[1] * $0.1 + m[2] }
            let ys = corners.map { m[3] * $0.0 + m[4] * $0.1 + m[5] }
            return YOLOXLabel(x1: min(max(xs.min()!, 0), Double(width)), y1: min(max(ys.min()!, 0), Double(height)),
                              x2: min(max(xs.max()!, 0), Double(width)), y2: min(max(ys.max()!, 0), Double(height)),
                              classID: label.classID)
        }
    }

    // MARK: Mosaic and MixUp

    /// `get_mosaic_coordinate`: where piece `index` lands on the `2w × 2h` canvas, and which
    /// part of the piece is used, as `(x1, y1, x2, y2)` pairs.
    static func mosaicCoordinates(index: Int, xc: Int, yc: Int, w: Int, h: Int,
                                  inputWidth: Int, inputHeight: Int) -> ([Int], [Int]) {
        switch index {
        case 0:
            let l = [max(xc - w, 0), max(yc - h, 0), xc, yc]
            return (l, [w - (l[2] - l[0]), h - (l[3] - l[1]), w, h])
        case 1:
            let l = [xc, max(yc - h, 0), min(xc + w, inputWidth * 2), yc]
            return (l, [0, h - (l[3] - l[1]), min(w, l[2] - l[0]), h])
        case 2:
            let l = [max(xc - w, 0), yc, xc, min(inputHeight * 2, yc + h)]
            return (l, [w - (l[2] - l[0]), 0, w, min(l[3] - l[1], h)])
        default:
            let l = [xc, yc, min(xc + w, inputWidth * 2), min(inputHeight * 2, yc + h)]
            return (l, [0, 0, min(w, l[2] - l[0]), min(l[3] - l[1], h)])
        }
    }

    /// One training sample, as `MosaicDetection.__getitem__` with `TrainTransform` builds it.
    /// - Parameters:
    ///   - index: The sample.
    ///   - count: Samples in the dataset.
    ///   - inputWidth: Network input width.
    ///   - inputHeight: Network input height.
    ///   - mosaic: Whether Mosaic is enabled at all (off for the final epochs).
    ///   - settings: Probabilities and ranges.
    ///   - load: Image and labels of a sample (YOLOX's `pull_item`).
    ///   - random: The random source.
    /// - Returns: The `inputWidth × inputHeight` image and up to `maxLabels` targets
    ///   `(class, cx, cy, w, h)` in input pixels.
    static func sample(index: Int, count: Int, inputWidth: Int, inputHeight: Int, mosaic: Bool,
                       settings: YOLOXAugmentationSettings,
                       load: (Int) -> (YOLOXImage, [YOLOXLabel]),
                       using random: inout some YOLOXRandomSource) -> (YOLOXImage, [YOLOXTarget]) {
        guard mosaic, random.unit() < settings.mosaicProbability else {
            let (image, labels) = load(index)
            return trainTransform(image, labels, inputWidth: inputWidth, inputHeight: inputHeight,
                                  settings: settings, using: &random)
        }
        let yc = Int(random.uniform(0.5 * Double(inputHeight), 1.5 * Double(inputHeight)))
        let xc = Int(random.uniform(0.5 * Double(inputWidth), 1.5 * Double(inputWidth)))
        let indices = [index] + (0..<3).map { _ in random.integer(0, count - 1) }

        var canvas = YOLOXImage(width: inputWidth * 2, height: inputHeight * 2, fill: 114)
        var labels: [YOLOXLabel] = []
        for (piece, sampleIndex) in indices.enumerated() {
            let (original, pieceLabels) = load(sampleIndex)
            let scale = min(Double(inputHeight) / Double(original.height), Double(inputWidth) / Double(original.width))
            let image = resize(original, width: Int(Double(original.width) * scale),
                               height: Int(Double(original.height) * scale))
            let (l, s) = mosaicCoordinates(index: piece, xc: xc, yc: yc, w: image.width, h: image.height,
                                           inputWidth: inputWidth, inputHeight: inputHeight)
            paste(image, rows: s[1]..<s[3], columns: s[0]..<s[2], into: &canvas, x: l[0], y: l[1])
            let (padW, padH) = (Double(l[0] - s[0]), Double(l[1] - s[1]))
            labels += pieceLabels.map {
                YOLOXLabel(x1: scale * $0.x1 + padW, y1: scale * $0.y1 + padH,
                           x2: scale * $0.x2 + padW, y2: scale * $0.y2 + padH, classID: $0.classID)
            }
        }
        let (w2, h2) = (Double(2 * inputWidth), Double(2 * inputHeight))
        labels = labels.map {
            YOLOXLabel(x1: min(max($0.x1, 0), w2), y1: min(max($0.y1, 0), h2),
                       x2: min(max($0.x2, 0), w2), y2: min(max($0.y2, 0), h2), classID: $0.classID)
        }

        let matrix = affineMatrix(width: inputWidth, height: inputHeight, degrees: settings.degrees,
                                  translate: settings.translate, scales: settings.mosaicScale,
                                  shear: settings.shear, using: &random)
        var image = warpAffine(canvas, matrix: matrix, width: inputWidth, height: inputHeight)
        labels = affine(labels, matrix: matrix, width: inputWidth, height: inputHeight)

        if settings.enableMixup, !labels.isEmpty, random.unit() < settings.mixupProbability {
            (image, labels) = mixup(image, labels, count: count, inputWidth: inputWidth, inputHeight: inputHeight,
                                    settings: settings, load: load, using: &random)
        }
        return trainTransform(image, labels, inputWidth: inputWidth, inputHeight: inputHeight,
                              settings: settings, using: &random)
    }

    /// `MosaicDetection.mixup`: blends a jittered, possibly flipped, letterboxed sample half
    /// and half into the image and adds its boxes.
    static func mixup(_ image: YOLOXImage, _ labels: [YOLOXLabel], count: Int, inputWidth: Int, inputHeight: Int,
                      settings: YOLOXAugmentationSettings, load: (Int) -> (YOLOXImage, [YOLOXLabel]),
                      using random: inout some YOLOXRandomSource) -> (YOLOXImage, [YOLOXLabel]) {
        let jitter = random.uniform(settings.mixupScale.0, settings.mixupScale.1)
        let flip = random.uniform(0, 1) > 0.5
        var copy: (YOLOXImage, [YOLOXLabel])
        repeat {
            copy = load(random.integer(0, count - 1))
        } while copy.1.isEmpty
        let (source, sourceLabels) = copy

        var (letterboxed, ratio) = letterbox(source, width: inputWidth, height: inputHeight)
        letterboxed = resize(letterboxed, width: Int(Double(letterboxed.width) * jitter),
                             height: Int(Double(letterboxed.height) * jitter))
        ratio *= jitter
        if flip { letterboxed = flipHorizontally(letterboxed) }

        let (originW, originH) = (letterboxed.width, letterboxed.height)
        let (targetW, targetH) = (image.width, image.height)
        var padded = YOLOXImage(width: max(originW, targetW), height: max(originH, targetH), fill: 0)
        paste(letterboxed, rows: 0..<originH, columns: 0..<originW, into: &padded, x: 0, y: 0)
        var (xOffset, yOffset) = (0, 0)
        if padded.height > targetH { yOffset = random.integer(0, padded.height - targetH - 1) }
        if padded.width > targetW { xOffset = random.integer(0, padded.width - targetW - 1) }

        var mixed = image
        for y in 0..<targetH {
            for x in 0..<targetW {
                for c in 0..<3 {
                    let a = Float(image.pixels[(y * targetW + x) * 3 + c])
                    let b = Float(padded.pixels[((y + yOffset) * padded.width + x + xOffset) * 3 + c])
                    mixed.pixels[(y * targetW + x) * 3 + c] = UInt8(0.5 * a + 0.5 * b)
                }
            }
        }

        let added = sourceLabels.map { label -> YOLOXLabel in
            // adjust_box_anns, then the flip, then the crop.
            var x1 = min(max(label.x1 * ratio, 0), Double(originW))
            var x2 = min(max(label.x2 * ratio, 0), Double(originW))
            let y1 = min(max(label.y1 * ratio, 0), Double(originH))
            let y2 = min(max(label.y2 * ratio, 0), Double(originH))
            if flip { (x1, x2) = (Double(originW) - x2, Double(originW) - x1) }
            return YOLOXLabel(x1: min(max(x1 - Double(xOffset), 0), Double(targetW)),
                              y1: min(max(y1 - Double(yOffset), 0), Double(targetH)),
                              x2: min(max(x2 - Double(xOffset), 0), Double(targetW)),
                              y2: min(max(y2 - Double(yOffset), 0), Double(targetH)),
                              classID: label.classID)
        }
        return (mixed, labels + added)
    }

    /// `TrainTransform`: HSV, horizontal flip, letterbox; drops boxes under 1 pixel and falls
    /// back to the unaugmented image if none are left.
    static func trainTransform(_ image: YOLOXImage, _ labels: [YOLOXLabel], inputWidth: Int, inputHeight: Int,
                               settings: YOLOXAugmentationSettings,
                               using random: inout some YOLOXRandomSource) -> (YOLOXImage, [YOLOXTarget]) {
        func centred(_ label: YOLOXLabel, _ r: Double) -> (Double, Double, Double, Double) {
            let w = label.x2 - label.x1, h = label.y2 - label.y1
            return ((label.x1 + w * 0.5) * r, (label.y1 + h * 0.5) * r, w * r, h * r)
        }
        func target(_ label: YOLOXLabel, _ box: (Double, Double, Double, Double)) -> YOLOXTarget {
            YOLOXTarget(classID: Int(label.classID), centerX: Float(box.0), centerY: Float(box.1),
                        width: Float(box.2), height: Float(box.3))
        }
        guard !labels.isEmpty else {
            return (letterbox(image, width: inputWidth, height: inputHeight).0, [])
        }
        var augmented = image
        if random.unit() < settings.hsvProbability {
            applyHSV(&augmented, gains: hsvGains(using: &random))
        }
        var boxes = labels
        if random.unit() < settings.flipProbability {
            augmented = flipHorizontally(augmented)
            let w = Double(augmented.width)
            boxes = boxes.map { YOLOXLabel(x1: w - $0.x2, y1: $0.y1, x2: w - $0.x1, y2: $0.y2, classID: $0.classID) }
        }
        let (output, r) = letterbox(augmented, width: inputWidth, height: inputHeight)
        var targets = boxes.compactMap { label -> YOLOXTarget? in
            let box = centred(label, r)
            return min(box.2, box.3) > 1 ? target(label, box) : nil
        }
        if targets.isEmpty {
            let (original, ro) = letterbox(image, width: inputWidth, height: inputHeight)
            targets = labels.map { target($0, centred($0, ro)) }
            return (original, Array(targets.prefix(settings.maxLabels)))
        }
        return (output, Array(targets.prefix(settings.maxLabels)))
    }
}
