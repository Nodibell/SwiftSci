// SPDX-License-Identifier: AGPL-3.0-only
// Part of SwiftSci's YOLO implementation: a Swift/MLX port of Ultralytics YOLO
// (https://github.com/ultralytics/ultralytics, Copyright Ultralytics, AGPL-3.0).
// Unlike the rest of SwiftSci (MIT), this file is licensed under the GNU AGPL-3.0.
// See NOTICE and LICENSE-AGPL-3.0.

// SwiftYOLO runs on MLX; without it the module is empty.
#if canImport(MLX)
import Foundation
import SwiftVision

/// Training augmentation for YOLO detection, following Ultralytics `v8_transforms`: 4-image mosaic, random affine
/// (translate/scale/rotate/shear), HSV jitter and flips. Mosaic is switched off for the last
/// ``closeMosaicEpochs`` epochs.
public struct YOLODetectionAugmentation: Sendable, Equatable, Codable {
    /// Probability of building a 4-image mosaic (`mosaic`).
    public var mosaic: Double
    /// Final epochs trained without mosaic (`close_mosaic`).
    public var closeMosaicEpochs: Int
    /// Maximum translation as a fraction of the image size (`translate`).
    public var translate: Double
    /// Scale gain: scale is sampled from `1 ± scale` (`scale`).
    public var scale: Double
    /// Maximum rotation in degrees (`degrees`).
    public var degrees: Double
    /// Maximum shear in degrees (`shear`).
    public var shear: Double
    /// Hue gain as a fraction of the hue circle (`hsv_h`).
    public var hue: Double
    /// Saturation gain (`hsv_s`).
    public var saturation: Double
    /// Value gain (`hsv_v`).
    public var value: Double
    /// Probability of a horizontal flip (`fliplr`).
    public var horizontalFlip: Double
    /// Probability of a vertical flip (`flipud`).
    public var verticalFlip: Double

    /// Creates augmentation settings; defaults are the Ultralytics detection defaults.
    public init(mosaic: Double = 1, closeMosaicEpochs: Int = 10, translate: Double = 0.1, scale: Double = 0.5,
                degrees: Double = 0, shear: Double = 0, hue: Double = 0.015, saturation: Double = 0.7,
                value: Double = 0.4, horizontalFlip: Double = 0.5, verticalFlip: Double = 0) {
        self.mosaic = mosaic
        self.closeMosaicEpochs = closeMosaicEpochs
        self.translate = translate
        self.scale = scale
        self.degrees = degrees
        self.shear = shear
        self.hue = hue
        self.saturation = saturation
        self.value = value
        self.horizontalFlip = horizontalFlip
        self.verticalFlip = verticalFlip
    }

    /// No augmentation: training images are letterboxed like validation images.
    public static let none = YOLODetectionAugmentation(mosaic: 0, closeMosaicEpochs: 0, translate: 0, scale: 0, hue: 0,
                                                       saturation: 0, value: 0, horizontalFlip: 0)
}

/// A planar RGB image with pixel-space `xyxy` boxes and class indices.
struct YOLODetectionImage: Sendable {
    var width: Int
    var height: Int
    /// `[3 · height · width]`, values in `[0, 1]`.
    var pixels: [Float]
    /// `[x1, y1, x2, y2]` in pixels.
    var boxes: [[Float]]
    var classes: [Int]

    static let fill: Float = 114 / 255

    /// Loads an image resized so its longer side is `size` (OpenCV `INTER_LINEAR`, as Ultralytics `load_image`).
    static func load(_ sample: YOLODatasetSample, classIndex: [String: Int], size: Int) throws -> YOLODetectionImage {
        let image = try ImageDataset.load(from: sample.imageURL)
        let w0 = image.width, h0 = image.height
        let r = Double(size) / Double(max(w0, h0))
        // `load_image`: w, h = min(ceil(w0 · r), imgsz), min(ceil(h0 · r), imgsz).
        let w = r == 1 ? w0 : min(size, max(1, Int((Double(w0) * r).rounded(.up))))
        let h = r == 1 ? h0 : min(size, max(1, Int((Double(h0) * r).rounded(.up))))
        var pixels: [Float] = []
        pixels.reserveCapacity(3 * w * h)
        for plane in YOLOClassificationPreprocessor.rgbPlanes(image) {
            pixels += ImageResampling.resizeLinear(plane, width: w0, height: h0, toWidth: w, toHeight: h)
        }
        var boxes: [[Float]] = [], classes: [Int] = []
        for box in sample.groundTruth {
            guard let index = classIndex[box.classLabel] else { continue }
            boxes.append([Float(box.xMin) * Float(w), Float(box.yMin) * Float(h), Float(box.xMax) * Float(w), Float(box.yMax) * Float(h)])
            classes.append(index)
        }
        return YOLODetectionImage(width: w, height: h, pixels: pixels, boxes: boxes, classes: classes)
    }

    /// Ultralytics `LetterBox(scaleup=False)` without augmentation, centred, padded with 114.
    func letterboxed(size: Int) -> YOLODetectionImage {
        let r = min(1, min(Double(size) / Double(width), Double(size) / Double(height)))
        let nw = Int((Double(width) * r).rounded()), nh = Int((Double(height) * r).rounded())
        let padX = Double(size - nw) / 2, padY = Double(size - nh) / 2
        let left = Int((padX - 0.1).rounded()), top = Int((padY - 0.1).rounded())
        var out = [Float](repeating: Self.fill, count: 3 * size * size)
        for c in 0..<3 {
            let plane = Array(pixels[(c * width * height)..<((c + 1) * width * height)])
            let resized = ImageResampling.resizeLinear(plane, width: width, height: height, toWidth: nw, toHeight: nh)
            for y in 0..<nh {
                for x in 0..<nw { out[c * size * size + (y + top) * size + x + left] = resized[y * nw + x] }
            }
        }
        let sx = Float(nw) / Float(width), sy = Float(nh) / Float(height)
        let boxes = self.boxes.map { [$0[0] * sx + Float(left), $0[1] * sy + Float(top), $0[2] * sx + Float(left), $0[3] * sy + Float(top)] }
        return YOLODetectionImage(width: size, height: size, pixels: out, boxes: boxes, classes: classes)
    }
}

extension YOLODetectionAugmentation {

    /// Produces one `size × size` training image from one image, or a mosaic of four.
    func apply(_ images: [YOLODetectionImage], size: Int, random: inout YOLORandom) -> YOLODetectionImage {
        var image = images[0]
        if images.count >= 4 {
            image = Self.mosaic(images, size: size, random: &random)
        }
        image = affine(image, size: size, random: &random)
        hsv(&image, random: &random)
        if random.chance(verticalFlip) { flip(&image, horizontal: false) }
        if random.chance(horizontalFlip) { flip(&image, horizontal: true) }
        return image
    }

    /// Ultralytics `Mosaic` (n = 4): a `2s × 2s` canvas split at a random centre.
    static func mosaic(_ images: [YOLODetectionImage], size s: Int, random: inout YOLORandom) -> YOLODetectionImage {
        let canvas = 2 * s
        let xc = Int(random.uniform(Double(s / 2)...Double(2 * s - s / 2)))
        let yc = Int(random.uniform(Double(s / 2)...Double(2 * s - s / 2)))
        var pixels = [Float](repeating: YOLODetectionImage.fill, count: 3 * canvas * canvas)
        var boxes: [[Float]] = [], classes: [Int] = []
        for (i, img) in images.prefix(4).enumerated() {
            let w = img.width, h = img.height
            let (x1a, y1a, x2a, y2a): (Int, Int, Int, Int)
            let (x1b, y1b): (Int, Int)
            switch i {
            case 0:
                (x1a, y1a, x2a, y2a) = (max(xc - w, 0), max(yc - h, 0), xc, yc)
                (x1b, y1b) = (w - (x2a - x1a), h - (y2a - y1a))
            case 1:
                (x1a, y1a, x2a, y2a) = (xc, max(yc - h, 0), min(xc + w, canvas), yc)
                (x1b, y1b) = (0, h - (y2a - y1a))
            case 2:
                (x1a, y1a, x2a, y2a) = (max(xc - w, 0), yc, xc, min(canvas, yc + h))
                (x1b, y1b) = (w - (x2a - x1a), 0)
            default:
                (x1a, y1a, x2a, y2a) = (xc, yc, min(xc + w, canvas), min(canvas, yc + h))
                (x1b, y1b) = (0, 0)
            }
            for c in 0..<3 {
                for y in 0..<(y2a - y1a) {
                    let src = c * w * h + (y1b + y) * w + x1b
                    let dst = c * canvas * canvas + (y1a + y) * canvas + x1a
                    for x in 0..<(x2a - x1a) { pixels[dst + x] = img.pixels[src + x] }
                }
            }
            let padW = Float(x1a - x1b), padH = Float(y1a - y1b)
            for (box, cls) in zip(img.boxes, img.classes) {
                let b = [box[0] + padW, box[1] + padH, box[2] + padW, box[3] + padH].map { min(max($0, 0), Float(canvas)) }
                if b[2] > b[0] && b[3] > b[1] { boxes.append(b); classes.append(cls) }
            }
        }
        return YOLODetectionImage(width: canvas, height: canvas, pixels: pixels, boxes: boxes, classes: classes)
    }

    /// Ultralytics `RandomPerspective` (affine only) to a `size × size` output with bilinear sampling and 114 border.
    func affine(_ image: YOLODetectionImage, size: Int, random: inout YOLORandom) -> YOLODetectionImage {
        // M = T · S · R · C (perspective is not used by YOLOv8 defaults).
        let a = random.uniform(-degrees...degrees) * .pi / 180
        let s = random.uniform((1 - scale)...(1 + scale))
        let shx = tan(random.uniform(-shear...shear) * .pi / 180)
        let shy = tan(random.uniform(-shear...shear) * .pi / 180)
        let tx = random.uniform((0.5 - translate)...(0.5 + translate)) * Double(size)
        let ty = random.uniform((0.5 - translate)...(0.5 + translate)) * Double(size)
        let cx = -Double(image.width) / 2, cy = -Double(image.height) / 2
        // R (cv2.getRotationMatrix2D at origin): [[s·cos, s·sin], [−s·sin, s·cos]].
        let r00 = s * cos(a), r01 = s * sin(a), r10 = -s * sin(a), r11 = s * cos(a)
        // S · R
        let m00 = r00 + shx * r10, m01 = r01 + shx * r11
        let m10 = shy * r00 + r10, m11 = shy * r01 + r11
        // T · (S R) · C
        let m02 = m00 * cx + m01 * cy + tx
        let m12 = m10 * cx + m11 * cy + ty
        let det = m00 * m11 - m01 * m10
        guard abs(det) > 1e-12 else { return image }
        // Inverse map for sampling.
        let i00 = m11 / det, i01 = -m01 / det, i10 = -m10 / det, i11 = m00 / det
        let i02 = -(i00 * m02 + i01 * m12), i12 = -(i10 * m02 + i11 * m12)
        let w = image.width, h = image.height
        var out = [Float](repeating: YOLODetectionImage.fill, count: 3 * size * size)
        for v in 0..<size {
            for u in 0..<size {
                let sx = i00 * Double(u) + i01 * Double(v) + i02
                let sy = i10 * Double(u) + i11 * Double(v) + i12
                guard sx > -1, sy > -1, sx < Double(w), sy < Double(h) else { continue }
                let x0 = Int(sx.rounded(.down)), y0 = Int(sy.rounded(.down))
                let fx = Float(sx - Double(x0)), fy = Float(sy - Double(y0))
                for c in 0..<3 {
                    let base = c * w * h
                    func px(_ x: Int, _ y: Int) -> Float {
                        (x >= 0 && y >= 0 && x < w && y < h) ? image.pixels[base + y * w + x] : YOLODetectionImage.fill
                    }
                    let top = px(x0, y0) * (1 - fx) + px(x0 + 1, y0) * fx
                    let bottom = px(x0, y0 + 1) * (1 - fx) + px(x0 + 1, y0 + 1) * fx
                    out[c * size * size + v * size + u] = top * (1 - fy) + bottom * fy
                }
            }
        }
        var boxes: [[Float]] = [], classes: [Int] = []
        for (box, cls) in zip(image.boxes, image.classes) {
            let corners = [(box[0], box[1]), (box[2], box[3]), (box[0], box[3]), (box[2], box[1])].map { (x, y) in
                (m00 * Double(x) + m01 * Double(y) + m02, m10 * Double(x) + m11 * Double(y) + m12)
            }
            let xs = corners.map(\.0), ys = corners.map(\.1)
            let b = [xs.min()!, ys.min()!, xs.max()!, ys.max()!].map { Float(min(max($0, 0), Double(size))) }
            // box_candidates: sides > 2 px, area ratio vs scaled original > 0.1, aspect ratio < 100.
            let w1 = Double(box[2] - box[0]) * s, h1 = Double(box[3] - box[1]) * s
            let w2 = Double(b[2] - b[0]), h2 = Double(b[3] - b[1])
            let ar = max(w2 / (h2 + 1e-16), h2 / (w2 + 1e-16))
            if w2 > 2, h2 > 2, w2 * h2 / (w1 * h1 + 1e-16) > 0.1, ar < 100 {
                boxes.append(b)
                classes.append(cls)
            }
        }
        return YOLODetectionImage(width: size, height: size, pixels: out, boxes: boxes, classes: classes)
    }

    /// Ultralytics `RandomHSV`: hue shift, saturation and value gains.
    func hsv(_ image: inout YOLODetectionImage, random: inout YOLORandom) {
        guard hue > 0 || saturation > 0 || value > 0 else { return }
        let dh = Float(random.uniform(-1...1) * hue)
        let gs = Float(random.uniform(-1...1) * saturation + 1)
        let gv = Float(random.uniform(-1...1) * value + 1)
        let n = image.width * image.height
        for i in 0..<n {
            let (h, s, v) = YOLOClassificationAugmentation.hsv(image.pixels[i], image.pixels[n + i], image.pixels[2 * n + i])
            var nh = h + dh
            nh -= nh.rounded(.down)
            let ns = s == 0 ? 0 : min(s * gs, 1)
            let (r, g, b) = YOLOClassificationAugmentation.rgb(nh, ns, min(v * gv, 1))
            image.pixels[i] = YOLOClassificationAugmentation.quantize(r)
            image.pixels[n + i] = YOLOClassificationAugmentation.quantize(g)
            image.pixels[2 * n + i] = YOLOClassificationAugmentation.quantize(b)
        }
    }

    func flip(_ image: inout YOLODetectionImage, horizontal: Bool) {
        let w = image.width, h = image.height
        var out = image.pixels
        for c in 0..<3 {
            for y in 0..<h {
                for x in 0..<w {
                    let src = horizontal ? c * w * h + y * w + (w - 1 - x) : c * w * h + (h - 1 - y) * w + x
                    out[c * w * h + y * w + x] = image.pixels[src]
                }
            }
        }
        image.pixels = out
        image.boxes = image.boxes.map {
            horizontal ? [Float(w) - $0[2], $0[1], Float(w) - $0[0], $0[3]] : [$0[0], Float(h) - $0[3], $0[2], Float(h) - $0[1]]
        }
    }
}
#endif // canImport(MLX)
