import Foundation

/// How a letterboxed image was placed inside its target canvas, to map boxes back.
public struct LetterboxGeometry: Sendable, Equatable {
    /// The resize factor applied to the original image (`resized = original × scale`).
    public let scale: Double
    /// Left padding in target pixels.
    public let offsetX: Int
    /// Top padding in target pixels.
    public let offsetY: Int
    /// Width of the original image.
    public let originalWidth: Int
    /// Height of the original image.
    public let originalHeight: Int

    /// Creates a geometry record.
    public init(scale: Double, offsetX: Int, offsetY: Int, originalWidth: Int, originalHeight: Int) {
        self.scale = scale
        self.offsetX = offsetX
        self.offsetY = offsetY
        self.originalWidth = originalWidth
        self.originalHeight = originalHeight
    }

    /// Maps a box from target (letterboxed) pixels back to original-image pixels,
    /// clipped to the original image.
    public func toOriginal(_ box: BoundingBox) -> BoundingBox {
        func x(_ value: Double) -> Double {
            min(max((value - Double(offsetX)) / scale, 0), Double(originalWidth))
        }
        func y(_ value: Double) -> Double {
            min(max((value - Double(offsetY)) / scale, 0), Double(originalHeight))
        }
        return BoundingBox(xMin: x(box.xMin), yMin: y(box.yMin), xMax: x(box.xMax), yMax: y(box.yMax),
                           confidence: box.confidence, classLabel: box.classLabel)
    }
}

/// Resizes an image to fit a target size without distortion and pads the rest.
public enum Letterbox {
    /// Where the resized image sits inside the target canvas.
    public enum Alignment: Sendable, Equatable {
        /// At the top-left corner; padding only on the right and bottom (YOLOX).
        case topLeft
        /// Centred; padding split between both sides.
        case center
    }

    /// Fits `image` into `width` × `height`, keeping its aspect ratio.
    ///
    /// The scale is `min(width / imageWidth, height / imageHeight)` and the resized size is
    /// truncated to whole pixels. Resampling is bilinear with pixel centres at half-integer
    /// positions and edge clamping, the convention of OpenCV's `INTER_LINEAR`.
    ///
    /// - Parameters:
    ///   - image: A planar image (`channels × height × width`), values usually in `[0, 1]`.
    ///   - width: Target width.
    ///   - height: Target height.
    ///   - fill: Value of the padding, for every channel (default: 114/255, YOLO grey).
    ///   - alignment: Placement of the resized image (default: ``Alignment/topLeft``).
    ///   - quantizeTo8Bit: Round resized values to multiples of 1/255, as resizing an 8-bit image does.
    ///     Results can differ from OpenCV by one grey level, because OpenCV's 8-bit path uses
    ///     platform-specific fixed-point arithmetic.
    /// - Throws: `VisionError.invalidInput` for empty images, mismatched data or a non-positive target.
    /// - Returns: The letterboxed image and the geometry to map boxes back.
    public static func apply(
        to image: ImageDataset,
        width: Int,
        height: Int,
        fill: Double = 114.0 / 255.0,
        alignment: Alignment = .topLeft,
        quantizeTo8Bit: Bool = true
    ) throws -> (image: ImageDataset, geometry: LetterboxGeometry) {
        let (sw, sh, channels) = (image.width, image.height, image.channels)
        guard sw > 0, sh > 0, channels > 0, image.data.count == sw * sh * channels else {
            throw VisionError.invalidInput(
                "Letterbox needs a non-empty planar image whose data matches its size, got \(sw)x\(sh)x\(channels) "
                    + "with \(image.data.count) values.")
        }
        guard width > 0, height > 0 else {
            throw VisionError.invalidInput("Letterbox target size must be positive, got \(width)x\(height).")
        }
        let scale = min(Double(width) / Double(sw), Double(height) / Double(sh))
        let rw = max(1, Int(Double(sw) * scale))
        let rh = max(1, Int(Double(sh) * scale))
        let offsetX = alignment == .center ? (width - rw) / 2 : 0
        let offsetY = alignment == .center ? (height - rh) / 2 : 0

        var output = [Double](repeating: fill, count: width * height * channels)
        let xTaps = taps(source: sw, destination: rw)
        let yTaps = taps(source: sh, destination: rh)
        image.data.withUnsafeBufferPointer { src in
            output.withUnsafeMutableBufferPointer { dst in
                for c in 0..<channels {
                    let srcPlane = c * sw * sh
                    let dstPlane = c * width * height
                    for y in 0..<rh {
                        let (y0, y1, wy) = yTaps[y]
                        let row0 = srcPlane + y0 * sw
                        let row1 = srcPlane + y1 * sw
                        let dstRow = dstPlane + (y + offsetY) * width + offsetX
                        for x in 0..<rw {
                            let (x0, x1, wx) = xTaps[x]
                            let top = src[row0 + x0] * (1 - wx) + src[row0 + x1] * wx
                            let bottom = src[row1 + x0] * (1 - wx) + src[row1 + x1] * wx
                            var value = top * (1 - wy) + bottom * wy
                            if quantizeTo8Bit {
                                value = (min(max(value, 0), 1) * 255).rounded() / 255
                            }
                            dst[dstRow + x] = value
                        }
                    }
                }
            }
        }
        let geometry = LetterboxGeometry(scale: scale, offsetX: offsetX, offsetY: offsetY,
                                         originalWidth: sw, originalHeight: sh)
        return (ImageDataset(width: width, height: height, channels: channels, data: output), geometry)
    }

    /// For each destination index: the two source indices and the weight of the second.
    private static func taps(source: Int, destination: Int) -> [(Int, Int, Double)] {
        let ratio = Double(source) / Double(destination)
        return (0..<destination).map { d in
            let position = (Double(d) + 0.5) * ratio - 0.5
            var i0 = Int(position.rounded(.down))
            var weight = position - Double(i0)
            if i0 < 0 {
                i0 = 0
                weight = 0
            }
            if i0 >= source - 1 {
                return (source - 1, source - 1, 0)
            }
            return (i0, i0 + 1, weight)
        }
    }
}
