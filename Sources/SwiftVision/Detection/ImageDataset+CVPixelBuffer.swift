#if canImport(CoreVideo) && canImport(ImageIO)
import CoreVideo
import Foundation
import ImageIO
#if canImport(CoreGraphics)
import CoreGraphics
#endif
#if canImport(CoreImage)
import CoreImage
#endif

extension ImageDataset {
    #if canImport(CoreImage)
    private static let sharedPixelBufferCIContext = CIContext(options: [.cacheIntermediates: false])
    #endif

    /// Creates an `ImageDataset` directly from a `CVPixelBuffer` without disk I/O or PNG/JPEG encoding.
    ///
    /// Fast paths read `kCVPixelFormatType_32BGRA` and `kCVPixelFormatType_32RGBA` directly from locked
    /// pixel memory while respecting `bytesPerRow` stride padding and `orientation`. Bi-planar YUV camera
    /// formats (`kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange`,
    /// `kCVPixelFormatType_420YpCbCr8BiPlanarFullRange`) and other Core Video formats are converted via
    /// Core Image using a shared `CIContext`.
    ///
    /// - Parameters:
    ///   - pixelBuffer: Source Core Video pixel buffer.
    ///   - orientation: Image orientation describing how the pixel buffer contents should be oriented
    ///     (default: `.up`).
    /// - Throws: ``VisionError/invalidInput(_:)`` if the buffer has zero dimensions, cannot be locked,
    ///   or uses an unsupported pixel format.
    public init(pixelBuffer: CVPixelBuffer, orientation: CGImagePropertyOrientation = .up) throws {
        self = try Self.from(pixelBuffer: pixelBuffer, orientation: orientation)
    }

    /// Converts a `CVPixelBuffer` into an `ImageDataset` with normalized RGB channels in `[0, 1]`.
    ///
    /// Handles `kCVPixelFormatType_32BGRA` and `kCVPixelFormatType_32RGBA` directly via locked pixel memory
    /// with `bytesPerRow` stride support, and converts YUV bi-planar camera buffers and other Core Video
    /// pixel formats via Core Image without disk I/O.
    ///
    /// - Parameters:
    ///   - pixelBuffer: Source Core Video pixel buffer.
    ///   - orientation: Image orientation describing how the pixel buffer contents should be oriented
    ///     (default: `.up`).
    /// - Throws: ``VisionError/invalidInput(_:)`` if the buffer has zero dimensions, cannot be locked,
    ///   or uses an unsupported pixel format.
    /// - Returns: An `ImageDataset` with 3 planar RGB channels normalized to `[0, 1]`.
    public static func from(
        pixelBuffer: CVPixelBuffer,
        orientation: CGImagePropertyOrientation = .up
    ) throws -> ImageDataset {
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        guard width > 0, height > 0 else {
            throw VisionError.invalidInput("CVPixelBuffer dimensions must be non-zero, got \(width)x\(height)")
        }

        let pixelFormat = CVPixelBufferGetPixelFormatType(pixelBuffer)
        switch pixelFormat {
        case kCVPixelFormatType_32BGRA:
            return try extractRGBABuffer(
                from: pixelBuffer,
                width: width,
                height: height,
                orientation: orientation,
                isBGRA: true
            )
        case kCVPixelFormatType_32RGBA:
            return try extractRGBABuffer(
                from: pixelBuffer,
                width: width,
                height: height,
                orientation: orientation,
                isBGRA: false
            )
        default:
            return try extractViaCoreImage(
                pixelBuffer: pixelBuffer,
                orientation: orientation
            )
        }
    }

    // MARK: - Private Helpers

    private static func extractRGBABuffer(
        from pixelBuffer: CVPixelBuffer,
        width: Int,
        height: Int,
        orientation: CGImagePropertyOrientation,
        isBGRA: Bool
    ) throws -> ImageDataset {
        let lockStatus = CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        guard lockStatus == kCVReturnSuccess else {
            throw VisionError.invalidInput("Failed to lock CVPixelBuffer base address (status: \(lockStatus))")
        }
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            throw VisionError.invalidInput("CVPixelBuffer has no base address")
        }

        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let minRowBytes = width * 4
        guard bytesPerRow >= minRowBytes else {
            throw VisionError.invalidInput(
                "CVPixelBuffer bytesPerRow (\(bytesPerRow)) is smaller than required row size (\(minRowBytes))"
            )
        }

        let (outWidth, outHeight): (Int, Int) = switch orientation {
        case .left, .leftMirrored, .right, .rightMirrored:
            (height, width)
        default:
            (width, height)
        }

        let pixelCount = outWidth * outHeight
        var doubleData = [Double](repeating: 0.0, count: pixelCount * 3)
        let basePtr = baseAddress.assumingMemoryBound(to: UInt8.self)
        let rOffset = isBGRA ? 2 : 0
        let gOffset = 1
        let bOffset = isBGRA ? 0 : 2

        if orientation == .up {
            for y in 0..<height {
                let rowPtr = basePtr.advanced(by: y * bytesPerRow)
                let dstRowBase = y * width
                for x in 0..<width {
                    let srcIdx = x * 4
                    let p = dstRowBase + x
                    doubleData[p] = Double(rowPtr[srcIdx + rOffset]) / 255.0
                    doubleData[pixelCount + p] = Double(rowPtr[srcIdx + gOffset]) / 255.0
                    doubleData[2 * pixelCount + p] = Double(rowPtr[srcIdx + bOffset]) / 255.0
                }
            }
        } else {
            for dstY in 0..<outHeight {
                let dstRowBase = dstY * outWidth
                for dstX in 0..<outWidth {
                    let (srcX, srcY): (Int, Int) = switch orientation {
                    case .up:
                        (dstX, dstY)
                    case .upMirrored:
                        (width - 1 - dstX, dstY)
                    case .down:
                        (width - 1 - dstX, height - 1 - dstY)
                    case .downMirrored:
                        (dstX, height - 1 - dstY)
                    case .leftMirrored:
                        (dstY, dstX)
                    case .right:
                        (dstY, height - 1 - dstX)
                    case .rightMirrored:
                        (width - 1 - dstY, height - 1 - dstX)
                    case .left:
                        (width - 1 - dstY, dstX)
                    @unknown default:
                        (dstX, dstY)
                    }
                    let srcIdx = srcY * bytesPerRow + srcX * 4
                    let p = dstRowBase + dstX
                    doubleData[p] = Double(basePtr[srcIdx + rOffset]) / 255.0
                    doubleData[pixelCount + p] = Double(basePtr[srcIdx + gOffset]) / 255.0
                    doubleData[2 * pixelCount + p] = Double(basePtr[srcIdx + bOffset]) / 255.0
                }
            }
        }

        return ImageDataset(width: outWidth, height: outHeight, channels: 3, data: doubleData)
    }

    private static func extractViaCoreImage(
        pixelBuffer: CVPixelBuffer,
        orientation: CGImagePropertyOrientation
    ) throws -> ImageDataset {
        #if canImport(CoreImage) && canImport(CoreGraphics)
        let baseImage = CIImage(cvPixelBuffer: pixelBuffer)
        let ciImage = orientation == .up ? baseImage : baseImage.oriented(orientation)
        let extent = ciImage.extent
        guard !extent.isNull, !extent.isInfinite, extent.width >= 1, extent.height >= 1 else {
            throw VisionError.invalidInput("CVPixelBuffer produced an empty or invalid CIImage extent")
        }
        guard let cgImage = sharedPixelBufferCIContext.createCGImage(ciImage, from: extent) else {
            let format = CVPixelBufferGetPixelFormatType(pixelBuffer)
            throw VisionError.invalidInput(
                "Failed to render CVPixelBuffer with pixel format \(format) via Core Image"
            )
        }
        return try from(cgImage: cgImage)
        #else
        throw VisionError.notImplemented("Core Image pixel buffer conversion is unavailable on this platform")
        #endif
    }
}
#endif
