import Foundation
#if canImport(MLX)
import MLX
import MLXNN
#endif
import Accelerate
import SwiftML


/// Lightweight CNN Feature Extractor.
public struct CNNFeatureExtractor: Sendable {
    /// Creates a new instance.
    public init() {}

    /// Extracts global average pooling features from flattened image array.
    /// - Parameters:
    ///   - image: Input raw image pixel data buffer.
    /// - Returns: Array of computed numeric values.
    public func extractFeatures(image: ImageDataset) -> [Double] {
        let pixelCount = image.width * image.height
        guard pixelCount > 0 else { return [] }
        var channelMeans = [Double](repeating: 0.0, count: image.channels)

        for c in 0..<image.channels {
            var sum = 0.0
            for p in 0..<pixelCount {
                let idx = c * pixelCount + p
                if idx < image.data.count {
                    sum += image.data[idx]
                }
            }
            channelMeans[c] = sum / Double(pixelCount)
        }
        return channelMeans
    }
}

// U-Net runs on MLX and exists only where MLX is linked.
#if canImport(MLX)
/// Deep Convolutional U-Net semantic segmentation model executing real neural network forward passes.
public actor UNetSegmentationModel {
    /// The input channels.
    public let inputChannels: Int
    /// The number of output segmentation classes.
    public let numClasses: Int
    /// The deep U-Net convolutional neural network.
    private let unet: UNetArchitecture

    /// Creates a new UNetSegmentationModel instance.
    /// - Parameters:
    ///   - inputChannels: Number of image channels (default 3).
    ///   - numClasses: Number of output segmentation classes (default 2).
    ///   - baseChannels: Number of base convolutional filter channels (default 16).
    public init(inputChannels: Int = 3, numClasses: Int = 2, baseChannels: Int = 16) {
        self.inputChannels = inputChannels
        self.numClasses = numClasses
        self.unet = UNetArchitecture(inChannels: inputChannels, numClasses: numClasses, baseChannels: baseChannels)
    }

    /// Predicts 2D class segmentation probability mask from image dataset using U-Net neural network forward pass.
    /// - Parameter image: The input image dataset.
    /// - Throws: `VisionError.invalidInput` if image dimensions are non-positive.
    /// - Returns: A 2D array of class segmentation probability masks [Height, Width].
    public func predict(image: ImageDataset) async throws -> [[Double]] {
        guard image.width > 0, image.height > 0 else {
            throw VisionError.invalidInput("Image dimensions must be positive")
        }
        let h = image.height
        let w = image.width
        let c = min(image.channels, inputChannels)

        // Convert [H * W * C] flat image data into NHWC MLXArray
        var floatData = [Float](repeating: 0.0, count: h * w * inputChannels)
        let pixelCount = h * w
        for p in 0..<pixelCount {
            for ch in 0..<c {
                let srcIdx = ch * pixelCount + p
                let dstIdx = p * inputChannels + ch
                if srcIdx < image.data.count {
                    floatData[dstIdx] = Float(image.data[srcIdx])
                }
            }
        }

        let inputTensor = MLXArray(floatData).reshaped([1, h, w, inputChannels])
        let logits = unet(inputTensor)
        eval(logits)

        // Extract class 1 (foreground) or binary sigmoid probabilities
        let flatLogits = logits[0].asArray(Float.self)
        var mask = [[Double]](repeating: [Double](repeating: 0.0, count: w), count: h)

        for r in 0..<h {
            for col in 0..<w {
                let pixelIdx = (r * w + col) * numClasses
                let logitVal = numClasses > 1 ? flatLogits[pixelIdx + 1] : flatLogits[pixelIdx]
                let prob = Double(1.0 / (1.0 + exp(-logitVal)))
                mask[r][col] = prob
            }
        }

        return mask
    }
}
#endif // canImport(MLX)
