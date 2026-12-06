import Foundation

/// One image of a YOLO-format dataset together with its resolved annotation file.
///
/// YOLO datasets mark background (negative) images with an **empty** `.txt` label file, while images without any
/// label file are unannotated. ``hasLabelFile`` and ``isNegativeExample`` keep the two cases apart; both have an empty
/// ``groundTruth``.
public struct YOLODatasetSample: Sendable, Equatable {
    /// Location of the image file.
    public let imageURL: URL
    /// Annotation file that was read for this image, or `nil` when no readable label file exists.
    public let labelURL: URL?
    /// Ground-truth boxes parsed from ``labelURL`` (empty for negative and unannotated images).
    public let groundTruth: [BoundingBox]

    /// Creates a dataset sample.
    /// - Parameters:
    ///   - imageURL: Location of the image file.
    ///   - labelURL: Annotation file that was read, or `nil` when the image has no label file.
    ///   - groundTruth: Ground-truth boxes parsed from `labelURL`.
    public init(imageURL: URL, labelURL: URL?, groundTruth: [BoundingBox]) {
        self.imageURL = imageURL
        self.labelURL = labelURL
        self.groundTruth = groundTruth
    }

    /// `true` when a readable annotation file was found for the image.
    public var hasLabelFile: Bool { labelURL != nil }

    /// `true` for an explicit background image: a label file exists but contains no valid boxes.
    public var isNegativeExample: Bool { labelURL != nil && groundTruth.isEmpty }
}

/// A deterministic partition of YOLO dataset samples into training and validation subsets.
public struct YOLODatasetSplit: Sendable, Equatable {
    /// Samples assigned to training, in scan order.
    public let train: [YOLODatasetSample]
    /// Samples assigned to validation, in scan order.
    public let validation: [YOLODatasetSample]

    /// Creates a split from explicit subsets.
    /// - Parameters:
    ///   - train: Training samples.
    ///   - validation: Validation samples.
    public init(train: [YOLODatasetSample], validation: [YOLODatasetSample]) {
        self.train = train
        self.validation = validation
    }
}

extension YOLOAnnotationParser {

    /// Discovers YOLO dataset images and annotations, reporting label-file presence for every image.
    ///
    /// Uses the same layouts, label resolution, class-name discovery, and ordering as
    /// ``parseDataset(imagesDirectory:labelsDirectory:classLabels:)``. When `maxImages` is smaller than the number of
    /// discovered images, a seeded uniform sample without replacement is drawn **before** annotation files are read,
    /// so large folders are not parsed in full. The same `seed` always selects the same images.
    ///
    /// - Parameters:
    ///   - imagesDirectory: Root folder containing image files.
    ///   - labelsDirectory: Optional custom directory containing annotation `.txt` files.
    ///   - classLabels: Class names mapping (auto-discovered from `data.yaml` / `dataset.yaml` when empty).
    ///   - maxImages: Optional cap on the number of returned images (`nil` returns all images).
    ///   - seed: Seed for the `maxImages` sample (default `42`).
    /// - Throws: `VisionError.invalidInput` if the directory is missing, `maxImages` is negative, or a sampled image's
    ///   label file cannot be read or has a malformed line (see
    ///   ``YOLOAnnotationParser/validatedBoxes(text:classLabels:source:)``); the message names the file and line.
    /// - Returns: Samples in deterministic path order.
    public static func parseDatasetSamples(
        imagesDirectory: URL,
        labelsDirectory: URL? = nil,
        classLabels: [String] = [],
        maxImages: Int? = nil,
        seed: UInt64 = 42
    ) throws -> [YOLODatasetSample] {
        try scanDataset(
            imagesDirectory: imagesDirectory,
            labelsDirectory: labelsDirectory,
            classLabels: classLabels,
            maxImages: maxImages,
            seed: seed
        )
    }

    /// Discovers samples like ``parseDatasetSamples(imagesDirectory:labelsDirectory:classLabels:maxImages:seed:)``,
    /// choosing what happens to images whose label file cannot be read or has a malformed line.
    ///
    /// - Parameters:
    ///   - imagesDirectory: Root folder containing image files.
    ///   - labelsDirectory: Optional custom directory containing annotation `.txt` files.
    ///   - classLabels: Class names mapping (auto-discovered from `data.yaml` / `dataset.yaml` when empty).
    ///   - maxImages: Optional cap on the number of sampled images, applied before labels are read, so skipping can
    ///     return fewer.
    ///   - seed: Seed for the `maxImages` sample.
    ///   - skipMalformedLabels: `true` leaves such images out of the result; they are never returned as background
    ///     images. `false` throws, as the overload without this parameter does.
    /// - Throws: `VisionError.invalidInput` if the directory is missing, `maxImages` is negative, or for a malformed
    ///   label when `skipMalformedLabels` is `false`.
    /// - Returns: Samples in deterministic path order.
    public static func parseDatasetSamples(
        imagesDirectory: URL,
        labelsDirectory: URL? = nil,
        classLabels: [String] = [],
        maxImages: Int? = nil,
        seed: UInt64 = 42,
        skipMalformedLabels: Bool
    ) throws -> [YOLODatasetSample] {
        try scanDataset(
            imagesDirectory: imagesDirectory,
            labelsDirectory: labelsDirectory,
            classLabels: classLabels,
            maxImages: maxImages,
            seed: seed,
            skipMalformedLabels: skipMalformedLabels
        )
    }

    /// Splits samples into training and validation subsets, stratified by annotation kind.
    ///
    /// Positive images (at least one box), negative images (empty label file), and unannotated images are split
    /// separately so each subset keeps their proportions. Within each group, `round(count × validationFraction)`
    /// samples chosen by a seeded shuffle go to validation; both subsets preserve the input order.
    ///
    /// - Parameters:
    ///   - samples: Samples to split, e.g. from ``parseDatasetSamples(imagesDirectory:labelsDirectory:classLabels:maxImages:seed:)``.
    ///   - validationFraction: Fraction of each group assigned to validation, in `[0, 1]`.
    ///   - seed: Seed for the per-group shuffle (default `42`).
    /// - Throws: `VisionError.invalidInput` if `validationFraction` is outside `[0, 1]` or not finite.
    /// - Returns: The deterministic split.
    public static func splitDataset(
        _ samples: [YOLODatasetSample],
        validationFraction: Double,
        seed: UInt64 = 42
    ) throws -> YOLODatasetSplit {
        guard validationFraction.isFinite, validationFraction >= 0.0, validationFraction <= 1.0 else {
            throw VisionError.invalidInput(
                "validationFraction must be in [0, 1], received \(validationFraction).")
        }
        var groups: [[Int]] = [[], [], []]
        for (index, sample) in samples.enumerated() {
            if !sample.groundTruth.isEmpty {
                groups[0].append(index)
            } else if sample.isNegativeExample {
                groups[1].append(index)
            } else {
                groups[2].append(index)
            }
        }
        var isValidation = [Bool](repeating: false, count: samples.count)
        for (groupIndex, group) in groups.enumerated() {
            let count = Int((Double(group.count) * validationFraction).rounded())
            let chosen = YOLODatasetSampling.sample(group, count: count, seed: seed &+ UInt64(groupIndex))
            for index in chosen { isValidation[index] = true }
        }
        var train: [YOLODatasetSample] = []
        var validation: [YOLODatasetSample] = []
        for (index, sample) in samples.enumerated() {
            if isValidation[index] { validation.append(sample) } else { train.append(sample) }
        }
        return YOLODatasetSplit(train: train, validation: validation)
    }
}

/// Seeded sampling helpers for YOLO dataset utilities.
enum YOLODatasetSampling {
    /// SplitMix64 generator: small, fast, and identical on every platform for a given seed.
    struct Generator: RandomNumberGenerator {
        private var state: UInt64
        init(seed: UInt64) { state = seed }
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }

    /// Draws `count` elements uniformly without replacement and returns them in their original order.
    static func sample<T>(_ elements: [T], count: Int, seed: UInt64) -> [T] {
        guard count < elements.count else { return elements }
        guard count > 0 else { return [] }
        var generator = Generator(seed: seed)
        var indices = Array(elements.indices)
        // Partial Fisher–Yates: the first `count` positions become a uniform sample.
        for i in 0..<count {
            let j = i + Int(generator.next(upperBound: UInt64(indices.count - i)))
            indices.swapAt(i, j)
        }
        return indices[0..<count].sorted().map { elements[$0] }
    }
}
