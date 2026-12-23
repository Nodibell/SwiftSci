// SPDX-License-Identifier: AGPL-3.0-only
// Part of SwiftSci's YOLO implementation: a Swift/MLX port of Ultralytics YOLO
// (https://github.com/ultralytics/ultralytics, Copyright Ultralytics, AGPL-3.0).
// Unlike the rest of SwiftSci (MIT), this file is licensed under the GNU AGPL-3.0.
// See NOTICE and LICENSE-AGPL-3.0.

// SwiftYOLO runs on MLX; without it the module is empty.
#if canImport(MLX)
import Foundation
#if canImport(CoreGraphics) && canImport(ImageIO)
import CoreGraphics
import ImageIO
import SwiftVision

extension YOLOClassificationDataset {
    /// Crops every labeled box of a YOLO detection split into a classification image folder and loads it.
    ///
    /// Each ground-truth box becomes one PNG at `<outputDirectory>/<class name>/<image name>-<image index>-<box index>.png`,
    /// cut from the original image without resampling. Images without boxes are skipped. Use it to train a
    /// ``YOLOClassifier`` on objects annotated for detection, for example faces labeled by expression:
    ///
    /// ```swift
    /// let samples = try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: root.appendingPathComponent("images/train"),
    ///                                                            labelsDirectory: root.appendingPathComponent("labels/train"))
    /// let train = try YOLOClassificationDataset(croppingDetectionSamples: samples,
    ///                                           into: URL(fileURLWithPath: "crops/train"), padding: 0.1)
    /// ```
    ///
    /// Files are written as PNG and overwritten when they already exist. The returned dataset lists only the crops
    /// written by this call, ordered by class and then path, as ``init(directory:)`` would load them.
    ///
    /// - Parameters:
    ///   - samples: Detection samples, e.g. from
    ///     `YOLOAnnotationParser/parseDatasetSamples(imagesDirectory:labelsDirectory:classLabels:maxImages:seed:)`.
    ///   - outputDirectory: Folder that receives one subfolder per class; created when missing.
    ///   - classNames: Classes in label order. Boxes of other classes are skipped, and listed classes without boxes
    ///     stay in the dataset with no samples, so a training and a validation split can share label indices.
    ///     `nil` (the default) uses the box labels present in `samples`, sorted.
    ///   - padding: Margin added on every side, as a fraction of the box's width and height, clamped to the image
    ///     (default `0`).
    ///   - minimumSize: Crops narrower or shorter than this many pixels are skipped (default `2`).
    /// - Throws: `VisionError.invalidInput` if `padding` is negative or not finite, `minimumSize` is below 1, a class
    ///   name is empty, `.` or `..`, an image cannot be decoded, a crop cannot be written, or no crop is produced.
    public init(croppingDetectionSamples samples: [YOLODatasetSample], into outputDirectory: URL,
                classNames: [String]? = nil, padding: Double = 0, minimumSize: Int = 2) throws {
        guard padding.isFinite, padding >= 0 else {
            throw VisionError.invalidInput("padding must be a finite value of at least 0, received \(padding)")
        }
        guard minimumSize >= 1 else {
            throw VisionError.invalidInput("minimumSize must be at least 1, received \(minimumSize)")
        }
        let names = classNames ?? Array(Set(samples.flatMap { $0.groundTruth.map(\.classLabel) })).sorted()
        guard !names.isEmpty else {
            throw VisionError.invalidInput("The detection samples contain no labeled boxes to crop")
        }
        if let bad = names.first(where: { $0.isEmpty || $0 == "." || $0 == ".." }) {
            throw VisionError.invalidInput("Class name \"\(bad)\" cannot be used as a folder name")
        }
        let classIndex = Dictionary(names.enumerated().map { ($1, $0) }, uniquingKeysWith: { first, _ in first })
        var crops = try SecurityScopedFileAccess.withWriteAccess(to: outputDirectory) { () throws -> [Sample] in
            let fm = FileManager.default
            let folders = names.map { outputDirectory.appendingPathComponent(Self.folderName(for: $0), isDirectory: true) }
            for folder in folders {
                do {
                    try fm.createDirectory(at: folder, withIntermediateDirectories: true)
                } catch {
                    throw VisionError.invalidInput("Could not create \(folder.path): \(error.localizedDescription)")
                }
            }

            var crops: [Sample] = []
            for (imageIndex, sample) in samples.enumerated() {
                let boxes = sample.groundTruth.enumerated().filter { classIndex[$0.element.classLabel] != nil }
                guard !boxes.isEmpty else { continue }
                guard let image = SecurityScopedFileAccess.withAccess(to: sample.imageURL, {
                    guard let source = CGImageSourceCreateWithURL(sample.imageURL as CFURL, nil) else { return nil as CGImage? }
                    return CGImageSourceCreateImageAtIndex(source, 0, nil)
                }) else {
                    throw VisionError.invalidInput("Could not decode image at \(sample.imageURL.path)")
                }
                let width = Double(image.width), height = Double(image.height)
                let stem = sample.imageURL.deletingPathExtension().lastPathComponent
                for (boxIndex, box) in boxes {
                    let padX = (box.xMax - box.xMin) * width * padding, padY = (box.yMax - box.yMin) * height * padding
                    let x0 = max(0, Int((box.xMin * width - padX).rounded(.down)))
                    let y0 = max(0, Int((box.yMin * height - padY).rounded(.down)))
                    let x1 = min(image.width, Int((box.xMax * width + padX).rounded(.up)))
                    let y1 = min(image.height, Int((box.yMax * height + padY).rounded(.up)))
                    guard x1 - x0 >= minimumSize, y1 - y0 >= minimumSize,
                          let crop = image.cropping(to: CGRect(x: x0, y: y0, width: x1 - x0, height: y1 - y0)) else {
                        continue
                    }
                    let label = classIndex[box.classLabel]!
                    let url = folders[label].appendingPathComponent("\(stem)-\(imageIndex)-\(boxIndex).png")
                    guard let destination = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil) else {
                        throw VisionError.invalidInput("Could not write \(url.path)")
                    }
                    CGImageDestinationAddImage(destination, crop, nil)
                    guard CGImageDestinationFinalize(destination) else {
                        throw VisionError.invalidInput("Could not write \(url.path)")
                    }
                    crops.append(Sample(url: url, label: label))
                }
            }
            return crops
        }
        guard !crops.isEmpty else {
            throw VisionError.invalidInput("No box of the classes \(names.joined(separator: ", ")) produced a crop of at "
                                           + "least \(minimumSize)×\(minimumSize) pixels")
        }
        crops.sort { ($0.label, $0.url.path) < ($1.label, $1.url.path) }
        try self.init(classNames: names, samples: crops)
    }

    /// Folder name for a class: path separators and colons become `_`.
    static func folderName(for className: String) -> String {
        String(className.map { $0 == "/" || $0 == ":" ? "_" : $0 })
    }
}
#endif
#endif // canImport(MLX)
