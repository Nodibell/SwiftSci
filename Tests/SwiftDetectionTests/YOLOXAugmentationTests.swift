import Foundation
import Testing
import SwiftSafeTensors
@testable import SwiftDetection

/// Compares the training augmentation with Megvii's YOLOX and OpenCV, using
/// `scripts/yolox/make_augmentation_fixtures.py`. The full pipeline is replayed with
/// YOLOX's own random draws.
@Suite("YOLOX augmentation matches YOLOX")
struct YOLOXAugmentationTests {

    private static func fixtures() throws -> SafeTensorsFile {
        let directory = try #require(Bundle.module.url(forResource: "Fixtures", withExtension: nil))
        return try SafeTensorsFile(contentsOf: directory.appendingPathComponent("yolox-augmentation.safetensors"))
    }

    private static func bytes(_ file: SafeTensorsFile, _ key: String) throws -> [UInt8] {
        let tensor = try #require(file.tensors[key], "missing \(key)")
        return Array(tensor.data)
    }

    private static func doubles(_ file: SafeTensorsFile, _ key: String) throws -> [Double] {
        let tensor = try #require(file.tensors[key], "missing \(key)")
        if tensor.dtype == .int64 {
            return tensor.data.withUnsafeBytes { raw in
                (0..<tensor.elementCount).map { Double(Int64(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 8, as: Int64.self))) }
            }
        }
        if tensor.dtype == .float64 {
            return tensor.data.withUnsafeBytes { raw in
                (0..<tensor.elementCount).map { Double(bitPattern: UInt64(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 8, as: UInt64.self))) }
            }
        }
        return try tensor.floats().map(Double.init)
    }

    private static func image(_ file: SafeTensorsFile, _ key: String) throws -> YOLOXImage {
        let tensor = try #require(file.tensors[key], "missing \(key)")
        return YOLOXImage(width: tensor.shape[1], height: tensor.shape[0], pixels: Array(tensor.data))
    }

    /// Fraction of channel values that differ by more than `tolerance`, and the largest difference.
    private static func difference(_ a: [UInt8], _ b: [UInt8], tolerance: Int) -> (Double, Int) {
        let diffs = zip(a, b).map { abs(Int($0) - Int($1)) }
        return (Double(diffs.filter { $0 > tolerance }.count) / Double(max(diffs.count, 1)), diffs.max() ?? 0)
    }

    /// Replays recorded `(kind, low, high, value)` draws and notes any call that does not match.
    struct Replay: YOLOXRandomSource {
        var draws: [[Double]]
        var position = 0
        var mismatches: [String] = []

        private mutating func next(_ kind: Double, _ low: Double, _ high: Double) -> Double {
            guard position < draws.count else {
                mismatches.append("draw \(position) beyond the \(draws.count) recorded")
                return 0
            }
            let d = draws[position]
            if d[0] != kind || abs(d[1] - low) > 1e-9 || abs(d[2] - high) > 1e-9 {
                mismatches.append("draw \(position): asked \(kind) \(low)...\(high), recorded \(d[0]) \(d[1])...\(d[2])")
            }
            position += 1
            return d[3]
        }

        mutating func unit() -> Double { next(0, 0, 0) }
        mutating func uniform(_ low: Double, _ high: Double) -> Double { next(1, low, high) }
        mutating func integer(_ low: Int, _ high: Int) -> Int { Int(next(2, Double(low), Double(high))) }
    }

    @Test("BGR to HSV is OpenCV's 8-bit conversion, exactly")
    func hsvConversion() throws {
        let file = try Self.fixtures()
        let bgr = try Self.bytes(file, "hsv.bgr")
        let expected = try Self.bytes(file, "hsv.hsv")
        var wrong = 0
        for p in stride(from: 0, to: bgr.count, by: 3) {
            let (h, s, v) = YOLOXAugmentation.hsv(b: Int(bgr[p]), g: Int(bgr[p + 1]), r: Int(bgr[p + 2]))
            if [h, s, v] != [Int(expected[p]), Int(expected[p + 1]), Int(expected[p + 2])] { wrong += 1 }
        }
        #expect(wrong == 0, "\(wrong) of \(bgr.count / 3) pixels differ")
    }

    @Test("augment_hsv with fixed gains matches OpenCV")
    func hsvGains() throws {
        let file = try Self.fixtures()
        let bgr = try Self.bytes(file, "hsv.bgr")
        let gains = try Self.doubles(file, "hsv.gains").map(Int.init)
        for i in 0..<(gains.count / 3) {
            var image = YOLOXImage(width: bgr.count / 3, height: 1, pixels: bgr)
            YOLOXAugmentation.applyHSV(&image, gains: (gains[3 * i], gains[3 * i + 1], gains[3 * i + 2]))
            // OpenCV converts a short array partly in SIMD blocks and partly in scalar code,
            // which round a few values differently; over all 11.8 million HSV values in one
            // array the formula here matches OpenCV 5.1 exactly.
            let (fraction, largest) = Self.difference(image.pixels, try Self.bytes(file, "hsv.out\(i)"), tolerance: 0)
            #expect(fraction < 0.002 && largest <= 1, "gains \(i): \(fraction * 100)% differ, up to \(largest)")
        }
    }

    @Test("warpAffine with a grey border matches OpenCV to a grey level")
    func warp() throws {
        let file = try Self.fixtures()
        let source = try Self.image(file, "warp.src")
        let matrix = try Self.doubles(file, "warp.matrix")
        let warped = YOLOXAugmentation.warpAffine(source, matrix: matrix, width: 96, height: 64)
        // OpenCV 5 warps in floating point as well; 3 of 18,432 values round the other way.
        let (fraction, largest) = Self.difference(warped.pixels, try Self.bytes(file, "warp.out"), tolerance: 0)
        #expect(fraction < 0.001 && largest <= 1, "\(fraction * 100)% differ, up to \(largest)")
    }

    @Test("Mosaic, affine, MixUp, HSV and flip reproduce YOLOX's samples from its random draws",
          arguments: [("mosaic", 8, true), ("plain", 5, false)])
    func pipeline(name: String, count: Int, mosaic: Bool) throws {
        let file = try Self.fixtures()
        var sources: [(YOLOXImage, [YOLOXLabel])] = []
        for i in 0..<5 {
            let values = try Self.doubles(file, "source\(i).labels")
            let labels = stride(from: 0, to: values.count, by: 5).map {
                YOLOXLabel(x1: values[$0], y1: values[$0 + 1], x2: values[$0 + 2], y2: values[$0 + 3], classID: values[$0 + 4])
            }
            sources.append((try Self.image(file, "source\(i).image"), labels))
        }
        for k in 0..<count {
            let index = Int(try Self.doubles(file, "\(name)\(k).index")[0])
            let flat = try Self.doubles(file, "\(name)\(k).draws")
            var replay = Replay(draws: stride(from: 0, to: flat.count, by: 4).map { Array(flat[$0..<($0 + 4)]) })
            let (image, targets) = YOLOXAugmentation.sample(
                index: index, count: sources.count, inputWidth: 96, inputHeight: 64, mosaic: mosaic,
                settings: YOLOXAugmentationSettings(), load: { sources[$0] }, using: &replay)
            #expect(replay.mismatches.isEmpty, "\(name)\(k): \(replay.mismatches.prefix(3))")
            #expect(replay.position == replay.draws.count, "\(name)\(k): used \(replay.position) of \(replay.draws.count) draws")

            let expected = try Self.doubles(file, "\(name)\(k).labels")
            #expect(targets.count * 5 == expected.count, "\(name)\(k): \(targets.count) targets, YOLOX \(expected.count / 5)")
            for (t, target) in targets.enumerated() where (t + 1) * 5 <= expected.count {
                let actual = [Double(target.classID), Double(target.centerX), Double(target.centerY),
                              Double(target.width), Double(target.height)]
                let row = Array(expected[(t * 5)..<(t * 5 + 5)])
                #expect(zip(actual, row).allSatisfy { abs($0 - $1) < 1e-3 }, "\(name)\(k) target \(t): \(actual) vs \(row)")
            }
            // OpenCV resizes 8-bit images in platform-specific fixed point (a grey level off
            // here and there), and a grey level before the HSV shift can move a pixel to the
            // next hue bin, up to ~8 levels per channel. Measured: mean 0.05-0.21, at most 3.4%
            // of values off by more than 1.
            let expectedImage = try Self.bytes(file, "\(name)\(k).image")
            let (fraction, largest) = Self.difference(image.pixels, expectedImage, tolerance: 1)
            let mean = zip(image.pixels, expectedImage).map { abs(Double($0) - Double($1)) }.reduce(0, +)
                / Double(max(image.pixels.count, 1))
            #expect(image.width == 96 && image.height == 64)
            #expect(mean < 0.3 && fraction < 0.05,
                    "\(name)\(k): mean difference \(mean), \(fraction * 100)% off by more than 1, up to \(largest)")
        }
    }

    @Test("Geometry helpers: mosaic quadrants, box affine and flip")
    func geometry() {
        // Quadrant 0 ends at the centre; quadrant 3 starts there.
        let (l0, s0) = YOLOXAugmentation.mosaicCoordinates(index: 0, xc: 50, yc: 40, w: 30, h: 60, inputWidth: 96, inputHeight: 64)
        #expect(l0 == [20, 0, 50, 40] && s0 == [0, 20, 30, 60])
        let (l3, s3) = YOLOXAugmentation.mosaicCoordinates(index: 3, xc: 150, yc: 100, w: 80, h: 60, inputWidth: 96, inputHeight: 64)
        #expect(l3 == [150, 100, 192, 128] && s3 == [0, 0, 42, 28])
        let identity = [1.0, 0, 5, 0, 1, -3]
        let moved = YOLOXAugmentation.affine([YOLOXLabel(x1: 1, y1: 10, x2: 20, y2: 30, classID: 2)], matrix: identity,
                                             width: 18, height: 40)
        #expect(moved == [YOLOXLabel(x1: 6, y1: 7, x2: 18, y2: 27, classID: 2)])
        let image = YOLOXImage(width: 2, height: 1, pixels: [1, 2, 3, 4, 5, 6])
        #expect(YOLOXAugmentation.flipHorizontally(image).pixels == [4, 5, 6, 1, 2, 3])
    }
}
