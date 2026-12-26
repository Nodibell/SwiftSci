import CryptoKit
import Foundation
import Testing
import SwiftSafeTensors

/// Checks the reader against files written by the reference `safetensors` library.
@Suite("SafeTensors files written by PyTorch")
struct ReferenceFileTests {

    private struct Expected: Decodable {
        let dtype: String
        let shape: [Int]
        let values: [Double]
    }

    @Test("The committed fixture decodes to the values PyTorch wrote")
    func committedFixture() throws {
        let fixtures = try #require(Bundle.module.url(forResource: "Fixtures", withExtension: nil))
        let file = try SafeTensorsFile(contentsOf: fixtures.appendingPathComponent("reference.safetensors"))
        let expected = try JSONDecoder().decode(
            [String: Expected].self, from: Data(contentsOf: fixtures.appendingPathComponent("reference.json")))

        #expect(Set(file.tensors.keys) == Set(expected.keys))
        #expect(file.metadata["fixture"] == "SwiftSci")
        for (name, want) in expected {
            let tensor = try #require(file.tensors[name])
            #expect(tensor.dtype.rawValue == want.dtype, "\(name)")
            #expect(tensor.shape == want.shape, "\(name)")
            switch tensor.dtype {
            case .float32, .float16, .bfloat16:
                #expect(try tensor.floats().map(Double.init) == want.values, "\(name)")
            case .int64:
                let values = tensor.data.withUnsafeBytes { raw in
                    (0..<tensor.elementCount).map { Double(Int64(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 8, as: Int64.self))) }
                }
                #expect(values == want.values, "\(name)")
            case .uint8, .bool:
                #expect(tensor.data.map(Double.init) == want.values, "\(name)")
            default:
                Issue.record("Unexpected dtype \(tensor.dtype) for \(name)")
            }
        }
        // Writing it again reproduces every tensor.
        #expect(try SafeTensorsFile(data: file.serialized()) == file)
    }

    private struct Manifest: Decodable {
        struct Entry: Decodable {
            let dtype: String
            let shape: [Int]
            let sha256: String
        }
        let file: String
        let tensors: [String: Entry]
    }

    /// Converted YOLOX weights are too large to commit. Point `SWIFTSCI_YOLOX_WEIGHTS` at the output
    /// directory of `scripts/yolox/convert_yolox_weights.py` to check every tensor of every file.
    static let weightsDirectory = ProcessInfo.processInfo.environment["SWIFTSCI_YOLOX_WEIGHTS"]

    @Test("Converted YOLOX weights match their manifests tensor by tensor",
          .enabled(if: weightsDirectory != nil, "Set SWIFTSCI_YOLOX_WEIGHTS to run"))
    func convertedWeights() throws {
        let directory = URL(fileURLWithPath: try #require(Self.weightsDirectory))
        let manifests = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.lastPathComponent.hasSuffix(".manifest.json") }
        #expect(!manifests.isEmpty)
        for manifestURL in manifests {
            let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifestURL))
            let file = try SafeTensorsFile(contentsOf: directory.appendingPathComponent(manifest.file))
            #expect(Set(file.tensors.keys) == Set(manifest.tensors.keys), "\(manifest.file)")
            for (name, entry) in manifest.tensors {
                let tensor = try #require(file.tensors[name], "\(manifest.file): \(name)")
                #expect(tensor.dtype.rawValue == entry.dtype && tensor.shape == entry.shape, "\(manifest.file): \(name)")
                let digest = SHA256.hash(data: tensor.data).map { String(format: "%02x", $0) }.joined()
                #expect(digest == entry.sha256, "\(manifest.file): \(name)")
                if tensor.dtype == .float32 {
                    #expect(try tensor.floats().allSatisfy(\.isFinite), "\(manifest.file): \(name)")
                }
            }
        }
    }
}
