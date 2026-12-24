import Foundation
import Testing
import SwiftDataFrame
@testable import SwiftLLM
#if canImport(MLX)
import MLX
#endif

@Suite("SwiftLLM Wave 2b Audit Regression Tests (LLM-01, PagedKVCache, Sampler, GGUFParser)")
struct LLMAuditWave2bTests {

    @Test("LLM-01: JSONGrammarDecoder enforces RFC 8259 numbers and strict string escapes")
    func testLLM01StrictRFC8259Lexing() {
        // Valid JSON tokens
        let validCases = [
            #"{"n":0}"#,
            #"{"n":-0}"#,
            #"{"n":42}"#,
            #"{"n":3.14e-2}"#,
            #"{"n":1.0E+10}"#,
            #"{"s":"\"\\\/\b\f\n\r\t\u0041\u00af"}"#,
            #"{"k\u0031":true}"#,
        ]
        for json in validCases {
            let decoder = JSONGrammarDecoder()
            var ok = true
            for ch in json {
                let s = String(ch)
                if !decoder.isValidToken(s) {
                    ok = false
                    break
                }
                decoder.advance(with: s)
            }
            #expect(ok, "Expected valid JSON: \(json)")
            #expect(decoder.state == .completed, "Expected completed for: \(json)")
        }

        // Invalid numbers and escapes must be rejected
        let invalidCases = [
            #"{"n":01}"#,
            #"{"n":-01}"#,
            #"{"n":1.}"#,
            #"{"n":1.e2}"#,
            #"{"n":1e}"#,
            #"{"n":1e+}"#,
            #"{"s":"\q"}"#,
            #"{"s":"\u123"}"#,
            #"{"s":"\u123g"}"#,
            #"{"\q":1}"#,
        ]
        for json in invalidCases {
            let decoder = JSONGrammarDecoder()
            var acceptedAll = true
            for ch in json {
                let s = String(ch)
                if !decoder.isValidToken(s) {
                    acceptedAll = false
                    break
                }
                decoder.advance(with: s)
            }
            #expect(!acceptedAll, "Expected invalid JSON to be rejected: \(json)")
        }
    }

    @Test("GGUFParser rejects excessive metadata/tensor counts, duplicate names, and overflows")
    func testGGUFParserAdversarialHeaders() throws {
        func makeHeader(version: UInt32 = 3, tensorCount: UInt64, metadataCount: UInt64) -> Data {
            var d = Data([0x47, 0x47, 0x55, 0x46])
            withUnsafeBytes(of: version.littleEndian) { d.append(contentsOf: $0) }
            withUnsafeBytes(of: tensorCount.littleEndian) { d.append(contentsOf: $0) }
            withUnsafeBytes(of: metadataCount.littleEndian) { d.append(contentsOf: $0) }
            return d
        }

        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent("gguf_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: dir) }

        let hugeMetaURL = dir.appendingPathComponent("huge_meta.gguf")
        try makeHeader(tensorCount: 0, metadataCount: 2_000_000).write(to: hugeMetaURL)
        #expect(throws: SwiftMLError.self) {
            _ = try GGUFParser.parse(url: hugeMetaURL)
        }

        let hugeTensorURL = dir.appendingPathComponent("huge_tensor.gguf")
        try makeHeader(tensorCount: 2_000_000, metadataCount: 0).write(to: hugeTensorURL)
        #expect(throws: SwiftMLError.self) {
            _ = try GGUFParser.parse(url: hugeTensorURL)
        }

        // Duplicate tensor names
        var dup = makeHeader(tensorCount: 2, metadataCount: 0)
        for _ in 0..<2 {
            let name = "w"
            withUnsafeBytes(of: UInt64(name.utf8.count).littleEndian) { dup.append(contentsOf: $0) }
            dup.append(contentsOf: name.utf8)
            withUnsafeBytes(of: UInt32(1).littleEndian) { dup.append(contentsOf: $0) } // dimsCount = 1
            withUnsafeBytes(of: UInt64(4).littleEndian) { dup.append(contentsOf: $0) } // dim = 4
            withUnsafeBytes(of: UInt32(0).littleEndian) { dup.append(contentsOf: $0) } // Float32
            withUnsafeBytes(of: UInt64(0).littleEndian) { dup.append(contentsOf: $0) } // offset 0
        }
        dup.append(Data(repeating: 0, count: 64))
        let dupURL = dir.appendingPathComponent("dup.gguf")
        try dup.write(to: dupURL)
        #expect(throws: SwiftMLError.self) {
            _ = try GGUFParser.parse(url: dupURL)
        }
    }

    #if canImport(MLX)
    @Test("PagedKVCache rejects overflowing numHeads * headDim and pageSize multiplication")
    func testPagedKVCacheOverflowGuards() {
        #expect(throws: SwiftMLError.self) {
            _ = try PagedKVCache(pageSize: 16, numHeads: Int.max / 2, headDim: 4, numLayers: 1)
        }
        #expect(throws: SwiftMLError.self) {
            _ = try PagedKVCache(pageSize: Int.max / 2, numHeads: 4, headDim: 4, numLayers: 1)
        }
    }

    @Test("Sampler.validate and validateLogits reject invalid hyperparameters and non-finite/empty logits")
    func testSamplerValidation() throws {
        try Sampler.validate(config: SamplingConfiguration(temperature: 0.7, topK: 40, topP: 0.9, repetitionPenalty: 1.1))

        #expect(throws: SwiftMLError.self) {
            try Sampler.validate(config: SamplingConfiguration(temperature: -0.1))
        }
        #expect(throws: SwiftMLError.self) {
            try Sampler.validate(config: SamplingConfiguration(temperature: .nan))
        }
        #expect(throws: SwiftMLError.self) {
            try Sampler.validate(config: SamplingConfiguration(topP: 1.5))
        }
        #expect(throws: SwiftMLError.self) {
            try Sampler.validate(config: SamplingConfiguration(topK: -1))
        }
        #expect(throws: SwiftMLError.self) {
            try Sampler.validate(config: SamplingConfiguration(repetitionPenalty: 0.0))
        }

        try Sampler.validateLogits(MLXArray([Float(1.0), 2.0, -3.0]))
        #expect(throws: SwiftMLError.self) {
            try Sampler.validateLogits(MLXArray([Float]()))
        }
        #expect(throws: SwiftMLError.self) {
            try Sampler.validateLogits(MLXArray([Float(1.0), .nan, 0.0]))
        }
        #expect(throws: SwiftMLError.self) {
            try Sampler.validateLogits(MLXArray([Float(1.0), .infinity]))
        }
    }
    #endif
}
