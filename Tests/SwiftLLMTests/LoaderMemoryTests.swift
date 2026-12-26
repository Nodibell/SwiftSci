#if canImport(MLX)
#if os(macOS)
import Testing
import Foundation
import MLX
import MLXNN
import SwiftNLP
@testable import SwiftLLM

/// G-057: model construction and SafeTensors parsing must not allocate unused or duplicated tensors.
@Suite("Loader memory (G-057)", .serialized)
struct LoaderMemoryTests {

    private func config(learned: Bool, maxSeqLen: Int = 4096) -> LLMConfig {
        LLMConfig(vocabSize: 12, numLayers: 1, hiddenDim: 16, numHeads: 4, numKVHeads: 2, intermediateSize: 24,
                  maxSeqLen: maxSeqLen, positionalEncoding: learned ? .learned : .rope())
    }

    @Test("Position table keeps its [maxSeqLen, hiddenDim] shape so saved parameter sets stay loadable")
    func positionTableShapeIsCompatible() throws {
        let tokenizer = BPETokenizer(vocab: ["a": 0], merges: [])
        for learned in [false, true] {
            let source = try TransformerDecoder(config: config(learned: learned, maxSeqLen: 64), tokenizer: tokenizer)
            #expect(source.posEmbedding.weight.shape == [64, 16])
            // A full, shape-verified parameter round trip (as used by persisted models) must succeed.
            let target = try TransformerDecoder(config: config(learned: learned, maxSeqLen: 64), tokenizer: tokenizer)
            try target.update(parameters: source.parameters(), verify: .all)
        }
    }

    @Test("RoPE forward pass and cached decoding match without reading the position table")
    func ropeForwardStillWorks() throws {
        let model = try TransformerDecoder(config: config(learned: false, maxSeqLen: 32),
                                       tokenizer: BPETokenizer(vocab: ["a": 0], merges: []))
        let ids = [0, 3, 5, 7]
        let full = model.forward(MLXArray(ids, [1, ids.count]))
        let caches = model.layers.map { _ in KVCache() }
        var steps: [MLXArray] = []
        for (i, id) in ids.enumerated() {
            steps.append(model.forward(MLXArray([id], [1, 1]), caches: caches, offset: i))
        }
        let cached = concatenated(steps, axis: 1)
        eval(full, cached)
        #expect(full.shape == [1, 4, 12])
        #expect(allClose(full, cached, rtol: 1e-5, atol: 1e-5).item(Bool.self))
    }

    @Test("SafeTensors slices decode every tensor at its offset without altering the file")
    func safeTensorsSlices() throws {
        let a: [Float] = [1.5, -2.25, 3, 4.75, 5, -6]
        let b: [Int32] = [7, -8, 9]
        let c: [UInt8] = [1, 2, 3, 4, 250]
        var payload = Data()
        func append<T>(_ values: [T]) -> [Int] {
            let start = payload.count
            values.withUnsafeBytes { payload.append(contentsOf: $0) }
            return [start, payload.count]
        }
        let offA = append(a), offB = append(b), offC = append(c)
        let header: [String: Any] = [
            "__metadata__": ["format": "pt"],
            "a": ["dtype": "F32", "shape": [2, 3], "data_offsets": offA],
            "b": ["dtype": "I32", "shape": [3], "data_offsets": offB],
            "c": ["dtype": "U8", "shape": [5], "data_offsets": offC],
        ]
        let headerData = try JSONSerialization.data(withJSONObject: header)
        var file = Data()
        var length = UInt64(headerData.count).littleEndian
        withUnsafeBytes(of: &length) { file.append(contentsOf: $0) }
        file.append(headerData)
        file.append(payload)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("g057-\(UUID().uuidString).safetensors")
        try file.write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }

        let tensors = try SafeTensorsParser.parse(url: url)
        #expect(tensors.count == 3)
        #expect(tensors["a"]?.shape == [2, 3])
        #expect(tensors["a"]?.asArray(Float.self) == a)
        #expect(tensors["b"]?.asArray(Int32.self) == b)
        #expect(tensors["c"]?.asArray(UInt8.self) == c)
        #expect(try Data(contentsOf: url) == file)
    }
}
#endif
#endif // canImport(MLX)
