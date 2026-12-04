import Foundation
import MLX
import SwiftLLM

func rssPeakMB() -> Double {
    var u = rusage(); getrusage(RUSAGE_SELF, &u); return Double(u.ru_maxrss) / 1_048_576
}
func footprintMB() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
    }
    return kr == KERN_SUCCESS ? Double(info.ledger_phys_footprint_peak) / 1_048_576 : -1
}
func mb(_ b: Int) -> Double { Double(b) / 1_048_576 }

func tokenizerJSON() throws -> Data {
    let visible = Array(33...126) + Array(161...172) + Array(174...255)
    var vocab: [String: Int] = [:]; var next = 256
    for byte in 0...255 {
        let scalar = visible.contains(byte) ? byte : next
        if !visible.contains(byte) { next += 1 }
        vocab[String(UnicodeScalar(scalar)!)] = byte
    }
    let regex = #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
    let root: [String: Any] = [
        "version": "1.0", "normalizer": NSNull(), "truncation": NSNull(), "padding": NSNull(),
        "added_tokens": [["id": 1000, "content": "<|begin_of_text|>", "special": true, "single_word": false,
                          "lstrip": false, "rstrip": false, "normalized": false]],
        "model": ["type": "BPE", "vocab": vocab, "merges": [], "ignore_merges": true, "dropout": NSNull(),
                  "unk_token": NSNull(), "continuing_subword_prefix": NSNull(), "end_of_word_suffix": NSNull(),
                  "fuse_unk": false, "byte_fallback": false],
        "pre_tokenizer": ["type": "Sequence", "pretokenizers": [
            ["type": "Split", "pattern": ["Regex": regex], "behavior": "Isolated", "invert": false],
            ["type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false]]],
        "decoder": ["type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true],
        "post_processor": ["type": "ByteLevel", "add_prefix_space": true, "trim_offsets": false, "use_regex": true]]
    return try JSONSerialization.data(withJSONObject: root)
}

func make(dir: URL, hidden: Int, layers: Int, heads: Int, kvHeads: Int, inter: Int, vocab: Int, maxPos: Int) throws {
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    let cfg = """
    {"model_type":"llama","hidden_size":\(hidden),"num_hidden_layers":\(layers),"num_attention_heads":\(heads),
     "num_key_value_heads":\(kvHeads),"intermediate_size":\(inter),"vocab_size":\(vocab),
     "max_position_embeddings":\(maxPos),"rms_norm_eps":1e-5,"rope_theta":500000.0,"tie_word_embeddings":true}
    """
    try Data(cfg.utf8).write(to: dir.appendingPathComponent("config.json"))
    try tokenizerJSON().write(to: dir.appendingPathComponent("tokenizer.json"))
    MLXRandom.seed(7)
    let kv = hidden / heads * kvHeads
    func r(_ s: [Int]) -> MLXArray { MLXRandom.normal(s) * 0.02 }
    var w: [String: MLXArray] = ["model.embed_tokens.weight": r([vocab, hidden]), "model.norm.weight": MLXArray.ones([hidden])]
    for i in 0..<layers {
        let p = "model.layers.\(i)"
        w["\(p).self_attn.q_proj.weight"] = r([hidden, hidden]); w["\(p).self_attn.k_proj.weight"] = r([kv, hidden])
        w["\(p).self_attn.v_proj.weight"] = r([kv, hidden]); w["\(p).self_attn.o_proj.weight"] = r([hidden, hidden])
        w["\(p).mlp.gate_proj.weight"] = r([inter, hidden]); w["\(p).mlp.up_proj.weight"] = r([inter, hidden])
        w["\(p).mlp.down_proj.weight"] = r([hidden, inter])
        w["\(p).input_layernorm.weight"] = MLXArray.ones([hidden]); w["\(p).post_attention_layernorm.weight"] = MLXArray.ones([hidden])
    }
    try MLX.save(arrays: w, url: dir.appendingPathComponent("model.safetensors"))
}

let args = CommandLine.arguments
let dir = URL(fileURLWithPath: args[2])
switch args[1] {
case "make-load":   // G-057: long-context RoPE model
    try make(dir: dir, hidden: 4096, layers: 1, heads: 32, kvHeads: 8, inter: 1024, vocab: 1024, maxPos: 131072)
case "make-gen":    // G-056: KV-cache heavy model
    try make(dir: dir, hidden: 1024, layers: 8, heads: 16, kvHeads: 16, inter: 1024, vocab: 1024, maxPos: 8192)
case "load":
    Memory.peakMemory = 0
    let t0 = Date()
    let d = try TransformerDecoder.load(directory: dir, maxSeqLen: args.count > 3 ? Int(args[3]) : nil)
    let secs = Date().timeIntervalSince(t0)
    _ = d
    print(String(format: "load mlx_peak_mb=%.1f mlx_active_mb=%.1f footprint_peak_mb=%.1f rss_peak_mb=%.1f secs=%.3f",
                 mb(Memory.peakMemory), mb(Memory.activeMemory), footprintMB(), rssPeakMB(), secs))
case "gen":
    let steps = Int(args[3])!
    let d = try TransformerDecoder.load(directory: dir)
    Memory.clearCache()
    let base = Memory.activeMemory
    Memory.peakMemory = 0
    let caches = d.layers.map { _ in KVCache() }
    var token = 65
    let t0 = Date()
    for i in 0..<steps {
        let logits = d.forward(MLXArray([Int32(token)], [1, 1]), caches: caches, offset: i)
        let next = argMax(logits[0, -1], axis: -1)
        eval(next)
        token = next.item(Int.self)
    }
    let secs = Date().timeIntervalSince(t0)
    print(String(format: "gen steps=%d mlx_peak_mb=%.1f mlx_peak_over_weights_mb=%.1f mlx_active_end_mb=%.1f mlx_cache_mb=%.1f footprint_peak_mb=%.1f tok_per_s=%.1f",
                 steps, mb(Memory.peakMemory), mb(Memory.peakMemory - base), mb(Memory.activeMemory),
                 mb(Memory.cacheMemory), footprintMB(), Double(steps) / secs))
default: fatalError("mode")
}
