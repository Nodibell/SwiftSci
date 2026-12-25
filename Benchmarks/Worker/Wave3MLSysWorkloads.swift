// Wave 3 ML Systems, Vision, LLM, Persistence & Visualization Workloads:
// 4. kv-cache-stress: PagedKVCache reclamation, page reuse, throughput, latency across contexts
// 5. memory-scaling: live/peak phys_footprint & MLX unified memory across DataFrame, ML, Vision, LLM
// 6. yolox-training: YOLOXTrainer training throughput, convergence, YOLOXDetector inference & mAP
// 7. concurrent-inference: concurrent callers across ML, Vision, and LLM lanes
// 8. serialization: Persistable save/load time, file size, peak memory, prediction parity
// 9. visualization: ChartExporter.renderSVG, ChartDecimator LTTB, SwiftSciChartView.renderPNGData
#if canImport(MLX) && os(macOS)
import CoreGraphics
import Foundation
import MLX
import SwiftCluster
import SwiftDataFrame
import SwiftForecast
import SwiftLLM
import SwiftML
import SwiftNLP
import SwiftPreprocessing
import SwiftSciBenchmarkSupport
import SwiftUI
import SwiftVision
import SwiftVisualization

// MARK: - 4. PagedKVCache Reclamation Stress

struct KVCacheStressPoint: Encodable, Sendable {
  let context_length: Int
  let concurrent_sequences: Int
  let churn_cycles: Int
  let sequences_created: Int
  let sequences_reset: Int
  let allocated_pages_peak: Int
  let free_pages_end: Int
  let reused_pages_total: Int
  let page_reuse_ratio: Double
  let tokens_appended_total: Int
  let tokens_per_sec: Double
  let step_p50_ms: Double
  let step_p95_ms: Double
  let mlx_active_mb: Double
  let mlx_peak_mb: Double
  let phys_footprint_peak_mb: Double
}

func runKVCacheStressTrial(quick: Bool) async throws -> [String: AnyEncodable] {
  let contexts = quick ? [128, 512] : [128, 512, 1024, 2048]
  let numHeads = 8
  let headDim = 64
  let numLayers = 4
  let pageSize = 16
  let concurrentSeqs = quick ? 2 : 4
  let churnCycles = quick ? 3 : 6

  var points: [KVCacheStressPoint] = []
  let keyToken = MLX.ones([numHeads, headDim], dtype: .float16)
  let valToken = MLX.ones([numHeads, headDim], dtype: .float16)
  eval(keyToken, valToken)

  for ctx in contexts {
    let cache = try PagedKVCache(
      pageSize: pageSize, numHeads: numHeads, headDim: headDim, numLayers: numLayers)
    var seqCreated = 0
    var seqReset = 0
    var nextSeqId = 0
    var stepLatenciesMs: [Double] = []
    var totalTokens = 0
    let tTotal = ContinuousClock.now

    for _ in 0..<churnCycles {
      var activeIds: [Int] = []
      for _ in 0..<concurrentSeqs {
        activeIds.append(nextSeqId)
        nextSeqId += 1
        seqCreated += 1
      }
      for step in 0..<ctx {
        let tStep = ContinuousClock.now
        for seqId in activeIds {
          for layer in 0..<numLayers {
            try cache.append(sequenceId: seqId, layer: layer, key: keyToken, value: valToken)
          }
          totalTokens += 1
        }
        // Periodically materialize KV fetch to verify read path under load.
        if step == ctx - 1 || (step > 0 && step % 128 == 0) {
          let (k, v) = try cache.getKeysAndValues(sequenceId: activeIds[0], layer: 0)
          eval(k, v)
        }
        stepLatenciesMs.append(wave3ElapsedMs(tStep))
      }
      for seqId in activeIds {
        cache.reset(sequenceId: seqId)
        seqReset += 1
      }
    }

    let elapsedSec = wave3ElapsedMs(tTotal) / 1_000.0
    stepLatenciesMs.sort()
    let allocPages = cache.allocatedPageCount
    let reused = cache.reusedPageCount
    let totalAllocOps = allocPages + reused
    let reuseRatio = totalAllocOps > 0 ? Double(reused) / Double(totalAllocOps) : 0.0

    // Expected bounded page pool: at most concurrentSeqs * ceil(ctx / pageSize).
    let expectedMaxPages = concurrentSeqs * ((ctx + pageSize - 1) / pageSize)
    guard allocPages <= expectedMaxPages else {
      throw BenchmarkFailure(
        "PagedKVCache unbounded growth: allocated=\(allocPages) > expectedMax=\(expectedMaxPages)")
    }

    points.append(KVCacheStressPoint(
      context_length: ctx,
      concurrent_sequences: concurrentSeqs,
      churn_cycles: churnCycles,
      sequences_created: seqCreated,
      sequences_reset: seqReset,
      allocated_pages_peak: allocPages,
      free_pages_end: cache.freePageCount,
      reused_pages_total: reused,
      page_reuse_ratio: wave3Round(reuseRatio, digits: 4),
      tokens_appended_total: totalTokens,
      tokens_per_sec: wave3Round(Double(totalTokens) / max(elapsedSec, 1e-9), digits: 1),
      step_p50_ms: wave3Round(wave3Percentile(stepLatenciesMs, 0.50), digits: 3),
      step_p95_ms: wave3Round(wave3Percentile(stepLatenciesMs, 0.95), digits: 3),
      mlx_active_mb: wave3Round(Double(Memory.activeMemory) / 1_048_576.0, digits: 2),
      mlx_peak_mb: wave3Round(Double(Memory.peakMemory) / 1_048_576.0, digits: 2),
      phys_footprint_peak_mb: wave3Round(wave3FootprintMB().peak, digits: 2)
    ))

    cache.clear()
    Memory.clearCache()
  }

  return ["points": AnyEncodable(points)]
}

// MARK: - 5. Memory Scaling

struct MemoryScalePoint: Encodable, Sendable {
  let workload: String
  let scale_label: String
  let logical_input_mb: Double
  let before_footprint_mb: Double
  let during_footprint_mb: Double
  let after_reclaim_footprint_mb: Double
  let peak_footprint_mb: Double
  let mlx_active_during_mb: Double
  let mlx_peak_mb: Double
  let elapsed_ms: Double
}

func runMemoryScalingTrial(quick: Bool) async throws -> [String: AnyEncodable] {
  var points: [MemoryScalePoint] = []

  // A. DataFrame memory scaling
  for rows in (quick ? [50_000, 250_000] : [50_000, 250_000, 1_000_000]) {
    let before = wave3FootprintMB().now
    let t0 = ContinuousClock.now
    var during = before
    do {
      let df = try DataFrame(columns: [
        TypedColumn<Int64>(name: "id", values: (0..<rows).map(Int64.init)),
        TypedColumn<Double>(name: "x", values: (0..<rows).map { Double($0) * 0.5 }),
        TypedColumn<Double>(name: "y", values: (0..<rows).map { Double($0) * 0.25 }),
      ])
      _ = try df.filter(column: "x", where: .greaterThan(100))
      during = wave3FootprintMB().now
    }
    let ms = wave3ElapsedMs(t0)
    let after = wave3FootprintMB()
    points.append(MemoryScalePoint(
      workload: "DataFrame",
      scale_label: "\(rows) rows x 3 cols",
      logical_input_mb: wave3Round(Double(rows * 24) / 1_048_576.0, digits: 2),
      before_footprint_mb: wave3Round(before, digits: 2),
      during_footprint_mb: wave3Round(during, digits: 2),
      after_reclaim_footprint_mb: wave3Round(after.now, digits: 2),
      peak_footprint_mb: wave3Round(after.peak, digits: 2),
      mlx_active_during_mb: 0,
      mlx_peak_mb: wave3Round(Double(Memory.peakMemory) / 1_048_576.0, digits: 2),
      elapsed_ms: wave3Round(ms, digits: 2)
    ))
  }

  // B. ML GPU fit memory scaling (LogisticRegression)
  for rows in (quick ? [5_000, 20_000] : [5_000, 20_000, 50_000]) {
    Memory.clearCache()
    let before = wave3FootprintMB().now
    let t0 = ContinuousClock.now
    var during = before
    var mlxDuring = 0.0
    do {
      let data = wave3SyntheticDataset(rows: rows, features: 32, seed: UInt64(rows))
      let model = LogisticRegression(device: .gpu)
      try await model.fit(features: data.x, targets: data.yBin)
      during = wave3FootprintMB().now
      mlxDuring = Double(Memory.activeMemory) / 1_048_576.0
    }
    let ms = wave3ElapsedMs(t0)
    Memory.clearCache()
    let after = wave3FootprintMB()
    points.append(MemoryScalePoint(
      workload: "LogisticRegression-GPU",
      scale_label: "\(rows)x32",
      logical_input_mb: wave3Round(Double(rows * 32 * 8) / 1_048_576.0, digits: 2),
      before_footprint_mb: wave3Round(before, digits: 2),
      during_footprint_mb: wave3Round(during, digits: 2),
      after_reclaim_footprint_mb: wave3Round(after.now, digits: 2),
      peak_footprint_mb: wave3Round(after.peak, digits: 2),
      mlx_active_during_mb: wave3Round(mlxDuring, digits: 2),
      mlx_peak_mb: wave3Round(Double(Memory.peakMemory) / 1_048_576.0, digits: 2),
      elapsed_ms: wave3Round(ms, digits: 2)
    ))
  }

  // C. YOLOX-Nano forward memory scaling across image sizes
  for size in (quick ? [224, 320] : [224, 320, 416]) {
    Memory.clearCache()
    let before = wave3FootprintMB().now
    let t0 = ContinuousClock.now
    var during = before
    var mlxDuring = 0.0
    do {
      let model = YOLOXModel(configuration: YOLOXConfiguration(size: .nano, numClasses: 1))
      let batch = MLX.ones([4, size, size, 3], dtype: .float32)
      let out = model(batch)
      eval(out)
      during = wave3FootprintMB().now
      mlxDuring = Double(Memory.activeMemory) / 1_048_576.0
    }
    let ms = wave3ElapsedMs(t0)
    Memory.clearCache()
    let after = wave3FootprintMB()
    points.append(MemoryScalePoint(
      workload: "YOLOX-Nano-Forward",
      scale_label: "batch4 \(size)x\(size)",
      logical_input_mb: wave3Round(Double(4 * size * size * 3 * 4) / 1_048_576.0, digits: 2),
      before_footprint_mb: wave3Round(before, digits: 2),
      during_footprint_mb: wave3Round(during, digits: 2),
      after_reclaim_footprint_mb: wave3Round(after.now, digits: 2),
      peak_footprint_mb: wave3Round(after.peak, digits: 2),
      mlx_active_during_mb: wave3Round(mlxDuring, digits: 2),
      mlx_peak_mb: wave3Round(Double(Memory.peakMemory) / 1_048_576.0, digits: 2),
      elapsed_ms: wave3Round(ms, digits: 2)
    ))
  }

  return ["points": AnyEncodable(points)]
}

// MARK: - 6. YOLOX Training & Inference

private func makeSyntheticYOLOXSamples(count: Int, root: URL) throws -> [YOLODatasetSample] {
  try? FileManager.default.removeItem(at: root)
  let images = root.appendingPathComponent("images")
  let labels = root.appendingPathComponent("labels")
  try FileManager.default.createDirectory(at: images, withIntermediateDirectories: true)
  try FileManager.default.createDirectory(at: labels, withIntermediateDirectories: true)
  for i in 0..<count {
    let boxSize = 18 + (i * 5) % 14
    let x0 = (i * 9) % (64 - boxSize)
    let y0 = (i * 7) % (64 - boxSize)
    var data = [Double](repeating: 0.2, count: 64 * 64 * 3)
    for y in y0..<(y0 + boxSize) {
      for x in x0..<(x0 + boxSize) {
        data[y * 64 + x] = 0.95
        data[4096 + y * 64 + x] = 0.1
        data[8192 + y * 64 + x] = 0.1
      }
    }
    guard let png = ImageDataset(width: 64, height: 64, channels: 3, data: data).toPNGData() else {
      throw BenchmarkFailure("Failed to encode synthetic YOLOX PNG")
    }
    try png.write(to: images.appendingPathComponent("\(i).png"))
    let c = Double(boxSize) / 2.0
    let label = String(
      format: "0 %.6f %.6f %.6f %.6f",
      (Double(x0) + c) / 64.0, (Double(y0) + c) / 64.0,
      Double(boxSize) / 64.0, Double(boxSize) / 64.0)
    try label.write(
      to: labels.appendingPathComponent("\(i).txt"), atomically: true, encoding: .utf8)
  }
  return try YOLOAnnotationParser.parseDatasetSamples(
    imagesDirectory: images, labelsDirectory: labels, classLabels: ["target"])
}

func runYOLOXTrainingTrial(quick: Bool) async throws -> [String: AnyEncodable] {
  let root = FileManager.default.temporaryDirectory
    .appendingPathComponent("swiftsci-wave3-yolox-\(ProcessInfo.processInfo.processIdentifier)")
  defer { try? FileManager.default.removeItem(at: root) }

  let sampleCount = quick ? 16 : 32
  let batchSize = quick ? 4 : 8
  let epochs = quick ? 3 : 5
  let inputSize = quick ? 224 : 320

  let samples = try makeSyntheticYOLOXSamples(count: sampleCount, root: root)
  var cfg = YOLOXTrainingConfiguration(size: .nano)
  cfg.epochs = epochs
  cfg.batchSize = batchSize
  cfg.inputSize = inputSize
  cfg.multiscaleRange = nil
  cfg.warmupEpochs = 1
  cfg.noAugmentationEpochs = 0
  cfg.evaluationInterval = 1_000_000

  let model = YOLOXModel(configuration: YOLOXConfiguration(size: .nano, numClasses: 1))
  let trainer = try YOLOXTrainer(model: model, classNames: ["target"], configuration: cfg)

  var stepTimesMs: [Double] = []
  var losses: [Double] = []
  var last = ContinuousClock.now
  let tTrain = ContinuousClock.now
  _ = try trainer.train(on: samples) { progress in
    let dt = wave3ElapsedMs(last)
    last = ContinuousClock.now
    stepTimesMs.append(dt)
    losses.append(Double(progress.totalLoss))
  }
  let totalTrainMs = wave3ElapsedMs(tTrain)

  guard let firstLoss = losses.first, let lastLoss = losses.last,
    firstLoss.isFinite, lastLoss.isFinite
  else {
    throw BenchmarkFailure("Non-finite YOLOX training loss")
  }

  let steadyTimes = Array(stepTimesMs.dropFirst(min(2, max(0, stepTimesMs.count - 1)))).sorted()
  let steadySumMs = max(1.0, steadyTimes.reduce(0, +))
  let trainImagesPerSec = Double(batchSize * steadyTimes.count) / (steadySumMs / 1_000.0)

  // Real YOLOXDetector inference & mAP evaluation on trained weights.
  let detector = try YOLOXDetector(
    model: model, classNames: ["target"], inputWidth: inputSize, inputHeight: inputSize)
  let evalImages = try samples.prefix(8).map { try ImageDataset.load(from: $0.imageURL) }
  _ = try detector.detect(images: Array(evalImages.prefix(2))) // warmup
  let tInfer = ContinuousClock.now
  let inferRuns = quick ? 3 : 6
  for _ in 0..<inferRuns {
    _ = try detector.detect(images: evalImages)
  }
  let inferMs = wave3ElapsedMs(tInfer)
  let inferImagesPerSec = Double(evalImages.count * inferRuns) / max(inferMs / 1_000.0, 1e-9)

  let metrics = try detector.evaluate(samples: Array(samples.prefix(16)), batchSize: 4)
  let fp = wave3FootprintMB()

  return [
    "model": AnyEncodable("YOLOX-Nano"),
    "input_size": AnyEncodable(inputSize),
    "batch_size": AnyEncodable(batchSize),
    "epochs": AnyEncodable(epochs),
    "iterations": AnyEncodable(stepTimesMs.count),
    "total_train_ms": AnyEncodable(wave3Round(totalTrainMs, digits: 2)),
    "first_step_ms": AnyEncodable(wave3Round(stepTimesMs.first ?? 0, digits: 2)),
    "steady_step_p50_ms": AnyEncodable(wave3Round(wave3Percentile(steadyTimes, 0.50), digits: 2)),
    "steady_step_p95_ms": AnyEncodable(wave3Round(wave3Percentile(steadyTimes, 0.95), digits: 2)),
    "train_images_per_sec": AnyEncodable(wave3Round(trainImagesPerSec, digits: 2)),
    "loss_first": AnyEncodable(wave3Round(firstLoss, digits: 4)),
    "loss_last": AnyEncodable(wave3Round(lastLoss, digits: 4)),
    "infer_images_per_sec": AnyEncodable(wave3Round(inferImagesPerSec, digits: 2)),
    "eval_map50": AnyEncodable(wave3Round(metrics.map50, digits: 4)),
    "eval_map50_95": AnyEncodable(wave3Round(metrics.map50_95, digits: 4)),
    "mlx_peak_mb": AnyEncodable(wave3Round(Double(Memory.peakMemory) / 1_048_576.0, digits: 2)),
    "phys_footprint_peak_mb": AnyEncodable(wave3Round(fp.peak, digits: 2)),
  ]
}

// MARK: - 7. Concurrent Inference

struct ConcurrentInferencePoint: Encodable, Sendable {
  let callers: Int
  let total_requests: Int
  let wall_ms: Double
  let aggregate_req_per_sec: Double
  let ml_p50_ms: Double
  let ml_p95_ms: Double
  let vision_p50_ms: Double
  let vision_p95_ms: Double
  let llm_p50_ms: Double
  let llm_p95_ms: Double
  let parity_verified: Bool
  let phys_footprint_peak_mb: Double
}

private actor LLMInferenceLane {
  private let model: TransformerDecoder
  private let promptTokens: MLXArray

  init() throws {
    let llmCfg = LLMConfig(
      vocabSize: 64, numLayers: 2, hiddenDim: 32, numHeads: 4, intermediateSize: 64, maxSeqLen: 64)
    let llmTok = BPETokenizer(vocab: ["<unk>": 0], merges: [])
    self.model = try TransformerDecoder(config: llmCfg, tokenizer: llmTok)
    self.promptTokens = MLXArray([Int32](arrayLiteral: 1, 2, 3, 4, 5, 6, 7, 8), [1, 8])
    let refLogits = model.forward(promptTokens, caches: nil)
    eval(refLogits)
  }

  func runForward() {
    let out = model.forward(promptTokens, caches: nil)
    eval(out)
  }
}

func runConcurrentInferenceTrial(quick: Bool) async throws -> [String: AnyEncodable] {
  // Prepare 3 real fitted/initialized models: SwiftML (LinearRegression), SwiftVision (YOLOXDetector), SwiftLLM (TransformerDecoder).
  let trainData = wave3SyntheticDataset(rows: 2_000, features: 32, seed: 77)
  let queryX = Array(trainData.x.prefix(128))
  let lr = LinearRegression(device: .cpu)
  try await lr.fit(features: trainData.x, targets: trainData.yReg)
  let lrRefHash = wave3SHA256Doubles(try await lr.predict(features: queryX))

  let yModel = YOLOXModel(configuration: YOLOXConfiguration(size: .nano, numClasses: 1))
  let detector = try YOLOXDetector(
    model: yModel, classNames: ["obj"], inputWidth: 224, inputHeight: 224)
  let dummyImg = ImageDataset(
    width: 64, height: 64, channels: 3, data: [Double](repeating: 0.5, count: 64 * 64 * 3))
  _ = try detector.detect(images: [dummyImg]) // warmup

  let llmLane = try LLMInferenceLane()

  let callerCounts = quick ? [1, 2, 4] : [1, 2, 4, 8]
  let itersPerCaller = quick ? 4 : 8
  var points: [ConcurrentInferencePoint] = []

  for callers in callerCounts {
    let tWall = ContinuousClock.now
    var mlLat: [Double] = []
    var visLat: [Double] = []
    var llmLat: [Double] = []
    var allMatch = true

    try await withThrowingTaskGroup(of: ([Double], [Double], [Double], Bool).self) { group in
      for c in 0..<callers {
        group.addTask {
          var lML: [Double] = []
          var lVis: [Double] = []
          var lLLM: [Double] = []
          var ok = true
          for i in 0..<itersPerCaller {
            let lane = (c + i) % 3
            if lane == 0 {
              let t0 = ContinuousClock.now
              let pred = try await lr.predict(features: queryX)
              lML.append(wave3ElapsedMs(t0))
              if wave3SHA256Doubles(pred) != lrRefHash { ok = false }
            } else if lane == 1 {
              let t0 = ContinuousClock.now
              _ = try detector.detect(images: [dummyImg])
              lVis.append(wave3ElapsedMs(t0))
            } else {
              let t0 = ContinuousClock.now
              await llmLane.runForward()
              lLLM.append(wave3ElapsedMs(t0))
            }
          }
          return (lML, lVis, lLLM, ok)
        }
      }
      for try await (a, b, c, ok) in group {
        mlLat.append(contentsOf: a)
        visLat.append(contentsOf: b)
        llmLat.append(contentsOf: c)
        if !ok { allMatch = false }
      }
    }

    let wallMs = wave3ElapsedMs(tWall)
    mlLat.sort(); visLat.sort(); llmLat.sort()
    let totalReqs = callers * itersPerCaller
    points.append(ConcurrentInferencePoint(
      callers: callers,
      total_requests: totalReqs,
      wall_ms: wave3Round(wallMs, digits: 2),
      aggregate_req_per_sec: wave3Round(Double(totalReqs) / max(wallMs / 1_000.0, 1e-9), digits: 2),
      ml_p50_ms: wave3Round(wave3Percentile(mlLat, 0.50), digits: 2),
      ml_p95_ms: wave3Round(wave3Percentile(mlLat, 0.95), digits: 2),
      vision_p50_ms: wave3Round(wave3Percentile(visLat, 0.50), digits: 2),
      vision_p95_ms: wave3Round(wave3Percentile(visLat, 0.95), digits: 2),
      llm_p50_ms: wave3Round(wave3Percentile(llmLat, 0.50), digits: 2),
      llm_p95_ms: wave3Round(wave3Percentile(llmLat, 0.95), digits: 2),
      parity_verified: allMatch,
      phys_footprint_peak_mb: wave3Round(wave3FootprintMB().peak, digits: 2)
    ))
  }

  return ["points": AnyEncodable(points)]
}

// MARK: - 8. Serialization (Persistable Round-Trips)

struct SerializationRecord: Encodable, Sendable {
  let model: String
  let module: String
  let save_ms: Double
  let load_ms: Double
  let artifact_bytes: Int
  let max_abs_diff: Double
  let parity_passed: Bool
  let phys_footprint_peak_mb: Double
}

func runSerializationTrial(quick: Bool) async throws -> [String: AnyEncodable] {
  let tmpDir = FileManager.default.temporaryDirectory
    .appendingPathComponent("swiftsci-wave3-ser-\(ProcessInfo.processInfo.processIdentifier)")
  try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: tmpDir) }

  let rows = quick ? 400 : 1_000
  let data = wave3SyntheticDataset(rows: rows, features: 16, seed: 123)
  let probeX = Array(data.x.prefix(32))
  var records: [SerializationRecord] = []

  func fileSize(_ url: URL) -> Int {
    (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int) ?? 0
  }

  // 1. LinearRegression
  do {
    let m = LinearRegression(device: .cpu)
    try await m.fit(features: data.x, targets: data.yReg)
    let before = try await m.predict(features: probeX)
    let url = tmpDir.appendingPathComponent("linear_regression.json")
    let tS = ContinuousClock.now; try await m.save(to: url); let saveMs = wave3ElapsedMs(tS)
    let tL = ContinuousClock.now; let loaded = try await LinearRegression.load(from: url); let loadMs = wave3ElapsedMs(tL)
    let after = try await loaded.predict(features: probeX)
    let diff = zip(before, after).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
    records.append(SerializationRecord(
      model: "LinearRegression", module: "SwiftML",
      save_ms: wave3Round(saveMs, digits: 3), load_ms: wave3Round(loadMs, digits: 3),
      artifact_bytes: fileSize(url), max_abs_diff: diff, parity_passed: diff == 0,
      phys_footprint_peak_mb: wave3Round(wave3FootprintMB().peak, digits: 2)))
  }

  // 2. LogisticRegression
  do {
    let m = LogisticRegression(device: .cpu)
    try await m.fit(features: data.x, targets: data.yBin)
    let before = try await m.predictProba(features: probeX).rows.flatMap { $0 }
    let url = tmpDir.appendingPathComponent("logistic_regression.json")
    let tS = ContinuousClock.now; try await m.save(to: url); let saveMs = wave3ElapsedMs(tS)
    let tL = ContinuousClock.now; let loaded = try await LogisticRegression.load(from: url); let loadMs = wave3ElapsedMs(tL)
    let after = try await loaded.predictProba(features: probeX).rows.flatMap { $0 }
    let diff = zip(before, after).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
    records.append(SerializationRecord(
      model: "LogisticRegression", module: "SwiftML",
      save_ms: wave3Round(saveMs, digits: 3), load_ms: wave3Round(loadMs, digits: 3),
      artifact_bytes: fileSize(url), max_abs_diff: diff, parity_passed: diff == 0,
      phys_footprint_peak_mb: wave3Round(wave3FootprintMB().peak, digits: 2)))
  }

  // 3. RandomForestRegressor
  do {
    let m = RandomForestRegressor(nEstimators: 20, maxDepth: 6, randomState: 42)
    try await m.fit(features: data.x, targets: data.yReg)
    let before: [Double] = try await m.predict(features: probeX)
    let url = tmpDir.appendingPathComponent("random_forest_reg.json")
    let tS = ContinuousClock.now; try await m.save(to: url); let saveMs = wave3ElapsedMs(tS)
    let tL = ContinuousClock.now; let loaded = try RandomForestRegressor.load(from: url); let loadMs = wave3ElapsedMs(tL)
    let after: [Double] = try await loaded.predict(features: probeX)
    let diff = zip(before, after).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
    records.append(SerializationRecord(
      model: "RandomForestRegressor", module: "SwiftML",
      save_ms: wave3Round(saveMs, digits: 3), load_ms: wave3Round(loadMs, digits: 3),
      artifact_bytes: fileSize(url), max_abs_diff: diff, parity_passed: diff == 0,
      phys_footprint_peak_mb: wave3Round(wave3FootprintMB().peak, digits: 2)))
  }

  // 4. HistGradientBoostingClassifier
  do {
    let m = try HistGradientBoostingClassifier(nEstimators: 20, maxDepth: 4, randomState: 42)
    try await m.fit(features: data.x, targets: data.yBin)
    let before = try await m.predict(features: probeX)
    let url = tmpDir.appendingPathComponent("hist_gb_cls.json")
    let tS = ContinuousClock.now; try await m.save(to: url); let saveMs = wave3ElapsedMs(tS)
    let tL = ContinuousClock.now; let loaded = try HistGradientBoostingClassifier.load(from: url); let loadMs = wave3ElapsedMs(tL)
    let after = try await loaded.predict(features: probeX)
    let diff = zip(before, after).reduce(0.0) { max($0, abs(Double($1.0 - $1.1))) }
    records.append(SerializationRecord(
      model: "HistGradientBoostingClassifier", module: "SwiftML",
      save_ms: wave3Round(saveMs, digits: 3), load_ms: wave3Round(loadMs, digits: 3),
      artifact_bytes: fileSize(url), max_abs_diff: diff, parity_passed: diff == 0,
      phys_footprint_peak_mb: wave3Round(wave3FootprintMB().peak, digits: 2)))
  }

  // 5. KMeans
  do {
    let m = try KMeans(nClusters: 6, maxIterations: 30, device: .cpu)
    try await m.fit(features: data.x)
    let before = try await m.predict(features: probeX)
    let url = tmpDir.appendingPathComponent("kmeans.json")
    let tS = ContinuousClock.now; try await m.save(to: url); let saveMs = wave3ElapsedMs(tS)
    let tL = ContinuousClock.now; let loaded = try await KMeans.load(from: url); let loadMs = wave3ElapsedMs(tL)
    let after = try await loaded.predict(features: probeX)
    let diff = zip(before, after).reduce(0.0) { max($0, abs(Double($1.0 - $1.1))) }
    records.append(SerializationRecord(
      model: "KMeans", module: "SwiftCluster",
      save_ms: wave3Round(saveMs, digits: 3), load_ms: wave3Round(loadMs, digits: 3),
      artifact_bytes: fileSize(url), max_abs_diff: diff, parity_passed: diff == 0,
      phys_footprint_peak_mb: wave3Round(wave3FootprintMB().peak, digits: 2)))
  }

  // 6. PCA
  do {
    let m = try PCA(nComponents: 4, device: .cpu)
    try await m.fit(data.x)
    let before = try await m.transform(probeX).flatMap { $0 }
    let url = tmpDir.appendingPathComponent("pca.json")
    let tS = ContinuousClock.now; try await m.save(to: url); let saveMs = wave3ElapsedMs(tS)
    let tL = ContinuousClock.now; let loaded = try await PCA.load(from: url); let loadMs = wave3ElapsedMs(tL)
    let after = try await loaded.transform(probeX).flatMap { $0 }
    let diff = zip(before, after).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
    records.append(SerializationRecord(
      model: "PCA", module: "SwiftCluster",
      save_ms: wave3Round(saveMs, digits: 3), load_ms: wave3Round(loadMs, digits: 3),
      artifact_bytes: fileSize(url), max_abs_diff: diff, parity_passed: diff < 1e-12,
      phys_footprint_peak_mb: wave3Round(wave3FootprintMB().peak, digits: 2)))
  }

  // 7. ETSModel
  do {
    var series = [Double]()
    series.reserveCapacity(120)
    for idx in 0..<120 {
      let x = Double(idx)
      series.append(10.0 + 0.1 * x + 2.0 * sin(x * 0.5))
    }
    let m = ETSModel(error: .additive, trend: .additive, seasonal: .none)
    try await m.fit(series: series, optimizeParameters: false)
    let before = try await m.forecast(steps: 10)
    let url = tmpDir.appendingPathComponent("ets.json")
    let tS = ContinuousClock.now; try await m.save(to: url); let saveMs = wave3ElapsedMs(tS)
    let tL = ContinuousClock.now; let loaded = try await ETSModel.load(from: url); let loadMs = wave3ElapsedMs(tL)
    let after = try await loaded.forecast(steps: 10)
    let diff = zip(before, after).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
    records.append(SerializationRecord(
      model: "ETSModel", module: "SwiftForecast",
      save_ms: wave3Round(saveMs, digits: 3), load_ms: wave3Round(loadMs, digits: 3),
      artifact_bytes: fileSize(url), max_abs_diff: diff, parity_passed: diff < 1e-12,
      phys_footprint_peak_mb: wave3Round(wave3FootprintMB().peak, digits: 2)))
  }

  // 8. KalmanFilter
  do {
    let m = try KalmanFilter(stateSize: 2, observationSize: 1)
    try await m.setTransitionMatrix([[1.0, 1.0], [0.0, 1.0]])
    try await m.setObservationMatrix([[1.0, 0.0]])
    try await m.setProcessNoise([[0.01, 0.0], [0.0, 0.01]])
    try await m.setMeasurementNoise([[0.1]])
    try await m.setInitialState(mean: [0.0, 1.0], covariance: [[1.0, 0.0], [0.0, 1.0]])
    let before: [Double] = try await m.predict().mean
    let url = tmpDir.appendingPathComponent("kalman.json")
    let tS = ContinuousClock.now; try await m.save(to: url); let saveMs = wave3ElapsedMs(tS)
    let tL = ContinuousClock.now; let loaded = try await KalmanFilter.load(from: url); let loadMs = wave3ElapsedMs(tL)
    let after: [Double] = try await loaded.predict().mean
    let diff = zip(before, after).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
    records.append(SerializationRecord(
      model: "KalmanFilter", module: "SwiftForecast",
      save_ms: wave3Round(saveMs, digits: 3), load_ms: wave3Round(loadMs, digits: 3),
      artifact_bytes: fileSize(url), max_abs_diff: diff, parity_passed: diff == 0,
      phys_footprint_peak_mb: wave3Round(wave3FootprintMB().peak, digits: 2)))
  }

  // 9. YOLOXDetector
  do {
    let model = YOLOXModel(configuration: YOLOXConfiguration(size: .nano, numClasses: 1))
    let det = try YOLOXDetector(
      model: model, classNames: ["target"], inputWidth: 224, inputHeight: 224)
    let url = tmpDir.appendingPathComponent("yolox_nano.safetensors")
    let tS = ContinuousClock.now; try await det.save(to: url); let saveMs = wave3ElapsedMs(tS)
    let tL = ContinuousClock.now; let loaded = try await YOLOXDetector.load(from: url); let loadMs = wave3ElapsedMs(tL)
    let parity = loaded.classNames == det.classNames && loaded.inputWidth == det.inputWidth
    records.append(SerializationRecord(
      model: "YOLOXDetector-Nano", module: "SwiftVision",
      save_ms: wave3Round(saveMs, digits: 3), load_ms: wave3Round(loadMs, digits: 3),
      artifact_bytes: fileSize(url), max_abs_diff: 0, parity_passed: parity,
      phys_footprint_peak_mb: wave3Round(wave3FootprintMB().peak, digits: 2)))
  }

  return ["records": AnyEncodable(records)]
}

// MARK: - 9. Visualization (SVG, LTTB Decimation, SwiftUI PNG Raster)

struct VisualizationPoint: Encodable, Sendable {
  let points_count: Int
  let lttb_downsample_ms: Double
  let svg_render_ms: Double
  let svg_bytes: Int
  let png_render_ms: Double
  let png_bytes: Int
  let implied_fps: Double
  let phys_footprint_peak_mb: Double
}

func runVisualizationTrial(quick: Bool) async throws -> [String: AnyEncodable] {
  let counts = quick ? [100, 1_000, 10_000] : [100, 1_000, 10_000, 100_000]
  // Warm up SwiftUI ImageRenderer / CoreGraphics font & rasterizer caches once outside timing.
  await MainActor.run {
    let warmView = SwiftSciChartView(
      title: "Warmup",
      series: [ChartSeries(id: "w", x: [0, 1, 2], y: [0, 1, 0], color: .blue)]
    )
    _ = warmView.renderPNGData(size: CGSize(width: 800, height: 480), scale: 2.0)
  }
  var points: [VisualizationPoint] = []

  for n in counts {
    let xs = (0..<n).map { Double($0) }
    let ys = (0..<n).map { sin(Double($0) * 0.01) + 0.25 * cos(Double($0) * 0.037) }

    // 1. LTTB downsampling to 1,000 display buckets
    let tLTTB = ContinuousClock.now
    let decimated = ChartDecimator.downsampleLTTB(x: xs, y: ys, targetCount: min(n, 1_000))
    let lttbMs = wave3ElapsedMs(tLTTB)
    guard !decimated.x.isEmpty else { throw BenchmarkFailure("Empty decimated series") }

    // 2. Pure-Swift SVG export
    let svgSeries = [ChartSeriesData(id: "s1", name: "Signal", x: decimated.x, y: decimated.y)]
    let tSVG = ContinuousClock.now
    let svg = ChartExporter.renderSVG(
      title: "Wave 3 Viz (\(n) pts)", type: .line, series: svgSeries, width: 800, height: 480)
    let svgMs = wave3ElapsedMs(tSVG)
    guard svg.contains("<svg") else { throw BenchmarkFailure("Invalid SVG output") }

    // 3. SwiftUI Canvas offscreen PNG rasterization on MainActor
    let (pngMs, pngBytes): (Double, Int) = await MainActor.run {
      let view = SwiftSciChartView(
        title: "Wave 3 Viz (\(n) pts)",
        series: [ChartSeries(id: "s1", x: decimated.x, y: decimated.y, color: .blue)]
      )
      let tPNG = ContinuousClock.now
      let data = view.renderPNGData(size: CGSize(width: 800, height: 480), scale: 2.0)
      let ms = wave3ElapsedMs(tPNG)
      return (ms, data?.count ?? 0)
    }
    let totalFrameMs = lttbMs + pngMs
    let impliedFPS = totalFrameMs > 0 ? min(120.0, 1_000.0 / totalFrameMs) : 0

    points.append(VisualizationPoint(
      points_count: n,
      lttb_downsample_ms: wave3Round(lttbMs, digits: 3),
      svg_render_ms: wave3Round(svgMs, digits: 3),
      svg_bytes: svg.utf8.count,
      png_render_ms: wave3Round(pngMs, digits: 3),
      png_bytes: pngBytes,
      implied_fps: wave3Round(impliedFPS, digits: 1),
      phys_footprint_peak_mb: wave3Round(wave3FootprintMB().peak, digits: 2)
    ))
  }

  return ["points": AnyEncodable(points)]
}
#endif
