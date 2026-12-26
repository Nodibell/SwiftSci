// Wave 3 Scaling & Hardware Routing Workloads:
// 1. worker-scaling: 1, 2, 4, 6, 8, 10, 12 concurrent Swift TaskGroup workers
// 2. cpu-gpu-crossover: CPU vs GPU fit time, numerical parity, memory, and HardwareRouter validation
// 3. dataframe-scaling: 10K -> 10M rows across DataFrame ops, CSV, and Parquet
#if canImport(MLX) && os(macOS)
import Foundation
import MLX
import SwiftCluster
import SwiftDataFrame
import SwiftML
import SwiftPreprocessing
import SwiftSciBenchmarkSupport
import SwiftStats

// MARK: - 1. Worker Scaling

struct WorkerScalingPoint: Encodable, Sendable {
  let workers: Int
  let tasks_total: Int
  let rows_per_task: Int
  let wall_ms: Double
  let ops_per_sec: Double
  let rows_per_sec: Double
  let speedup_vs_1: Double
  let scaling_efficiency: Double
  let task_p50_ms: Double
  let task_p95_ms: Double
  let task_p99_ms: Double
  let hash_verified: Bool
  let phys_footprint_peak_mb: Double
}

func runWorkerScalingTrial(quick: Bool) async throws -> [String: AnyEncodable] {
  let workerCounts = quick ? [1, 2, 4, 8] : [1, 2, 4, 6, 8, 10, 12]
  let rowsPerTask = quick ? 20_000 : 50_000
  let tasksPerWorker = quick ? 2 : 4

  // Build deterministic immutable template columns once outside timing.
  let ids = (0..<rowsPerTask).map { Int64($0) }
  let groups = (0..<rowsPerTask).map { Int64($0 % 64) }
  let xs = (0..<rowsPerTask).map { Double(($0 * 17) % 1000 - 500) / 10.0 }
  let ys = (0..<rowsPerTask).map { Double(($0 * 31) % 1000 - 250) / 10.0 }
  let baseFrame = try DataFrame(columns: [
    TypedColumn<Int64>(name: "id", values: ids),
    TypedColumn<Int64>(name: "group", values: groups),
    TypedColumn<Double>(name: "x", values: xs),
    TypedColumn<Double>(name: "y", values: ys),
  ])

  func runUnit(_ frame: DataFrame) throws -> (Double, String) {
    let t0 = ContinuousClock.now
    let filtered = try frame.filter(column: "x", where: .greaterThan(0))
    let grouped = try filtered.groupBy("group").agg(["x": .sum, "y": .mean])
    let sorted = try grouped.sortBy("x_sum")
    let sums = try sorted.toTargetVector("x_sum")
    let meanVal = try Stats.mean(sums)
    let stdVal = try Stats.standardDeviation(sums, ddof: 1)
    let ms = wave3ElapsedMs(t0)
    let hash = wave3SHA256Doubles(sums + [meanVal, stdVal])
    return (ms, hash)
  }

  // Warmup + reference hash from single execution.
  let (_, expectedHash) = try runUnit(baseFrame)

  var points: [WorkerScalingPoint] = []
  var baselineSingleWorkerPerTaskMs: Double = 0

  for workers in workerCounts {
    let totalTasks = workers * tasksPerWorker
    let tWall = ContinuousClock.now
    var taskDurations: [Double] = []
    var allHashesMatch = true

    try await withThrowingTaskGroup(of: [(Double, Bool)].self) { group in
      for _ in 0..<workers {
        let localFrame = baseFrame
        group.addTask {
          var results: [(Double, Bool)] = []
          results.reserveCapacity(tasksPerWorker)
          for _ in 0..<tasksPerWorker {
            let (ms, h) = try runUnit(localFrame)
            results.append((ms, h == expectedHash))
          }
          return results
        }
      }
      for try await workerResults in group {
        for (ms, matched) in workerResults {
          taskDurations.append(ms)
          if !matched { allHashesMatch = false }
        }
      }
    }

    let wallMs = wave3ElapsedMs(tWall)
    let opsPerSec = Double(totalTasks) / max(wallMs / 1_000.0, 1e-9)
    let rowsPerSec = Double(totalTasks * rowsPerTask) / max(wallMs / 1_000.0, 1e-9)
    if workers == 1 {
      baselineSingleWorkerPerTaskMs = wallMs / Double(totalTasks)
    }
    let idealWallMs = baselineSingleWorkerPerTaskMs * Double(totalTasks) / Double(workers)
    let speedup = (baselineSingleWorkerPerTaskMs * Double(totalTasks)) / max(wallMs, 1e-9)
    let efficiency = idealWallMs / max(wallMs, 1e-9)
    taskDurations.sort()

    points.append(WorkerScalingPoint(
      workers: workers,
      tasks_total: totalTasks,
      rows_per_task: rowsPerTask,
      wall_ms: wave3Round(wallMs, digits: 2),
      ops_per_sec: wave3Round(opsPerSec, digits: 2),
      rows_per_sec: wave3Round(rowsPerSec, digits: 0),
      speedup_vs_1: wave3Round(speedup, digits: 3),
      scaling_efficiency: wave3Round(efficiency, digits: 3),
      task_p50_ms: wave3Round(wave3Percentile(taskDurations, 0.50), digits: 2),
      task_p95_ms: wave3Round(wave3Percentile(taskDurations, 0.95), digits: 2),
      task_p99_ms: wave3Round(wave3Percentile(taskDurations, 0.99), digits: 2),
      hash_verified: allHashesMatch,
      phys_footprint_peak_mb: wave3Round(wave3FootprintMB().peak, digits: 2)
    ))
  }

  return [
    "cpu_active_processor_count": AnyEncodable(ProcessInfo.processInfo.activeProcessorCount),
    "points": AnyEncodable(points),
  ]
}

// MARK: - 2. CPU / GPU Crossover (HardwareRouter Threshold Validation)

struct CrossoverPoint: Encodable, Sendable {
  let model: String
  let rows: Int
  let features: Int
  let cells: Int
  let router_auto_device: String
  let cpu_ms: Double
  let gpu_ms: Double
  let gpu_speedup: Double
  let max_abs_diff: Double
  let mlx_peak_mb: Double
  let phys_footprint_peak_mb: Double
}

func runCPUGPUCrossoverTrial(quick: Bool) async throws -> [String: AnyEncodable] {
  let models = ["LinearRegression", "LogisticRegression", "LinearSVC", "KMeans", "PCA"]
  let configs: [(rows: Int, features: Int)] = quick
    ? [(500, 32), (5_000, 32), (20_000, 32)]
    : [(500, 32), (2_000, 32), (5_000, 32), (20_000, 32), (50_000, 32), (5_000, 128)]

  // Warmup Metal & CPU kernels once.
  let warm = wave3SyntheticDataset(rows: 256, features: 32, seed: 1)
  for dev in [ExecutionDevice.cpu, .gpu] {
    try await LinearRegression(device: dev).fit(features: warm.x, targets: warm.yReg)
    try await LogisticRegression(device: dev).fit(features: warm.x, targets: warm.yBin)
    try await LinearSVC(C: 1.0, device: dev).fit(features: warm.x, targets: warm.yBin)
    try await KMeans(nClusters: 8, maxIterations: 30, device: dev).fit(features: warm.x)
    try await PCA(nComponents: 8, device: dev).fit(warm.x)
  }

  var points: [CrossoverPoint] = []
  for cfg in configs {
    let data = wave3SyntheticDataset(rows: cfg.rows, features: cfg.features, seed: UInt64(cfg.rows + cfg.features))
    let probeX = Array(data.x.prefix(min(64, cfg.rows)))

    for model in models {
      let autoDev = await HardwareRouter.shared.resolveDevice(
        for: model, sampleCount: cfg.rows, featureCount: cfg.features, requestedDevice: .auto)

      let repeats = cfg.rows <= 5_000 ? 3 : 1
      var cpuTimes: [Double] = []
      var gpuTimes: [Double] = []
      var cpuOut: [Double] = []
      var gpuOut: [Double] = []

      for dev in [ExecutionDevice.cpu, .gpu] {
        for r in 0..<repeats {
          let t0 = ContinuousClock.now
          let out: [Double]
          switch model {
          case "LinearRegression":
            let m = LinearRegression(device: dev)
            try await m.fit(features: data.x, targets: data.yReg)
            out = r == 0 ? try await m.predict(features: probeX) : []
          case "LogisticRegression":
            let m = LogisticRegression(device: dev)
            try await m.fit(features: data.x, targets: data.yBin)
            if r == 0 {
              let preds = try await m.predictProba(features: probeX)
              out = preds.rows.flatMap { $0 }
            } else {
              out = []
            }
          case "LinearSVC":
            let m = LinearSVC(C: 1.0, device: dev)
            try await m.fit(features: data.x, targets: data.yBin)
            if r == 0 {
              let preds: [Int] = try await m.predict(features: probeX)
              out = preds.map(Double.init)
            } else {
              out = []
            }
          case "KMeans":
            let m = try KMeans(nClusters: 8, maxIterations: 40, device: dev)
            try await m.fit(features: data.x)
            if r == 0 {
              let labels = try await m.predict(features: probeX)
              out = labels.map(Double.init)
            } else {
              out = []
            }
          case "PCA":
            let m = try PCA(nComponents: 8, device: dev)
            try await m.fit(data.x)
            if r == 0 {
              let transformed = try await m.transform(probeX)
              // Sign-invariant comparison via absolute projection magnitude.
              out = transformed.flatMap { $0.map(abs) }
            } else {
              out = []
            }
          default:
            throw BenchmarkFailure("Unknown crossover model \(model)")
          }
          let ms = wave3ElapsedMs(t0)
          if dev == .cpu {
            cpuTimes.append(ms)
            if r == 0 { cpuOut = out }
          } else {
            gpuTimes.append(ms)
            if r == 0 { gpuOut = out }
          }
        }
      }

      cpuTimes.sort()
      gpuTimes.sort()
      let cpuMed = cpuTimes[cpuTimes.count / 2]
      let gpuMed = gpuTimes[gpuTimes.count / 2]
      let maxDiff = zip(cpuOut, gpuOut).reduce(0.0) { max($0, abs($1.0 - $1.1)) }

      points.append(CrossoverPoint(
        model: model,
        rows: cfg.rows,
        features: cfg.features,
        cells: cfg.rows * cfg.features,
        router_auto_device: "\(autoDev)",
        cpu_ms: wave3Round(cpuMed, digits: 2),
        gpu_ms: wave3Round(gpuMed, digits: 2),
        gpu_speedup: wave3Round(cpuMed / max(gpuMed, 0.001), digits: 3),
        max_abs_diff: wave3Round(maxDiff, digits: 6),
        mlx_peak_mb: wave3Round(Double(Memory.peakMemory) / 1_048_576.0, digits: 2),
        phys_footprint_peak_mb: wave3Round(wave3FootprintMB().peak, digits: 2)
      ))
    }
  }

  let t = HardwareRouter.Thresholds.current
  return [
    "router_thresholds_macos": AnyEncodable([
      "linearModels": t.linearModels ?? -1,
      "linearSVC": t.linearSVC ?? -1,
      "kMeans": t.kMeans ?? -1,
      "pca": t.pca ?? -1,
    ]),
    "points": AnyEncodable(points),
  ]
}

// MARK: - 3. DataFrame Scaling (10K -> 10M rows)

struct DataFrameScalePoint: Encodable, Sendable {
  let rows: Int
  let build_ms: Double
  let filter_ms: Double
  let filter_rows_per_sec: Double
  let group_ms: Double
  let group_rows_per_sec: Double
  let sort_ms: Double
  let sort_rows_per_sec: Double
  let join_ms: Double
  let parquet_write_ms: Double
  let parquet_read_ms: Double
  let parquet_bytes: Int
  let csv_write_ms: Double
  let csv_read_ms: Double
  let phys_footprint_mb: Double
  let phys_footprint_peak_mb: Double
}

func runDataFrameScalingTrial(quick: Bool) async throws -> [String: AnyEncodable] {
  let rowCounts = quick ? [10_000, 100_000] : [10_000, 100_000, 1_000_000, 10_000_000]
  let tmpDir = FileManager.default.temporaryDirectory
    .appendingPathComponent("swiftsci-wave3-df-\(ProcessInfo.processInfo.processIdentifier)")
  try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: tmpDir) }

  var points: [DataFrameScalePoint] = []
  for rows in rowCounts {
    let tBuild = ContinuousClock.now
    var ids = [Int64](); ids.reserveCapacity(rows)
    var groups = [Int64](); groups.reserveCapacity(rows)
    var xs = [Double](); xs.reserveCapacity(rows)
    var ys = [Double](); ys.reserveCapacity(rows)
    for i in 0..<rows {
      ids.append(Int64(i))
      groups.append(Int64(i % 100))
      xs.append(Double((i &* 17) % 1000 - 500) / 4.0)
      ys.append(Double((i &* 31) % 1000 - 250) / 4.0)
    }
    let df = try DataFrame(columns: [
      TypedColumn<Int64>(name: "id", values: ids),
      TypedColumn<Int64>(name: "group", values: groups),
      TypedColumn<Double>(name: "x", values: xs),
      TypedColumn<Double>(name: "y", values: ys),
    ])
    let buildMs = wave3ElapsedMs(tBuild)

    let tFilter = ContinuousClock.now
    let filtered = try df.filter(column: "x", where: .greaterThan(0))
    let filterMs = wave3ElapsedMs(tFilter)
    guard filtered.shape.rows > 0 else { throw BenchmarkFailure("Empty filter result") }

    let tGroup = ContinuousClock.now
    let grouped = try df.groupBy("group").agg(["x": .sum, "y": .mean])
    let groupMs = wave3ElapsedMs(tGroup)
    guard grouped.shape.rows == 100 else { throw BenchmarkFailure("Unexpected group count \(grouped.shape.rows)") }

    let tSort = ContinuousClock.now
    let sorted = try df.sortBy("x")
    let sortMs = wave3ElapsedMs(tSort)
    guard sorted.shape.rows == rows else { throw BenchmarkFailure("Sort row count mismatch") }

    // Join against a 100-row dimension table on `group` (realistic fact-to-dim inner join up to 10M rows).
    let dim = try DataFrame(columns: [
      TypedColumn<Int64>(name: "group", values: (0..<100).map(Int64.init)),
      TypedColumn<Double>(name: "weight", values: (0..<100).map { Double($0) * 0.25 }),
    ])
    let tJoin = ContinuousClock.now
    let joined = try df.joinSIMD(dim, on: "group", how: .inner)
    let joinMs = wave3ElapsedMs(tJoin)
    guard joined.shape.rows == rows else { throw BenchmarkFailure("Join row count mismatch") }

    // Parquet & CSV I/O (up to 1M rows; at 10M rows measure Parquet/CSV on a 1M-row slice or full Parquet).
    var pqWriteMs = 0.0
    var pqReadMs = 0.0
    var pqBytes = 0
    var csvWriteMs = 0.0
    var csvReadMs = 0.0

    let pqURL = tmpDir.appendingPathComponent("scale-\(rows).parquet")
    let tPqW = ContinuousClock.now
    try await ParquetWriter.write(dataFrame: df, to: pqURL)
    pqWriteMs = wave3ElapsedMs(tPqW)
    pqBytes = (try? FileManager.default.attributesOfItem(atPath: pqURL.path)[.size] as? Int) ?? 0

    let tPqR = ContinuousClock.now
    let pqBack = try await ParquetReader.read(url: pqURL)
    pqReadMs = wave3ElapsedMs(tPqR)
    guard pqBack.shape.rows == rows else { throw BenchmarkFailure("Parquet round-trip row mismatch") }
    try? FileManager.default.removeItem(at: pqURL)

    if rows <= 1_000_000 {
      let csvURL = tmpDir.appendingPathComponent("scale-\(rows).csv")
      let tCsvW = ContinuousClock.now
      try await df.writeCSV(to: csvURL)
      csvWriteMs = wave3ElapsedMs(tCsvW)

      let tCsvR = ContinuousClock.now
      let csvBack = try await DataFrame(csv: csvURL)
      csvReadMs = wave3ElapsedMs(tCsvR)
      guard csvBack.shape.rows == rows else { throw BenchmarkFailure("CSV round-trip row mismatch") }
      try? FileManager.default.removeItem(at: csvURL)
    }

    let fp = wave3FootprintMB()
    points.append(DataFrameScalePoint(
      rows: rows,
      build_ms: wave3Round(buildMs, digits: 2),
      filter_ms: wave3Round(filterMs, digits: 2),
      filter_rows_per_sec: wave3Round(Double(rows) / max(filterMs / 1_000.0, 1e-9), digits: 0),
      group_ms: wave3Round(groupMs, digits: 2),
      group_rows_per_sec: wave3Round(Double(rows) / max(groupMs / 1_000.0, 1e-9), digits: 0),
      sort_ms: wave3Round(sortMs, digits: 2),
      sort_rows_per_sec: wave3Round(Double(rows) / max(sortMs / 1_000.0, 1e-9), digits: 0),
      join_ms: wave3Round(joinMs, digits: 2),
      parquet_write_ms: wave3Round(pqWriteMs, digits: 2),
      parquet_read_ms: wave3Round(pqReadMs, digits: 2),
      parquet_bytes: pqBytes,
      csv_write_ms: wave3Round(csvWriteMs, digits: 2),
      csv_read_ms: wave3Round(csvReadMs, digits: 2),
      phys_footprint_mb: wave3Round(fp.now, digits: 2),
      phys_footprint_peak_mb: wave3Round(fp.peak, digits: 2)
    ))
  }

  return ["points": AnyEncodable(points)]
}
#endif
