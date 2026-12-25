// Wave 3 benchmark trial infrastructure (SwiftSci 4.0.0 baseline).
// Runs real SwiftSci 4.0 APIs and records wall-clock latency, throughput, thermal state,
// task_vm_info physical footprint, ru_maxrss, and MLX unified memory counters.
#if canImport(MLX) && os(macOS)
import CryptoKit
import Darwin
import Foundation
import MLX
import SwiftSciBenchmarkSupport

struct Wave3TrialRequest: Decodable, Sendable {
  let trial: String
  let quick: Bool?
}

struct Wave3MemorySnapshot: Encodable, Sendable {
  let phys_footprint_mb: Double
  let phys_footprint_peak_mb: Double
  let ru_maxrss_mb: Double
  let mlx_active_mb: Double
  let mlx_cache_mb: Double
  let mlx_peak_mb: Double
  let thermal_state: String
  let low_power_mode: Bool
}

struct Wave3TrialResponse: Encodable, Sendable {
  let schema_version: Int
  let trial: String
  let status: String
  let elapsed_seconds: Double
  let memory_before: Wave3MemorySnapshot
  let memory_after: Wave3MemorySnapshot
  let metrics: [String: AnyEncodable]
  let error: String?
}

struct AnyEncodable: Encodable, Sendable {
  private let _encode: @Sendable (any Encoder) throws -> Void

  init<T: Encodable & Sendable>(_ value: T) {
    self._encode = { encoder in
      try value.encode(to: encoder)
    }
  }

  func encode(to encoder: any Encoder) throws {
    try _encode(encoder)
  }
}

func wave3FootprintMB() -> (now: Double, peak: Double) {
  var info = task_vm_info_data_t()
  var count = mach_msg_type_number_t(
    MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
  let kr = withUnsafeMutablePointer(to: &info) {
    $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
      task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
    }
  }
  guard kr == KERN_SUCCESS else { return (-1, -1) }
  return (
    Double(info.phys_footprint) / 1_048_576.0,
    Double(info.ledger_phys_footprint_peak) / 1_048_576.0
  )
}

func wave3MaxRSSMB() -> Double {
  var usage = rusage()
  getrusage(RUSAGE_SELF, &usage)
  return Double(usage.ru_maxrss) / 1_048_576.0
}

func wave3ThermalState() -> String {
  switch ProcessInfo.processInfo.thermalState {
  case .nominal: return "nominal"
  case .fair: return "fair"
  case .serious: return "serious"
  case .critical: return "critical"
  @unknown default: return "unknown"
  }
}

func wave3MemorySnapshot() -> Wave3MemorySnapshot {
  let fp = wave3FootprintMB()
  return Wave3MemorySnapshot(
    phys_footprint_mb: (fp.now * 100).rounded() / 100,
    phys_footprint_peak_mb: (fp.peak * 100).rounded() / 100,
    ru_maxrss_mb: (wave3MaxRSSMB() * 100).rounded() / 100,
    mlx_active_mb: (Double(Memory.activeMemory) / 1_048_576.0 * 100).rounded() / 100,
    mlx_cache_mb: (Double(Memory.cacheMemory) / 1_048_576.0 * 100).rounded() / 100,
    mlx_peak_mb: (Double(Memory.peakMemory) / 1_048_576.0 * 100).rounded() / 100,
    thermal_state: wave3ThermalState(),
    low_power_mode: ProcessInfo.processInfo.isLowPowerModeEnabled
  )
}

func wave3ElapsedMs(_ start: ContinuousClock.Instant) -> Double {
  let c = start.duration(to: .now).components
  return Double(c.seconds) * 1_000.0 + Double(c.attoseconds) / 1e15
}

func wave3Percentile(_ sortedValues: [Double], _ p: Double) -> Double {
  guard !sortedValues.isEmpty else { return 0 }
  let clamped = max(0, min(1, p))
  let idx = Int(Double(sortedValues.count - 1) * clamped)
  return sortedValues[idx]
}

func wave3Round(_ value: Double, digits: Int = 3) -> Double {
  let scale = pow(10.0, Double(digits))
  return (value * scale).rounded() / scale
}

func wave3SHA256Doubles(_ values: [Double]) -> String {
  values.withUnsafeBytes {
    SHA256.hash(data: Data($0)).map { String(format: "%02x", $0) }.joined()
  }
}

struct Wave3LCG {
  var state: UInt64
  init(seed: UInt64) {
    self.state = seed &* 2654435761 &+ 1
  }
  mutating func nextUniform() -> Double {
    state = state &* 6364136223846793005 &+ 1442695040888963407
    return Double(state >> 11) / Double(1 << 53) * 2.0 - 1.0
  }
}

func wave3SyntheticDataset(rows: Int, features: Int, seed: UInt64 = 42) -> (
  x: [[Double]], yReg: [Double], yBin: [Double]
) {
  var rng = Wave3LCG(seed: seed)
  let weights = (0..<features).map { _ in rng.nextUniform() }
  var x = [[Double]]()
  var yReg = [Double]()
  var yBin = [Double]()
  x.reserveCapacity(rows)
  yReg.reserveCapacity(rows)
  yBin.reserveCapacity(rows)
  for _ in 0..<rows {
    var row = [Double]()
    row.reserveCapacity(features)
    var dot = 0.25
    for j in 0..<features {
      let v = rng.nextUniform()
      row.append(v)
      dot += v * weights[j]
    }
    let noise = 0.05 * rng.nextUniform()
    x.append(row)
    yReg.append(dot + noise)
    yBin.append(dot + noise > 0.25 ? 1.0 : 0.0)
  }
  return (x, yReg, yBin)
}

func runWave3Trial(requestURL: URL, responseURL: URL) async -> Int32 {
  let started = ContinuousClock.now
  let memBefore = wave3MemorySnapshot()
  var trialName = "unknown"
  do {
    let req = try JSONDecoder().decode(Wave3TrialRequest.self, from: Data(contentsOf: requestURL))
    trialName = req.trial
    let quick = req.quick ?? false
    let metrics: [String: AnyEncodable]
    switch req.trial {
    case "worker-scaling":
      metrics = try await runWorkerScalingTrial(quick: quick)
    case "cpu-gpu-crossover":
      metrics = try await runCPUGPUCrossoverTrial(quick: quick)
    case "dataframe-scaling":
      metrics = try await runDataFrameScalingTrial(quick: quick)
    case "kv-cache-stress":
      metrics = try await runKVCacheStressTrial(quick: quick)
    case "memory-scaling":
      metrics = try await runMemoryScalingTrial(quick: quick)
    case "yolox-training":
      metrics = try await runYOLOXTrainingTrial(quick: quick)
    case "concurrent-inference":
      metrics = try await runConcurrentInferenceTrial(quick: quick)
    case "serialization":
      metrics = try await runSerializationTrial(quick: quick)
    case "visualization":
      metrics = try await runVisualizationTrial(quick: quick)
    default:
      throw BenchmarkFailure("Unsupported Wave 3 trial: \(req.trial)")
    }
    let elapsedSec = wave3ElapsedMs(started) / 1_000.0
    let memAfter = wave3MemorySnapshot()
    let resp = Wave3TrialResponse(
      schema_version: 1,
      trial: trialName,
      status: "passed",
      elapsed_seconds: wave3Round(elapsedSec, digits: 3),
      memory_before: memBefore,
      memory_after: memAfter,
      metrics: metrics,
      error: nil
    )
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try encoder.encode(resp).write(to: responseURL, options: .atomic)
    return 0
  } catch {
    let elapsedSec = wave3ElapsedMs(started) / 1_000.0
    let memAfter = wave3MemorySnapshot()
    let resp = Wave3TrialResponse(
      schema_version: 1,
      trial: trialName,
      status: "failed",
      elapsed_seconds: wave3Round(elapsedSec, digits: 3),
      memory_before: memBefore,
      memory_after: memAfter,
      metrics: [:],
      error: String(describing: error)
    )
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try? encoder.encode(resp).write(to: responseURL, options: .atomic)
    fputs("Wave 3 trial '\(trialName)' failed: \(error)\n", stderr)
    return 1
  }
}
#endif
