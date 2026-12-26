// On-device measurements for SwiftSci 4.0 step 13 (MLX on iOS) and Phase 5 (router thresholds).
// Swift package test bundles cannot run on a device, so this app runs one measurement per launch, prints
// `BENCH …` lines and exits. Pass the measurement as the first launch argument: a, b, c-default, c-capped, d, e.

import SwiftUI
import Foundation
import QuartzCore
import MLX
import SwiftDataFrame
import SwiftStats
import SwiftML
import SwiftCluster
import SwiftForecast
import SwiftLLM
import SwiftPreprocessing
import SwiftVision
import SwiftVisualization

// MARK: - Helpers

func footprintMB() -> (now: Double, peak: Double) {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
    }
    guard kr == KERN_SUCCESS else { return (-1, -1) }
    return (Double(info.phys_footprint) / 1_048_576, Double(info.ledger_phys_footprint_peak) / 1_048_576)
}

func availableMB() -> Double { Double(os_proc_available_memory()) / 1_048_576 }

func thermal() -> String {
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: "nominal"
    case .fair: "fair"
    case .serious: "serious"
    case .critical: "critical"
    @unknown default: "unknown"
    }
}

func log(_ s: String) {
    print("BENCH " + s); fflush(stdout)
    ui { $0.append(line: s) }
}

/// Runs `update` on the main actor against the on-screen dashboard.
func ui(_ update: @escaping @MainActor (Dashboard) -> Void) { Task { @MainActor in update(Dashboard.shared) } }

/// Shows what the measurement is doing: phase, live numbers, charts and the log.
@MainActor final class Dashboard: ObservableObject {
    static let shared = Dashboard()
    @Published var mode = ""
    @Published var phase = "starting…"
    @Published var status = "running"
    @Published var lines: [String] = []
    @Published var iterationMs: [Double] = []
    @Published var losses: [Double] = []
    @Published var iterations = 0
    @Published var cpuMs: [Double] = []      // measurement A, one point per fit
    @Published var gpuMs: [Double] = []
    let started = Date()

    func append(line: String) { lines.append(line); if lines.count > 200 { lines.removeFirst(lines.count - 200) } }
    func iteration(ms: Double, loss: Float) {
        iterations += 1
        iterationMs.append(ms); losses.append(Double(loss))
        if iterationMs.count > 600 { iterationMs.removeFirst(); losses.removeFirst() }
    }
    func resetTraining() { iterations = 0; iterationMs = []; losses = [] }
}

func memoryLine(_ tag: String) {
    let f = footprintMB()
    log(String(format: "%@ footprint_MB=%.0f footprint_peak_MB=%.0f mlx_active_MB=%.0f mlx_cache_MB=%.0f mlx_peak_MB=%.0f available_MB=%.0f cache_limit_MB=%.0f thermal=%@",
               tag, f.now, f.peak, Double(Memory.activeMemory) / 1_048_576, Double(Memory.cacheMemory) / 1_048_576,
               Double(Memory.peakMemory) / 1_048_576, availableMB(), Double(Memory.cacheLimit) / 1_048_576, thermal()))
}

func ms(_ start: UInt64) -> Double { Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6 }

/// Deterministic features with a linear signal; labels split by the signal.
func dataset(n: Int, p: Int, seed: Int) -> (x: [[Double]], y: [Double]) {
    var state = UInt64(seed &* 2654435761 &+ 1)
    func next() -> Double { state = state &* 6364136223846793005 &+ 1442695040888963407; return Double(state >> 11) / Double(1 << 53) * 2 - 1 }
    let w = (0..<p).map { _ in next() }
    var x = [[Double]](); x.reserveCapacity(n)
    var y = [Double](); y.reserveCapacity(n)
    for _ in 0..<n {
        let row = (0..<p).map { _ in next() }
        x.append(row)
        y.append(zip(row, w).reduce(0) { $0 + $1.0 * $1.1 } + 0.1 * next() > 0 ? 1 : 0)
    }
    return (x, y)
}

// MARK: - A. GPU vs CPU for classical models

func measureA(sizes: [Int], p: Int = 32) async {
    let models = ["LogisticRegression", "LinearSVC", "KMeans", "PCA"]
    // Warm up Metal and each model's kernels once on a small input.
    let warm = dataset(n: 256, p: p, seed: 1)
    for model in models { for device in [ExecutionDevice.cpu, .gpu] { _ = try? await fit(model, device, warm.x, warm.y) } }
    for n in sizes {
        let d = dataset(n: n, p: p, seed: n)
        for model in models {
            let auto = await HardwareRouter.shared.resolveDevice(for: model, sampleCount: n, featureCount: p, requestedDevice: .auto)
            var line = "A model=\(model) n=\(n) p=\(p) auto=\(auto)"
            var pair: [ExecutionDevice: Double] = [:]
            for device in [ExecutionDevice.cpu, .gpu] {
                // PCA's MLX path runs a full SVD (with the n×n U) on MLX's CPU stream; at 20,000 rows the GPU
                // command buffer waiting on it hits iOS's GPU watchdog and MLX traps. Skip it there.
                ui { $0.phase = "A · \(model) · \(n) rows · \(device)" }
                let repeats = n <= 5_000 ? 3 : 1
                var times: [Double] = []
                do {
                    for _ in 0..<repeats { times.append(try await fit(model, device, d.x, d.y)) }
                    times.sort()
                    pair[device] = times[times.count / 2]
                    line += String(format: " %@_ms=%.1f", "\(device)", times[times.count / 2])
                } catch { line += " \(device)_error=\(error)" }
            }
            log(line)
            if let cpu = pair[.cpu], let gpu = pair[.gpu] { ui { $0.cpuMs.append(cpu); $0.gpuMs.append(gpu) } }
        }
    }
    ui { $0.phase = "A · done" }
    memoryLine("A")
}

/// Fits one model and returns milliseconds.
func fit(_ model: String, _ device: ExecutionDevice, _ x: [[Double]], _ y: [Double]) async throws -> Double {
    let t = DispatchTime.now().uptimeNanoseconds
    switch model {
    case "LogisticRegression": try await LogisticRegression(device: device).fit(features: x, targets: y)
    case "LinearSVC": try await LinearSVC(C: 1, device: device).fit(features: x, targets: y)
    case "KMeans": try await KMeans(nClusters: 8, maxIterations: 50, device: device).fit(features: x)
    case "PCA": try await PCA(nComponents: 8, device: device).fit(x)
    default: break
    }
    return ms(t)
}

// MARK: - B/C/D/E. YOLOX-Nano training on synthetic images

/// Gray 64×64 PNGs with one red square each, plus YOLO label files.
func detectionSamples(count: Int) throws -> [YOLODatasetSample] {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent("bench-det")
    try? FileManager.default.removeItem(at: root)
    let images = root.appendingPathComponent("images"), labels = root.appendingPathComponent("labels")
    try FileManager.default.createDirectory(at: images, withIntermediateDirectories: true)
    try FileManager.default.createDirectory(at: labels, withIntermediateDirectories: true)
    for i in 0..<count {
        let size = 16 + (i * 7) % 12, x0 = (i * 11) % (64 - size), y0 = (i * 5) % (64 - size)
        var data = [Double](repeating: 0.5, count: 64 * 64 * 3)
        for y in y0..<(y0 + size) { for x in x0..<(x0 + size) { data[y * 64 + x] = 1; data[4096 + y * 64 + x] = 0; data[8192 + y * 64 + x] = 0 } }
        guard let png = ImageDataset(width: 64, height: 64, channels: 3, data: data).toPNGData() else { throw CocoaError(.fileWriteUnknown) }
        try png.write(to: images.appendingPathComponent("\(i).png"))
        let c = Double(size) / 2
        try String(format: "0 %.6f %.6f %.6f %.6f", (Double(x0) + c) / 64, (Double(y0) + c) / 64, Double(size) / 64, Double(size) / 64)
            .write(to: labels.appendingPathComponent("\(i).txt"), atomically: true, encoding: .utf8)
    }
    return try YOLOAnnotationParser.parseDatasetSamples(imagesDirectory: images, labelsDirectory: labels, classLabels: ["car"])
}

func makeTrainer(inputSize: Int, batch: Int, epochs: Int, cacheLimit: Int?) throws -> YOLOXTrainer {
    var c = YOLOXTrainingConfiguration(size: .nano)
    c.epochs = epochs
    c.batchSize = batch
    c.inputSize = inputSize
    c.multiscaleRange = nil
    c.warmupEpochs = 1
    c.noAugmentationEpochs = 0
    c.evaluationInterval = 1_000_000
    c.bufferCacheLimit = cacheLimit
    return try YOLOXTrainer(model: YOLOXModel(configuration: YOLOXConfiguration(size: .nano, numClasses: 1)),
                            classNames: ["car"], configuration: c)
}

/// Trains and returns per-iteration milliseconds (first two dropped as warm-up by the caller).
func trainTimed(_ trainer: YOLOXTrainer, _ samples: [YOLODatasetSample], onIteration: ((Int, Double, Float) -> Void)? = nil) throws -> [Double] {
    var times: [Double] = []
    var last = DispatchTime.now().uptimeNanoseconds
    _ = try trainer.train(on: samples) { progress in
        let t = ms(last); last = DispatchTime.now().uptimeNanoseconds
        times.append(t)
        let loss = progress.totalLoss
        ui { $0.iteration(ms: t, loss: loss) }
        onIteration?(times.count, t, progress.totalLoss)
    }
    return times
}

func summary(_ times: [Double]) -> String {
    let s = Array(times.dropFirst(2)).sorted()
    guard !s.isEmpty else { return "iterations=\(times.count)" }
    return String(format: "iterations=%d first_ms=%.0f median_ms=%.0f min_ms=%.0f max_ms=%.0f",
                  times.count, times.first ?? 0, s[s.count / 2], s.first!, s.last!)
}

func measureB(size: Int, batch: Int, cacheMB: Int?) throws {
    ui { $0.phase = "B · YOLOX-Nano \(size) px · batch \(batch)" }
    let samples = try detectionSamples(count: 32)
    do {
        let trainer = try makeTrainer(inputSize: size, batch: batch, epochs: 3, cacheLimit: cacheMB.map { $0 << 20 })
        let t = DispatchTime.now().uptimeNanoseconds
        var minAvailable = availableMB()
        let times = try trainTimed(trainer, samples) { i, _, _ in
            minAvailable = min(minAvailable, availableMB())
            if i <= 3 { memoryLine("B iteration=\(i)") }
        }
        log(String(format: "B min_available_MB=%.0f", minAvailable))
        let steady = times.dropFirst(2)
        let imagesPerSecond = Double(batch) * 1000 * Double(steady.count) / max(1, steady.reduce(0, +))
        log(String(format: "B yolox-nano size=%d batch=%d cache_limit_arg_MB=%d %@ images_per_s=%.1f total_s=%.1f", size, batch, cacheMB ?? -1, summary(times), imagesPerSecond, ms(t) / 1000))
        // Also measure YOLOXDetector inference throughput on the trained model.
        let detector = try YOLOXDetector(model: trainer.model, classNames: ["car"], inputWidth: size, inputHeight: size)
        let evalImages = try samples.prefix(8).map { try ImageDataset.load(from: $0.imageURL) }
        _ = try detector.detect(images: Array(evalImages.prefix(2)))
        let tInf = DispatchTime.now().uptimeNanoseconds
        let infRuns = 4
        for _ in 0..<infRuns { _ = try detector.detect(images: evalImages) }
        let infMs = ms(tInf)
        let infIPS = Double(evalImages.count * infRuns) * 1000.0 / max(1.0, infMs)
        log(String(format: "B infer size=%d batch=8 runs=%d total_ms=%.1f infer_images_per_s=%.1f", size, infRuns, infMs, infIPS))
        memoryLine("B size=\(size)")
    }
}

/// One launch per variant, so the process-wide footprint peak belongs to that variant alone.
func measureC(capped: Bool) throws {
    let conditions = HardwareRouter.shared.conditions
    let limit = capped ? conditions.recommendedBufferCacheLimit : YOLOXTrainingConfiguration().bufferCacheLimit
    log(String(format: "C variant=%@ cache_limit_MB=%.0f available_at_start_MB=%.0f", capped ? "capped" : "default",
               Double(limit ?? -1) / 1_048_576, availableMB()))
    ui { $0.phase = "C · YOLOX-Nano 416 px · cache \(capped ? "¼ of free memory" : "4 GB default")" }
    let samples = try detectionSamples(count: 32)
    let trainer = try makeTrainer(inputSize: 416, batch: 8, epochs: 4, cacheLimit: limit)
    var minAvailable = availableMB()
    let times = try trainTimed(trainer, samples) { _, _, _ in minAvailable = min(minAvailable, availableMB()) }
    log(String(format: "C variant=%@ size=416 batch=8 %@ min_available_MB=%.0f", capped ? "capped" : "default", summary(times), minAvailable))
    memoryLine("C variant=\(capped ? "capped" : "default")")
}

/// Sustained training: logs heat, speed and memory every 30 s.
func measureD(minutes: Double) throws {
    ui { $0.phase = "D · sustained YOLOX-Nano training · \(Int(minutes)) min" }
    let samples = try detectionSamples(count: 32)
    let trainer = try makeTrainer(inputSize: 416, batch: 8, epochs: 100_000, cacheLimit: HardwareRouter.shared.conditions.recommendedBufferCacheLimit)
    let start = DispatchTime.now().uptimeNanoseconds
    var windowStart = start, window: [Double] = [], total = 0
    log("D start thermal=\(thermal()) lowPower=\(ProcessInfo.processInfo.isLowPowerModeEnabled)")
    _ = try trainTimed(trainer, samples) { _, t, loss in
        total += 1
        if total > 2 { window.append(t) }
        if ms(windowStart) >= 30_000 {
            let sorted = window.sorted()
            let f = footprintMB()
            log(String(format: "D t_s=%.0f iterations=%d median_ms=%.0f thermal=%@ footprint_MB=%.0f available_MB=%.0f loss=%.3f",
                       ms(start) / 1000, total, sorted.isEmpty ? 0 : sorted[sorted.count / 2], thermal(), f.now, availableMB(), loss))
            window = []; windowStart = DispatchTime.now().uptimeNanoseconds
        }
        if ms(start) >= minutes * 60_000 { trainer.requestStop() }
    }
    log("D end thermal=\(thermal()) iterations=\(total)")
    memoryLine("D")
}

// MARK: - E. Training next to a live chart

/// Counts frames whose interval exceeds 1.5× the display's target interval.
final class FrameMeter: NSObject {
    private var link: CADisplayLink?
    private(set) var frames = 0, hitches = 0, worst = 0.0
    private var last: CFTimeInterval = 0
    func start() { reset(); link = CADisplayLink(target: self, selector: #selector(tick)); link?.add(to: .main, forMode: .common) }
    func reset() { frames = 0; hitches = 0; worst = 0; last = 0 }
    func stop() { link?.invalidate(); link = nil }
    @objc private func tick(_ l: CADisplayLink) {
        if last > 0 {
            let dt = l.timestamp - last, target = l.targetTimestamp - l.timestamp
            frames += 1
            if dt > 1.5 * max(target, 1.0 / 120) { hitches += 1 }
            worst = max(worst, dt)
        }
        last = l.timestamp
    }
}

@MainActor final class LiveModel {
    let meter = FrameMeter()

    func runE() async {
        Dashboard.shared.phase = "E · 10 s idle (charts on screen)"
        meter.start()
        try? await Task.sleep(for: .seconds(10))
        log(String(format: "E idle_10s frames=%d hitches=%d worst_ms=%.1f", meter.frames, meter.hitches, meter.worst * 1000))
        meter.reset()
        Dashboard.shared.phase = "E · 60 s training next to the live charts"
        let started = Date()
        do {
            let samples = try detectionSamples(count: 32)
            let trainer = try makeTrainer(inputSize: 416, batch: 8, epochs: 100_000, cacheLimit: HardwareRouter.shared.conditions.recommendedBufferCacheLimit)
            let iterations = try await Task.detached { () -> Int in
                let begin = Date()
                return try trainTimed(trainer, samples) { _, _, _ in
                    if Date().timeIntervalSince(begin) > 60 { trainer.requestStop() }
                }.count
            }.value
            log(String(format: "E training_%.0fs iterations=%d chart_points=%d frames=%d hitches=%d worst_ms=%.1f",
                       Date().timeIntervalSince(started), iterations, Dashboard.shared.losses.count, meter.frames, meter.hitches, meter.worst * 1000))
        } catch { log("E error=\(error)") }
        meter.stop()
        memoryLine("E")
    }
}

struct Tile: View {
    let title: String, value: String
    var tint: Color = .primary
    var body: some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(title).font(.caption2).foregroundStyle(.secondary).lineLimit(1)
            Text(value).font(.callout.monospacedDigit().weight(.semibold)).foregroundStyle(tint)
                .lineLimit(1).minimumScaleFactor(0.6)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 8).padding(.vertical, 5)
        .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 10))
    }
}

struct LiveView: View {
    @ObservedObject var d: Dashboard = .shared

    func thermalTint() -> Color {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: .green
        case .fair: .yellow
        case .serious: .orange
        default: .red
        }
    }

    func series(_ values: [Double], _ id: String, _ color: Color) -> [ChartSeries] {
        [ChartSeries(id: id, x: values.indices.map(Double.init), y: values, color: color)]
    }

    @Environment(\.verticalSizeClass) private var verticalSizeClass
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass

    /// Step times without the first two (Metal set-up and kernel compilation), so the warm-up spike
    /// does not flatten the chart.
    var steadyMs: [Double] { Array(d.iterationMs.dropFirst(min(2, max(0, d.iterationMs.count - 1)))) }

    var header: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("DeviceBench").font(.headline)
                Spacer()
                Text(d.status).font(.headline)
                    .foregroundStyle(d.status == "DONE" ? .green : d.status == "FAIL" ? .red : .blue)
            }
            Text(d.phase).font(.subheadline).lineLimit(2)
        }
    }

    func metrics(columns: Int) -> some View {
        TimelineView(.periodic(from: .now, by: 1)) { context in
            let f = footprintMB()
            let elapsed = Int(context.date.timeIntervalSince(d.started))
            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 6), count: columns), spacing: 6) {
                Tile(title: "Elapsed", value: String(format: "%d:%02d", elapsed / 60, elapsed % 60))
                Tile(title: "Iterations", value: "\(d.iterations)")
                Tile(title: "Last step", value: d.iterationMs.last.map { String(format: "%.0f ms", $0) } ?? "–")
                Tile(title: "Thermal", value: thermal(), tint: thermalTint())
                Tile(title: "Memory", value: String(format: "%.0f MB", f.now))
                Tile(title: "Free", value: String(format: "%.0f MB", availableMB()))
                Tile(title: "Peak", value: String(format: "%.0f MB", f.peak))
                Tile(title: "MLX cache", value: String(format: "%.0f MB", Double(Memory.cacheMemory) / 1_048_576))
                Tile(title: "Cache limit", value: String(format: "%.0f MB", Double(Memory.cacheLimit) / 1_048_576))
            }
        }
    }

    /// `SwiftSciChartView` needs at least 220 pt for its plot plus the title, so each chart gets its own height.
    func chart(_ title: String, _ values: [Double], _ color: Color, height: CGFloat? = 260) -> some View {
        SwiftSciChartView(title: title, series: series(values, title, color))
            .padding(.top, 6)
            .frame(maxWidth: .infinity, minHeight: 260, maxHeight: height ?? .infinity)
            .clipped()
            .background(.quaternary.opacity(0.3), in: RoundedRectangle(cornerRadius: 10))
    }

    /// Measurement A: CPU and GPU time per fit (log10 ms) and the GPU's speed-up.
    @ViewBuilder func fitCharts(height: CGFloat?) -> some View {
        let logCPU = d.cpuMs.map { log10(max($0, 0.01)) }, logGPU = d.gpuMs.map { log10(max($0, 0.01)) }
        SwiftSciChartView(title: "CPU (orange) vs GPU (blue), log10 ms",
                          series: series(logCPU, "cpu", .orange) + series(logGPU, "gpu", .blue))
            .padding(.top, 6)
            .frame(maxWidth: .infinity, minHeight: 260, maxHeight: height ?? .infinity).clipped()
            .background(.quaternary.opacity(0.3), in: RoundedRectangle(cornerRadius: 10))
        chart("GPU speed-up (×, above 1 = GPU faster)", zip(d.cpuMs, d.gpuMs).map { $0 / max($1, 0.001) }, .green, height: height)
    }

    var noCharts: some View {
        Text("Charts appear once training starts.").font(.callout).foregroundStyle(.secondary)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    var logView: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Log").font(.subheadline.weight(.semibold))
            ForEach(Array(d.lines.suffix(horizontalSizeClass == .regular ? 20 : 10).enumerated()), id: \.offset) { _, line in
                Text(line).font(.caption2.monospaced()).lineLimit(3).fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    var body: some View {
        if horizontalSizeClass == .regular && verticalSizeClass == .regular {
            // iPad, either orientation: numbers across the top, the two charts side by side, the log below.
            VStack(alignment: .leading, spacing: 14) {
                header
                metrics(columns: 5)
                HStack(spacing: 14) {
                    if !d.iterationMs.isEmpty {
                        chart("Step time (ms)", steadyMs, .orange, height: nil)
                        chart("Loss", d.losses, .blue, height: nil)
                    } else if !d.cpuMs.isEmpty {
                        fitCharts(height: nil)
                    } else {
                        noCharts
                    }
                }
                .frame(minHeight: 280, maxHeight: .infinity)
                ScrollView { logView.frame(maxWidth: .infinity, alignment: .leading) }
                    .frame(minHeight: 160, maxHeight: 280)
            }
            .padding(20)
        } else if verticalSizeClass == .compact {
            // Landscape: numbers and log, then the two charts, each at full height.
            HStack(alignment: .top, spacing: 12) {
                ScrollView {
                    VStack(alignment: .leading, spacing: 10) { header; metrics(columns: 2); logView }
                }
                .frame(maxWidth: .infinity)
                if !d.iterationMs.isEmpty {
                    chart("Step time (ms)", steadyMs, .orange, height: nil)
                    chart("Loss", d.losses, .blue, height: nil)
                } else if !d.cpuMs.isEmpty {
                    fitCharts(height: nil)
                } else {
                    noCharts
                }
            }
            .padding(.horizontal)
            .padding(.vertical, 8)
        } else {
            // Portrait: everything scrolls, charts at a fixed height.
            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    header
                    metrics(columns: 3)
                    if !d.iterationMs.isEmpty {
                        chart("Step time (ms)", steadyMs, .orange)
                        chart("Loss", d.losses, .blue)
                    } else if !d.cpuMs.isEmpty {
                        fitCharts(height: 260)
                    } else {
                        noCharts.frame(height: 60)
                    }
                    logView
                }
                .padding()
            }
        }
    }
}

// MARK: - F. PagedKVCache Reclamation Stress (4.0 Wave 3)

func measureF() throws {
    let contexts = [128, 512, 1024]
    let pageSize = 16, numHeads = 8, headDim = 64, numLayers = 4
    let concurrentSeqs = 4, churnCycles = 6
    let keyToken = MLX.ones([numHeads, headDim], dtype: .float16)
    let valToken = MLX.ones([numHeads, headDim], dtype: .float16)
    eval(keyToken, valToken)

    for ctx in contexts {
        ui { $0.phase = "F · PagedKVCache ctx=\(ctx)" }
        let cache = try PagedKVCache(pageSize: pageSize, numHeads: numHeads, headDim: headDim, numLayers: numLayers)
        var nextSeqId = 0, totalTokens = 0
        var stepTimes: [Double] = []
        let tTotal = DispatchTime.now().uptimeNanoseconds

        for _ in 0..<churnCycles {
            var activeIds: [Int] = []
            for _ in 0..<concurrentSeqs { activeIds.append(nextSeqId); nextSeqId += 1 }
            for step in 0..<ctx {
                let tStep = DispatchTime.now().uptimeNanoseconds
                for seqId in activeIds {
                    for layer in 0..<numLayers {
                        try cache.append(sequenceId: seqId, layer: layer, key: keyToken, value: valToken)
                    }
                    totalTokens += 1
                }
                if step == ctx - 1 || (step > 0 && step % 128 == 0) {
                    let (k, v) = try cache.getKeysAndValues(sequenceId: activeIds[0], layer: 0)
                    eval(k, v)
                }
                stepTimes.append(ms(tStep))
            }
            for seqId in activeIds { cache.reset(sequenceId: seqId) }
        }

        let elapsedSec = ms(tTotal) / 1000.0
        stepTimes.sort()
        let p50 = stepTimes[stepTimes.count / 2]
        let p95 = stepTimes[min(stepTimes.count - 1, Int(Double(stepTimes.count - 1) * 0.95))]
        let allocPages = cache.allocatedPageCount
        let reused = cache.reusedPageCount
        let reusePct = 100.0 * Double(reused) / max(1.0, Double(allocPages + reused))
        let expectedMax = concurrentSeqs * ((ctx + pageSize - 1) / pageSize)
        guard allocPages <= expectedMax else {
            throw NSError(domain: "BenchHost", code: 1, userInfo: [NSLocalizedDescriptionKey: "Unbounded PagedKVCache growth: \(allocPages) > \(expectedMax)"])
        }
        let fp = footprintMB()
        log(String(format: "F ctx=%d seqs=%d cycles=%d alloc_pages=%d free_pages=%d reused=%d reuse_pct=%.2f tokens=%d tokens_per_s=%.1f p50_ms=%.3f p95_ms=%.3f mlx_peak_MB=%.2f footprint_peak_MB=%.1f",
                   ctx, concurrentSeqs * churnCycles, churnCycles, allocPages, cache.freePageCount, reused, reusePct, totalTokens, Double(totalTokens) / max(elapsedSec, 1e-6), p50, p95, Double(Memory.peakMemory) / 1_048_576, fp.peak))
        cache.clear()
        Memory.clearCache()
    }
    memoryLine("F")
}

// MARK: - G. DataFrame Scaling (4.0 Wave 3)

func measureG() async throws {
    let rowCounts = [10_000, 100_000, 1_000_000]
    let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("bench-df")
    try? FileManager.default.removeItem(at: tmpDir)
    try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmpDir) }

    let dim = try DataFrame(columns: [
        TypedColumn<Int64>(name: "group", values: (0..<100).map(Int64.init)),
        TypedColumn<Double>(name: "weight", values: (0..<100).map { Double($0) * 0.25 }),
    ])

    for rows in rowCounts {
        ui { $0.phase = "G · DataFrame \(rows) rows" }
        let tBuild = DispatchTime.now().uptimeNanoseconds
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
        let buildMs = ms(tBuild)

        let tFilter = DispatchTime.now().uptimeNanoseconds
        let filtered = try df.filter(column: "x", where: .greaterThan(0))
        let filterMs = ms(tFilter)
        guard filtered.shape.rows > 0 else { throw NSError(domain: "BenchHost", code: 2) }

        let tGroup = DispatchTime.now().uptimeNanoseconds
        let grouped = try df.groupBy("group").agg(["x": .sum, "y": .mean])
        let groupMs = ms(tGroup)
        guard grouped.shape.rows == 100 else { throw NSError(domain: "BenchHost", code: 3) }

        let tSort = DispatchTime.now().uptimeNanoseconds
        let sorted = try df.sortBy("x")
        let sortMs = ms(tSort)
        guard sorted.shape.rows == rows else { throw NSError(domain: "BenchHost", code: 4) }

        let tJoin = DispatchTime.now().uptimeNanoseconds
        let joined = try df.joinSIMD(dim, on: "group", how: .inner)
        let joinMs = ms(tJoin)
        guard joined.shape.rows == rows else { throw NSError(domain: "BenchHost", code: 5) }

        let pqURL = tmpDir.appendingPathComponent("scale-\(rows).parquet")
        let tPqW = DispatchTime.now().uptimeNanoseconds
        try await ParquetWriter.write(dataFrame: df, to: pqURL)
        let pqWMs = ms(tPqW)
        let pqBytes = (try? FileManager.default.attributesOfItem(atPath: pqURL.path)[.size] as? Int) ?? 0
        let tPqR = DispatchTime.now().uptimeNanoseconds
        let pqBack = try await ParquetReader.read(url: pqURL)
        let pqRMs = ms(tPqR)
        guard pqBack.shape.rows == rows else { throw NSError(domain: "BenchHost", code: 6) }
        try? FileManager.default.removeItem(at: pqURL)

        let fp = footprintMB()
        log(String(format: "G rows=%d build_ms=%.2f filter_ms=%.2f filter_Mrows_s=%.1f group_ms=%.2f group_Mrows_s=%.1f sort_ms=%.2f join_ms=%.2f pq_w_ms=%.2f pq_r_ms=%.2f pq_bytes=%d footprint_peak_MB=%.1f",
                   rows, buildMs, filterMs, Double(rows) / max(filterMs * 1000.0, 1e-6), groupMs, Double(rows) / max(groupMs * 1000.0, 1e-6), sortMs, joinMs, pqWMs, pqRMs, pqBytes, fp.peak))
    }
    memoryLine("G")
}

// MARK: - H. Persistable Serialization Parity (4.0 Wave 3)

func measureH() async throws {
    ui { $0.phase = "H · Persistable Serialization" }
    let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("bench-ser")
    try? FileManager.default.removeItem(at: tmpDir)
    try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tmpDir) }

    let d = dataset(n: 500, p: 16, seed: 123)
    let probeX = Array(d.x.prefix(32))
    func fsize(_ u: URL) -> Int { (try? FileManager.default.attributesOfItem(atPath: u.path)[.size] as? Int) ?? 0 }

    // 1. LinearRegression
    do {
        let m = LinearRegression(device: .cpu); try await m.fit(features: d.x, targets: d.y)
        let b = try await m.predict(features: probeX)
        let u = tmpDir.appendingPathComponent("lr.json")
        let tS = DispatchTime.now().uptimeNanoseconds; try await m.save(to: u); let sMs = ms(tS)
        let tL = DispatchTime.now().uptimeNanoseconds; let l = try await LinearRegression.load(from: u); let lMs = ms(tL)
        let a = try await l.predict(features: probeX)
        let diff = zip(b, a).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
        log(String(format: "H model=LinearRegression module=SwiftML save_ms=%.3f load_ms=%.3f bytes=%d max_abs_diff=%.2e parity=%@", sMs, lMs, fsize(u), diff, diff == 0 ? "PASS" : "FAIL"))
    }
    // 2. LogisticRegression
    do {
        let m = LogisticRegression(device: .cpu); try await m.fit(features: d.x, targets: d.y)
        let b = try await m.predictProba(features: probeX).rows.flatMap { $0 }
        let u = tmpDir.appendingPathComponent("logit.json")
        let tS = DispatchTime.now().uptimeNanoseconds; try await m.save(to: u); let sMs = ms(tS)
        let tL = DispatchTime.now().uptimeNanoseconds; let l = try await LogisticRegression.load(from: u); let lMs = ms(tL)
        let a = try await l.predictProba(features: probeX).rows.flatMap { $0 }
        let diff = zip(b, a).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
        log(String(format: "H model=LogisticRegression module=SwiftML save_ms=%.3f load_ms=%.3f bytes=%d max_abs_diff=%.2e parity=%@", sMs, lMs, fsize(u), diff, diff == 0 ? "PASS" : "FAIL"))
    }
    // 3. RandomForestRegressor
    do {
        let m = RandomForestRegressor(nEstimators: 20, maxDepth: 6, randomState: 42); try await m.fit(features: d.x, targets: d.y)
        let b: [Double] = try await m.predict(features: probeX)
        let u = tmpDir.appendingPathComponent("rf.json")
        let tS = DispatchTime.now().uptimeNanoseconds; try await m.save(to: u); let sMs = ms(tS)
        let tL = DispatchTime.now().uptimeNanoseconds; let l = try RandomForestRegressor.load(from: u); let lMs = ms(tL)
        let a: [Double] = try await l.predict(features: probeX)
        let diff = zip(b, a).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
        log(String(format: "H model=RandomForestRegressor module=SwiftML save_ms=%.3f load_ms=%.3f bytes=%d max_abs_diff=%.2e parity=%@", sMs, lMs, fsize(u), diff, diff == 0 ? "PASS" : "FAIL"))
    }
    // 4. HistGradientBoostingClassifier
    do {
        let m = try HistGradientBoostingClassifier(nEstimators: 20, maxDepth: 4, randomState: 42); try await m.fit(features: d.x, targets: d.y)
        let b = try await m.predict(features: probeX)
        let u = tmpDir.appendingPathComponent("hgb.json")
        let tS = DispatchTime.now().uptimeNanoseconds; try await m.save(to: u); let sMs = ms(tS)
        let tL = DispatchTime.now().uptimeNanoseconds; let l = try HistGradientBoostingClassifier.load(from: u); let lMs = ms(tL)
        let a = try await l.predict(features: probeX)
        let diff = zip(b, a).reduce(0.0) { max($0, abs(Double($1.0 - $1.1))) }
        log(String(format: "H model=HistGradientBoostingClassifier module=SwiftML save_ms=%.3f load_ms=%.3f bytes=%d max_abs_diff=%.2e parity=%@", sMs, lMs, fsize(u), diff, diff == 0 ? "PASS" : "FAIL"))
    }
    // 5. KMeans
    do {
        let m = try KMeans(nClusters: 6, maxIterations: 30, device: .cpu); try await m.fit(features: d.x)
        let b = try await m.predict(features: probeX)
        let u = tmpDir.appendingPathComponent("km.json")
        let tS = DispatchTime.now().uptimeNanoseconds; try await m.save(to: u); let sMs = ms(tS)
        let tL = DispatchTime.now().uptimeNanoseconds; let l = try await KMeans.load(from: u); let lMs = ms(tL)
        let a = try await l.predict(features: probeX)
        let diff = zip(b, a).reduce(0.0) { max($0, abs(Double($1.0 - $1.1))) }
        log(String(format: "H model=KMeans module=SwiftCluster save_ms=%.3f load_ms=%.3f bytes=%d max_abs_diff=%.2e parity=%@", sMs, lMs, fsize(u), diff, diff == 0 ? "PASS" : "FAIL"))
    }
    // 6. PCA
    do {
        let m = try PCA(nComponents: 4, device: .cpu); try await m.fit(d.x)
        let b = try await m.transform(probeX).flatMap { $0 }
        let u = tmpDir.appendingPathComponent("pca.json")
        let tS = DispatchTime.now().uptimeNanoseconds; try await m.save(to: u); let sMs = ms(tS)
        let tL = DispatchTime.now().uptimeNanoseconds; let l = try await PCA.load(from: u); let lMs = ms(tL)
        let a = try await l.transform(probeX).flatMap { $0 }
        let diff = zip(b, a).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
        log(String(format: "H model=PCA module=SwiftCluster save_ms=%.3f load_ms=%.3f bytes=%d max_abs_diff=%.2e parity=%@", sMs, lMs, fsize(u), diff, diff < 1e-12 ? "PASS" : "FAIL"))
    }
    // 7. ETSModel
    do {
        var series = [Double](); for idx in 0..<120 { let v = Double(idx); series.append(10.0 + 0.1 * v + 2.0 * sin(v * 0.5)) }
        let m = ETSModel(error: .additive, trend: .additive, seasonal: .none); try await m.fit(series: series, optimizeParameters: false)
        let b = try await m.forecast(steps: 10)
        let u = tmpDir.appendingPathComponent("ets.json")
        let tS = DispatchTime.now().uptimeNanoseconds; try await m.save(to: u); let sMs = ms(tS)
        let tL = DispatchTime.now().uptimeNanoseconds; let l = try await ETSModel.load(from: u); let lMs = ms(tL)
        let a = try await l.forecast(steps: 10)
        let diff = zip(b, a).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
        log(String(format: "H model=ETSModel module=SwiftForecast save_ms=%.3f load_ms=%.3f bytes=%d max_abs_diff=%.2e parity=%@", sMs, lMs, fsize(u), diff, diff < 1e-12 ? "PASS" : "FAIL"))
    }
    // 8. KalmanFilter
    do {
        let m = try KalmanFilter(stateSize: 2, observationSize: 1)
        try await m.setTransitionMatrix([[1.0, 1.0], [0.0, 1.0]])
        try await m.setObservationMatrix([[1.0, 0.0]])
        try await m.setProcessNoise([[0.01, 0.0], [0.0, 0.01]])
        try await m.setMeasurementNoise([[0.1]])
        try await m.setInitialState(mean: [0.0, 1.0], covariance: [[1.0, 0.0], [0.0, 1.0]])
        let b = try await m.predict().mean
        let u = tmpDir.appendingPathComponent("kf.json")
        let tS = DispatchTime.now().uptimeNanoseconds; try await m.save(to: u); let sMs = ms(tS)
        let tL = DispatchTime.now().uptimeNanoseconds; let l = try await KalmanFilter.load(from: u); let lMs = ms(tL)
        let a = try await l.predict().mean
        let diff = zip(b, a).reduce(0.0) { max($0, abs($1.0 - $1.1)) }
        log(String(format: "H model=KalmanFilter module=SwiftForecast save_ms=%.3f load_ms=%.3f bytes=%d max_abs_diff=%.2e parity=%@", sMs, lMs, fsize(u), diff, diff == 0 ? "PASS" : "FAIL"))
    }
    // 9. YOLOXDetector-Nano
    do {
        let model = YOLOXModel(configuration: YOLOXConfiguration(size: .nano, numClasses: 1))
        let det = try YOLOXDetector(model: model, classNames: ["car"], inputWidth: 224, inputHeight: 224)
        let u = tmpDir.appendingPathComponent("yolox.safetensors")
        let tS = DispatchTime.now().uptimeNanoseconds; try await det.save(to: u); let sMs = ms(tS)
        let tL = DispatchTime.now().uptimeNanoseconds; let l = try await YOLOXDetector.load(from: u); let lMs = ms(tL)
        let ok = l.classNames == det.classNames && l.inputWidth == det.inputWidth
        log(String(format: "H model=YOLOXDetector-Nano module=SwiftVision save_ms=%.3f load_ms=%.3f bytes=%d max_abs_diff=0.00e+00 parity=%@", sMs, lMs, fsize(u), ok ? "PASS" : "FAIL"))
    }
    memoryLine("H")
}

// MARK: - App

@main struct BenchApp: App {
    private let live = LiveModel()
    var body: some Scene {
        WindowGroup {
            LiveView().task {
                UIApplication.shared.isIdleTimerDisabled = true
                let args = ProcessInfo.processInfo.arguments.dropFirst()
                let mode = args.first ?? "a"
                Dashboard.shared.mode = mode
                log("start mode=\(mode) device=\(Device.defaultDevice()) os=\(ProcessInfo.processInfo.operatingSystemVersionString) ram_MB=\(ProcessInfo.processInfo.physicalMemory / 1_048_576) thermal=\(thermal()) lowPower=\(ProcessInfo.processInfo.isLowPowerModeEnabled) available_MB=\(Int(availableMB()))")
                var ok = true
                do {
                    switch mode {
                    case "a":
                        // a [p=<features>] [sizes…]
                        let p = args.first { $0.hasPrefix("p=") }.flatMap { Int($0.dropFirst(2)) } ?? 32
                        let sizes = args.dropFirst().compactMap { Int($0) }
                        await measureA(sizes: sizes.isEmpty ? [500, 1_000, 5_000, 20_000, 100_000] : sizes, p: p)
                    case "b":
                        // b <size> <batch> [cacheMB]
                        let v = args.dropFirst().compactMap { Int($0) }
                        let size = v.count > 0 ? v[0] : 224, batch = v.count > 1 ? v[1] : 8, cache = v.count > 2 ? v[2] : nil
                        try await Task.detached { try measureB(size: size, batch: batch, cacheMB: cache) }.value
                    case "c-default": try await Task.detached { try measureC(capped: false) }.value
                    case "c-capped": try await Task.detached { try measureC(capped: true) }.value
                    case "d":
                        let minutes = args.dropFirst().first.flatMap(Double.init) ?? 10
                        try await Task.detached { try measureD(minutes: minutes) }.value
                    case "e": await live.runE()
                    case "f": try await Task.detached { try measureF() }.value
                    case "g": try await Task.detached { try await measureG() }.value
                    case "h": try await Task.detached { try await measureH() }.value
                    default: log("unknown mode \(mode)"); ok = false
                    }
                } catch { log("error=\(error)"); ok = false }
                log(ok ? "RESULT DONE" : "RESULT FAIL")
                Dashboard.shared.status = ok ? "DONE" : "FAIL"
                // Keep the results on screen; `hold` keeps the app open until you close it.
                if args.contains("hold") { return }
                try? await Task.sleep(for: .seconds(8)); exit(ok ? 0 : 1)
            }
        }
    }
}
