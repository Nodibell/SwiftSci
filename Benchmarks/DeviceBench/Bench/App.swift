// On-device measurements for SwiftSci 4.0 step 13 (MLX on iOS) and Phase 5 (router thresholds).
// Swift package test bundles cannot run on a device, so this app runs one measurement per launch, prints
// `BENCH …` lines and exits. Pass the measurement as the first launch argument: a, b, c-default, c-capped, d, e.

import SwiftUI
import Foundation
import QuartzCore
import MLX
import SwiftML
import SwiftCluster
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
