// Device smoke test for 4.0 decision D2 (#125 step 6): MLX on the GPU, SwiftML on the GPU, YOLO inference and peak
// memory on a physical iPhone. Swift package test bundles cannot run on a device, so this app runs the checks at launch.

import SwiftUI
import Foundation
import MLX
import SwiftML
import SwiftVision
import SwiftYOLO

func footprintPeakMB() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
    }
    return kr == KERN_SUCCESS ? Double(info.ledger_phys_footprint_peak) / 1_048_576 : -1
}

func log(_ s: String) { print("SMOKE " + s); fflush(stdout) }

func runSmoke() async -> Bool {
    var ok = true
    log("device=\(Device.defaultDevice()) os=\(ProcessInfo.processInfo.operatingSystemVersionString) ram=\(ProcessInfo.processInfo.physicalMemory / 1_048_576)MB")
    // 1. Raw MLX on the GPU
    let a = MLXArray.ones([1024, 1024]); let b = MLXArray.ones([1024, 1024])
    let t0 = Date(); let c = matmul(a, b); eval(c)
    let v = c[0, 0].item(Float.self)
    log(String(format: "mlx matmul1024 value=%.0f expected=1024 ms=%.1f", v, Date().timeIntervalSince(t0) * 1000)); ok = ok && v == 1024
    // 2. SwiftML on the GPU
    do {
        let x = (0..<2000).map { i -> [Double] in let t = Double(i) / 2000; return [t, 1 - t * t] }
        let y = x.map { 3 * $0[0] - 2 * $0[1] + 0.5 }
        let lr = LinearRegression(device: .gpu)
        try await lr.fit(features: x, targets: y)
        let p = try await lr.predict(features: [[0.25, 0.5]])
        let dev = await lr.resolvedDevice.map { "\($0)" } ?? "nil"; let solver = await lr.solverUsed.map { "\($0)" } ?? "nil"
        let err = abs(p[0] - (3 * 0.25 - 2 * 0.5 + 0.5)); ok = ok && err < 1e-3
        log(String(format: "LinearRegression gpu pred_err=%.2e device=%@ solver=%@", err, dev, solver))
        let yc = x.map { $0[0] > 0.5 ? 1.0 : 0.0 }
        let logit = LogisticRegression(device: .gpu)
        try await logit.fit(features: x, targets: yc)
        let pc: [Int] = try await logit.predict(features: x)
        let acc = Double(zip(pc, yc).filter { Double($0) == $1 }.count) / Double(yc.count); ok = ok && acc > 0.95
        log(String(format: "LogisticRegression gpu accuracy=%.3f", acc))
    } catch { ok = false; log("SwiftML error: \(error)") }
    // 3. YOLOv8n 640x640
    do {
        let detector = YOLODetector(scale: .detection(.n), confidenceThreshold: 0.25, iouThreshold: 0.45)
        var px = [Double](repeating: 0, count: 640 * 640 * 3)
        for i in px.indices { px[i] = Double((i * 7919) % 255) / 255 }
        let img = try ImageDataset(width: 640, height: 640, channels: 3, data: px)
        let w = Date(); _ = try await detector.detect(image: img); let warm = Date().timeIntervalSince(w) * 1000
        var ms: [Double] = []
        for _ in 0..<10 { let t = Date(); _ = try await detector.detect(image: img); ms.append(Date().timeIntervalSince(t) * 1000) }
        ms.sort()
        log(String(format: "yolov8n-640 warmup_ms=%.1f median_ms=%.1f min_ms=%.1f max_ms=%.1f", warm, ms[5], ms[0], ms[9]))
    } catch { ok = false; log("YOLO error: \(error)") }
    log(String(format: "mlx_peak_MB=%.1f footprint_peak_MB=%.1f", Double(Memory.peakMemory) / 1_048_576, footprintPeakMB()))
    log(ok ? "RESULT PASS" : "RESULT FAIL")
    return ok
}

@main struct SmokeApp: App {
    @State private var status = "running…"
    var body: some Scene {
        WindowGroup {
            Text(status).font(.title).task {
                let ok = await runSmoke(); status = ok ? "PASS" : "FAIL"
                try? await Task.sleep(for: .seconds(2)); exit(ok ? 0 : 1)
            }
        }
    }
}
