import Darwin
import Observation
import SwiftUI
import SwiftVision

/// Entry point for the SwiftSci YOLOX iOS 26 demo application.
///
/// Uses only MIT/Apache-2.0 SwiftSci modules (`SwiftVision` and `SwiftVisualization`).
@main
struct YOLOXCameraDemoApp: App {
    @State private var store = DemoSessionStore()

    var body: some Scene {
        WindowGroup {
            ContentView(store: store)
        }
    }
}

/// Root 3-tab interface coordinating live detection, on-device fine-tuning, and Core ML export.
struct ContentView: View {
    @Bindable var store: DemoSessionStore

    var body: some View {
        TabView(selection: $store.selectedTab) {
            DetectionView(store: store)
                .tabItem {
                    Label("Detect", systemImage: "camera.viewfinder")
                }
                .tag(DemoTab.detect)

            FineTuningView(store: store)
                .tabItem {
                    Label("Fine-Tune", systemImage: "slider.horizontal.3")
                }
                .tag(DemoTab.fineTune)

            ExportView(store: store)
                .tabItem {
                    Label("Export", systemImage: "square.and.arrow.up")
                }
                .tag(DemoTab.export)
        }
    }
}

/// Navigation tabs for the demo app.
enum DemoTab: Hashable {
    case detect
    case fineTune
    case export
}

/// Shared application state holding the active `YOLOXDetector`, resumable checkpoint path,
/// and live device thermal/memory telemetry.
@Observable
@MainActor
final class DemoSessionStore {
    nonisolated static let syntheticClassNames = ["circle", "square", "triangle"]

    nonisolated static var isSimulator: Bool {
        #if targetEnvironment(simulator)
        true
        #else
        false
        #endif
    }

    var selectedTab: DemoTab = .detect
    var activeDetector: YOLOXDetector?
    var detectorSummary: String = "Initializing…"
    var detectorInitError: String?
    var confidenceThreshold: Double = 0.25

    var lastTrainingCheckpointURL: URL?
    var thermalState: ProcessInfo.ThermalState = ProcessInfo.processInfo.thermalState
    var memoryFootprintMB: Double = 0
    var availableMemoryMB: Double = 0

    let fineTuningCoordinator = FineTuningCoordinator()

    var checkpointDirectoryURL: URL {
        documentsDirectory.appendingPathComponent("YOLOXCheckpoints", isDirectory: true)
    }

    var exportsDirectoryURL: URL {
        documentsDirectory.appendingPathComponent("YOLOXExports", isDirectory: true)
    }

    private var documentsDirectory: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
    }

    init() {
        refreshCheckpointAvailability()
        refreshDeviceMetrics()
        initializeDefaultDetector()
    }

    func initializeDefaultDetector() {
        if Self.isSimulator {
            activeDetector = nil
            detectorSummary = "Simulator Preview (YOLOX-Nano)"
            detectorInitError = nil
            return
        }

        do {
            let model = YOLOXModel(
                configuration: YOLOXConfiguration(size: .nano, numClasses: Self.syntheticClassNames.count)
            )
            model.initializeBiases()
            let detector = try YOLOXDetector(
                model: model,
                classNames: Self.syntheticClassNames,
                inputWidth: YOLOXModelSize.nano.inputSize,
                inputHeight: YOLOXModelSize.nano.inputSize,
                confidenceThreshold: confidenceThreshold
            )
            activeDetector = detector
            detectorSummary = "Fresh YOLOX-Nano (3 synthetic classes)"
            detectorInitError = nil
        } catch {
            detectorSummary = "Initialization failed"
            detectorInitError = error.localizedDescription
        }
    }

    func installDetector(_ detector: YOLOXDetector, summary: String) {
        activeDetector = detector
        confidenceThreshold = detector.confidenceThreshold
        detectorSummary = summary
        detectorInitError = nil
    }

    func updateConfidenceThreshold(_ newThreshold: Double) {
        let clamped = min(max(newThreshold, 0.05), 0.95)
        confidenceThreshold = clamped

        guard let current = activeDetector else { return }
        if let updated = try? YOLOXDetector(
            model: current.model,
            classNames: current.classNames,
            inputWidth: current.inputWidth,
            inputHeight: current.inputHeight,
            confidenceThreshold: clamped,
            iouThreshold: current.iouThreshold,
            classAgnosticNMS: current.classAgnosticNMS
        ) {
            activeDetector = updated
        }
    }

    func loadDetector(from url: URL) async throws {
        if Self.isSimulator {
            throw DemoError.simulatorUnsupported(
                "Loading MLX SafeTensors weights requires a physical Apple Silicon iOS device."
            )
        }
        let hasAccess = url.startAccessingSecurityScopedResource()
        defer {
            if hasAccess { url.stopAccessingSecurityScopedResource() }
        }
        let loaded = try await YOLOXDetector.load(from: url)
        installDetector(loaded, summary: "Loaded: \(url.lastPathComponent)")
    }

    func refreshCheckpointAvailability() {
        let candidate = checkpointDirectoryURL.appendingPathComponent("last.training.safetensors")
        lastTrainingCheckpointURL = FileManager.default.fileExists(atPath: candidate.path) ? candidate : nil
    }

    func refreshDeviceMetrics() {
        thermalState = ProcessInfo.processInfo.thermalState
        memoryFootprintMB = Self.currentFootprintMB()
        availableMemoryMB = Double(os_proc_available_memory()) / 1_048_576.0
    }

    var thermalLabel: String {
        switch thermalState {
        case .nominal: "Nominal"
        case .fair: "Fair"
        case .serious: "Serious"
        case .critical: "Critical"
        @unknown default: "Unknown"
        }
    }

    var thermalColor: Color {
        switch thermalState {
        case .nominal: .green
        case .fair: .yellow
        case .serious: .orange
        case .critical: .red
        @unknown default: .secondary
        }
    }

    private static func currentFootprintMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return 0 }
        return Double(info.phys_footprint) / 1_048_576.0
    }
}

enum DemoError: LocalizedError {
    case simulatorUnsupported(String)
    case noActiveDetector

    var errorDescription: String? {
        switch self {
        case .simulatorUnsupported(let message):
            return message
        case .noActiveDetector:
            return "No active YOLOX detector is available."
        }
    }
}
