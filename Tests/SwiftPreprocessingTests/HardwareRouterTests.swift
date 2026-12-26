import Testing
import Foundation
@testable import SwiftPreprocessing

@Suite("HardwareRouter Heuristics Tests (Phase 7)")
struct HardwareRouterTests {

    /// Whether MLX is linked and can start; without it (or on the simulator) the router sends everything to the CPU.
    static let mlxLinked: Bool = {
        #if canImport(MLX) && !targetEnvironment(simulator)
        return true
        #else
        return false
        #endif
    }()

    @Test("Without MLX every request resolves to the CPU", .disabled(if: Self.mlxLinked, "MLX is linked"))
    func cpuOnlyWithoutMLX() async {
        let router = HardwareRouter.shared
        for device in [ExecutionDevice.auto, .cpu, .gpu, .ane] {
            #expect(await router.resolveDevice(for: "KMeans", sampleCount: 1_000_000, featureCount: 64,
                                               requestedDevice: device) == .cpu)
        }
    }

    @Test("HardwareRouter routes MLP to the CPU at every size (MLP trains with Accelerate)")
    func testMLPRouting() async {
        let router = HardwareRouter.shared
        for name in ["MLP", "MLPClassifier", "MLPRegressor"] {
            for n in [100, 5_000, 1_000_000] {
                #expect(await router.resolveDevice(for: name, sampleCount: n, featureCount: 50, requestedDevice: .auto) == .cpu)
            }
        }
    }

    @Test("Conditions come from the provider; current() reads the system")
    func conditionsSnapshot() {
        let hot = ComputeConditions(thermalState: .critical, isLowPowerModeEnabled: false, availableMemory: 2_000_000_000)
        let router = HardwareRouter(conditionsProvider: { hot })
        #expect(router.conditions == hot)
        #expect(router.conditions.isConstrained)

        let now = ComputeConditions.current()
        #expect(now.thermalState == ProcessInfo.processInfo.thermalState)
        #if os(iOS) || os(visionOS)
        #expect((now.availableMemory ?? -1) >= 0)
        #else
        #expect(now.availableMemory == nil)
        #endif
    }

    @Test("isConstrained: hot or Low Power Mode")
    func constrainedConditions() {
        func c(_ t: ProcessInfo.ThermalState, _ lpm: Bool) -> Bool {
            ComputeConditions(thermalState: t, isLowPowerModeEnabled: lpm, availableMemory: nil).isConstrained
        }
        #expect(!c(.nominal, false))
        #expect(!c(.fair, false))
        #expect(c(.serious, false))
        #expect(c(.critical, false))
        #expect(c(.nominal, true))
    }

    @Test("MLX buffer cache limit: a quarter of available memory, only ever lowered")
    func bufferCacheLimit() {
        let unknown = ComputeConditions(thermalState: .nominal, isLowPowerModeEnabled: false, availableMemory: nil)
        #expect(unknown.recommendedBufferCacheLimit == nil)
        #expect(unknown.bufferCacheLimit(lowering: .max) == nil)

        let known = ComputeConditions(thermalState: .nominal, isLowPowerModeEnabled: false, availableMemory: 4_000)
        #expect(known.recommendedBufferCacheLimit == 1_000)
        #expect(known.bufferCacheLimit(lowering: 1_000_000) == 1_000)
        #expect(known.bufferCacheLimit(lowering: 1_000) == nil)
        #expect(known.bufferCacheLimit(lowering: 500) == nil)

        let none = ComputeConditions(thermalState: .nominal, isLowPowerModeEnabled: false, availableMemory: 0)
        #expect(none.bufferCacheLimit(lowering: 10) == 0)
    }

    @Test("HardwareRouter routes tree algorithms always to CPU")
    func testTreeAlgorithmsRouting() async {
        let router = HardwareRouter.shared

        let rfDev = await router.resolveDevice(for: "RandomForestClassifier", sampleCount: 100_000, featureCount: 100, requestedDevice: .auto)
        #expect(rfDev == .cpu)

        let gbdtDev = await router.resolveDevice(for: "GradientBoostedTreesRegressor", sampleCount: 100_000, featureCount: 100, requestedDevice: .auto)
        #expect(gbdtDev == .cpu)

        let dtDev = await router.resolveDevice(for: "DecisionTreeClassifier", sampleCount: 100_000, featureCount: 100, requestedDevice: .auto)
        #expect(dtDev == .cpu)
    }

    @Test("HardwareRouter thresholds sit exactly on the measured boundaries", .enabled(if: Self.mlxLinked, "GPU routing needs MLX"))
    func testThresholdBoundaries() async {
        let r = HardwareRouter(conditionsProvider: {
            ComputeConditions(thermalState: .nominal, isLowPowerModeEnabled: false, availableMemory: nil)
        })
        let t = HardwareRouter.Thresholds.current
        let rules: [(String, Int?)] = [("KMeans", t.kMeans), ("PCA", t.pca), ("LinearSVC", t.linearSVC),
                                       ("LinearRegression", t.linearModels), ("LogisticRegression", t.linearModels)]
        for (algorithm, threshold) in rules {
            guard let threshold else {
                #expect(await r.resolveDevice(for: algorithm, sampleCount: 1_000_000, featureCount: 1_000, requestedDevice: .auto) == .cpu)
                continue
            }
            // Cells, not rows: the same boundary for any shape.
            for features in [1, 16] {
                let rows = threshold / features
                #expect(await r.resolveDevice(for: algorithm, sampleCount: rows - 1, featureCount: features, requestedDevice: .auto) == .cpu)
                #expect(await r.resolveDevice(for: algorithm, sampleCount: rows, featureCount: features, requestedDevice: .auto) == .gpu)
            }
        }
    }

    @Test("Measured thresholds: macOS and iOS differ where the hardware does")
    func measuredThresholds() {
        let mac = HardwareRouter.Thresholds.macOS, phone = HardwareRouter.Thresholds.iOS
        #expect(mac == .init(linearModels: 100_000, linearSVC: 250_000, kMeans: 500_000, pca: 200_000))
        #expect(phone == .init(linearModels: 50_000, linearSVC: 100_000, kMeans: nil, pca: 200_000))
        #if os(macOS)
        #expect(HardwareRouter.Thresholds.current == mac)
        #else
        #expect(HardwareRouter.Thresholds.current == phone)
        #endif
    }

    @Test("HardwareRouter does not trap on invalid or overflowing dimensions", .enabled(if: Self.mlxLinked, "GPU routing needs MLX"))
    func testInvalidDimensions() async {
        let r = HardwareRouter(conditionsProvider: {
            ComputeConditions(thermalState: .nominal, isLowPowerModeEnabled: false, availableMemory: nil)
        })
        for algo in ["KMeans", "LinearSVC", "PCA", "MLP", "LinearRegression", "Unknown"] {
            #expect(await r.resolveDevice(for: algo, sampleCount: 0, featureCount: 10, requestedDevice: .auto) == .cpu)
            #expect(await r.resolveDevice(for: algo, sampleCount: 10, featureCount: 0, requestedDevice: .auto) == .cpu)
            #expect(await r.resolveDevice(for: algo, sampleCount: -5, featureCount: -7, requestedDevice: .auto) == .cpu)
        }
        #expect(await r.resolveDevice(for: "KMeans", sampleCount: Int.max, featureCount: Int.max, requestedDevice: .auto) == .gpu)
        #expect(await r.resolveDevice(for: "LinearSVC", sampleCount: Int.max, featureCount: 2, requestedDevice: .auto) == .gpu)
        #expect(await r.resolveDevice(for: "RandomForest", sampleCount: Int.max, featureCount: Int.max, requestedDevice: .auto) == .cpu)
    }

    @Test("HardwareRouter adapts .auto routing to thermal, Low Power Mode, and memory pressure while preserving explicit overrides", .enabled(if: Self.mlxLinked, "GPU routing needs MLX"))
    func testAdaptivePressureRouting() async {
        let largeSamples = 100_000
        let features = 32 // 3,200,000 cells — well above all GPU thresholds

        // Nominal and fair thermal states with ample (or unreported) memory route to GPU.
        for state in [ProcessInfo.ThermalState.nominal, .fair] {
            let router = HardwareRouter(conditionsProvider: {
                ComputeConditions(thermalState: state, isLowPowerModeEnabled: false, availableMemory: nil)
            })
            #expect(await router.resolveDevice(for: "LinearRegression", sampleCount: largeSamples, featureCount: features, requestedDevice: .auto) == .gpu)
        }

        // Serious and critical thermal states force .auto to CPU, but honor explicit .gpu / .ane / .cpu.
        for state in [ProcessInfo.ThermalState.serious, .critical] {
            let router = HardwareRouter(conditionsProvider: {
                ComputeConditions(thermalState: state, isLowPowerModeEnabled: false, availableMemory: 4_000_000_000)
            })
            #expect(await router.resolveDevice(for: "LinearRegression", sampleCount: largeSamples, featureCount: features, requestedDevice: .auto) == .cpu)
            #expect(await router.resolveDevice(for: "PCA", sampleCount: largeSamples, featureCount: features, requestedDevice: .auto) == .cpu)
            #expect(await router.resolveDevice(for: "LinearRegression", sampleCount: largeSamples, featureCount: features, requestedDevice: .gpu) == .gpu)
            #expect(await router.resolveDevice(for: "LinearRegression", sampleCount: largeSamples, featureCount: features, requestedDevice: .ane) == .gpu)
            #expect(await router.resolveDevice(for: "LinearRegression", sampleCount: largeSamples, featureCount: features, requestedDevice: .cpu) == .cpu)
        }

        // Low Power Mode forces .auto to CPU even when thermal state is nominal.
        let lowPowerRouter = HardwareRouter(conditionsProvider: {
            ComputeConditions(thermalState: .nominal, isLowPowerModeEnabled: true, availableMemory: 4_000_000_000)
        })
        #expect(await lowPowerRouter.resolveDevice(for: "LinearRegression", sampleCount: largeSamples, featureCount: features, requestedDevice: .auto) == .cpu)
        #expect(await lowPowerRouter.resolveDevice(for: "LinearRegression", sampleCount: largeSamples, featureCount: features, requestedDevice: .gpu) == .gpu)

        // Low available memory below minimumAvailableMemoryForGPU forces .auto to CPU; at or above allows GPU.
        let minMem = HardwareRouter.minimumAvailableMemoryForGPU
        for lowMem in [0, 128 * 1024 * 1024, minMem - 1] {
            let lowMemRouter = HardwareRouter(conditionsProvider: {
                ComputeConditions(thermalState: .nominal, isLowPowerModeEnabled: false, availableMemory: lowMem)
            })
            #expect(await lowMemRouter.resolveDevice(for: "LinearRegression", sampleCount: largeSamples, featureCount: features, requestedDevice: .auto) == .cpu)
            #expect(await lowMemRouter.resolveDevice(for: "LinearRegression", sampleCount: largeSamples, featureCount: features, requestedDevice: .gpu) == .gpu)
        }

        let boundaryMemRouter = HardwareRouter(conditionsProvider: {
            ComputeConditions(thermalState: .nominal, isLowPowerModeEnabled: false, availableMemory: minMem)
        })
        #expect(await boundaryMemRouter.resolveDevice(for: "LinearRegression", sampleCount: largeSamples, featureCount: features, requestedDevice: .auto) == .gpu)
    }

    @Test("HardwareRouter maps ANE to GPU and honors .auto/.cpu/.gpu", .enabled(if: Self.mlxLinked, "GPU routing needs MLX"))
    func testAneAndAuto() async {
        let r = HardwareRouter.shared
        #expect(await r.resolveDevice(for: "KMeans", sampleCount: 1, featureCount: 1, requestedDevice: .ane) == .gpu)
        #expect(await r.resolveDevice(for: "KMeans", sampleCount: 10, featureCount: 10, requestedDevice: .auto) == .cpu)
    }

    @Test("HardwareRouter honors explicit device requests", .enabled(if: Self.mlxLinked, "GPU routing needs MLX"))
    func testExplicitDeviceRouting() async {
        let router = HardwareRouter.shared

        let explicitCpu = await router.resolveDevice(for: "MLPClassifier", sampleCount: 50_000, featureCount: 100, requestedDevice: .cpu)
        #expect(explicitCpu == .cpu)

        let explicitGpu = await router.resolveDevice(for: "DecisionTreeClassifier", sampleCount: 10, featureCount: 2, requestedDevice: .gpu)
        #expect(explicitGpu == .gpu)
    }
}
