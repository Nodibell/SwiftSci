import Foundation
#if canImport(MLX)
import MLX
#endif

/// Serializes device selection and MLX default-device changes (global MLX state).
public actor HardwareRouter {
    /// The shared.
    public static let shared = HardwareRouter()

    private let conditionsProvider: @Sendable () -> ComputeConditions

    private init() {
        self.conditionsProvider = { ComputeConditions.current() }
    }

    /// A router that reads its conditions from `conditionsProvider` (tests).
    init(conditionsProvider: @escaping @Sendable () -> ComputeConditions) {
        self.conditionsProvider = conditionsProvider
    }

    /// Conservative minimum available process memory (512 MiB) required before `.auto` routes work to the GPU.
    ///
    /// When ``ComputeConditions/availableMemory`` is reported (iOS and visionOS) and falls below this threshold,
    /// `.auto` falls back to `.cpu` to avoid jetsam termination from Metal/MLX buffer allocations.
    public static let minimumAvailableMemoryForGPU: Int = 512 * 1024 * 1024

    /// The device conditions now: thermal state, Low Power Mode and, on iOS and visionOS,
    /// the memory the process can still allocate.
    ///
    /// Automatic (`.auto`) routing consults these conditions and falls back to `.cpu` when the device is
    /// constrained (thermal state `.serious` or `.critical`, or Low Power Mode enabled) or when reported
    /// available memory is below ``minimumAvailableMemoryForGPU``. Explicit `.cpu`, `.gpu`, and `.ane`
    /// requests are always honored.
    public nonisolated var conditions: ComputeConditions { conditionsProvider() }

    /// Resolves `.auto` into a concrete device using algorithm-specific heuristics and live ``ComputeConditions``.
    ///
    /// Each rule compares the input's cells (`sampleCount × featureCount`) with ``Thresholds/current``, measured where
    /// the GPU starts to win on an M4 Pro Mac (macOS) and an iPhone 15 Pro (iOS, visionOS), with 32 and 128 features
    /// (`Documentation/Design/4.0-Spike.md` §2b). Below a threshold the model runs on the CPU. MLP variants, tree models
    /// and other algorithms always run on the CPU. The thresholds depend on the hardware, matrix shape and dtype; select
    /// a device explicitly when a workflow needs a particular one.
    /// Non-positive dimensions resolve to `.cpu`; overflowing `n*p` is treated as very large without trapping.
    ///
    /// Under pressure — thermal state `.serious` or `.critical`, Low Power Mode enabled, or reported
    /// ``ComputeConditions/availableMemory`` below ``minimumAvailableMemoryForGPU`` — `.auto` dynamically routes to
    /// `.cpu` instead of `.gpu`. Explicit `.cpu`, `.gpu`, and `.ane` requests bypass these pressure guards.
    ///
    /// When the result is `.gpu` and the system reports available memory (iOS, visionOS), the MLX buffer
    /// cache limit is lowered to ``ComputeConditions/recommendedBufferCacheLimit`` if it is higher, so cached
    /// buffers do not push the app over its memory limit. A lower limit you set is kept.
    /// - Parameters:
    ///   - algorithm: Optimization or decomposition algorithm choice.
    ///   - sampleCount: Number of sample observations.
    ///   - featureCount: Number of feature dimensions.
    ///   - requestedDevice: Target hardware execution device (.cpu, .gpu, or .auto).
    /// - Returns: Resolved execution hardware device target (`.cpu` or `.gpu`). Always `.cpu` when MLX is not linked and on the simulator.
    public func resolveDevice(
        for algorithm: String,
        sampleCount: Int,
        featureCount: Int,
        requestedDevice: ExecutionDevice
    ) -> ExecutionDevice {
        #if !canImport(MLX) || targetEnvironment(simulator)
        // Without MLX (the `MLX` trait off, or visionOS until a device test) every model runs on the CPU. So does
        // the iOS simulator: MLX builds there but cannot create its Metal device and aborts on first use.
        return .cpu
        #else
        let currentConditions = conditions
        let device = autoRoute(
            for: algorithm,
            sampleCount: sampleCount,
            featureCount: featureCount,
            requestedDevice: requestedDevice,
            conditions: currentConditions
        )
        if device == .gpu, let limit = currentConditions.bufferCacheLimit(lowering: Memory.cacheLimit) {
            Memory.cacheLimit = limit
        }
        return device
        #endif
    }

    /// Input sizes, in cells (`sampleCount × featureCount`), from which `.auto` picks the GPU; `nil` keeps the
    /// algorithm on the CPU at every size.
    public struct Thresholds: Sendable, Equatable {
        /// `LinearRegression` and `LogisticRegression`.
        public var linearModels: Int?
        /// `LinearSVC`.
        public var linearSVC: Int?
        /// `KMeans`.
        public var kMeans: Int?
        /// `PCA`.
        public var pca: Int?

        /// Measured on an M4 Pro Mac: the GPU wins from about 100,000 cells for the linear models, 250,000 for
        /// `LinearSVC`, 500,000 for `KMeans` and 200,000 for `PCA`.
        public static let macOS = Thresholds(linearModels: 100_000, linearSVC: 250_000, kMeans: 500_000, pca: 200_000)
        /// Measured on an iPhone 15 Pro: the GPU wins earlier for the linear models (its CPU is slower), never for
        /// `KMeans` up to 12.8 million cells, and from about 200,000 cells for `PCA`.
        public static let iOS = Thresholds(linearModels: 50_000, linearSVC: 100_000, kMeans: nil, pca: 200_000)

        /// The thresholds for this platform: ``macOS`` on macOS, ``iOS`` on iOS and visionOS.
        public static var current: Thresholds {
            #if os(macOS)
            return .macOS
            #else
            return .iOS
            #endif
        }
    }

    #if canImport(MLX)
    private func autoRoute(
        for algorithm: String,
        sampleCount: Int,
        featureCount: Int,
        requestedDevice: ExecutionDevice,
        conditions: ComputeConditions
    ) -> ExecutionDevice {
        guard requestedDevice == .auto else {
            // Direct MLX training uses GPU; deployed ANE execution is handled via CoreMLExporter.
            if requestedDevice == .ane { return .gpu }
            return requestedDevice
        }

        // Under thermal throttling, Low Power Mode, or low available memory, keep `.auto` work on the CPU.
        if conditions.isConstrained {
            return .cpu
        }
        if let availableMemory = conditions.availableMemory,
           availableMemory < Self.minimumAvailableMemoryForGPU {
            return .cpu
        }

        // Contract for `.auto`: non-positive dimensions describe no work and resolve to `.cpu`.
        // A product that overflows `Int` is far above every threshold and counts as "large",
        // so it saturates to `Int.max` instead of trapping.
        guard sampleCount > 0, featureCount > 0 else { return .cpu }
        let (product, overflow) = sampleCount.multipliedReportingOverflow(by: featureCount)
        let cells = overflow ? Int.max : product
        let t = Thresholds.current
        func route(_ threshold: Int?) -> ExecutionDevice {
            guard let threshold else { return .cpu }
            return cells < threshold ? .cpu : .gpu
        }
        switch algorithm {
        case "KMeans":
            return route(t.kMeans)
        case "PCA":
            return route(t.pca)
        case "LinearSVC":
            return route(t.linearSVC)
        case "LinearRegression", "LogisticRegression":
            return route(t.linearModels)
        case "DBSCAN", "MLP", "MLPClassifier", "MLPRegressor", "RandomForest", "RandomForestClassifier", "RandomForestRegressor", "GBDT", "GradientBoostedTreesRegressor", "DecisionTree", "DecisionTreeClassifier", "DecisionTreeRegressor", "IsolationForest", "KNNImputer", "TFIDF", "BPETokenizer":
            return .cpu
        default:
            return .cpu
        }
    }
    #endif

}
