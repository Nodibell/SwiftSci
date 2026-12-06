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

    /// The device conditions now: thermal state, Low Power Mode and, on iOS and visionOS,
    /// the memory the process can still allocate. Routing does not depend on them yet.
    public nonisolated var conditions: ComputeConditions { conditionsProvider() }

    /// Resolves `.auto` into a concrete device using algorithm-specific heuristics.
    ///
    /// Thresholds are starting points, not universal optima: they depend on the Apple Silicon
    /// configuration, matrix shape, dtype and GPU dispatch overhead. Current rules:
    /// KMeans `n*p < 500_000` → CPU; PCA `n < 2_000 && p < 500` → CPU; LinearSVC `n*p < 50_000` → CPU;
    /// Linear/LogisticRegression `n < 1_000` → CPU; MLP variants, tree models and others → CPU
    /// (`MLPClassifier` and `MLPRegressor` train with Accelerate on the CPU).
    /// Non-positive dimensions resolve to `.cpu`; overflowing `n*p` is treated as very large without trapping.
    ///
    /// When the result is `.gpu` and the system reports available memory (iOS, visionOS), the MLX buffer
    /// cache limit is lowered to ``ComputeConditions/recommendedBufferCacheLimit`` if it is higher, so cached
    /// buffers do not push the app over its memory limit. A lower limit you set is kept.
    /// - Parameters:
    ///   - algorithm: Optimization or decomposition algorithm choice.
    ///   - sampleCount: Number of sample observations.
    ///   - featureCount: Number of feature dimensions.
    ///   - requestedDevice: Target hardware execution device (.cpu, .gpu, or .auto).
    /// - Returns: Resolved execution hardware device target (`.cpu` or `.gpu`). Always `.cpu` when MLX is not linked.
    public func resolveDevice(
        for algorithm: String,
        sampleCount: Int,
        featureCount: Int,
        requestedDevice: ExecutionDevice
    ) -> ExecutionDevice {
        #if !canImport(MLX)
        // Without MLX (the `MLX` trait off, or a platform where MLX is not linked yet) every model runs on the CPU.
        return .cpu
        #else
        let device = autoRoute(for: algorithm, sampleCount: sampleCount, featureCount: featureCount,
                               requestedDevice: requestedDevice)
        if device == .gpu, let limit = conditions.bufferCacheLimit(lowering: Memory.cacheLimit) {
            Memory.cacheLimit = limit
        }
        return device
        #endif
    }

    #if canImport(MLX)
    private func autoRoute(
        for algorithm: String,
        sampleCount: Int,
        featureCount: Int,
        requestedDevice: ExecutionDevice
    ) -> ExecutionDevice {
        guard requestedDevice == .auto else {
            // Direct MLX training uses GPU; deployed ANE execution is handled via CoreMLExporter.
            if requestedDevice == .ane { return .gpu }
            return requestedDevice
        }

        // Contract for `.auto`: non-positive dimensions describe no work and resolve to `.cpu`.
        // A product that overflows `Int` is far above every threshold and counts as "large",
        // so it saturates to `Int.max` instead of trapping.
        guard sampleCount > 0, featureCount > 0 else { return .cpu }
        let (product, overflow) = sampleCount.multipliedReportingOverflow(by: featureCount)
        let cells = overflow ? Int.max : product
        switch algorithm {
        case "KMeans":
            return cells < 500_000 ? .cpu : .gpu
        case "PCA":
            return (sampleCount < 2_000 && featureCount < 500) ? .cpu : .gpu
        case "LinearSVC":
            return cells < 50_000 ? .cpu : .gpu
        case "LinearRegression", "LogisticRegression":
            return sampleCount < 1_000 ? .cpu : .gpu
        case "DBSCAN", "MLP", "MLPClassifier", "MLPRegressor", "RandomForest", "RandomForestClassifier", "RandomForestRegressor", "GBDT", "GradientBoostedTreesRegressor", "DecisionTree", "DecisionTreeClassifier", "DecisionTreeRegressor", "IsolationForest", "KNNImputer", "TFIDF", "BPETokenizer":
            return .cpu
        default:
            return .cpu
        }
    }
    #endif

}
