import Foundation
#if os(iOS) || os(visionOS)
import os
#endif

/// A snapshot of the device conditions that affect on-device training: thermal state,
/// Low Power Mode and the memory the process can still allocate.
///
/// ``HardwareRouter`` consults these conditions during `.auto` routing, falling back to `.cpu`
/// when ``isConstrained`` is `true` or when ``availableMemory`` is below
/// ``HardwareRouter/minimumAvailableMemoryForGPU``. You can also read them directly to adapt
/// your own work, for example to pause training when ``isConstrained`` is `true`.
public struct ComputeConditions: Sendable, Equatable {
    /// The system's thermal state.
    public var thermalState: ProcessInfo.ThermalState
    /// Whether Low Power Mode is on.
    public var isLowPowerModeEnabled: Bool
    /// Bytes the process can still allocate before iOS or visionOS terminates it, or `nil`
    /// where the system reports no such limit (macOS).
    public var availableMemory: Int?

    /// Creates a snapshot from explicit values.
    /// - Parameters:
    ///   - thermalState: The thermal state.
    ///   - isLowPowerModeEnabled: Whether Low Power Mode is on.
    ///   - availableMemory: Bytes the process can still allocate, or `nil` if unknown.
    public init(thermalState: ProcessInfo.ThermalState, isLowPowerModeEnabled: Bool, availableMemory: Int?) {
        self.thermalState = thermalState
        self.isLowPowerModeEnabled = isLowPowerModeEnabled
        self.availableMemory = availableMemory
    }

    /// The conditions now, read from `ProcessInfo` and, on iOS and visionOS, `os_proc_available_memory()`.
    public static func current() -> ComputeConditions {
        let info = ProcessInfo.processInfo
        #if os(iOS) || os(visionOS)
        let available: Int? = Int(os_proc_available_memory())
        #else
        let available: Int? = nil
        #endif
        return ComputeConditions(thermalState: info.thermalState,
                                 isLowPowerModeEnabled: info.isLowPowerModeEnabled,
                                 availableMemory: available)
    }

    /// Whether the device is hot (`.serious` or `.critical`) or in Low Power Mode.
    public var isConstrained: Bool {
        isLowPowerModeEnabled || thermalState == .serious || thermalState == .critical
    }

    /// The largest MLX buffer cache, in bytes, that leaves room for new allocations: a quarter
    /// of ``availableMemory``, or `nil` when available memory is unknown.
    public var recommendedBufferCacheLimit: Int? {
        availableMemory.map { max(0, $0) / 4 }
    }

    /// `limit`, lowered to ``recommendedBufferCacheLimit`` when that is smaller. Trainers apply this to their
    /// configured cache limit, so on iOS and visionOS the cache never takes more than a quarter of available memory.
    /// - Parameter limit: The requested MLX buffer-cache limit in bytes.
    /// - Returns: The limit to apply.
    public func cappedBufferCacheLimit(_ limit: Int) -> Int {
        recommendedBufferCacheLimit.map { min(limit, $0) } ?? limit
    }

    /// The cache limit to set given the `current` one: the recommended limit when it is lower,
    /// otherwise `nil` (leave the current limit alone).
    /// - Parameter current: The current MLX buffer-cache limit in bytes.
    /// - Returns: The lower limit to set, or `nil` if the current one already fits.
    public func bufferCacheLimit(lowering current: Int) -> Int? {
        guard let recommended = recommendedBufferCacheLimit, recommended < current else { return nil }
        return recommended
    }
}
