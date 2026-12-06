import SwiftPreprocessing

/// The device a GPU request resolves to: the GPU where MLX is linked, the CPU where it is not
/// (the `MLX` trait off, visionOS, or the simulator).
#if canImport(MLX) && !targetEnvironment(simulator)
let gpuRoute: ExecutionDevice = .gpu
#else
let gpuRoute: ExecutionDevice = .cpu
#endif
