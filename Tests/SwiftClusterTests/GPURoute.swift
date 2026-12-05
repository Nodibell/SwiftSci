import SwiftPreprocessing

/// The device a GPU request resolves to: the GPU where MLX is linked, the CPU where it is not
/// (the `MLX` trait off, or iOS and visionOS until MLX is enabled there).
#if canImport(MLX)
let gpuRoute: ExecutionDevice = .gpu
#else
let gpuRoute: ExecutionDevice = .cpu
#endif
