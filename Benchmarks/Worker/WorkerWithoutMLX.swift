#if !(canImport(MLX) && os(macOS))
import Foundation

/// Entry point when SwiftSci is built without the `MLX` trait, or for iOS and visionOS: the benchmark workloads need
/// MLX and macOS (they start helper processes). For on-device measurements use `Benchmarks/DeviceBench`.
@main struct WorkerWithoutMLX {
    static func main() {
        FileHandle.standardError.write(Data("SwiftSciBenchmarkWorker needs the MLX trait; build without --disable-default-traits.\n".utf8))
        exit(2)
    }
}
#endif
