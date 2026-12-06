#if !canImport(MLX)
import Foundation

/// Entry point when SwiftSci is built without the `MLX` trait: the benchmark workloads need MLX.
@main struct WorkerWithoutMLX {
    static func main() {
        FileHandle.standardError.write(Data("SwiftSciBenchmarkWorker needs the MLX trait; build without --disable-default-traits.\n".utf8))
        exit(2)
    }
}
#endif
