// swift-tools-version: 6.0
// Peak-memory harness for SwiftLLM loading (G-057) and cached generation (G-056).
// Point `SWIFTSCI_PATH` at the SwiftSci checkout to measure (default: this repository).
import Foundation
import PackageDescription

let sci = ProcessInfo.processInfo.environment["SWIFTSCI_PATH"] ?? "../.."
let package = Package(
    name: "LLMMemory",
    platforms: [.macOS(.v15)],
    dependencies: [
        .package(path: sci),
        .package(url: "https://github.com/ml-explore/mlx-swift.git", exact: "0.33.0"),
    ],
    targets: [
        .executableTarget(name: "LLMMemory", dependencies: [
            .product(name: "SwiftLLM", package: "SwiftSci"),
            .product(name: "MLX", package: "mlx-swift"),
        ]),
    ]
)
