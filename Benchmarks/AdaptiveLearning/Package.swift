// swift-tools-version: 6.3
import PackageDescription

let package = Package(
    name: "AdaptiveLearningBench",
    platforms: [.macOS(.v26)],
    dependencies: [
        .package(path: "../..", traits: [])
    ],
    targets: [
        .executableTarget(
            name: "AdaptiveBench",
            dependencies: [
                .product(name: "SwiftDataFrame", package: "SwiftSci"),
                .product(name: "SwiftPreprocessing", package: "SwiftSci"),
                .product(name: "SwiftML", package: "SwiftSci"),
                .product(name: "SwiftForecast", package: "SwiftSci"),
                .product(name: "SwiftOptimize", package: "SwiftSci"),
                .product(name: "SwiftWorkflow", package: "SwiftSci")
            ]
        )
    ]
)
