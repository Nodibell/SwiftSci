// swift-tools-version: 6.3

import PackageDescription

let globalSwiftSettings: [SwiftSetting] = [
    .enableUpcomingFeature("ExistentialAny")
]

let globalCSettings: [CSetting] = [
    .define("ACCELERATE_NEW_LAPACK")
]

/// Where MLX is linked: macOS and iOS with the `MLX` trait on (decision D2: measured on an iPhone 15 Pro, step 13).
/// visionOS is not linked: it has not been tested on a device (no device available), so it uses the CPU path. On the iOS simulator MLX cannot start; `HardwareRouter` routes to the CPU there.
let mlxCondition: TargetDependencyCondition? = .when(platforms: [.macOS, .iOS], traits: ["MLX"])

let package = Package(
    name: "SwiftSci",
    platforms: [
        .macOS(.v26), .iOS(.v26), .visionOS(.v26),
    ],
    products: [
        .library(name: "SwiftDataFrame",     targets: ["SwiftDataFrame"]),
        .library(name: "SwiftStats",         targets: ["SwiftStats"]),
        .library(name: "SwiftPreprocessing", targets: ["SwiftPreprocessing"]),
        .library(name: "SwiftML",            targets: ["SwiftML"]),
        .library(name: "SwiftCluster",       targets: ["SwiftCluster"]),
        .library(name: "SwiftNLP",           targets: ["SwiftNLP"]),
        .library(name: "SwiftOptimize",      targets: ["SwiftOptimize"]),
        .library(name: "SwiftForecast",      targets: ["SwiftForecast"]),
        .library(name: "SwiftLLM",           targets: ["SwiftLLM"]),
        .library(name: "SwiftExplain",       targets: ["SwiftExplain"]),
        .library(name: "SwiftVisualization", targets: ["SwiftVisualization"]),
        .library(name: "SwiftSafeTensors",   targets: ["SwiftSafeTensors"]),
        .library(name: "SwiftVision",        targets: ["SwiftVision"]),
        .library(name: "SwiftYOLO",          targets: ["SwiftYOLO"]),
        .library(name: "SwiftDatabase",      targets: ["SwiftDatabase"]),
        .library(name: "SwiftAgent",         targets: ["SwiftAgent"]),
        .library(name: "SwiftWorkflow",      targets: ["SwiftWorkflow"]),
        .executable(name: "swiftsci",        targets: ["SwiftSciCLI"]),
        .executable(name: "ScientificWorkflow", targets: ["ScientificWorkflow"]),
    ],
    // MLX (Apple Silicon GPU) is behind a default-on trait (4.0 decision D1). Disable it with
    // `traits: []` on the package dependency, or `--disable-default-traits` on the command line, for a CPU-only build.
    // MLX links on macOS and iOS (decision D2, step 13); visionOS (not tested on a device) uses the CPU path.
    traits: [
        .trait(name: "MLX", description: "Apple Silicon GPU acceleration through mlx-swift (macOS and iOS)."),
        .default(enabledTraits: ["MLX"]),
    ],
    dependencies: [
        .package(
            url: "https://github.com/apple/swift-argument-parser.git",
            from: "1.3.0"
        ),
        .package(
            url: "https://github.com/google/flatbuffers.git",
            exact: "25.2.10"
        ),
        .package(
            url: "https://github.com/apache/arrow-swift.git",
            from: "21.0.0"
        ),
        .package(
            url: "https://github.com/ml-explore/mlx-swift.git",
            from: "0.33.0"
        ),
        .package(
            url: "https://github.com/swiftlang/swift-docc-plugin",
            from: "1.3.0"
        ),
    ],

    targets: [
        // ── SwiftDataFrame ──────────────────────────────────────────────
        .target(
            name: "SwiftDataFrame",
            dependencies: [
                .product(name: "Arrow", package: "arrow-swift"),
                .product(name: "FlatBuffers", package: "flatbuffers"),
            ],
            path: "Sources/SwiftDataFrame",
            resources: [
                .process("SwiftDataFrame.docc")
            ],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),
        .testTarget(
            name: "SwiftDataFrameTests",
            dependencies: ["SwiftDataFrame"],
            path: "Tests/SwiftDataFrameTests",
            resources: [.copy("Fixtures/ParquetInterop")],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),

        // ── SwiftStats ───────────────────────────────────────────────────
        .target(
            name: "SwiftStats",
            dependencies: ["SwiftDataFrame"],
            path: "Sources/SwiftStats",
            resources: [
                .process("SwiftStats.docc")
            ],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings,
            linkerSettings: [
                .linkedFramework("Accelerate"),
            ]

        ),
        .testTarget(
            name: "SwiftStatsTests",
            dependencies: ["SwiftStats"],
            path: "Tests/SwiftStatsTests",
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),

        // ── SwiftPreprocessing ────────────────────────────────────────────
        .target(
            name: "SwiftPreprocessing",
            dependencies: [
                "SwiftDataFrame",
                "SwiftStats",
                .product(name: "MLX", package: "mlx-swift",
                         condition: mlxCondition),
            ],
            path: "Sources/SwiftPreprocessing",
            resources: [
                .process("SwiftPreprocessing.docc")
            ],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings,
            linkerSettings: [
                .linkedFramework("Accelerate"),
            ]
        ),
        .testTarget(
            name: "SwiftPreprocessingTests",
            dependencies: ["SwiftPreprocessing"],
            path: "Tests/SwiftPreprocessingTests",
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),

        // ── SwiftML ──────────────────────────────────────────────────────
        .target(
            name: "SwiftML",
            dependencies: [
                "SwiftDataFrame",
                "SwiftPreprocessing",
                .product(name: "MLX",   package: "mlx-swift",
                         condition: mlxCondition),
                .product(name: "MLXNN", package: "mlx-swift",
                         condition: mlxCondition),
            ],
            path: "Sources/SwiftML",
            resources: [
                .process("SwiftML.docc")
            ],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings,
            linkerSettings: [
                .linkedFramework("Accelerate"),
            ]
        ),
        .testTarget(
            name: "SwiftMLTests",
            dependencies: ["SwiftML"],
            path: "Tests/SwiftMLTests",
            resources: [.copy("Fixtures/CoreMLFloat16")],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),

        // ── SwiftCluster ─────────────────────────────────────────────────
        .target(
            name: "SwiftCluster",
            dependencies: [
                "SwiftDataFrame",
                "SwiftStats",
                "SwiftPreprocessing",
                .product(name: "MLX", package: "mlx-swift",
                         condition: mlxCondition),
            ],
            path: "Sources/SwiftCluster",
            resources: [
                .process("SwiftCluster.docc")
            ],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings,
            linkerSettings: [
                .linkedFramework("Accelerate"),
            ]
        ),
        .testTarget(
            name: "SwiftClusterTests",
            dependencies: ["SwiftCluster", "SwiftPreprocessing"],
            path: "Tests/SwiftClusterTests",
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),

        // ── SwiftNLP ─────────────────────────────────────────────────────
        .target(
            name: "SwiftNLP",
            dependencies: [
                "SwiftDataFrame",
                "SwiftML",
            ],

            path: "Sources/SwiftNLP",
            resources: [
                .process("SwiftNLP.docc")
            ],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),
        .testTarget(
            name: "SwiftNLPTests",
            dependencies: ["SwiftNLP"],
            path: "Tests/SwiftNLPTests",
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),

        // ── SwiftOptimize ────────────────────────────────────────────────
        .target(
            name: "SwiftOptimize",
            dependencies: [
                "SwiftDataFrame",
                "SwiftML",
            ],
            path: "Sources/SwiftOptimize",
            resources: [
                .process("SwiftOptimize.docc")
            ],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),
        .testTarget(
            name: "SwiftOptimizeTests",
            dependencies: ["SwiftOptimize"],
            path: "Tests/SwiftOptimizeTests",
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),

        // ── SwiftForecast ────────────────────────────────────────────────
        .target(
            name: "SwiftForecast",
            dependencies: [
                "SwiftDataFrame",
                "SwiftStats",
            ],
            path: "Sources/SwiftForecast",
            resources: [
                .process("SwiftForecast.docc")
            ],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings,
            linkerSettings: [
                .linkedFramework("Accelerate"),
            ]
        ),
        .testTarget(
            name: "SwiftForecastTests",
            dependencies: ["SwiftForecast"],
            path: "Tests/SwiftForecastTests",
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
            
        ),

        // ── SwiftSafeTensors ─────────────────────────────────────────────
        // Reads and writes the SafeTensors format in plain Swift, without MLX. Shared by
        // SwiftLLM (checkpoints) and SwiftVision (YOLOX weights).
        .target(
            name: "SwiftSafeTensors",
            dependencies: [],
            path: "Sources/SwiftSafeTensors",
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),
        .testTarget(
            name: "SwiftSafeTensorsTests",
            dependencies: ["SwiftSafeTensors"],
            path: "Tests/SwiftSafeTensorsTests",
            resources: [.copy("Fixtures")],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),

        // ── SwiftLLM ─────────────────────────────────────────────────────
        .target(
            name: "SwiftLLM",
            dependencies: [
                "SwiftNLP",
                "SwiftSafeTensors",
                .product(name: "MLX",   package: "mlx-swift",
                         condition: mlxCondition),
                .product(name: "MLXNN", package: "mlx-swift",
                         condition: mlxCondition),
            ],
            path: "Sources/SwiftLLM",
            // Reference copy only: QuantizedLinear compiles the kernel from its inline source at runtime.
            exclude: ["Kernels/QuantizedGEMM.metal"],
            resources: [
                .process("SwiftLLM.docc")
            ],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),
        .testTarget(
            name: "SwiftLLMTests",
            dependencies: ["SwiftLLM"],
            path: "Tests/SwiftLLMTests",
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
            
        ),

        // ── SwiftExplain ─────────────────────────────────────────────────
        .target(
            name: "SwiftExplain",
            dependencies: [
                "SwiftML",
                "SwiftStats",
                "SwiftPreprocessing",
            ],
            path: "Sources/SwiftExplain",
            resources: [
                .process("SwiftExplain.docc")
            ],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),
        .testTarget(
            name: "SwiftExplainTests",
            dependencies: ["SwiftExplain"],
            path: "Tests/SwiftExplainTests",
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),

        // ── SwiftVisualization ─────────────────────────────────────────────
        .target(
            name: "SwiftVisualization",
            dependencies: [
                "SwiftDataFrame",
                "SwiftStats",
            ],
            path: "Sources/SwiftVisualization",
            resources: [
                .process("SwiftVisualization.docc")
            ],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),
        .testTarget(
            name: "SwiftVisualizationTests",
            dependencies: ["SwiftVisualization"],
            path: "Tests/SwiftVisualizationTests",
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),

        // ── SwiftVision ──────────────────────────────────────────────────
        .target(
            name: "SwiftVision",
            dependencies: [
                "SwiftDataFrame",
                "SwiftML",
                "SwiftPreprocessing",
                "SwiftSafeTensors",
                .product(name: "MLX",   package: "mlx-swift", condition: mlxCondition),
                .product(name: "MLXNN", package: "mlx-swift", condition: mlxCondition),
            ],
            path: "Sources/SwiftVision",
            resources: [
                .process("SwiftVision.docc")
            ],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),
        .testTarget(
            name: "SwiftVisionTests",
            dependencies: ["SwiftVision", "SwiftSafeTensors"],
            path: "Tests/SwiftVisionTests",
            resources: [.copy("Fixtures")],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),

        // ── SwiftYOLO ────────────────────────────────────────────────────
        // YOLOv8 and YOLO11: a Swift/MLX port of Ultralytics YOLO, licensed under the GNU AGPL-3.0
        // (see NOTICE). Kept out of SwiftVision, which is MIT (YOLOX: Apache-2.0).
        .target(
            name: "SwiftYOLO",
            dependencies: [
                "SwiftVision",
                "SwiftML",
                "SwiftPreprocessing",
                "SwiftSafeTensors",
                .product(name: "MLX",   package: "mlx-swift", condition: mlxCondition),
                .product(name: "MLXNN", package: "mlx-swift", condition: mlxCondition),
            ],
            path: "Sources/SwiftYOLO",
            resources: [
                .process("SwiftYOLO.docc")
            ],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),
        .testTarget(
            name: "SwiftYOLOTests",
            dependencies: ["SwiftYOLO", "SwiftVision"],
            path: "Tests/SwiftYOLOTests",
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),

        // ── SwiftDatabase ────────────────────────────────────────────────
        .target(
            name: "SwiftDatabase",
            dependencies: [
                "SwiftDataFrame",
            ],
            path: "Sources/SwiftDatabase",
            resources: [
                .process("SwiftDatabase.docc")
            ],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings,
            linkerSettings: [
                .linkedLibrary("sqlite3"),
            ]
        ),
        .testTarget(
            name: "SwiftDatabaseTests",
            dependencies: ["SwiftDatabase"],
            path: "Tests/SwiftDatabaseTests",
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),

        // ── SwiftAgent ───────────────────────────────────────────────────
        .target(
            name: "SwiftAgent",
            dependencies: [
                "SwiftDataFrame",
                "SwiftStats",
                "SwiftPreprocessing",
                "SwiftML",
                "SwiftCluster",
                "SwiftOptimize",
                "SwiftForecast",
                "SwiftExplain",
                "SwiftNLP",
                "SwiftVision",
                "SwiftDatabase",
                "SwiftVisualization",
                "SwiftLLM",
            ],
            path: "Sources/SwiftAgent",
            resources: [
                .process("SwiftAgent.docc")
            ],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings,
            linkerSettings: [
                .linkedLibrary("sqlite3"),
                .linkedFramework("Accelerate"),
            ]
        ),
        .testTarget(
            name: "SwiftAgentTests",
            dependencies: [
                "SwiftAgent",
                "SwiftDataFrame",
                "SwiftStats",
                "SwiftPreprocessing",
                "SwiftML",
                "SwiftCluster",
                "SwiftOptimize",
                "SwiftForecast",
                "SwiftExplain",
                "SwiftNLP",
                "SwiftVision",
                "SwiftDatabase",
                "SwiftVisualization",
                "SwiftLLM",
            ],
            path: "Tests/SwiftAgentTests",
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings,
            linkerSettings: [
                .linkedLibrary("sqlite3"),
                .linkedFramework("Accelerate"),
            ]
        ),

        .target(
            name: "SwiftSciBenchmarkSupport",
            path: "Benchmarks/Support"
        ),
        .executableTarget(
            name: "SwiftSciBenchmarkWorker",
            dependencies: ["SwiftSciBenchmarkSupport", "SwiftDataFrame", "SwiftStats", "SwiftPreprocessing", "SwiftOptimize", "SwiftNLP", "SwiftDatabase", "SwiftAgent", "SwiftVision", "SwiftYOLO", "SwiftML", "SwiftCluster", "SwiftForecast", "SwiftExplain", "SwiftLLM", "SwiftVisualization", "SwiftWorkflow",
                .product(name: "MLX", package: "mlx-swift", condition: mlxCondition),
                .product(name: "MLXNN", package: "mlx-swift", condition: mlxCondition)],
            path: "Benchmarks/Worker",
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),
        .testTarget(
            name: "SwiftSciBenchmarkSupportTests",
            dependencies: ["SwiftSciBenchmarkSupport"],
            path: "Tests/SwiftSciBenchmarkSupportTests"
        ),

        .target(
            name: "SwiftWorkflow",
            dependencies: ["SwiftDataFrame", "SwiftPreprocessing", "SwiftCluster", "SwiftML", "SwiftOptimize"],
            path: "Sources/SwiftWorkflow",
            resources: [
                .process("SwiftWorkflow.docc")
            ],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),
        .testTarget(
            name: "SwiftWorkflowTests",
            dependencies: ["SwiftWorkflow", "SwiftDataFrame", "SwiftPreprocessing", "SwiftCluster", "SwiftML", "SwiftOptimize"],
            path: "Tests/SwiftWorkflowTests",
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),
        .executableTarget(
            name: "ScientificWorkflow",
            dependencies: [
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
                "SwiftDataFrame", "SwiftWorkflow", "SwiftOptimize"
            ],
            path: "Examples/NumericalWorkflow",
            exclude: ["README.md", "verify.py", "verify-persistence.py"],
            resources: [.copy("Data")],
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),

        // ── SwiftSciCLI ──────────────────────────────────────────────
        .executableTarget(
            name: "SwiftSciCLI",
            dependencies: [
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
                "SwiftDataFrame",
                "SwiftML"
            ],
            path: "Sources/SwiftSciCLI",
            cSettings: globalCSettings,
            swiftSettings: globalSwiftSettings
        ),
    ]
)
