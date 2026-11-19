// swift-tools-version: 6.4
// Package.swift - Haru-4B (higurashi-ai) real-time full-duplex spoken dialogue for Apple Silicon (MLX)
// Copyright 2026 Vincent Gourbin

import PackageDescription

let package = Package(
    name: "HaruSwift",
    platforms: [.macOS(.v15), .iOS(.v27)],
    products: [
        // MARK: - Libraries
        /// Configuration, weights, models (backbone, codec, MeanFlow head) and the duplex session.
        .library(name: "HaruCore", targets: ["HaruCore"]),
        /// Core Audio duplex I/O, playback schedule, reply latency (upstream's client, Apache-2.0).
        .library(name: "HaruAudio", targets: ["HaruAudio"]),
        // MARK: - CLI Tools
        .executable(name: "haru", targets: ["HaruCLI"]),
        /// macOS app: talk with Haru (card, voice, devices, live transcript); package with Scripts/package-app.sh.
        .executable(name: "haru-studio", targets: ["HaruStudio"]),
    ],
    dependencies: [
        // Same validated range as sperid-swift-mlx: host apps (Fluxforge Studio) pin 0.31.6 exact.
        // Widen the upper bound only after the full real-weight run.
        .package(url: "https://github.com/ml-explore/mlx-swift", "0.31.6"..<"0.33.0"),
        .package(url: "https://github.com/apple/swift-argument-parser", from: "1.8.2"),
        .package(url: "https://github.com/VincentGourbin/swift-mlx-profiler", from: "1.5.1"),
        // Tokenizers only (tokenizer.json of the checkpoint), from Jalon 0 card T-0.4.
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.3.3"),
    ],
    targets: [
        // MARK: - Libraries
        .target(
            name: "HaruCore",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "MLXProfiler", package: "swift-mlx-profiler"),
            ],
            // Upstream card templates and example cards (Apache-2.0, higurashi-ai/Haru @ 7fe6b76).
            resources: [.copy("Resources/Cards")]
        ),
        .target(name: "HaruAudio"),
        // MARK: - CLI Tools
        .executableTarget(
            name: "HaruCLI",
            dependencies: [
                "HaruCore",
                "HaruAudio",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ]
        ),
        .executableTarget(
            name: "HaruStudio",
            dependencies: ["HaruCore", "HaruAudio", .product(name: "MLX", package: "mlx-swift")],
            exclude: ["Info.plist"]
        ),
        // MARK: - Tests
        .testTarget(
            name: "HaruTests",
            dependencies: ["HaruCore"],
            resources: [.copy("Fixtures")]
        ),
    ]
)
