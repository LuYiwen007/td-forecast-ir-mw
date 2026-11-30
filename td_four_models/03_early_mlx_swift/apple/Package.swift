// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "TDEarlyFusionModelStandalone",
    platforms: [.macOS(.v14)],
    products: [.executable(name: "td-mlx", targets: ["TDMLX"])],
    dependencies: [.package(path: "third_party/mlx-swift")],
    targets: [.executableTarget(name: "TDMLX", dependencies: [
        .product(name: "MLX", package: "mlx-swift"),
        .product(name: "MLXNN", package: "mlx-swift"),
        .product(name: "MLXOptimizers", package: "mlx-swift"),
        .product(name: "MLXRandom", package: "mlx-swift"),
    ])],
    swiftLanguageModes: [.v5]
)
