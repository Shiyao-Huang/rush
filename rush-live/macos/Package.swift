// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "RushLive",
    platforms: [.macOS(.v15)],
    products: [.executable(name: "RushLive", targets: ["RushLive"])],
    targets: [
        .executableTarget(name: "RushLive", path: "Sources/RushLive",
                          swiftSettings: [.swiftLanguageMode(.v5)]),
    ]
)
