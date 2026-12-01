import AppKit
import Foundation
import WebKit

/// Runs the bundled Rush Live server (embedded Python + MLX) on a free localhost port and reports when it is ready.
/// Keys come only from the Keychain (Settings); nothing secret is written to disk or bundled.
@MainActor
final class ServerController: ObservableObject {
    static let shared = ServerController()

    enum Phase: Equatable {
        case starting(String)
        case ready(URL)
        case failed(String)
    }

    @Published private(set) var phase: Phase = .starting("正在启动 Rush…")
    private var process: Process?
    private var logHandle: FileHandle?
    let dataDir: URL

    var logURL: URL { dataDir.appendingPathComponent("logs/server.log") }

    private init() {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        dataDir = base.appendingPathComponent("RushLive", isDirectory: true)
        try? FileManager.default.createDirectory(at: dataDir.appendingPathComponent("logs"),
                                                 withIntermediateDirectories: true)
    }

    func start() {
        stop()
        phase = .starting("正在启动 Rush…")
        guard let res = Bundle.main.resourceURL else {
            phase = .failed("找不到应用资源。")
            return
        }
        let python = res.appendingPathComponent("python/bin/python3.12")
        let weights = res.appendingPathComponent("weights")
        let helper = Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers/rush-tts")
        guard FileManager.default.isExecutableFile(atPath: python.path) else {
            phase = .failed("应用内的 Python 运行时缺失，请重新安装 Rush Live。")
            return
        }
        let port = Self.freePort()
        var env: [String: String] = [
            "HOME": NSHomeDirectory(),
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "LANG": "zh_CN.UTF-8",
            "PYTHONPATH": res.appendingPathComponent("app").path,
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "RUSH_WEIGHTS_DIR": weights.path,
            "RUSH_CACHE_DIR": weights.appendingPathComponent("cache").path,
            "RUSH_RUNS_DIR": dataDir.appendingPathComponent("runs").path,
            "RUSH_TTS_BIN": helper.path,
            "RUSH_VOLC_ENV": "",        // no key files: only the Keychain (below)
            "RUSH_GLM_SETTINGS": "",    // never read other apps' settings
            "RUSH_PARENT_PID": String(ProcessInfo.processInfo.processIdentifier),
        ]
        // Models downloaded from the model download service (GB10) live outside the read-only bundle.
        let userWeights = dataDir.appendingPathComponent("weights", isDirectory: true)
        try? FileManager.default.createDirectory(at: userWeights, withIntermediateDirectories: true)
        let bundledQwen = weights.appendingPathComponent("Qwen3.5-0.8B")
        env["RUSH_USER_WEIGHTS_DIR"] = userWeights.path
        env["RUSH_QWEN35_DIR"] = FileManager.default.fileExists(atPath: bundledQwen.path)
            ? bundledQwen.path : userWeights.appendingPathComponent("Qwen3.5-0.8B").path
        env["RUSH_MODEL_SERVER"] = ModelServer.url
        if let k = Keychain.get("VOLC_API_KEY"), !k.isEmpty { env["VOLC_API_KEY"] = k }
        if let k = Keychain.get("ZHIPU_API_KEY"), !k.isEmpty { env["ZHIPU_API_KEY"] = k }

        let p = Process()
        p.executableURL = python
        p.arguments = ["-m", "rushlive.server", "--host", "127.0.0.1", "--port", String(port), "--quant", "w8", "--models", "rush-0.3b"]
        p.environment = env
        p.currentDirectoryURL = dataDir
        FileManager.default.createFile(atPath: logURL.path, contents: nil)
        if let h = try? FileHandle(forWritingTo: logURL) {
            p.standardOutput = h
            p.standardError = h
            logHandle = h
        }
        p.terminationHandler = { proc in
            Task { @MainActor in
                let c = ServerController.shared
                guard c.process === proc else { return }
                switch c.phase {
                case .ready: c.phase = .failed("Rush 服务意外退出（代码 \(proc.terminationStatus)）。")
                case .starting: c.phase = .failed("Rush 服务没能启动（代码 \(proc.terminationStatus)）。")
                case .failed: break
                }
            }
        }
        do {
            try p.run()
        } catch {
            phase = .failed("无法启动内置 Python：\(error.localizedDescription)")
            return
        }
        process = p
        let url = URL(string: "http://127.0.0.1:\(port)/")!
        Task { await self.waitUntilHealthy(url, p) }
    }

    private func waitUntilHealthy(_ url: URL, _ proc: Process) async {
        let health = url.appendingPathComponent("health")
        for i in 0..<240 {  // up to 2 minutes (first launch maps ~1.3 GB of weights)
            guard process === proc, proc.isRunning else { return }
            if let (data, resp) = try? await URLSession.shared.data(from: health),
               (resp as? HTTPURLResponse)?.statusCode == 200,
               let j = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let models = j["models"] as? [String], !models.isEmpty {
                phase = .ready(url)
                return
            }
            if i == 4 { phase = .starting("正在加载模型…") }
            try? await Task.sleep(nanoseconds: 500_000_000)
        }
        phase = .failed("Rush 服务 2 分钟内没有就绪。")
    }

    func stop() {
        guard let p = process else { return }
        process = nil
        if p.isRunning {
            p.terminate()
            let deadline = Date().addingTimeInterval(3)
            while p.isRunning && Date() < deadline { usleep(50_000) }
            if p.isRunning { kill(p.processIdentifier, SIGKILL) }
        }
        try? logHandle?.close()
        logHandle = nil
    }

    func openInBrowser() {
        if case .ready(let url) = phase { NSWorkspace.shared.open(url) }
    }

    func revealLogs() {
        NSWorkspace.shared.activateFileViewerSelecting([logURL])
    }

    static func freePort() -> Int {
        let s = socket(AF_INET, SOCK_STREAM, 0)
        defer { close(s) }
        var addr = sockaddr_in()
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        addr.sin_port = 0
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        _ = withUnsafeMutablePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(s, $0, len) }
        }
        _ = withUnsafeMutablePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { getsockname(s, $0, &len) }
        }
        let port = Int(UInt16(bigEndian: addr.sin_port))
        return port > 0 ? port : 7870
    }
}


/// Where the app downloads models that are not bundled (the internal download service on GB10).
enum ModelServer {
    static let defaultURL = "http://10.11.4.250:8765/v1"
    static var url: String {
        let v = UserDefaults.standard.string(forKey: "modelServer")?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return v.isEmpty ? defaultURL : v
    }
}

/// The live page, so menu commands can drive it.
@MainActor
final class WebViewStore {
    static let shared = WebViewStore()
    weak var webView: WKWebView?

    func run(_ js: String) {
        webView?.evaluateJavaScript("window.rushLive && (\(js))", completionHandler: nil)
    }
}
