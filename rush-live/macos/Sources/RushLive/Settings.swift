import Security
import SwiftUI

/// API keys live only in this Mac's Keychain (this device only). They are never written to files or bundled.
enum Keychain {
    static let service = "dev.rushlive.RushLive"

    static func get(_ account: String) -> String? {
        let q: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecReturnData as String: true,
            kSecMatchLimit as String: kSecMatchLimitOne,
        ]
        var out: CFTypeRef?
        guard SecItemCopyMatching(q as CFDictionary, &out) == errSecSuccess, let d = out as? Data else { return nil }
        return String(data: d, encoding: .utf8)
    }

    static func set(_ account: String, _ value: String) {
        let base: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
        ]
        SecItemDelete(base as CFDictionary)
        let v = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !v.isEmpty else { return }
        var add = base
        add[kSecValueData as String] = Data(v.utf8)
        add[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        SecItemAdd(add as CFDictionary, nil)
    }
}

struct SettingsView: View {
    @EnvironmentObject var server: ServerController
    @State private var volc = Keychain.get("VOLC_API_KEY") ?? ""
    @State private var zhipu = Keychain.get("ZHIPU_API_KEY") ?? ""
    @State private var saved = false
    @State private var modelServer = UserDefaults.standard.string(forKey: "modelServer") ?? ""

    var body: some View {
        Form {
            Section {
                SecureField("火山引擎 API Key", text: $volc)
                Text("填写后可以选用豆包云端音色；不填则使用本机音色（离线、延迟最低）。")
                    .font(.footnote).foregroundStyle(.secondary)
            } header: {
                Text("语音合成")
            }
            Section {
                SecureField("智谱 GLM Coding Plan Key", text: $zhipu)
                Text("填写后，问天气、新闻、股价这类实时问题时会先联网搜索。")
                    .font(.footnote).foregroundStyle(.secondary)
            } header: {
                Text("联网搜索")
            }
            Section {
                TextField("下载服务地址", text: $modelServer, prompt: Text(ModelServer.defaultURL))
                Text("应用内置 Rush-0.3B；Rush-0.8B 和 Edge 从这里下载（公司内网的 GB10）。下载的文件逐个校验 SHA-256，保存在 ~/Library/Application Support/RushLive/weights。")
                    .font(.footnote).foregroundStyle(.secondary)
            } header: {
                Text("模型下载")
            }
            Section {
                Text("密钥只保存在这台 Mac 的钥匙串里，不会写入任何文件，也不会随应用分发。")
                    .font(.footnote).foregroundStyle(.secondary)
                HStack {
                    if saved { Label("已保存，服务已重启", systemImage: "checkmark.circle.fill").foregroundStyle(.green) }
                    Spacer()
                    Button("保存并重启服务") {
                        Keychain.set("VOLC_API_KEY", volc)
                        Keychain.set("ZHIPU_API_KEY", zhipu)
                        UserDefaults.standard.set(modelServer.trimmingCharacters(in: .whitespacesAndNewlines), forKey: "modelServer")
                        server.start()
                        saved = true
                    }
                    .keyboardShortcut(.defaultAction)
                }
            }
        }
        .formStyle(.grouped)
        .frame(width: 480)
        .padding(.vertical, 8)
    }
}
