import AppKit
import SwiftUI

@main
struct RushLiveApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate

    var body: some Scene {
        Window("Rush Live", id: "main") {
            ContentView()
                .environmentObject(ServerController.shared)
                .frame(minWidth: 420, idealWidth: 1000, minHeight: 600, idealHeight: 760)
        }
        .defaultSize(width: 1000, height: 760)
        .commands {
            CommandMenu("对话") {
                Button("开始 / 结束对话") { WebViewStore.shared.run("window.rushLive.toggleConversation()") }
                    .keyboardShortcut(.return, modifiers: [.command])
                Button("仅文字回复（不出声）") { WebViewStore.shared.run("window.rushLive.setTextOnly(!window.rushLive.textOnly)") }
                    .keyboardShortcut("t", modifiers: [.command, .shift])
                Button("麦克风静音") { WebViewStore.shared.run("window.rushLive.toggleMute()") }
                    .keyboardShortcut("m", modifiers: [.command, .shift])
                Divider()
                Button("检查器") { WebViewStore.shared.run("window.rushLive.toggleInspector()") }
                    .keyboardShortcut("i", modifiers: [.command])
                Button("模型…") { WebViewStore.shared.run("window.rushLive.modelMenu.toggle()") }
                    .keyboardShortcut("l", modifiers: [.command, .shift])
            }
            CommandMenu("Rush") {
                Button("在浏览器中打开") { ServerController.shared.openInBrowser() }
                    .keyboardShortcut("o", modifiers: [.command, .shift])
                Button("重启服务") { ServerController.shared.start() }
                    .keyboardShortcut("r", modifiers: [.command, .shift])
                Divider()
                Button("显示日志") { ServerController.shared.revealLogs() }
            }
        }
        Settings {
            SettingsView().environmentObject(ServerController.shared)
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        MainActor.assumeIsolated { ServerController.shared.start() }
    }

    func applicationWillTerminate(_ notification: Notification) {
        MainActor.assumeIsolated { ServerController.shared.stop() }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

struct ContentView: View {
    @EnvironmentObject var server: ServerController

    var body: some View {
        ZStack {
            switch server.phase {
            case .ready(let url):
                WebView(url: url).transition(.opacity)
            case .starting(let message):
                StartingView(message: message)
            case .failed(let message):
                FailedView(message: message)
            }
        }
        .animation(.easeInOut(duration: 0.35), value: server.phase)
    }
}

/// Matches the web UI's orb so the hand-off from native to web is seamless.
struct Orb: View {
    @State private var breathe = false

    var body: some View {
        Circle()
            .fill(RadialGradient(colors: [.white, Color(red: 1, green: 0.56, blue: 0.69),
                                          Color(red: 0.66, green: 0.34, blue: 0.97), Color(red: 0.17, green: 0.4, blue: 1)],
                                 center: UnitPoint(x: 0.38, y: 0.34), startRadius: 2, endRadius: 120))
            .frame(width: 150, height: 150)
            .blur(radius: 1.5)
            .scaleEffect(breathe ? 1.04 : 0.96)
            .opacity(0.9)
            .animation(.easeInOut(duration: 1.6).repeatForever(autoreverses: true), value: breathe)
            .onAppear { breathe = true }
    }
}

struct StartingView: View {
    let message: String

    var body: some View {
        VStack(spacing: 26) {
            Orb()
            Text(message).font(.system(size: 15)).foregroundStyle(.secondary)
            ProgressView().controlSize(.small)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

struct FailedView: View {
    let message: String
    @EnvironmentObject var server: ServerController

    var body: some View {
        VStack(spacing: 18) {
            Image(systemName: "exclamationmark.triangle.fill").font(.system(size: 34)).foregroundStyle(.orange)
            Text(message).font(.system(size: 15)).multilineTextAlignment(.center)
            HStack(spacing: 12) {
                Button("重试") { server.start() }.keyboardShortcut(.defaultAction)
                Button("显示日志") { server.revealLogs() }
            }
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}
