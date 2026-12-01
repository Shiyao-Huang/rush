import AppKit
import SwiftUI
import WebKit

/// The Rush Live web UI in a native WKWebView. Microphone capture is granted only to the local server's origin.
struct WebView: NSViewRepresentable {
    let url: URL

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> WKWebView {
        let cfg = WKWebViewConfiguration()
        cfg.mediaTypesRequiringUserActionForPlayback = []   // Rush's voice plays without an extra click
        cfg.preferences.isElementFullscreenEnabled = false
        // Tell the page it runs inside the app (hides the duplicate wordmark; the window title has it).
        cfg.userContentController.addUserScript(WKUserScript(
            source: "document.documentElement.classList.add('in-app');",
            injectionTime: .atDocumentStart, forMainFrameOnly: true))
        let wv = WKWebView(frame: .zero, configuration: cfg)
        WebViewStore.shared.webView = wv
        wv.uiDelegate = context.coordinator
        wv.navigationDelegate = context.coordinator
        wv.underPageBackgroundColor = .windowBackgroundColor
        wv.allowsBackForwardNavigationGestures = false
        wv.load(URLRequest(url: url))
        return wv
    }

    func updateNSView(_ wv: WKWebView, context: Context) {
        if wv.url?.port != url.port { wv.load(URLRequest(url: url)) }  // server restarted on a new port
    }

    final class Coordinator: NSObject, WKUIDelegate, WKNavigationDelegate {
        func webView(_ webView: WKWebView, requestMediaCapturePermissionFor origin: WKSecurityOrigin,
                     initiatedByFrame frame: WKFrameInfo, type: WKMediaCaptureType,
                     decisionHandler: @escaping (WKPermissionDecision) -> Void) {
            decisionHandler(origin.host == "127.0.0.1" && type == .microphone ? .grant : .deny)
        }

        func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                     decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
            if let u = action.request.url, u.host != "127.0.0.1", action.navigationType == .linkActivated {
                NSWorkspace.shared.open(u)   // external links go to the default browser
                decisionHandler(.cancel)
                return
            }
            decisionHandler(.allow)
        }

        func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String,
                     initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping () -> Void) {
            let a = NSAlert()
            a.messageText = message
            a.runModal()
            completionHandler()
        }
    }
}
