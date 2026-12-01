// Renders the Rush Live app icon (dark squircle + the UI's gradient orb) into an .iconset for iconutil.
//   swift packaging/make_icon.swift build/AppIcon.iconset
import AppKit

let out = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)

func render(_ px: Int) -> Data {
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: px, pixelsHigh: px, bitsPerSample: 8,
                               samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                               bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let s = CGFloat(px)
    let inset = s * 0.098                       // Big Sur icon grid: 824/1024 body
    let body = NSRect(x: inset, y: inset, width: s - 2 * inset, height: s - 2 * inset)
    let shape = NSBezierPath(roundedRect: body, xRadius: body.width * 0.225, yRadius: body.width * 0.225)
    NSGradient(colors: [NSColor(red: 0.08, green: 0.09, blue: 0.13, alpha: 1),
                        NSColor(red: 0.02, green: 0.02, blue: 0.04, alpha: 1)])!.draw(in: shape, angle: -90)
    let r = body.width * 0.30
    let c = NSPoint(x: s / 2, y: s / 2)
    let glow = NSGradient(colors: [NSColor(red: 0.66, green: 0.34, blue: 0.97, alpha: 0.35), .clear])!
    glow.draw(fromCenter: c, radius: 0, toCenter: c, radius: r * 1.7, options: [])
    let orb = NSBezierPath(ovalIn: NSRect(x: c.x - r, y: c.y - r, width: 2 * r, height: 2 * r))
    let grad = NSGradient(colorsAndLocations:
        (NSColor.white, 0.0), (NSColor(red: 1, green: 0.56, blue: 0.69, alpha: 1), 0.35),
        (NSColor(red: 0.66, green: 0.34, blue: 0.97, alpha: 1), 0.7), (NSColor(red: 0.17, green: 0.4, blue: 1, alpha: 1), 1.0))!
    NSGraphicsContext.saveGraphicsState()
    orb.addClip()
    grad.draw(fromCenter: NSPoint(x: c.x - r * 0.24, y: c.y + r * 0.32), radius: 0, toCenter: c, radius: r * 1.25, options: [.drawsAfterEndingLocation])
    NSGraphicsContext.restoreGraphicsState()
    NSGraphicsContext.restoreGraphicsState()
    return rep.representation(using: .png, properties: [:])!
}

for (name, px) in [("16x16", 16), ("16x16@2x", 32), ("32x32", 32), ("32x32@2x", 64), ("128x128", 128),
                   ("128x128@2x", 256), ("256x256", 256), ("256x256@2x", 512), ("512x512", 512), ("512x512@2x", 1024)] {
    try! render(px).write(to: out.appendingPathComponent("icon_\(name).png"))
}
print("iconset ->", out.path)
