// RushTTS: persistent on-device speech synthesizer for Rush Live.
// stdin : one JSON command per line
//   {"op":"speak","id":"resp_1:0","text":"…","voice":"com.apple.voice.compact.zh-CN.Tingting","rate":0.5}
//   {"op":"cancel","id":"resp_1:0"}   {"op":"cancel_all"}   {"op":"voices"}
// stdout: frames  [u32 LE header_len][header JSON][u32 LE payload_len][payload]
//   header {"t":"ready"} | {"t":"pcm","id":…,"sr":22050} (payload = int16 LE mono)
//          {"t":"done","id":…,"cancelled":bool,"ms":…} | {"t":"voices","voices":[…]} | {"t":"error","msg":…}
import AVFoundation
import Foundation

let out = FileHandle.standardOutput
let outLock = NSLock()

func emit(_ header: [String: Any], _ payload: Data = Data()) {
    guard let h = try? JSONSerialization.data(withJSONObject: header) else { return }
    var frame = Data()
    var hl = UInt32(h.count).littleEndian
    var pl = UInt32(payload.count).littleEndian
    frame.append(Data(bytes: &hl, count: 4)); frame.append(h)
    frame.append(Data(bytes: &pl, count: 4)); frame.append(payload)
    outLock.lock(); out.write(frame); outLock.unlock()
}

struct Job { let id: String; let text: String; let voice: String?; let rate: Float }

final class Speaker {
    let synth = AVSpeechSynthesizer()
    var queue: [Job] = []
    var current: Job?
    var cancelled = Set<String>()
    var started = Date()

    func voicesPayload() -> [[String: Any]] {
        AVSpeechSynthesisVoice.speechVoices().map { v in
            let q: String
            switch v.quality { case .premium: q = "premium"; case .enhanced: q = "enhanced"; default: q = "default" }
            return ["id": v.identifier, "name": v.name, "language": v.language, "quality": q]
        }
    }

    func enqueue(_ j: Job) { queue.append(j); pump() }

    func cancel(_ id: String) {
        cancelled.insert(id)
        queue.removeAll { $0.id == id }
        if current?.id == id { synth.stopSpeaking(at: .immediate); finish(cancelled: true) }
    }

    func cancelAll() {
        for j in queue { cancelled.insert(j.id) }
        queue.removeAll()
        if let c = current { cancelled.insert(c.id); synth.stopSpeaking(at: .immediate); finish(cancelled: true) }
    }

    func pump() {
        guard current == nil, !queue.isEmpty else { return }
        let j = queue.removeFirst()
        current = j
        started = Date()
        let u = AVSpeechUtterance(string: j.text)
        if let vid = j.voice, let v = AVSpeechSynthesisVoice(identifier: vid) { u.voice = v }
        u.rate = j.rate
        let jid = j.id
        synth.write(u) { [weak self] buf in
            DispatchQueue.main.async {
                guard let self = self, self.current?.id == jid else { return }
                guard let pcm = buf as? AVAudioPCMBuffer else { return }
                if pcm.frameLength == 0 { self.finish(cancelled: false); return }
                if self.cancelled.contains(jid) { return }
                let n = Int(pcm.frameLength)
                var data = Data(count: n * 2)
                data.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
                    let dst = raw.bindMemory(to: Int16.self)
                    if let f = pcm.floatChannelData?[0] {
                        for i in 0..<n { dst[i] = Int16(max(-1.0, min(1.0, f[i])) * 32767.0).littleEndian }
                    } else if let s = pcm.int16ChannelData?[0] {
                        for i in 0..<n { dst[i] = s[i].littleEndian }
                    }
                }
                emit(["t": "pcm", "id": jid, "sr": pcm.format.sampleRate], data)
            }
        }
    }

    func finish(cancelled: Bool) {
        guard let c = current else { return }
        emit(["t": "done", "id": c.id, "cancelled": cancelled || self.cancelled.contains(c.id),
              "ms": Date().timeIntervalSince(started) * 1000.0])
        self.cancelled.remove(c.id)
        current = nil
        pump()
    }
}

let speaker = Speaker()

Thread.detachNewThread {
    while let line = readLine(strippingNewline: true) {
        guard let d = line.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
              let op = obj["op"] as? String else {
            emit(["t": "error", "msg": "bad command"]); continue
        }
        DispatchQueue.main.async {
            switch op {
            case "speak":
                let rate = (obj["rate"] as? NSNumber)?.floatValue ?? AVSpeechUtteranceDefaultSpeechRate
                speaker.enqueue(Job(id: obj["id"] as? String ?? UUID().uuidString, text: obj["text"] as? String ?? "",
                                    voice: obj["voice"] as? String, rate: rate))
            case "cancel": speaker.cancel(obj["id"] as? String ?? "")
            case "cancel_all": speaker.cancelAll()
            case "voices": emit(["t": "voices", "voices": speaker.voicesPayload()])
            default: emit(["t": "error", "msg": "unknown op \(op)"])
            }
        }
    }
    exit(0)
}

emit(["t": "ready"])
RunLoop.main.run()
