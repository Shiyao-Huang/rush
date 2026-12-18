"""On-device TTS for Rush Live: a persistent native AVSpeechSynthesizer helper (macOS)."""
from __future__ import annotations

import json
import os
import queue
import re
import struct
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np
from scipy.signal import resample_poly

from ..paths import CACHE_DIR, TTS_SWIFT_SRC

QUALITY_RANK = {"premium": 3, "enhanced": 2, "default": 1}
_CJK = re.compile(r"[㐀-鿿豈-﫿]")
_STRIP = re.compile(r"[*#`_~>|\[\]{}<>]|[\U0001F300-\U0001FAFF☀-➿]")


def language_of(text: str) -> str:
    cjk = len(_CJK.findall(text))
    letters = len(re.findall(r"[A-Za-z]", text))
    return "zh" if cjk >= max(1, letters // 4) else "en"


def speakable(text: str) -> str:
    return re.sub(r"\s+", " ", _STRIP.sub(" ", text)).strip()


def _binary() -> Path:
    if os.environ.get("RUSH_TTS_BIN"):  # the Mac app ships a prebuilt, signed helper
        return Path(os.environ["RUSH_TTS_BIN"])
    exe = CACHE_DIR / "bin" / "rush-tts"
    if exe.exists() and not TTS_SWIFT_SRC.exists():
        return exe
    if not exe.exists() or exe.stat().st_mtime < TTS_SWIFT_SRC.stat().st_mtime:
        exe.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["swiftc", "-O", str(TTS_SWIFT_SRC), "-o", str(exe)], check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return exe


class RushTTS:
    """Thread-safe client. synthesize(text) -> int16 PCM at `out_rate` (whole segment, resampled once)."""

    def __init__(self, out_rate: int = 24000) -> None:
        self.out_rate = out_rate
        self.proc = subprocess.Popen([str(_binary())], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, bufsize=0)
        self._wlock = threading.Lock()
        self._jobs: Dict[str, "queue.Queue"] = {}
        self._voices_q: "queue.Queue" = queue.Queue()
        self._ready = threading.Event()
        threading.Thread(target=self._reader, daemon=True, name="rush-tts-reader").start()
        if not self._ready.wait(10):
            raise RuntimeError("rush-tts helper did not start")
        self.voices = self._list_voices()
        self._seq = 0

    def warmup(self) -> None:
        """First use of a voice costs ~0.4-0.6 s (asset load); pay it at startup, not on the first reply."""
        for lang, txt in (("zh", "你好。"), ("en", "Hello.")):
            v = self.pick_voice(lang)
            if v:
                self.synthesize(txt, v["id"])

    # ---------------------------------------------------------------- plumbing
    def _send(self, obj: dict) -> None:
        with self._wlock:
            self.proc.stdin.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
            self.proc.stdin.flush()

    def _read_exact(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self.proc.stdout.read(n - len(buf))
            if not chunk:
                raise EOFError
            buf += chunk
        return buf

    def _reader(self) -> None:
        try:
            while True:
                (hl,) = struct.unpack("<I", self._read_exact(4))
                header = json.loads(self._read_exact(hl).decode("utf-8"))
                (pl,) = struct.unpack("<I", self._read_exact(4))
                payload = self._read_exact(pl) if pl else b""
                t = header.get("t")
                if t == "ready":
                    self._ready.set()
                elif t == "voices":
                    self._voices_q.put(header["voices"])
                elif t in ("pcm", "done"):
                    q = self._jobs.get(header.get("id", ""))
                    if q is not None:
                        q.put((header, payload))
        except (EOFError, ValueError, OSError):
            for q in list(self._jobs.values()):
                q.put(({"t": "done", "cancelled": True, "error": "helper exited"}, b""))

    def _list_voices(self) -> List[dict]:
        self._send({"op": "voices"})
        vs = self._voices_q.get(timeout=10)
        return sorted(vs, key=lambda v: (v["language"], -QUALITY_RANK.get(v["quality"], 0), v["name"]))

    # ---------------------------------------------------------------- API
    def pick_voice(self, lang: str, requested: Optional[str] = None) -> Optional[dict]:
        if requested and requested != "auto":
            for v in self.voices:
                if v["id"] == requested:
                    return v
        prefs = ["zh-CN", "zh-TW", "zh-HK"] if lang == "zh" else ["en-US", "en-GB", "en-AU"]
        skip = ("eloquence", "speech.synthesis.voice")  # novelty / formant voices
        for loc in prefs:
            cands = [v for v in self.voices if v["language"] == loc and not any(s in v["id"] for s in skip)]
            if cands:
                return max(cands, key=lambda v: QUALITY_RANK.get(v["quality"], 0))
        return None

    def synthesize(self, text: str, voice_id: Optional[str], rate: float = 0.52,
                   cancel: Optional[threading.Event] = None, rate_hz: Optional[int] = None) -> Optional[np.ndarray]:
        out_rate = int(rate_hz or self.out_rate)
        text = speakable(text)
        if not text:
            return np.zeros(0, dtype=np.int16)
        self._seq += 1
        jid = f"j{self._seq}"
        q: "queue.Queue" = queue.Queue()
        self._jobs[jid] = q
        self._send({"op": "speak", "id": jid, "text": text, "voice": voice_id, "rate": rate})
        parts, sr = [], 22050
        try:
            while True:
                if cancel is not None and cancel.is_set():
                    self._send({"op": "cancel", "id": jid})
                    return None
                try:
                    header, payload = q.get(timeout=0.02)
                except queue.Empty:
                    continue
                if header["t"] == "pcm":
                    sr = int(header.get("sr", sr))
                    parts.append(np.frombuffer(payload, dtype="<i2"))
                else:
                    if header.get("cancelled"):
                        return None
                    break
        finally:
            self._jobs.pop(jid, None)
        if not parts:
            return np.zeros(0, dtype=np.int16)
        pcm = np.concatenate(parts).astype(np.float32) / 32768.0
        if sr != out_rate:
            g = np.gcd(sr, out_rate)
            pcm = resample_poly(pcm, out_rate // g, sr // g)
        return np.clip(pcm * 32768.0, -32768, 32767).astype(np.int16)

    def close(self) -> None:
        try:
            self.proc.terminate()
        except Exception:
            pass


def segments(text_stream: Iterator[str], first_min_chars: int = 6) -> Iterator[str]:
    """Group streamed text into speakable segments: sentence ends, plus an early comma break for the
    first segment so speech starts sooner."""
    buf, first = "", True
    for delta in text_stream:
        buf += delta
        while True:
            m = re.search(r"[。！？!?；;\n]|[.](?=\s)", buf)
            if first and not m and len(buf) >= first_min_chars:
                m = re.search(r"[，,、：:]", buf[first_min_chars - 1:])
                if m:
                    cut = first_min_chars - 1 + m.end()
                    seg, buf, first = buf[:cut], buf[cut:], False
                    if seg.strip():
                        yield seg
                    continue
            if not m:
                break
            seg, buf = buf[: m.end()], buf[m.end():]
            first = False
            if seg.strip():
                yield seg
    if buf.strip():
        yield buf


def _selftest() -> None:
    t = RushTTS()
    t0 = time.perf_counter()
    t.warmup()
    print(f"warmup {(time.perf_counter() - t0) * 1000:.0f} ms")
    print("voices:", [(v["name"], v["language"], v["quality"]) for v in t.voices if v["language"][:2] in ("zh", "en")][:8])
    for txt in ("北京是中国的首都。", "The capital of France is Paris."):
        v = t.pick_voice(language_of(txt))
        t0 = time.perf_counter()
        pcm = t.synthesize(txt, v["id"] if v else None)
        print(f"{txt} -> {v['name'] if v else None}: {len(pcm) / 24000:.2f}s audio in {(time.perf_counter() - t0) * 1000:.0f} ms")
    ev = threading.Event()
    threading.Timer(0.005, ev.set).start()
    print("cancelled ->", t.synthesize("这是一段比较长的文字，用来测试取消合成是否立即生效。" * 3, None, cancel=ev) is None)
    print(list(segments(iter(["当然，我来", "为你推荐一部电影。请告诉", "我你喜欢哪种类型。Sure! It is", " fine. Ok"]))))
    t.close()


if __name__ == "__main__":
    _selftest()


class TTSHub:
    """Routes speech to Qwen3-TTS (neural), Volcengine Doubao TTS (cloud), or the on-device Swift voice.

    voice ids:
      - "auto": default engine (volc if configured, else qwen3 if RUSH_QWEN3_TTS_URL is set, else local;
                set RUSH_QWEN3_TTS_DEFAULT=1 to prefer qwen3 over volc on "auto")
      - "auto:qwen3": Qwen3-TTS preset by language (chelsie_zh / chelsie_en)
      - "auto:local": on-device AVSpeech voice by language
      - "qwen3:<voice>": Qwen3-TTS preset (chelsie_zh, chelsie_en, brand_zh, brand_en) or cloned voice
      - "volc:<speaker>": Volcengine Doubao voice
      - an AVSpeech voice id

    A failed remote/neural request before audio starts falls back cleanly to the on-device voice."""

    def __init__(self, out_rate: int = 24000) -> None:
        from .qwen3_tts import Qwen3TTS
        from .volc import VolcTTS

        self.out_rate = out_rate
        self.local = RushTTS(out_rate)
        self.volc = VolcTTS(out_rate)
        self.qwen3 = Qwen3TTS(out_rate)
        self.kokoro_url = os.environ.get("RUSH_KOKORO_URL") or os.environ.get("RUSH_ASYNC_V3_URL") or "http://127.0.0.1:8016"
        self.kokoro_voices = [
            {"id": "kokoro:zf_001", "name": "Kokoro-82M-zh (中英双语极速)", "language": "zh-CN", "quality": "neural"},
            {"id": "kokoro:zm_010", "name": "Kokoro-82M-zh (中英双语极速 · 男声)", "language": "zh-CN", "quality": "neural"},
            {"id": "kokoro:af_maple", "name": "Kokoro-82M-en (Maple English)", "language": "en-US", "quality": "neural"},
            {"id": "kokoro:af_sol", "name": "Kokoro-82M-en (Sol English)", "language": "en-US", "quality": "neural"},
        ]
        self.voices = self.kokoro_voices + self.qwen3.voices + self.volc.voices + self.local.voices
        prefer_qwen3 = os.environ.get("RUSH_QWEN3_TTS_DEFAULT", "0") == "1"
        if prefer_qwen3 and self.qwen3.available:
            self.default_engine = "qwen3"
        elif self.volc.available and os.environ.get("RUSH_VOLC_TTS_DEFAULT", "0") == "1":
            self.default_engine = "volc"
        else:
            self.default_engine = "kokoro"
        self.cloud_errors = 0

    def warmup(self) -> None:
        self.local.warmup()
        if self.qwen3.available:
            try:
                self.qwen3.warmup()
            except Exception:
                self.qwen3.errors += 1
        if self.volc.available:
            try:
                self.volc.warmup()
            except Exception:
                self.cloud_errors += 1

    def pick_voice(self, lang: str, requested: Optional[str] = None, offline_only: bool = False) -> Optional[dict]:
        if requested and requested.startswith("kokoro:"):
            return next((v for v in self.kokoro_voices if v["id"] == requested), self.kokoro_voices[0])
        if requested == "auto:kokoro":
            return self.kokoro_voices[0]
        if requested and requested.startswith("qwen3:") and self.qwen3.available:
            return self.qwen3.pick_voice(lang, requested)
        if requested == "auto:qwen3" and self.qwen3.available:
            return self.qwen3.pick_voice(lang)
        if (not offline_only) and requested and requested.startswith("volc:") and self.volc.available:
            return next((v for v in self.volc.voices if v["id"] == requested), self.volc.voices[0])
        if requested in (None, "", "auto"):
            if self.default_engine == "kokoro":
                return self.kokoro_voices[0]
            if self.default_engine == "qwen3" and self.qwen3.available:
                return self.qwen3.pick_voice(lang)
            if (not offline_only) and self.volc.available:
                return self.volc.voices[0]  # Doubao voices are bilingual
        return self.local.pick_voice(lang, None if requested in ("auto", "auto:local", "auto:qwen3", "auto:kokoro") else requested)

    def _stream_kokoro(self, text: str, voice_id: str, cancel: Optional[threading.Event] = None,
                       rate_hz: Optional[int] = None, speed: float = 1.0) -> Iterator[np.ndarray]:
        import base64
        import urllib.request
        out_rate = int(rate_hz or self.out_rate)
        payload = json.dumps({"text": text, "voice": voice_id, "speed": float(speed)}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.kokoro_url.rstrip('/')}/v1/tts",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=15.0) as resp:
            for raw_line in resp:
                if cancel is not None and cancel.is_set():
                    return
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                ev = json.loads(line)
                b64 = ev.get("pcm16_b64") or ""
                if not b64:
                    continue
                pcm = np.frombuffer(base64.b64decode(b64), dtype="<i2")
                sr = int(ev.get("sr") or 24000)
                if sr != out_rate and len(pcm):
                    g = int(np.gcd(sr, out_rate))
                    f32 = resample_poly(pcm.astype(np.float32) / 32768.0, out_rate // g, sr // g)
                    pcm = np.clip(f32 * 32768.0, -32768, 32767).astype(np.int16)
                if len(pcm):
                    yield pcm

    def stream(self, text: str, voice: Optional[dict], cancel: Optional[threading.Event] = None,
               rate_hz: Optional[int] = None, lang: str = "zh", speed: float = 1.0,
               hidden_states_b64: str = "", hidden_shape: Optional[List[int]] = None) -> Iterator[np.ndarray]:
        from .demux import demux_text

        demuxed, _, _ = demux_text(text)
        text_s = speakable(demuxed)
        if not text_s:
            return
        if voice and voice["id"].startswith("kokoro:"):
            sent = False
            try:
                for chunk in self._stream_kokoro(text_s, voice["id"], cancel=cancel, rate_hz=rate_hz, speed=speed):
                    sent = True
                    yield chunk
                return
            except Exception:
                if sent:
                    return
                voice = self.local.pick_voice(lang)
        if voice and voice["id"].startswith("qwen3:"):
            sent = False
            try:
                for chunk in self.qwen3.stream(
                    text_s,
                    voice["id"],
                    cancel=cancel,
                    rate_hz=rate_hz,
                    lang=lang,
                    speed=speed,
                    hidden_states_b64=hidden_states_b64,
                    hidden_shape=hidden_shape,
                ):
                    sent = True
                    yield chunk
                return
            except Exception:
                self.qwen3.errors += 1
                if sent:
                    return
                voice = self.local.pick_voice(lang)
        if voice and voice["id"].startswith("volc:"):
            sent = False
            try:
                for chunk in self.volc.stream(text_s, voice["id"], cancel=cancel, rate_hz=rate_hz):
                    sent = True
                    yield chunk
                return
            except Exception:
                self.cloud_errors += 1
                if sent:
                    return
                voice = self.local.pick_voice(lang)
        pcm = self.local.synthesize(text_s, voice["id"] if voice else None, cancel=cancel, rate_hz=rate_hz)
        if pcm is not None and len(pcm):
            yield pcm
