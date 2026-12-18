"""RushEngine: the Rush-0.3B family on MLX, exposed as the primitives a duplex session needs.

  features(mic, tts_ref, k)   frozen Qwen3-ASR ears -> h_cat [k, 3584]           (shared by adapters)
  turn_score(h_cat, k)        "turn" adapter: P(<|speak|>) at the last <aud> of the
                              training-format context  prefix + (<aud> <|listen|>)*(k-1) + <aud>
  transcribe(turn)            continue that context with <|speak|> -> Chinese transcript
  answer(h_cat, k, ...)       "answer" adapter: prefix [+ interrupted reply + <|barge_in|>] + <aud>*k
                              + <|speak|> -> streamed reply tokens until <|eot|>
  text_answer(text)           frozen base only (no adapter) on the chat template = pure-text path
"""
from __future__ import annotations

import re
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional

import mlx.core as mx
import numpy as np

from .adapters import Adapter
from .encoder import AudioFrontend
from .lm import KVCache, RushLM, quantize_model, tree_nbytes
from .paths import ASR_PREFIX, CONTROL_TOKENS, DUPLEX_TOKENS, QA_PREFIX, model_spec
from .tokenizer import RushTokenizer, StreamDetokenizer

QUANT_BITS = {"fp16": 16, "w8": 8, "w4": 4}


class _GpuGate:
    """One Metal device, one command queue: EVERY MLX graph build/eval in the process (all engines, the shared
    Qwen3-ASR encoder, model (re)loading) must be serialized. Two threads committing at once abort the process with
    "-[IOGPUMetalCommandBuffer validate]: commit command buffer with uncommitted encoder" (seen with a rush-0.3b and
    a rush-0.3b-edge session overlapping, 2026-11-30). Perception calls take `priority()`: the 160 ms tick of ANY
    session outranks reply decoding of ANY session; decode steps poll `contended()` between tokens."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self._waiters = 0
        self._waiters_lock = threading.Lock()

    def contended(self) -> bool:
        return self._waiters > 0

    @contextmanager
    def priority(self):
        with self._waiters_lock:
            self._waiters += 1
        self.lock.acquire()
        with self._waiters_lock:
            self._waiters -= 1
        try:
            yield
        finally:
            self.lock.release()


GPU = _GpuGate()
_SENT_SPLIT = re.compile(r"(?<=[。！？!?；;])|(?<=[.](?=\s))")


@dataclass
class DecodeConfig:
    max_new_tokens: int = 120
    repetition_penalty: float = 1.15
    no_repeat_ngram: int = 4
    temperature: float = 0.0  # 0 = greedy (recorded in every response for reproducibility)
    max_sentences: int = 0  # 0 = unlimited; voice replies use 3 (the training answers are essay-length)
    soft_units: int = 0  # after this many units (CJK chars + English words) stop at the next sentence end
    hard_units: int = 0  # stop here and trim back to the last sentence/clause end


@dataclass
class TurnScore:
    p_ctrl: Dict[str, float]
    p_speak: float
    reflex: Optional[Dict[str, float]]
    k: int
    cache: object = field(repr=False)
    adapter_name: str = "turn"
    lm_ms: float = 0.0


@dataclass
class Token:
    id: int
    delta: str
    hidden_states_b64: str = ""
    hidden_shape: Optional[List[int]] = None


@dataclass
class Route:
    expert: str  # "en" | "zh"
    p_en: float


@dataclass
class Stop:
    reason: str  # eot | max_tokens | repetition | cancelled
    text: str
    n_tokens: int
    decode_ms: float


class RushEngine:
    def __init__(self, quant: str = "fp16", turn_prefix: str = "asr", answer_format: str = "contiguous",
                 model: str = "rush-0.3b", front: Optional[AudioFrontend] = None) -> None:
        with GPU.lock:  # loading/quantizing/prefilling runs Metal kernels too; never alongside a live session
            self._build(quant, turn_prefix, answer_format, model, front)

    def _build(self, quant: str, turn_prefix: str, answer_format: str, model: str,
               front: Optional[AudioFrontend]) -> None:
        if quant not in QUANT_BITS:
            raise ValueError(f"quant must be one of {list(QUANT_BITS)}")
        t0 = time.perf_counter()
        self.model_id = model
        self.spec = spec = model_spec(model)
        base = spec["duplex_base"]
        self.dup = {name: base + i for i, name in enumerate(DUPLEX_TOKENS)}
        self.duplex_base = base
        self.ctrl_ids = [self.dup[c] for c in CONTROL_TOKENS]
        self.eot = self.dup["<|eot|>"]
        self.stop_ids = set(spec["stop_ids"]) | {self.eot}
        self.quant = quant
        self.turn_prefix_kind = turn_prefix
        self.answer_format = spec.get("answer_format") or answer_format
        self.lock = GPU.lock  # process-wide: engines share one GPU (and rush-0.3b/0.8b share one encoder)
        self.tok = RushTokenizer(spec["base_dir"], base, spec["chat"])
        if spec.get("frontend"):  # model-specific ears (Edge-v2.3: 6-layer pruned encoder trained with it)
            self.front = AudioFrontend(dtype=mx.float16, pruned_ckpt=spec["frontend"])
        else:
            self.front = front or AudioFrontend(dtype=mx.float16)
        self.router = _load_router(spec["router"]) if spec.get("router") else None
        if spec["arch"] == "qwen3_5":
            from .lm35 import Rush35LM

            self.lm, base_meta = Rush35LM.load_base(spec["base_dir"], base, dtype=mx.float16)
        else:
            self.lm, base_meta = RushLM.load_base(dtype=mx.float16)
        self.adapters: Dict[str, Adapter] = {}
        self.adapter_meta: Dict[str, dict] = {}
        loaded: Dict[str, tuple] = {}
        for role, ck in spec["adapters"].items():
            if str(ck) not in loaded:  # one checkpoint may serve several roles (0.8B: P1 is turn + answer)
                loaded[str(ck)] = Adapter.load(ck, dtype=mx.float16, duplex_base=base)
            self.adapters[role], self.adapter_meta[role] = loaded[str(ck)]
        quantize_model(self.lm, {str(id(a)): a for a in self.adapters.values()}, QUANT_BITS[quant])
        self.prefix = {
            "asr": self._prefill_text(self.tok.encode(ASR_PREFIX)),
            "qa": self._prefill_text(self.tok.encode(QA_PREFIX)),
        }
        self._custom_prefix_key: Optional[tuple] = None
        self._custom_prefix_cache = None
        self.load_s = time.perf_counter() - t0
        self.meta = {
            "model": model, "display": spec["display"], "note": spec.get("note"),
            "base": {"name": spec["base_name"],
                     "arch": "Qwen3.5 (18 GatedDeltaNet + 6 gated attention)" if spec["arch"] == "qwen3_5" else "Qwen3ForCausalLM",
                     "layers": self.lm.n_layers, "hidden": self.lm.d, "params": base_meta["n_params"], "frozen": True},
            "encoder": {"name": self.front.name, "params": self.front.n_params, "frozen": True,
                        "rate_hz": 6.25, "dtype": "float16"},
            "router": ({"source": Path(spec["router"]).name, "experts": {"en": "answer_en", "zh": "answer"}}
                       if self.router else None),
            "adapters": {r: {k: m.get(k) for k in ("source", "step", "src_sha256", "trained_rows", "has_reflex")}
                         for r, m in self.adapter_meta.items()},
            "quant": quant,
            "weights_mb": round((tree_nbytes(self.lm) + sum(tree_nbytes(a) for a in {id(a): a for a in self.adapters.values()}.values())
                                 + sum(v.nbytes for v in _params(self.front.model))) / 2 ** 20, 1),
            "load_s": round(self.load_s, 2),
            "turn_prefix": turn_prefix,
            "answer_format": answer_format,
        }

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _fork(prefix):
        return type(prefix).from_prefix(prefix)

    def _prefill_text(self, ids: List[int]):
        c = self.lm.new_cache()
        h = self.lm.forward(self.lm.embed(ids, None), c)
        mx.eval(h, *c.state())
        return c

    def warmup(self) -> None:
        with GPU.lock:
            self._warmup()

    def _warmup(self) -> None:
        wav = (np.random.default_rng(0).standard_normal(2560 * 10) * 0.01).astype(np.float32)
        h = self.features(wav, None, 10)
        ts = self.turn_score(h, 10)
        for _ in self.answer(h, 10, cfg=DecodeConfig(max_new_tokens=4)):
            pass
        for _ in self.text_answer("你好", cfg=DecodeConfig(max_new_tokens=4)):
            pass
        _ = ts

    # ------------------------------------------------------------------ perception
    @staticmethod
    def _priority():
        return GPU.priority()

    def features(self, mic: np.ndarray, tts_ref: Optional[np.ndarray], k: int) -> mx.array:
        with self._priority():
            h = self.front.encode_dual(mic, tts_ref, k)[:k]
            mx.eval(h)
            return h

    def turn_score(self, h_cat: mx.array, k: int, adapter: str = "turn") -> TurnScore:
        t0 = time.perf_counter()
        with self._priority():
            a = self.adapters[adapter]
            k = min(k, h_cat.shape[0])
            x_aud = a.projector(h_cat[:k])  # [k, d]
            listen = a.rows[self.dup["<|listen|>"] - self.duplex_base].astype(x_aud.dtype)
            if k > 1:
                pairs = mx.stack([x_aud[:-1], mx.broadcast_to(listen, x_aud[:-1].shape)], axis=1).reshape(-1, x_aud.shape[1])
                x = mx.concatenate([pairs, x_aud[-1:]], axis=0)
            else:
                x = x_aud
            amask = mx.array([(i % 2 == 0) for i in range(x.shape[0])])
            cache = self._fork(self.prefix[self.turn_prefix_kind])
            h = self.lm.forward(x[None], cache, amask, a)[0, -1]
            rows = a.rows[mx.array([i - self.duplex_base for i in self.ctrl_ids])]
            ctrl = (h @ rows.astype(h.dtype).T).astype(mx.float32)
            p = mx.softmax(ctrl, axis=-1)
            r = mx.sigmoid(a.reflex(h_cat[k - 1]).astype(mx.float32)) if a.has_reflex else None
            mx.eval(p, *cache.state(), *([r] if r is not None else []))
            pv, rv = p.tolist(), (r.tolist() if r is not None else None)
        return TurnScore(
            p_ctrl={c.strip("<|>"): round(float(v), 4) for c, v in zip(CONTROL_TOKENS, pv)},
            p_speak=float(pv[CONTROL_TOKENS.index("<|speak|>")]),
            reflex=None if rv is None else {"eou": round(rv[0], 4), "barge_in": round(rv[1], 4),
                                            "estop": round(rv[2], 4), "echo_or_silence": round(rv[3], 4)},
            k=k, cache=cache, adapter_name=adapter, lm_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def transcribe(self, turn: TurnScore, max_new_tokens: int = 48) -> str:
        """Continue the turn context with <|speak|>. Only trusted when the result is Chinese."""
        cfg = DecodeConfig(max_new_tokens=max_new_tokens, repetition_penalty=1.1, no_repeat_ngram=4)
        with self.lock:
            a = self.adapters[turn.adapter_name]
            cache = turn.cache
            h = self.lm.forward(self.lm.embed([self.dup["<|speak|>"]], a), cache)
        text = ""
        for ev in self._decode_locked(cache, h, a, cfg, None):  # per-step lock: never stalls perception
            if isinstance(ev, Stop):
                text = ev.text
        return text.strip()

    # ------------------------------------------------------------------ generation
    def answer(self, h_cat: mx.array, k: int, interrupted_text: str = "", cfg: Optional[DecodeConfig] = None,
               cancel: Optional[threading.Event] = None, prefix: str = "qa", instructions: str = "") -> Iterator[object]:
        cfg = cfg or DecodeConfig()
        role, route = "answer", None
        if self.router is not None and "answer_en" in self.adapters:
            # utterance-level acoustic language router (DualFFN-MoE): en -> P1 expert, zh -> P2 expert
            with self.lock:
                pe = self.router(h_cat[: min(k, h_cat.shape[0]), : h_cat.shape[1] // 2])
            role = "answer_en" if pe >= 0.5 else "answer"
            route = Route(expert="en" if role == "answer_en" else "zh", p_en=round(pe, 4))
        if route is not None:
            yield route  # never yield while holding the engine lock
        inst = (instructions or "").strip()
        with self.lock:
            a = self.adapters[role]
            if inst:
                ckey = (prefix, inst)
                if self._custom_prefix_key != ckey or self._custom_prefix_cache is None:
                    base_p = QA_PREFIX if prefix == "qa" else ASR_PREFIX
                    self._custom_prefix_cache = self._prefill_text(self.tok.encode(f"{base_p}{inst}\n"))
                    self._custom_prefix_key = ckey
                cache = self._fork(self._custom_prefix_cache)
            else:
                cache = self._fork(self.prefix[prefix])
            k = min(k, h_cat.shape[0])
            if interrupted_text:
                # Training format "interruption_recovery": truncated previous reply + <|barge_in|>
                ids = self.tok.encode(interrupted_text) + [self.dup["<|barge_in|>"]]
                self.lm.forward(self.lm.embed(ids, a), cache)
            x_aud = a.projector(h_cat[:k])
            if self.answer_format == "interleaved":
                listen = a.rows[self.dup["<|listen|>"] - self.duplex_base].astype(x_aud.dtype)
                pairs = mx.stack([x_aud, mx.broadcast_to(listen, x_aud.shape)], 1).reshape(-1, x_aud.shape[1])[:-1]
                amask = mx.array([(i % 2 == 0) for i in range(pairs.shape[0])] + [False])
                x = mx.concatenate([pairs, a.rows[self.dup["<|speak|>"] - self.duplex_base][None].astype(x_aud.dtype)], 0)
            else:
                speak = a.rows[self.dup["<|speak|>"] - self.duplex_base][None].astype(x_aud.dtype)
                x = mx.concatenate([x_aud, speak], 0)
                amask = mx.array([True] * k + [False])
            h = self.lm.forward(x[None], cache, amask, a)
        yield from self._decode_locked(cache, h, a, cfg, cancel)

    def text_answer(self, user_text: str, cfg: Optional[DecodeConfig] = None,
                    cancel: Optional[threading.Event] = None, instructions: str = "") -> Iterator[object]:
        cfg = cfg or DecodeConfig()
        inst = (instructions or "").strip()
        with self.lock:
            cache = self.lm.new_cache()
            ids = self.tok.chat_prompt(user_text)
            if inst:
                ids = self.tok.encode(f"<|im_start|>system\n{inst}<|im_end|>\n") + ids
            h = self.lm.forward(self.lm.embed(ids, None), cache)
        yield from self._decode_locked(cache, h, None, cfg, cancel)

    def _decode_locked(self, cache, h, adapter, cfg, cancel) -> Iterator[object]:
        # Hold the engine lock per step only, so perception ticks can interleave with long replies.
        gen = self._decode(cache, h, adapter, cfg, cancel)
        while True:
            while GPU.contended():  # any session's 160 ms perception tick outranks reply decoding
                time.sleep(0.0005)
            with self.lock:
                try:
                    ev = next(gen)
                except StopIteration:
                    return
            yield ev

    def _decode(self, cache: KVCache, h: mx.array, adapter: Optional[Adapter], cfg: DecodeConfig,
                cancel: Optional[threading.Event] = None) -> Iterator[object]:
        t0 = time.perf_counter()
        detok = StreamDetokenizer(self.tok)
        out: List[int] = []
        stop_ids = self.stop_ids
        eot, dbase = self.eot, self.duplex_base
        reason = "max_tokens"
        for _ in range(cfg.max_new_tokens):
            if cancel is not None and cancel.is_set():
                reason = "cancelled"
                break
            lg = self.lm.logits(h[:, -1], adapter)[0].astype(mx.float32)
            lg = np.array(lg)
            keep = lg[eot] if adapter is not None else None
            lg[dbase:] = -np.inf  # duplex / untrained slots are never text
            if keep is not None:  # answer/transcript: the only legal duplex token after <|speak|> is <|eot|>
                lg[eot] = keep
            if out and cfg.repetition_penalty != 1.0:
                seen = np.fromiter(set(out), dtype=np.int64)
                v = lg[seen]
                lg[seen] = np.where(v > 0, v / cfg.repetition_penalty, v * cfg.repetition_penalty)
            n = cfg.no_repeat_ngram
            if n > 1 and len(out) >= n - 1:
                tail = tuple(out[-(n - 1):])
                for j in range(len(out) - n + 1):
                    if tuple(out[j:j + n - 1]) == tail:
                        lg[out[j + n - 1]] = -np.inf
            nxt = int(lg.argmax())
            if nxt in stop_ids:
                reason = "eot"
                break
            out.append(nxt)
            delta = detok.push(nxt)
            if delta:
                yield Token(nxt, delta)
            if _repeats_sentence(detok.text):
                reason = "repetition"
                break
            if cfg.max_sentences and _complete_sentences(detok.text) >= cfg.max_sentences:
                reason = "max_sentences"
                break
            if cfg.soft_units or cfg.hard_units:
                u = _units(detok.text)
                if cfg.soft_units and u >= cfg.soft_units and _ends_sentence(detok.text):
                    reason = "concise"
                    break
                if cfg.hard_units and u >= cfg.hard_units:
                    reason = "concise"
                    break
            h = self.lm.forward(self.lm.embed([nxt], None), cache)
        text = detok.text
        if reason == "repetition":
            text = _drop_repeated_tail(text)
        if reason in ("max_tokens", "concise") and not _ends_sentence(text):
            text = _trim_to_clause(text)
        yield Stop(reason, text, len(out), (time.perf_counter() - t0) * 1000.0)


class _Router:
    """AcousticSpeechRouter: mean-pool h_mic -> LayerNorm -> Linear(1792,64) -> SiLU -> Linear(64,2) + expert_bias."""

    def __init__(self, w: dict) -> None:
        self.w = w

    def __call__(self, h_mic: mx.array) -> float:
        x = mx.mean(h_mic.astype(mx.float32), axis=0)
        x = mx.fast.layer_norm(x, self.w["ln_w"], self.w["ln_b"], 1e-5)
        x = self.w["l1_w"] @ x + self.w["l1_b"]
        x = x * mx.sigmoid(x)
        logits = self.w["l2_w"] @ x + self.w["l2_b"] + self.w["bias"]
        return float(mx.softmax(logits)[0].item())


def _load_router(path) -> _Router:
    """Router weights as MLX arrays. Converted once (torch) to CACHE_DIR/routers/<stem>.safetensors; the packaged app
    ships only that file."""
    from .paths import CACHE_DIR

    from .paths import cached

    path = Path(path)
    out = CACHE_DIR / "routers" / f"{path.stem}.safetensors"
    if not path.exists():
        hit = cached("routers", path.stem)
        if hit is not None:
            return _Router(dict(mx.load(str(hit))))
    if out.exists() and (not path.exists() or out.stat().st_mtime >= path.stat().st_mtime):
        return _Router(dict(mx.load(str(out))))
    import torch

    r = torch.load(str(path), map_location="cpu")["speech_router"]
    f = lambda t: mx.array(t.detach().to(torch.float32).numpy())  # noqa: E731
    w = {"ln_w": f(r["net.0.weight"]), "ln_b": f(r["net.0.bias"]), "l1_w": f(r["net.1.weight"]),
         "l1_b": f(r["net.1.bias"]), "l2_w": f(r["net.3.weight"]), "l2_b": f(r["net.3.bias"]), "bias": f(r["expert_bias"])}
    out.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out), w)
    return _Router(w)


def _params(m):
    from mlx.utils import tree_flatten

    return [v for _, v in tree_flatten(m.parameters())]


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def _units(text: str) -> float:
    """Speech-time units: one per CJK char (~4.5/s spoken) and 1.6 per English word (~2.7/s spoken)."""
    return len(re.findall(r"[一-鿿]", text)) + 1.6 * len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text))


def _ends_sentence(text: str) -> bool:
    t = text.rstrip()
    return bool(t) and (t[-1] in "。！？!?" or bool(re.search(r"[A-Za-z\)\"']\.$", t)))


def _trim_to_clause(text: str) -> str:
    """Cut back to the last sentence end; else to the last clause break, closed with a full stop."""
    m = list(re.finditer(r"[。！？!?]|(?<=[A-Za-z\)\"'])\.(?=\s|$)", text))
    if m:
        return text[: m[-1].end()].strip()
    c = list(re.finditer(r"[，,；;：:、]", text))
    if c:
        head = text[: c[-1].start()].rstrip()
        return head + ("。" if re.search(r"[一-鿿]", head) else ".")
    return text.strip()


def _complete_sentences(text: str) -> int:
    """Sentences closed by a terminator (a trailing '.' counts only after a letter, not inside '3.14')."""
    n = len(re.findall(r"[。！？!?](?![。！？!?])", text)) + len(re.findall(r"(?<=[A-Za-z\)\"'])\.(?=\s|$)", text))
    return n


def _repeats_sentence(text: str) -> bool:
    if not text or text[-1] not in "。！？!?；;.":
        return False
    s = _sentences(text)
    return len(s) >= 2 and s[-1] in s[:-1] and len(s[-1]) >= 2


def _drop_repeated_tail(text: str) -> str:
    s = _sentences(text)
    while len(s) >= 2 and s[-1] in s[:-1]:
        s.pop()
    return _join(s)



def _join(parts: List[str]) -> str:
    out = ""
    for p in parts:
        if out and re.match(r"[A-Za-z0-9]", p) and out[-1] in ".!?;":
            out += " "
        out += p
    return out
