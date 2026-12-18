"""Weight locations and model constants (read-only inputs; nothing here is ever written)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QX = Path(os.environ.get("RUSH_QX_ROOT", str(ROOT.parent)))
WEIGHTS = Path(os.environ.get("RUSH_WEIGHTS_DIR", str(QX / "local_weights")))

BASE_DIR = WEIGHTS / "MNN-Pocket-0.3B"
AUDIO_PKG = WEIGHTS / "audio_pkg"
CACHE_DIR = Path(os.environ.get("RUSH_CACHE_DIR", str(ROOT / ".cache")))
# Writable state. The Mac app points these at ~/Library/Application Support/RushLive (its bundle is read-only).
RUNS_DIR = Path(os.environ.get("RUSH_RUNS_DIR", str(ROOT / "runs")))
# Models downloaded by the Mac app (same tree as the bundled weights: <base dir>/..., cache/adapters/..., ...).
USER_WEIGHTS = Path(os.environ["RUSH_USER_WEIGHTS_DIR"]) if os.environ.get("RUSH_USER_WEIGHTS_DIR") else None
CACHE_DIRS = [CACHE_DIR] + ([USER_WEIGHTS / "cache"] if USER_WEIGHTS else [])


def cached(kind: str, stem: str, suffix: str = ".safetensors"):
    """Converted weights `<kind>/<stem><suffix>` from the bundle cache or the downloaded-models cache (first hit)."""
    for root in CACHE_DIRS:
        f = root / kind / f"{stem}{suffix}"
        if f.exists():
            return f
    return None
SAMPLES_DIR = ROOT / "probe" / "audio"
WEB_DIR = ROOT / "web"
TTS_SWIFT_SRC = ROOT / "rushlive" / "tts" / "RushTTS.swift"

QWEN35_HUB = Path(os.environ.get("RUSH_QWEN35_DIR", str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B")))


def qwen35_dir() -> Path:
    snaps = QWEN35_HUB / "snapshots"
    if snaps.exists():
        return sorted(snaps.iterdir())[0]
    if not QWEN35_HUB.exists() and USER_WEIGHTS is not None and (USER_WEIGHTS / "Qwen3.5-0.8B").exists():
        return USER_WEIGHTS / "Qwen3.5-0.8B"  # downloaded by the app
    return QWEN35_HUB


# Adapter registry: role -> checkpoint. Both are trained DualFFN residual audio adapters over the
# same frozen MNN-Pocket-0.3B base + frozen Qwen3-ASR encoder (Rush-0.3B family).
#  - "turn":   Stage P1 + DAPO. Calibrated per-tick <|speak|> head (semantic end-of-turn) and a
#              Chinese ASR mode (AISHELL-trained). Probe: probe/probe_eou_bargein.py.
#  - "answer": Stage P2 bilingual. Best spoken-QA answers (zh/en).
ADAPTERS = {
    "turn": WEIGHTS / "dualffn_03b_stage_p1_dapo_ckpt.pt",
    "answer": WEIGHTS / "dualffn_03b_stage_p2_bilingual_ckpt.pt",
}

SAMPLE_RATE = 16000
TICK_SAMPLES = 2560  # 160 ms -> one <|aud|> token (6.25 Hz)
TICK_MS = 160
MAX_UTTERANCE_TICKS = 75  # 12 s: longest clip seen in training (Stage P2 reader drops > 12 s)

BASE_VOCAB = 65536
DUPLEX_TOKENS = [
    "<|aud|>", "<|listen|>", "<|backchannel|>", "<|barge_in|>", "<|estop|>", "<|tool_call|>",
    "<|speak|>", "<|eot|>", "<|spk_ref|>", "<|spk_lock|>", "<|spk_release|>", "<|spk_switch|>",
]
DUPLEX_IDS = {name: BASE_VOCAB + i for i, name in enumerate(DUPLEX_TOKENS)}
CONTROL_TOKENS = ["<|listen|>", "<|backchannel|>", "<|barge_in|>", "<|estop|>", "<|tool_call|>", "<|speak|>"]
IM_END = 65512
ENDOFTEXT = 65510

# Training prompts (models/dualffn_duplex_pretrain.py main()): task "asr" vs task "qa".
ASR_PREFIX = "你是一个全双工语音助手，按160ms节拍监听并实时响应。\n"
QA_PREFIX = "你是一个全双工语音助手，按160ms节拍监听并直接用自然简洁的语言回答用户问题。\n"


# Model registry: everything model-specific the engine needs. Both models share the frozen Qwen3-ASR ears.
MODELS = {
    "rush-0.3b": {
        "display": "Rush-0.3B", "note": "中英双专家回答（MoE）· 语义判断说完", "arch": "qwen3", "base_name": "MNN-Pocket-0.3B", "base_dir": BASE_DIR,
        "duplex_base": BASE_VOCAB, "stop_ids": (IM_END, ENDOFTEXT),
        "chat": ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"),
        "adapters": {**ADAPTERS, "answer_en": ADAPTERS["turn"]},  # MoE experts: zh -> P2, en -> P1+DAPO
        "router": WEIGHTS / "dualffn_moe_router_03b_ckpt.pt",
        # turn-taking policy calibrated on probe/ (P(speak) at the 1st silent tick is unreliable for this head)
        "policy": {"eou_s1": None, "semantic": True, "echo_reject": True},
    },
    "rush-0.3b-edge": {
        # Edge-v2.3: OPD adapter trained on a 6-layer pruned Qwen3-ASR encoder (layers 0,3,7,10,14,17) it carries
        "display": "Rush-0.3B Edge (6L 69M)", "note": "极速端侧版 · 6 层 68.9M 裁剪听觉 (-67% 编码算力) · OBQA 44.84%", "arch": "qwen3", "base_name": "MNN-Pocket-0.3B", "base_dir": BASE_DIR,
        "duplex_base": BASE_VOCAB, "stop_ids": (IM_END, ENDOFTEXT),
        "chat": ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"),
        "adapters": {"turn": WEIGHTS / "dualffn_03b_6L_v23_opd_ckpt.pt", "answer": WEIGHTS / "dualffn_03b_6L_v23_opd_ckpt.pt"},
        "frontend": WEIGHTS / "dualffn_03b_6L_v23_opd_ckpt.pt",
        "answer_format": "interleaved",
        # its control head stays ~0 at true utterance ends (probe 2026-11-30): end turns on silence only and do not
        # use the head for echo rejection (it would reject every real interruption)
        "policy": {"eou_s1": None, "semantic": False, "echo_reject": False},
    },
    "rush-0.8b": {
        # turn = Stage P1+DAPO (per-tick <|speak|> head + zh ASR mode; it parrots zh questions, so it can't answer)
        # answer = LS-MOPD-A2 (on-policy distilled answers; falls back to P1 if the file is absent)
        "display": "Rush-0.8B LS-MOPD", "note": "Qwen3.5-0.8B 旗舰版 · Core-3 57.88% · 中文 92.5% / 极低复读", "arch": "qwen3_5", "base_name": "Qwen3.5-0.8B", "base_dir": None,  # resolved lazily
        "duplex_base": 248300, "stop_ids": (248046, 248044),  # <|im_end|>, <|endoftext|>
        "chat": ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        "adapters": {"turn": WEIGHTS / "dualffn_08b_stage_p1_dapo_ckpt.pt",
                     "answer": WEIGHTS / "ls_mopd_08b_ckpt.pt"},
        "fallback_answer": WEIGHTS / "dualffn_08b_stage_p1_dapo_ckpt.pt",
        # calibrated (probe/calib_08b_turn.json): true ends >= 0.87 already at the 1st silent tick
        # eou_s1 (end at the 1st silent tick when P >= 0.90) was calibrated on clean clips; on live speech both
        # such ends were followed by the user continuing within 330 ms (sess_b5fe0087e5) -> off, like 0.3B.
        "policy": {"eou_s1": None, "semantic": True, "echo_reject": True},
    },
    "async-v3-2b-mlx": {
        "display": "Rush-2B v0.3.0 (M1) 8-bit + MTP-4 (Gate v9)",
        "note": "零 Whisper 原生全双工 · Gate v9 + Rush-2B v0.3.0 (M1) 8-bit MLX + MTP-4 + 单进程 Qwen3-TTS-0.6B (127.0.0.1:8016)",
        "arch": "async_v3_http",
        "base_name": "Qwen3.5-2B",
        "base_dir": Path("."),
        "endpoint": os.environ.get("RUSH_ASYNC_V3_URL", "http://127.0.0.1:8016"),
        "duplex_base": BASE_VOCAB,
        "stop_ids": (IM_END, ENDOFTEXT),
        "adapters": {},
        "policy": {"eou_s1": None, "semantic": True, "echo_reject": False},
    },
}


def _present(ckpt: Path, kind: str) -> bool:
    """A checkpoint counts as present if the .pt exists or its converted MLX weights do (bundled or downloaded)."""
    ckpt = Path(ckpt)
    return ckpt.exists() or cached(kind, ckpt.stem) is not None


def model_spec(model: str) -> dict:
    spec = dict(MODELS[model])
    spec["adapters"] = dict(spec["adapters"])
    if spec["base_dir"] is None:
        spec["base_dir"] = qwen35_dir()
    if spec.get("router") and not _present(spec["router"], "routers"):
        spec["router"] = None
        spec["adapters"].pop("answer_en", None)
    if spec["adapters"].get("answer") and not _present(spec["adapters"]["answer"], "adapters") and spec.get("fallback_answer"):
        spec["adapters"]["answer"] = spec["fallback_answer"]
    return spec


def model_available(model: str) -> bool:
    """All weights for `model` are on this machine (a model whose base or adapters are missing can't be loaded)."""
    try:
        spec = model_spec(model)
    except Exception:
        return False
    if spec.get("arch") == "async_v3_http":
        import urllib.request

        ep = str(spec.get("endpoint", "http://127.0.0.1:8016")).rstrip("/")
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"{ep}/health", timeout=0.4) as r:
                return r.status == 200
        except Exception:
            return False
    bdir = Path(spec["base_dir"])
    base_ok = bdir.exists() and (bdir / "tokenizer.json").exists() and any(p.exists() for p in bdir.glob("*.safetensors"))
    front_ok = (not spec.get("frontend")) or _present(spec["frontend"], "encoders")
    return base_ok and front_ok and all(_present(ck, "adapters") for ck in spec["adapters"].values())
