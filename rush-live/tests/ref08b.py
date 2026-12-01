#!/usr/bin/env python3
"""Ground truth for Rush-0.8B: official transformers Qwen3.5 (CPU fp32) + DualFFN exactly as DualFFNLayer.

Run with the isolated reference venv (transformers 5.x):  .venv-ref/bin/python tests/ref08b.py [ckpt.pt]
Inputs: .cache/feats/*.npy from tests/dump_feats.py (MLX encoder in fp32, verified exact vs PyTorch).
Writes .cache/ref08b/<ckpt-stem>.json with text logits, per-tick P(<|speak|>) and greedy answers.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import Qwen3_5ForConditionalGeneration

ROOT = Path(__file__).resolve().parent.parent
QX = ROOT.parent
BASE = sorted((Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots").iterdir())[0]
CTRL = ["<|listen|>", "<|backchannel|>", "<|barge_in|>", "<|estop|>", "<|tool_call|>", "<|speak|>"]
ASR_PREFIX = "你是一个全双工语音助手，按160ms节拍监听并实时响应。\n"
QA_PREFIX = "你是一个全双工语音助手，按160ms节拍监听并直接用自然简洁的语言回答用户问题。\n"
TEXT_PROBE = "请用一句话解释什么是全双工语音交互。"


class Ctx:
    mask = None


class DualFFN(nn.Module):
    """Replica of dualffn_duplex_pretrain.DualFFNLayer (no LAuReL): where(mask, text + audio, text)."""

    def __init__(self, text_mlp, sd, ctx):
        super().__init__()
        self.text_mlp, self.ctx = text_mlp, ctx
        d_ff, d = sd["gate_proj.weight"].shape
        self.gate = nn.Linear(d, d_ff, bias=False)
        self.up = nn.Linear(d, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d, bias=False)
        with torch.no_grad():
            self.gate.weight.copy_(sd["gate_proj.weight"].float())
            self.up.weight.copy_(sd["up_proj.weight"].float())
            self.down.weight.copy_(sd["down_proj.weight"].float())

    def forward(self, x):
        out = self.text_mlp(x)
        m = self.ctx.mask
        if m is None or m.shape[:2] != x.shape[:2]:
            return out
        aud = self.down(F.silu(self.gate(x)) * self.up(x))
        return torch.where(m.unsqueeze(-1), out + aud, out)


def main() -> None:
    ckpt = Path(sys.argv[1]) if len(sys.argv) > 1 else QX / "local_weights/dualffn_08b_stage_p1_dapo_ckpt.pt"
    torch.manual_seed(0)
    t0 = time.time()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(BASE), dtype=torch.float32).eval()
    lm = model.model.language_model
    head = model.lm_head
    tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
    ck = torch.load(str(ckpt), map_location="cpu")
    ids = {k: int(v) for k, v in ck["duplex_ids"].items()}

    with torch.no_grad():
        text_ids = torch.tensor([enc(TEXT_PROBE)])
        base_text_logits = head(lm(input_ids=text_ids, use_cache=False).last_hidden_state)[0].numpy()

    ctx = Ctx()
    for layer, sd in zip(lm.layers, ck["audio_mlps"]):
        layer.mlp = DualFFN(layer.mlp, sd, ctx)
    p = ck["projector"]
    d_in, d_mid, d_out = p["1.weight"].shape[1], p["1.weight"].shape[0], p["4.weight"].shape[0]
    proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_mid, bias=False), nn.SiLU(), nn.LayerNorm(d_mid),
                         nn.Linear(d_mid, d_out, bias=False))
    proj.load_state_dict({k: v.float() for k, v in p.items()}, strict=True)
    emb = lm.get_input_embeddings()
    with torch.no_grad():
        rows = ck["duplex_emb_rows"].float()
        emb.weight[sorted(ids.values())[: rows.shape[0]]] = rows
        assert head.weight.data_ptr() == emb.weight.data_ptr(), "lm_head must be tied"
        after_text_logits = head(lm(input_ids=text_ids, use_cache=False).last_hidden_state)[0].numpy()
    report = {"ckpt": ckpt.name, "base": str(BASE.name), "ids": ids, "load_s": round(time.time() - t0, 1),
              "text": {"ids": enc(TEXT_PROBE), "logits_top5": np.argsort(-base_text_logits, -1)[:, :5].tolist(),
                       "logits_slice": base_text_logits[:, :2048].tolist(),
                       "zero_forgetting_max_diff": float(np.abs(after_text_logits - base_text_logits).max())}}
    feats_dir = ROOT / ".cache/feats"
    index = json.loads((feats_dir / "index.json").read_text())

    def embed_seq(prefix_ids, h, k, mode):
        a = proj(torch.from_numpy(h[:k]).float())  # [k, d]
        rows_ids, am, pos = list(prefix_ids), [False] * len(prefix_ids), []
        for t in range(k):
            pos.append(len(rows_ids)); rows_ids.append(ids["<|aud|>"]); am.append(True)
            if mode == "interleaved":
                rows_ids.append(ids["<|listen|>"]); am.append(False)
        if mode == "contiguous":
            rows_ids.append(ids["<|speak|>"]); am.append(False)
        x = emb(torch.tensor([rows_ids])).clone()
        x[0, torch.tensor(pos)] = a
        return x, torch.tensor([am]), pos

    def forward(x, mask, cache=None):
        ctx.mask = mask
        try:
            o = lm(inputs_embeds=x, use_cache=cache is not False, cache=None if cache in (None, False) else cache)
        finally:
            ctx.mask = None
        return o

    ctrl_rows = [ids[c] for c in CTRL]
    with torch.no_grad():
        report["ctrl"] = {}
        for name in ("ctrl_zh_beijing", "ctrl_en_paris", "ctrl_zh_movie"):
            h, k = np.load(feats_dir / f"{name}.npy"), index[name]["k"]
            for pname, pref in (("qa", QA_PREFIX), ("asr", ASR_PREFIX)):
                x, m, pos = embed_seq(enc(pref), h, k, "interleaved")
                hs = forward(x, m, False).last_hidden_state[0]
                P = torch.softmax(hs[pos] @ emb.weight[ctrl_rows].T, -1)[:, 5].numpy()
                report["ctrl"][f"{name}|{pname}"] = [round(float(v), 5) for v in P]
                print(f"[ctrl] {name:16s} {pname}: " + " ".join(f"{v:.2f}" for v in P), flush=True)

        report["answers"] = {}
        stops = {ids["<|eot|>"], 248044, 248046}
        for name in ("zh_beijing", "en_paris", "zh_movie", "zh_intro", "en_ocean", "zh_math"):
            h, k = np.load(feats_dir / f"{name}.npy"), index[name]["k"]
            for pname, pref in (("qa", QA_PREFIX), ("asr", ASR_PREFIX)):
                x, m, _ = embed_seq(enc(pref), h, k, "contiguous")
                o = forward(x, m)
                cache, out = o.cache if hasattr(o, "cache") else o.past_key_values, []
                hs = o.last_hidden_state[:, -1]
                for _ in range(40):
                    lg = head(hs)[0]
                    keep = lg[ids["<|eot|>"]].clone()
                    lg[248300:248320] = -float("inf")
                    lg[ids["<|eot|>"]] = keep
                    nt = int(lg.argmax())
                    if nt in stops:
                        break
                    out.append(nt)
                    o = forward(emb(torch.tensor([[nt]])), None, cache)
                    cache = o.cache if hasattr(o, "cache") else o.past_key_values
                    hs = o.last_hidden_state[:, -1]
                txt = tok.decode(out, skip_special_tokens=True)
                report["answers"][f"{name}|{pname}"] = {"tokens": out, "text": txt}
                print(f"[answer] {name:12s} {pname}: {txt[:90]!r}", flush=True)
    out_path = ROOT / ".cache/ref08b" / f"{ckpt.stem}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False))
    print("saved", out_path, "zero-forgetting max diff", report["text"]["zero_forgetting_max_diff"])


if __name__ == "__main__":
    main()
