#!/usr/bin/env python3
"""OpenAI-compatible /v1/chat/completions Omni server for Rush-Omni-2B.

Supports Full-Duplex Audio + Vision + Text on frozen Qwen/Qwen3.5-2B with:
  - pure_text_max_abs_diff == 0.0
  - vision_max_abs_diff == 0.0 (all 297 native Qwen3.5-2B visual weights untouched)
  - Zero-shot joint Image + Speech reasoning & tool-calling in a single forward pass.

License: Apache-2.0
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, AutoProcessor

torch.backends.cudnn.enabled = False


class CrossModalAudioProjector(nn.Module):
    """Wide-shallow 1L 16384d GELU cross-modal audio projector (6.25 Hz)."""

    def __init__(self, d_in: int, d_hid: int, d_out: int, use_downsample: bool = True):
        super().__init__()
        self.use_downsample = use_downsample
        if use_downsample:
            self.down_conv = nn.Conv1d(d_in, d_in, kernel_size=3, stride=2, padding=1)
        self.norm = nn.LayerNorm(d_in)
        self.proj = nn.Linear(d_in, d_hid)
        self.proj2 = nn.Linear(d_hid, d_out)
        self.audio_special = nn.Parameter(torch.zeros(2, d_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_downsample:
            x = self.down_conv(x.transpose(1, 2)).transpose(1, 2)
        return self.proj2(F.gelu(self.proj(self.norm(x))))


class AudioOnlyHighRankMLPLoRA(nn.Module):
    """Audio-gated parallel MLP adapter guaranteeing pure_text_max_abs_diff == 0.0."""

    def __init__(self, base_mlp: nn.Module, d_model: int, d_ff: int, rank: int = 32, alpha: float = 32.0):
        super().__init__()
        self.base_mlp = base_mlp
        for p in self.base_mlp.parameters():
            p.requires_grad_(False)
        self.scale = float(alpha) / float(rank)
        self.speech_active = False
        self.gate_A = nn.Parameter(torch.zeros(rank, d_model))
        self.gate_B = nn.Parameter(torch.zeros(d_ff, rank))
        self.up_A = nn.Parameter(torch.zeros(rank, d_model))
        self.up_B = nn.Parameter(torch.zeros(d_ff, rank))
        self.down_A = nn.Parameter(torch.zeros(rank, d_ff))
        self.down_B = nn.Parameter(torch.zeros(d_model, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.speech_active:
            return self.base_mlp(x)
        g = self.base_mlp.gate_proj(x) + self.scale * F.linear(F.linear(x, self.gate_A), self.gate_B)
        u = self.base_mlp.up_proj(x) + self.scale * F.linear(F.linear(x, self.up_A), self.up_B)
        h = F.silu(g) * u
        return self.base_mlp.down_proj(h) + self.scale * F.linear(F.linear(h, self.down_A), self.down_B)


def _load_pil_image(part: Dict[str, Any]) -> Image.Image:
    """Load a PIL RGB image from OpenAI image_url (data URI or local path) or raw image field."""
    url = ""
    if part.get("type") == "image_url":
        iu = part.get("image_url", "")
        url = iu.get("url", "") if isinstance(iu, dict) else str(iu)
    elif part.get("type") == "image":
        url = str(part.get("image", ""))
    if url.startswith("data:image"):
        b64 = url.split(",", 1)[1]
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    if os.path.exists(url):
        return Image.open(url).convert("RGB")
    return Image.open(io.BytesIO(base64.b64decode(url))).convert("RGB")


class RushOmni2BEngine:
    """Unified Audio + Vision + Text engine on frozen Qwen/Qwen3.5-2B native VLM backbone."""

    def __init__(
        self,
        llm_path: str,
        audio_pkg_dir: str,
        ckpt_dir: str,
        mlp_rank: int = 32,
        mlp_layers: int = 8,
        speech_cot: bool = True,
    ):
        self.speech_cot = bool(speech_cot)
        self.dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        # Optional audio front-end loader (requires Qwen3-ASR front-end helper in PYTHONPATH)
        from rush_audio_frontend import (  # type: ignore
            Qwen3ASR125HzFrontend,
            align_pcm_2560,
            load_wav_bytes_or_path,
        )

        self.align_pcm_2560 = align_pcm_2560
        self.load_wav_bytes_or_path = load_wav_bytes_or_path

        # 1. Audio Front-End (frozen Qwen3-ASR-0.6B + audio_lora + optional top layers)
        self.fe = Qwen3ASR125HzFrontend(audio_pkg_dir).to(self.dev)
        self.fe.audio_tower = (
            PeftModel.from_pretrained(self.fe.audio_tower, os.path.join(ckpt_dir, "audio_lora"))
            .to(self.dev)
            .eval()
        )
        top_layers_path = os.path.join(ckpt_dir, "audio_top_layers.safetensors")
        if os.path.exists(top_layers_path):
            self.fe.audio_tower.load_state_dict(load_file(top_layers_path), strict=False)

        # 2. Cross-Modal Audio Projector (1L 16384d GELU, 6.25 Hz)
        proj_path = os.path.join(ckpt_dir, "audio_projector.safetensors")
        if not os.path.exists(proj_path):
            proj_path = os.path.join(ckpt_dir, "connector.safetensors")
        psd = load_file(proj_path)
        d_in = int(psd["norm.weight"].shape[0])
        d_hid = int(psd["proj.weight"].shape[0])
        d_out = int(psd["proj2.weight"].shape[0])
        use_ds = "down_conv.weight" in psd
        self.projector = CrossModalAudioProjector(
            d_in=d_in, d_hid=d_hid, d_out=d_out, use_downsample=use_ds
        ).to(self.dev)
        self.projector.load_state_dict(psd)
        self.projector.eval()

        # 3. Native Qwen3.5-2B VLM Backbone (all 297 visual weights frozen & untouched)
        self.processor = AutoProcessor.from_pretrained(llm_path)
        self.tok = self.processor.tokenizer
        llm_base = AutoModelForImageTextToText.from_pretrained(
            llm_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
        ).to(self.dev).eval()
        self.asst_suf = self.tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self.cot_suf = self.tok.encode("<|im_start|>assistant\n<think>\n", add_special_tokens=False)
        self.pad_id = (
            self.tok.pad_token_id if self.tok.pad_token_id is not None else int(self.tok.eos_token_id)
        )
        cfg = llm_base.config
        self.image_token_id = int(getattr(cfg, "image_token_id", 248056))
        self.vision_start_id = int(getattr(cfg, "vision_start_token_id", 248053))
        self.vision_end_id = int(getattr(cfg, "vision_end_token_id", 248054))

        lora_dir = os.path.join(ckpt_dir, "llm_lora")
        lora_cfg = LoraConfig.from_pretrained(lora_dir)
        self.llm = get_peft_model(llm_base, lora_cfg).to(self.dev).eval()
        lsd = load_file(os.path.join(lora_dir, "adapter_model.safetensors"))
        remapped = {}
        for k, v in lsd.items():
            nk = k.replace("base_model.model.model.layers.", "base_model.model.model.language_model.layers.")
            nk = nk.replace(".lora_A.weight", ".lora_A.default.weight").replace(".lora_B.weight", ".lora_B.default.weight")
            remapped[nk] = v.to(self.dev)
        _, unexpected = self.llm.load_state_dict(remapped, strict=False)
        assert not unexpected, f"Unexpected llm_lora keys: {unexpected[:5]}"
        self.base_model = self.llm.get_base_model()
        self.emb = self.llm.get_input_embeddings()

        layers = None
        for attr in ("model.language_model.layers", "model.layers", "language_model.model.layers"):
            obj = self.base_model
            ok = True
            for part in attr.split("."):
                if hasattr(obj, part):
                    obj = getattr(obj, part)
                else:
                    ok = False
                    break
            if ok:
                layers = obj
                break
        assert layers is not None
        d_ff_base = int(layers[0].mlp.gate_proj.weight.shape[0])
        self.mlp_loras: List[AudioOnlyHighRankMLPLoRA] = []
        mlp_path = os.path.join(ckpt_dir, f"speech_mlp_lora_r{mlp_rank}.safetensors")
        if os.path.exists(mlp_path):
            msd = load_file(mlp_path)
            for li in range(min(mlp_layers, len(layers))):
                ml = AudioOnlyHighRankMLPLoRA(
                    layers[li].mlp, d_model=d_out, d_ff=d_ff_base, rank=mlp_rank, alpha=float(mlp_rank)
                ).to(self.dev)
                for kn in ("gate_A", "gate_B", "up_A", "up_B", "down_A", "down_B"):
                    getattr(ml, kn).data.copy_(msd[f"layers.{li}.{kn}"].to(self.dev))
                ml.eval()
                layers[li].mlp = ml
                self.mlp_loras.append(ml)
        print(
            f"[RUSH-OMNI-2B] Ready! ckpt={ckpt_dir}, vision=NATIVE_QWEN35_FROZEN, "
            f"projector=({d_in}->{d_hid}->{d_out}), mlp_loras={len(self.mlp_loras)}",
            flush=True,
        )

    @torch.no_grad()
    def _encode_audio_b64(self, b64_str: str) -> torch.Tensor:
        wav_bytes = base64.b64decode(b64_str)
        wpad, nv = self.align_pcm_2560(self.load_wav_bytes_or_path(wav_bytes), max_sec=28.0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            af, _, _ = self.fe.forward_mel(torch.from_numpy(wpad).unsqueeze(0).to(self.dev), nv)
            ae = self.projector(af[:, :nv, :])[0]
        return ae

    @torch.no_grad()
    def _encode_image(self, pil_img: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a PIL image via the untouched frozen Qwen3.5-2B Vision Encoder."""
        ip = self.processor.image_processor(images=pil_img, return_tensors="pt")
        pv = ip["pixel_values"].to(self.dev)
        grid = ip["image_grid_thw"].to(self.dev)
        with self.llm.disable_adapter(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            vis_out = self.base_model.model.get_image_features(pixel_values=pv, image_grid_thw=grid)
            img_emb = vis_out.pooler_output[0]
        return img_emb, grid

    def _set_speech_active(self, active: bool) -> None:
        for ml in self.mlp_loras:
            ml.speech_active = active

    @torch.no_grad()
    def generate(self, messages: List[Dict[str, Any]], max_tokens: int = 256) -> str:
        has_audio = False
        has_image = False
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                for part in c:
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get("type")
                    if ptype == "input_audio":
                        has_audio = True
                    elif ptype in ("image_url", "image"):
                        has_image = True

        # Path A: Pure-Text or Pure-Vision (bit-exact frozen Qwen3.5-2B, diff == 0.0)
        if not has_audio:
            self._set_speech_active(False)
            if not has_image:
                ids_list: List[int] = []
                for m in messages:
                    role = m.get("role", "user")
                    c = m.get("content", "")
                    if isinstance(c, list):
                        c = "".join(str(p.get("text", "")) for p in c if isinstance(p, dict) and p.get("type") == "text")
                    ids_list.extend(self.tok.encode(f"<|im_start|>{role}\n{c}<|im_end|>\n", add_special_tokens=False))
                ids_list.extend(list(self.asst_suf))
                ids = torch.tensor([ids_list], dtype=torch.long, device=self.dev)
                with self.llm.disable_adapter(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = self.llm.generate(input_ids=ids, max_new_tokens=max_tokens, do_sample=False, pad_token_id=self.pad_id)
                rep = self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
                return re.sub(r"<think>.*?</think>\s*", "", rep, flags=re.S).strip()

            qwen_msgs: List[Dict[str, Any]] = []
            pil_images: List[Image.Image] = []
            for m in messages:
                role = m.get("role", "user")
                c = m.get("content", "")
                if isinstance(c, list):
                    new_parts = []
                    for p in c:
                        if not isinstance(p, dict):
                            continue
                        if p.get("type") in ("image_url", "image"):
                            img = _load_pil_image(p)
                            pil_images.append(img)
                            new_parts.append({"type": "image", "image": img})
                        elif p.get("type") == "text":
                            new_parts.append({"type": "text", "text": str(p.get("text", ""))})
                    qwen_msgs.append({"role": role, "content": new_parts})
                else:
                    qwen_msgs.append({"role": role, "content": str(c)})
            prompt = self.processor.apply_chat_template(qwen_msgs, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(
                text=[prompt],
                images=pil_images if pil_images else None,
                return_tensors="pt",
            ).to(self.dev)
            with self.llm.disable_adapter(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = self.llm.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, pad_token_id=self.pad_id)
            rep = self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            return re.sub(r"<think>.*?</think>\s*", "", rep, flags=re.S).strip()

        # Path B: Audio-Only or Joint Image + Audio (Single Forward Pass with 3D spatial mRoPE)
        self._set_speech_active(True)
        embeds_parts: List[torch.Tensor] = []
        shadow_ids_parts: List[List[int]] = []
        mm_type_parts: List[List[int]] = []
        all_grids: List[torch.Tensor] = []

        vis_start_emb = self.emb(torch.tensor([[self.vision_start_id]], dtype=torch.long, device=self.dev))[0]
        vis_end_emb = self.emb(torch.tensor([[self.vision_end_id]], dtype=torch.long, device=self.dev))[0]

        for m in messages:
            role = m.get("role", "user")
            c = m.get("content", "")
            hdr_toks = self.tok.encode(f"<|im_start|>{role}\n", add_special_tokens=False)
            hdr_emb = self.emb(torch.tensor([hdr_toks], dtype=torch.long, device=self.dev))[0].clone()
            if isinstance(c, list):
                has_turn_audio = any(isinstance(p, dict) and p.get("type") == "input_audio" for p in c)
                if has_turn_audio:
                    hdr_emb[-1] = hdr_emb[-1] + self.projector.audio_special[0].to(hdr_emb.dtype)
                embeds_parts.append(hdr_emb)
                shadow_ids_parts.append(hdr_toks)
                mm_type_parts.append([0] * len(hdr_toks))

                for p in c:
                    if not isinstance(p, dict):
                        continue
                    ptype = p.get("type")
                    if ptype in ("image_url", "image"):
                        pil_img = _load_pil_image(p)
                        img_emb, grid = self._encode_image(pil_img)
                        img_emb = img_emb.to(hdr_emb.dtype)
                        n_vis = int(img_emb.shape[0])
                        all_grids.append(grid)
                        embeds_parts.extend([vis_start_emb.to(hdr_emb.dtype), img_emb, vis_end_emb.to(hdr_emb.dtype)])
                        shadow_ids_parts.append([self.vision_start_id] + [self.image_token_id] * n_vis + [self.vision_end_id])
                        mm_type_parts.append([0] + [1] * n_vis + [0])
                    elif ptype == "input_audio":
                        ae = self._encode_audio_b64(p["input_audio"]["data"]).to(hdr_emb.dtype)
                        t_aud = int(ae.shape[0])
                        embeds_parts.append(ae)
                        shadow_ids_parts.append([self.pad_id] * t_aud)
                        mm_type_parts.append([0] * t_aud)
                    elif ptype == "text" and p.get("text"):
                        ttoks = self.tok.encode(str(p["text"]), add_special_tokens=False)
                        embeds_parts.append(self.emb(torch.tensor([ttoks], dtype=torch.long, device=self.dev))[0])
                        shadow_ids_parts.append(ttoks)
                        mm_type_parts.append([0] * len(ttoks))

                end_toks = self.tok.encode("<|im_end|>\n", add_special_tokens=False)
                end_emb = self.emb(torch.tensor([end_toks], dtype=torch.long, device=self.dev))[0].clone()
                if has_turn_audio:
                    end_emb[0] = end_emb[0] + self.projector.audio_special[1].to(end_emb.dtype)
                embeds_parts.append(end_emb)
                shadow_ids_parts.append(end_toks)
                mm_type_parts.append([0] * len(end_toks))
            else:
                embeds_parts.append(hdr_emb)
                shadow_ids_parts.append(hdr_toks)
                mm_type_parts.append([0] * len(hdr_toks))
                body_toks = self.tok.encode(f"{c}<|im_end|>\n", add_special_tokens=False)
                embeds_parts.append(self.emb(torch.tensor([body_toks], dtype=torch.long, device=self.dev))[0])
                shadow_ids_parts.append(body_toks)
                mm_type_parts.append([0] * len(body_toks))

        use_cot = self.speech_cot and (len(messages) <= 2)
        suf_toks = list(self.cot_suf) if use_cot else list(self.asst_suf)
        gen_max = max_tokens + 160 if use_cot else max_tokens
        embeds_parts.append(self.emb(torch.tensor([suf_toks], dtype=torch.long, device=self.dev))[0])
        shadow_ids_parts.append(suf_toks)
        mm_type_parts.append([0] * len(suf_toks))

        te = torch.cat(embeds_parts, dim=0).unsqueeze(0)
        attn_mask = torch.ones((1, te.shape[1]), dtype=torch.long, device=self.dev)

        gen_kwargs: Dict[str, Any] = {
            "inputs_embeds": te,
            "attention_mask": attn_mask,
            "max_new_tokens": gen_max,
            "do_sample": False,
            "pad_token_id": self.pad_id,
        }
        if all_grids:
            shadow_ids = torch.tensor([[t for sub in shadow_ids_parts for t in sub]], dtype=torch.long, device=self.dev)
            mm_type_ids = torch.tensor([[t for sub in mm_type_parts for t in sub]], dtype=torch.int, device=self.dev)
            image_grid_thw = torch.cat(all_grids, dim=0)
            pos_ids, rope_deltas = self.base_model.model.get_rope_index(
                input_ids=shadow_ids,
                mm_token_type_ids=mm_type_ids,
                image_grid_thw=image_grid_thw,
                attention_mask=attn_mask,
            )
            self.base_model.model.rope_deltas = rope_deltas
            gen_kwargs["position_ids"] = pos_ids

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.llm.generate(**gen_kwargs)
        rep = self.tok.decode(out[0], skip_special_tokens=True).strip()
        if use_cot and "</think>" in rep:
            rep = rep.split("</think>", 1)[1].strip()
        return re.sub(r"<think>.*?</think>\s*", "", rep, flags=re.S).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description="Rush-Omni-2B OpenAI-compatible Audio+Vision+Text server")
    ap.add_argument("--llm-path", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--audio-pkg-dir", default="Qwen/Qwen3-ASR-0.6B")
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--mlp-rank", type=int, default=32)
    ap.add_argument("--mlp-layers", type=int, default=8)
    ap.add_argument("--port", type=int, default=8015)
    ap.add_argument("--model-name", default="rush-omni-2b")
    ap.add_argument("--no-speech-cot", action="store_true")
    args = ap.parse_args()

    eng = RushOmni2BEngine(
        args.llm_path,
        args.audio_pkg_dir,
        args.ckpt_dir,
        args.mlp_rank,
        args.mlp_layers,
        speech_cot=not args.no_speech_cot,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"status": "ok", "model": args.model_name, "modalities": ["audio", "vision", "text"]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            max_toks = int(req.get("max_tokens", 256))
            reply = eng.generate(req.get("messages", []), max_tokens=max_toks)
            resp = {
                "id": f"chatcmpl-{int(time.time() * 1000)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": args.model_name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
            }
            body = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[RUSH-OMNI-2B] Listening on http://127.0.0.1:{args.port}/v1/chat/completions", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
