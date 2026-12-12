#!/usr/bin/env python3
"""
Single-Authority Multi-Turn Prompt & Sliding-Window Contract (`multiturn_contract.py`).

Shared by BOTH training scripts and serving (`serve_native_duplex.py`) so that:
  [System + Early Text History] + [Recent-Window Native Audio/Text Turns + [INTERRUPTED]]
produces 100% bit-identical token IDs and boundary markers across training and inference.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DECODE_CONTRACT_PATH = Path(__file__).resolve().parent / "decode_contract.json"

USER_OPEN = "<|im_start|>user\n"
TURN_CLOSE = "<|im_end|>\n"
ASSISTANT_OPEN = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
ASSISTANT_OPEN_AFTER_CLOSE = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
DEFAULT_MAX_NATIVE_WINDOW_TURNS = 3


def load_decode_contract(path: Optional[Path] = None) -> Dict[str, Any]:
    p = Path(path) if path is not None else DECODE_CONTRACT_PATH
    data = json.loads(p.read_text(encoding="utf-8"))
    payload = {k: v for k, v in data.items() if k != "contract_sha256"}
    canon = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    expected_sha = hashlib.sha256(canon).hexdigest()
    recorded_sha = str(data.get("contract_sha256", ""))
    if recorded_sha != expected_sha:
        raise ValueError(f"decode_contract.json SHA256 mismatch: recorded={recorded_sha} != computed={expected_sha}")
    return data


def normalize_history(history: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Clean & deduplicate consecutive same-role turns without injecting fake placeholders."""
    norm: List[Dict[str, str]] = []
    for m in history:
        role = str(m.get("role", "user"))
        content = str(m.get("content", "")).strip()
        if not content:
            continue
        if role == "assistant" and norm and norm[-1]["role"] == "assistant":
            norm[-1]["content"] = content
            continue
        if role == "user" and norm and norm[-1]["role"] == "user":
            norm[-1]["content"] = content
            continue
        norm.append({"role": role, "content": content})
    return norm


def build_system_block(system_prompt: Optional[str], default_prompt: str) -> str:
    sys_txt = str(system_prompt).strip() if system_prompt and str(system_prompt).strip() else default_prompt
    return f"<|im_start|>system\n{sys_txt}{TURN_CLOSE}"


def build_text_prefix_str(
    history: List[Dict[str, str]],
    default_system_prompt: str,
    system_prompt: Optional[str] = None,
    tool_events: Optional[List[Dict[str, Any]]] = None,
    interrupted_draft: str = "",
    append_user_open: bool = True,
) -> str:
    """Authoritative `[System + Early Text History + Tool/Draft Bookmarks (+ <|im_start|>user\\n)]` formatter."""
    has_sys = any(m.get("role") == "system" and str(m.get("content", "")).strip() for m in history)
    parts: List[str] = []
    if not has_sys:
        parts.append(build_system_block(system_prompt, default_system_prompt))
    for m in normalize_history(history):
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}{TURN_CLOSE}")
    for ev in (tool_events or []):
        parts.append(f"<|im_start|>system\n[async_tool_result id={ev['tool_id']}]: {ev['result']}{TURN_CLOSE}")
    if interrupted_draft and interrupted_draft.strip():
        parts.append(f"<|im_start|>system\n[interrupted_draft_remaining]: {interrupted_draft.strip()}{TURN_CLOSE}")
    if append_user_open:
        parts.append(USER_OPEN)
    return "".join(parts)


def format_assistant_reply_block(reply_text: str, interrupted: bool = False) -> str:
    body = reply_text.strip()
    if interrupted and not body.endswith("[INTERRUPTED]"):
        body = f"{body} [INTERRUPTED]".strip()
    return f"{ASSISTANT_OPEN}{body}{TURN_CLOSE}"


def build_multiturn_sequence_ids(
    tokenizer: Any,
    system_prompt: str,
    early_history: List[Dict[str, str]],
    window_turns: List[Dict[str, Any]],
    current_turn_modality: str,
    current_turn_text: str = "",
    current_turn_audio_len: int = 0,
    audio_placeholder_id: int = -1,
    tool_events: Optional[List[Dict[str, Any]]] = None,
    interrupted_draft: str = "",
) -> List[int]:
    """
    Build exact flat token-ID sequence for `[System + Early Text History] + [Window Turns] + [Current Turn]`.
    Audio spans are represented by `[audio_placeholder_id] * n_valid` so training and serving can assert
    100% bit-exact token-ID & audio-span alignment!
    """
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)
    ids: List[int] = []
    # 1. System + Early Text History (without trailing USER_OPEN yet)
    prefix = build_text_prefix_str(
        history=early_history,
        default_system_prompt=system_prompt,
        system_prompt=system_prompt,
        append_user_open=False,
    )
    ids.extend(enc(prefix))

    # 2. Recent-window turns (native audio or native text + assistant reply / [INTERRUPTED])
    for wt in window_turns:
        ids.extend(enc(USER_OPEN))
        if wt.get("modality") == "audio":
            ids.extend([audio_placeholder_id] * int(wt["audio_len"]))
        else:
            ids.extend(enc(str(wt.get("user_text") or "")))
        ids.extend(enc(format_assistant_reply_block(str(wt.get("reply_text") or ""), interrupted=bool(wt.get("interrupted", False)))))

    # 3. Optional pending tool events & interrupted draft bookmark before current turn
    for ev in (tool_events or []):
        ids.extend(enc(f"<|im_start|>system\n[async_tool_result id={ev['tool_id']}]: {ev['result']}{TURN_CLOSE}"))
    if interrupted_draft and interrupted_draft.strip():
        ids.extend(enc(f"<|im_start|>system\n[interrupted_draft_remaining]: {interrupted_draft.strip()}{TURN_CLOSE}"))

    # 4. Current user turn + assistant open
    ids.extend(enc(USER_OPEN))
    if current_turn_modality == "audio":
        ids.extend([audio_placeholder_id] * int(current_turn_audio_len))
    else:
        ids.extend(enc(current_turn_text))
    ids.extend(enc(ASSISTANT_OPEN))
    return ids
