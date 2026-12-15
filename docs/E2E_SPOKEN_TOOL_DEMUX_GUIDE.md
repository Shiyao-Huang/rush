# End-to-End Speech + Function Call Guide (`SpokenToolDemuxer` + `ZeroInitHiddenBridge`)

This guide documents how `Rush-2B v0.3.0` streams natural spoken responses directly from hidden states into frozen `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` while strictly keeping `<tool_call>`, `<tool_response>`, `<think>`, and inline duplex control tokens silent.

Reference implementation: [`async-duplex-engine/rush_e2e_hidden_bridge.py`](../async-duplex-engine/rush_e2e_hidden_bridge.py).

## 1. Architecture Overview

A single `Rush-2B` turn can interleave spoken utterances with silent control or tool-execution segments:

```text
Rush-2B (Qwen3.5-2B frozen, hidden_size=2048, vocab=151,936)
  stream of (tok_id, text_piece, e_talker, h_thinker)
        │
        ▼
SpokenToolDemuxer (prefix-safe lookahead FSM)
  ├── SILENT_TOOL      (<tool_call>...</tool_call>)       ──► Tool Executor (NEVER sent to TTS)
  ├── SILENT_TOOL_RESP (<tool_response>...</tool_response>) ──► Thinker KV Cache only
  ├── SILENT_THINK     (<think>...</think>)               ──► Dropped silently
  ├── INLINE_SILENT    (<|listen|>, <|speak|>, <|barge_in|>, <|im_end|>, <|im_start|>)
  └── SPOKEN           (confirmed speech tokens 1:1 aligned with h_thinker)
        │
        ▼
ZeroInitHiddenBridge v2 (~5.25M params, fp32 master, L2 soft-cap <= 0.10 default)
  e_fused(t) = e_talker(t) + soft_cap(tanh(res_alpha) * Bridge(h_thinker(t)))
        │
        ▼
Frozen Qwen3-TTS-12Hz-0.6B-CustomVoice Talker (12.5 Hz / 80 ms 24 kHz PCM frames)
```

### Key Invariants

1. **Zero LLM drift**: `Qwen/Qwen3.5-2B` stays frozen (`pure_text_max_abs_diff == 0.0`).
2. **Step-0 bit-exact TTS clarity**: `ZeroInitHiddenBridge` initializes `down_proj.weight = 0` and `res_alpha = 1.0`. At step 0, `Bridge(h_t) == 0.0` identically (`step0_logits_max_abs_diff == 0.0`), while non-zero gradients flow into `down_proj` from step 1.
3. **Per-token L2 soft-cap guardrail**: `max_delta_ratio = 0.18` smoothly bounds `||delta|| / ||talker_text_emb|| < 0.18` via `cap * tanh(ratio / cap)`, transferring prosody and conversational context without distorting phonemes.
4. **Zero tool leakage into TTS**: `SpokenToolDemuxer` buffers any `<` prefix that could start a silent tag (`<tool_call>`, `<tool_response>`, `<think>`, `<|speak|>`, etc.) until disambiguated, guaranteeing `tool_token_leak_to_tts == 0` even when tags split arbitrarily across BPE tokens (e.g. `"<"`, `"tool"`, `"_call>"`).

## 2. Quick Start (Python API)

```python
import asyncio
import torch
from rush_e2e_hidden_bridge import (
    AsyncZeroLatencyDuplexPipe,
    HiddenBridgeConfig,
    SpokenToolDemuxer,
    ZeroInitHiddenBridge,
)

# 1. Initialize ZeroInitHiddenBridge v2 (keep fp32 master weights)
cfg = HiddenBridgeConfig(
    thinker_hidden_size=2048,
    talker_text_hidden_size=2048,
    bottleneck_dim=854,       # ~5.25M params
    max_residual_scale=1.0,
    max_delta_ratio=0.18,     # strict per-token L2 soft-cap
)
bridge = ZeroInitHiddenBridge(cfg).eval()
# Load trained v0.3.0 checkpoint when available:
# bridge.load_state_dict(torch.load("bridge_v2/zero_init_hidden_bridge_v2.pt", map_location="cpu"))

# 2. Prefix-safe streaming demuxer for mixed Spoken + Function Call turns
demux = SpokenToolDemuxer()

async def demuxed_thinker_stream(raw_token_stream):
    """Yields only confirmed SPOKEN (tok_id, e_talker, h_thinker) tuples to TTS."""
    async for tok_id, text_piece, e_talker, h_thinker in raw_token_stream:
        for s_tok_id, _s_text, s_et, s_ht in demux.feed(tok_id, text_piece, e_talker, h_thinker):
            yield s_tok_id, s_et, s_ht
    for s_tok_id, _s_text, s_et, s_ht in demux.flush():
        yield s_tok_id, s_et, s_ht

# 3. Overlapped producer -> consumer duplex pipeline with <1 ms barge-in cancel
pipe = AsyncZeroLatencyDuplexPipe(bridge)

async def run_duplex_turn(raw_token_stream, talker_step_fn):
    pcm_frames, ttfa_ms = await pipe.run_turn(
        demuxed_thinker_stream(raw_token_stream),
        talker_step_fn,
    )
    # Any extracted <tool_call> payloads are ready in demux.tool_call_texts
    return pcm_frames, ttfa_ms, list(demux.tool_call_texts)
```

### Handling Instant Barge-In

When `Gate v8` triggers `<|barge_in|>` mid-utterance, call:

```python
pipe.barge_in_cancel()
```

This immediately cancels both the Thinker producer and Talker consumer queues while recording `pipe.spoken_tokens` so the dialogue manager can inject exact `[INTERRUPTED]` history back into `Rush-2B` under `multiturn_contract.py`.

## 3. Training Guardrails (If Fine-Tuning `ZeroInitHiddenBridge`)

- Keep `ZeroInitHiddenBridge` in **`float32` master precision** (`bridge.to(device, dtype=torch.float32)`), cast inputs to `float32` around `bridge(...)`, and cast `fused_text_emb` back to `raw_text_emb.dtype`.
- Apply `weight_decay=0.0` to `in_norm.weight` and `res_alpha` (`ndim < 2`), and `weight_decay=0.01` to projection matrices.
- Add `compute_bridge_delta_l2_reg(fused_text_emb, raw_text_emb, target_ratio=0.12, weight=0.05)` to keep typical token-level perturbation around `<= 0.12` while the hard soft-cap enforces `< 0.18`.

## 4. Built-In Self-Test

Verify Step-0 bit-exactness, first-step gradient flow, L2 soft-cap (`< 0.18`), async barge-in cancellation, and zero tool-token leakage (`tool_token_leak_to_tts == 0`):

```bash
python3 async-duplex-engine/rush_e2e_hidden_bridge.py --self-test
```

Expected pass line:

```text
RUSH_E2E_HIDDEN_BRIDGE_PASS: params=5.25M, step0_max_abs_diff=0.0, down_proj_grad=..., l2_cap_max_ratio=0.1800<0.18, tool_token_leak_to_tts=0, ...
```
