# Rush v0.3 Technical Report: Zero-Forgetting Full-Duplex Speech LLMs, Orthogonal Model Merging, and Hybrid L1/L2 Turn-Taking

**Authors**: Rush Research & Engineering Team  
**License**: 100% Apache-2.0 — zero commercial revenue cap (`Shiyao-Huang/rush`, `swmt/Rush-2B`, `swmt/Rush-0.8B`, `swmt/Rush-0.3B`)

---

## 1. Executive Summary & Main Pareto Frontier

We present **Rush v0.3**, a zero-forgetting (`pure_text_max_abs_diff == 0.00000000`) family of native full-duplex speech language models spanning `0.32B` to `2.0B` active LLM parameters (`Rush-0.3B v0.1.0`, `Rush-0.8B v0.2.0`, `Rush-2B v0.3.0`). Rush keeps the pretrained text backbone and Qwen3-ASR front-end 100% frozen, attaching either residual DualFFN speech experts (`0.3B / 0.8B`) or a **Cross-Modal Audio Projector (`1L 16384d GELU`)** and isolated speech LoRA pathways (`2B`).

1. **Orthogonal Model Merging (`Rush-2B v0.3.0 M1`)**: Combines English VoiceBench gains with bilingual conversational fluency via modular capability composition, reaching **`63.24%` full VoiceBench Core-3 Macro (`n=4,049`, `+2.70pp` over `v0.2.0`, `85.22%` retention, `31.62/B`)** and **`37/42` (`88.10%`) on `Volc-42`** (matching `Sophon-Realtime-32B-Flash`).
2. **Hybrid L1/L2 Full-Duplex Turn-Taking (`Gate v8 -> Gate v9 -> Calibrated L2 LoRA`)**: Lifts official `Full-Duplex-Bench` (`v1.0 + v1.5`) 4-dim macro from `71.68%` to **`81.62%` (`+9.94pp`)**, 6-dim extended average from `49.79%` to **`77.92%` (`+28.13pp`)**, v1.5 backchannel hold to **`100.0%`**, talking-to-other hold to **`74.0%`**, and background-speech hold to **`67.0%`**.
3. **Native Apple Silicon MLX Speed & Function-Call Demuxing (`SpokenToolDemuxer`)**: Prefix-safe streaming demuxing guarantees `tool_token_leak_to_tts == 0`; native Apple Silicon MLX 8-bit full-duplex runs at **`TTFA 138.7 ms`**, WS first-audio **`239 ms`**, and **Kokoro `RTF = 0.0316`** (`314 MB` TTS footprint).

## 2. Official Full-Duplex-Bench (`v1.0 + v1.5`) Evolution

<p align="center">
  <img src="../assets/fig3_fdb_evolution.svg" alt="Figure: Official Full-Duplex-Bench 7-subset evolution from Gate v8 to Gate v9 + L2 Arbiter" width="900"/>
</p>

| Configuration | Pause Wait (`n=137`) | Backchannel Hold v1.5 (`n=98`) | Smooth Turn Post-Pause (`n=137`) | Smooth Turn Context (`n=200`) | User Interruption v1.0 (`n=200`) | **4-Dim Macro** | Talking-to-Other (`n=100`) | Background Speech (`n=100`) | **6-Dim Extended** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gate_v8_raw` (`a52c78aa...`) | `0.00%` | `86.73%` | `100.0%` | `100.0%` | `100.0%` | `71.68%` | `1.0%` | `11.0%` | `49.79%` |
| `gate_v9_smooth` (`f080bc0e...`) | `16.79%` | `94.90%` | `99.27%` | `99.00%` | `100.0%` | `77.67%` | `0.0%` | `1.0%` | `51.95%` |
| `gate_v9_l1_l2` (zero-shot L2) | `16.79%` | **`100.0%`** | `99.27%` | `99.00%` | `94.00%` | `77.45%` | `15.0%` | `29.0%` | `58.96%` |
| **`gate_v9_l1_l2_cal`** (`L2 LoRA`, `78–86 ms`) | **`63.50%`** | **`100.0%`** | `99.27%` | `70.50%` | `92.50%` | **`81.62%`** | **`74.0%`** | **`67.0%`** | **`77.92%`** |

## 3. Honest Negative Results & Physical Boundaries

1. **Static 3-Way Function-Call Merging Trade-Off**: Statically merging a dedicated Function-Call LoRA into `M1` lifted strict spoken FC to `9/10` (`0%` FP) but degraded `OpenBookQA` by `-4` to `-8pp`; therefore `Rush-2B v0.3.0` retains `M1` and recommends hot-swappable FC adapters or joint training.
2. **TTS Prosody Boundary**: `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` hard-disables text `instruct` (`instruct=None`), and self-distilled hidden adapters compress pitch dynamic range (`-34.4%` F0 range).
3. **Zero Benchmark Contamination**: All training manifests enforce `post_filter_overlap == 0` against VoiceBench (`n=4,049`), `Volc-42`, `Free-32`, and `long_horizon_24`.

## 4. Audited Artifact SHA-256 Registry (`v0.3.0` Live on `swmt/Rush-2B`)

| Artifact | SHA-256 |
|---|---|
| `adapter/connector.safetensors` (`M1`) | `e382082577c6d01171ec29183793edbe12c6c43d6593bd05d2170962d114e001` |
| `adapter/audio_lora/adapter_model.safetensors` | `30ec6b2a7970e156b8da9c0ed5110c197151302e1d3357309f116e4990e6f55a` |
| `adapter/llm_lora/adapter_model.safetensors` (`M1`) | `e36ca3ecf7c60a0dcc2f3108ab6dca82152b348390692cded8bbf31706785fdd` |
| `adapter/llm_lora_mlx/adapters.safetensors` (`M1`) | `4b466d3f3abfcb66c36e901a20fc98e72e5b414596b8cd54e17b8da457ec54fa` |
| `gate_v9/audio_causal_gate_v9.pt` | `f080bc0e969e5d6713970ed0b9554614b6d53f3efd1f2b4d18f7724df886bb4c` |
| `decode_contract.json` | `3ca276f8581c3f7be54a3d139845a27ce434ca56f0d66b1d4cf8335a5de84021` |
