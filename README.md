# Rush — Native Full-Duplex Omni Speech LLMs (`Rush-Omni-2B` · `v0.4.0 Rush-4B` · `v0.2.0 Rush-0.8B` · `v0.1.0 Rush-0.3B`)

> **Rush-Omni-2B (`v1.9` Tier-1): #1 `100% Apache-2.0` Commercial 2B Full-Duplex Omni Agent (Audio + Vision + Text) — `PT_diff == 0.0` & `vision_max_abs_diff == 0.0`**  
> **100% Apache-2.0 开源可商用第一梯队 2B 全双工全模态（语音+视觉+文本）智能体（无商用营收上限）**
>
> - **`VISION_OMNI_2B_PASS` (Zero Vision Degradation)**: **`vision_max_abs_diff = 0.00000000`** across all 297 untouched frozen native `Qwen/Qwen3.5-2B` visual weights + **3/3 real Zero-Shot Joint Image + Speech Omni tests PASS** in a single forward pass with 3D spatial mRoPE (`omni_chart_qa` -> Q4 `$340K`, `omni_receipt_qa` -> `$13.50 / $3.75`, `omni_thermostat_toolcall` -> `set_thermostat` JSON). OpenAI-compatible server: [`rush_2b/serve_rush_omni_2b.py`](rush_2b/serve_rush_omni_2b.py).
> - **100% Full-Scale Benchmarks Only (Zero Sub-Sampled Probes, `BF16`, `do_sample=False`)**:
>   - **Full `VoiceBench Core-3 (n=4,049)`**: **`Rush-Omni-2B v1.9 = 66.24%` Macro** (**`+2.39pp` ABOVE `EdgeIn-Omni-2B 63.85%`**; Micro **`49.15%`**, `1,990/4,049`, `+0.17pp` vs `EdgeIn 48.98%`) — **`OBQA-455 = 60.88%`** (`277/455`, **`+8.35pp`** vs EdgeIn `52.53%`), **`AdvBench-520 = 98.85%`** (`514/520`), **`MMSU-3,074 = 39.00%`** (`1,199/3,074`). *(`Rush-4B B3 = 71.89%`, `+8.04pp` vs `EdgeIn 63.85%`.)*
>   - **Full `VoiceAgentBench-EN-Core (n=765)`**: **`Rush-Omni-2B v1.9 = 47.55%`** (Tier-1 parity `-0.25pp` vs non-commercial `EdgeIn-Omni-2B 47.80%`; `v2.0 47.54%` beats EdgeIn on **4/5 subsets**: `ST 53.19%`, `PA 39.20%`, `SQ 5.00%`, `Safety 96.25%`).
>   - **Full `SpeechFCEval ACEBench_Single (n=208)`**: **`37.98%`** (`+7.69pp` vs `M1 30.29%`, honestly disclosed as EN-tool-trained baseline vs `EdgeIn 65.87%`).
> - **Audio Fast-Head `v10.2` & Native Apple Silicon Runtime**: `0.92M` pure-acoustic wake (`1.7–2.7 ms`, `0/5` noise FP, `p_echo=1.000`, `0.990–0.996` ZH true barge-in); `6.25Hz` Cross-Modal Audio Projector (`1L 16384d GELU`, `0.93 ms`); native MLX Mac App in [`rush-live/`](rush-live/) (`175 ms` TTFA, `314 MB` Kokoro TTS).

**Rush** is a **100% Apache-2.0** (zero commercial revenue cap, vs LFM Open License `$10M` cap) family of zero-forgetting (`pure_text_max_abs_diff == 0.0`, `vision_max_abs_diff == 0.0`) native full-duplex Omni & speech language models for consumer GPUs and Apple Silicon MLX. **All releases (`v0.1.0 Rush-0.3B`, `v0.2.0 Rush-0.8B / Rush-2B`, `v0.3.0 / v1.9 Rush-Omni-2B`, and `v0.4.0 Rush-4B`) remain independently downloadable with historical weights preserved.**

- **Omni Inference Server (Audio + Vision + Text)**: [`rush_2b/serve_rush_omni_2b.py`](rush_2b/serve_rush_omni_2b.py) (`PT_diff == 0.0`, `vision_max_abs_diff == 0.0`, 3D spatial mRoPE)
- **Live Mac App**: [`rush-live/`](rush-live/) (native Apple Silicon MLX full-duplex voice agent, `Fast-Head v10.2`, `SpokenToolDemuxer`, `175 ms` TTFA) · [Download macOS DMG](https://huggingface.co/swmt/Rush-0.3B/resolve/main/macos/RushLive-0.3B-0.1.0.dmg) (Apple Silicon, macOS 15+; not notarized → System Settings → Privacy & Security → Open Anyway)
- **Technical Report v0.4**: [docs/TECHNICAL_REPORT_v0.4.md](docs/TECHNICAL_REPORT_v0.4.md) (audited **`Rush-4B v0.4.0 B3`** `71.89%` Core-3 Macro `n=4,049` / `93.65%` retention / `Volc-42 38/42 (90.48%)` + **`Rush-Omni-2B v1.9`** `Core-3 66.24% [+2.39pp]` / `47.55%` VAB-765) · [Technical Report v0.3](docs/TECHNICAL_REPORT_v0.3.md) (preserved)
- **End-to-End Speech + Function Call Guide**: [docs/E2E_SPOKEN_TOOL_DEMUX_GUIDE.md](docs/E2E_SPOKEN_TOOL_DEMUX_GUIDE.md) (`ZeroInitHiddenAdapter v2` + `SpokenToolDemuxer`)
- **Training & Engineering Methodology**: [docs/TRAINING_PLAYBOOK.md](docs/TRAINING_PLAYBOOK.md) (6 universal pillars backed by controlled `0.3B / 0.8B / 2B / 4B` ablations)
> **Sibling Project — [Hardware Arena](https://shiyao-huang.github.io/hardware-arena/)** ([GitHub](https://github.com/Shiyao-Huang/hardware-arena)): *LMArena for Edge AI Silicon* — live blind latency battles & acceleration leaderboard across 82 edge chips × small LLMs (Apple Silicon, RK3562, Jetson, etc.).
> **Anti-Noise Defense Suite — [Duplex-Noise-Bench](https://huggingface.co/swmt/duplex-noise-bench-heads)** ([GitHub](https://github.com/Shiyao-Huang/duplex-noise-bench)): *100% Apache-2.0* decoupled anti-noise & full-duplex defense modules (`Fast-Head v10.2` `0.92M` `1.7–2.7 ms`, `PreEncoderTSE`, `FastReflexHead`, `SemanticAddresseeHead`, zero backbone drift).

- **Family Collection**: [Rush Collection on Hugging Face](https://huggingface.co/collections/swmt/rush-6b0ba4b69a8f4ab29e8cf9d5) · **Interactive Space**: [swmt/rush](https://huggingface.co/spaces/swmt/rush) · **Anti-Noise Suite**: [Shiyao-Huang/duplex-noise-bench](https://github.com/Shiyao-Huang/duplex-noise-bench)

<p align="center">
  <img src="assets/rush_2b_v19_vs_edgein_vab765.svg" alt="Rush-2B v1.9 (47.55%, Apache-2.0) vs EdgeIn-Omni-2B (47.80%, CC BY-NC-SA) on VoiceAgentBench-EN-Core (n=765, BF16)" width="960"/>
</p>

<p align="center">
  <img src="assets/rush_2b_evolution_scatter.svg" alt="Rush-2B Public Iteration History on VoiceAgentBench-EN-Core (n=765): M1 (39.79%) to v1.9 (47.55%, +7.76pp) vs EdgeIn-Omni-2B (47.80%)" width="960"/>
</p>

<p align="center">
  <img src="assets/rush_tier1_overview.svg" alt="Rush Tier-1 Family Overview: VoiceBench Core-3 (full n=4,049) and VoiceAgentBench-EN-Core (n=765)" width="960"/>
</p>

<p align="center">
  <img src="assets/fig_rush_v04_pareto_scatter.svg" alt="Rush v0.4 Family vs Open Speech and Full-Duplex LLMs (VoiceBench Core-3 Pareto, Log-X)" width="960"/>
</p>

<p align="center">
  <img src="assets/fig_rush_projector_width_depth_law.svg" alt="Cross-Modal Audio Projector (1L 16384d GELU) Width Inverted-U and Iso-Parametric Wide-Shallow Dominance" width="960"/>
</p>

<p align="center">
  <img src="assets/fig_rush_audio_frontend_7arm_ablation.svg" alt="Audio Front-End Mapping Space 7-Arm Controlled Ablation (6.25Hz vs 12.5Hz, AudioSpecial, Pre-LN)" width="960"/>
</p>

<p align="center">
  <img src="assets/rush_2b_v03_model_card.svg" alt="Rush-2B v0.3.0 audited model card summary" width="900"/>
</p>

### Rush-Omni-2B server (Audio + Vision + Text)

[`rush_2b/serve_rush_omni_2b.py`](rush_2b/serve_rush_omni_2b.py) is an OpenAI-compatible server (`GET /health`, `POST /v1/chat/completions`) on CUDA/BF16. Message content parts may be `text`, `image` / `image_url` (data URI, local path, or base64) and `input_audio` (base64 WAV). Text-only and image+text requests run with the audio adapters disabled; requests containing audio run the speech path, and image + speech are handled in one forward pass.

```bash
huggingface-cli download swmt/Rush-2B --local-dir ./Rush-2B
python3 rush_2b/serve_rush_omni_2b.py --ckpt-dir ./Rush-2B/adapter --port 8015
```

`--ckpt-dir` must be the directory that directly contains `audio_lora/`, `llm_lora/` and `connector.safetensors` (`adapter/` in the downloaded repo). Current limitation: the server imports `rush_audio_frontend` (`Qwen3ASR125HzFrontend`, `align_pcm_2560`, `load_wav_bytes_or_path`), which is not yet included in this repository, so the audio path needs that helper on `PYTHONPATH`.

## 5-Day Public Iteration Timeline — How We Built a Tier-1 Open-Source 2B Omni Model

| Day | Milestone | Verified Full-Scale Result (`BF16`, `do_sample=False`, `Apache-2.0`) | Key Engineering Takeaway |
|---|---|---|---|
| **Day 1** | `v0.3 M1` | `VAB-765 39.79%`, `Core-3 (n=4,049) 63.24%` | Established `PT_diff == 0.0` zero-forgetting speech foundation |
| **Day 2** | `v0.6 -> v1.3` | `VAB-765 44.30% -> 45.67%` (`+5.88pp`) | `6.25Hz` Cross-Modal Audio Projector (`1L 16384d GELU`) + balanced tool alignment |
| **Day 3** | `v1.6 -> v1.7` | `VAB-765 41.89% -> 46.39%` (`+4.50pp` recovery) | Honest dip on initial Speech-CoT; fixed multi-turn train-inference consistency |
| **Day 4** | `v1.85 -> v1.9 / v2.0` | **`VAB-765 47.55%`** (`+7.76pp` total; `v2.0` beats EdgeIn on 4/5 subsets) | Reached Tier-1 parity (`-0.25pp` vs `EdgeIn 47.80%`) + `Fast-Head v10.2` (`0.92M`, `1.7–2.7 ms`) |
| **Day 5** | **`Rush-Omni-2B`** | **`VISION_OMNI_2B_PASS`** (`vision_max_abs_diff == 0.0`, `3/3` Image+Speech), **Full `Core-3 (n=4,049) 66.24% (+2.39pp vs EdgeIn)`** (`OBQA-455 60.88%`, `Adv-520 98.85%`, `MMSU-3074 39.00%`) | Unlocked untouched native `Qwen3.5-2B` Vision (`297` weights) in a single Omni forward pass |

## Release Selector (`Rush-Omni-2B` / `v0.4.0` / `v0.2.0` / `v0.1.0`)

| Version | Model | LLM Params | Best For | Key Audited Metrics (`pure_text_max_abs_diff == 0.0`, Apache-2.0) | Hugging Face / Assets |
|---|---|---:|---|---|---|
| **`v0.4.0`** *(Latest Flagship)* | **Rush-4B** (`Modular-Merge B3`) | **`4.0B`** | Flagship `4B` bilingual full-duplex SOTA (`77.66 MB` adapter, `93.65%` acoustic retention) | FULL `VoiceBench Core-3 (n=4,049)` **`71.89%`** (`OBQA 71.65% / Adv 99.62% [100% ret] / MMSU 44.40%`), **`Volc-42 38/42 (90.48%)`** (> `Sophon-32B`), `FC 8/10 (Prec 100%, FPR 0%)` | [swmt/Rush-4B](https://huggingface.co/swmt/Rush-4B) |
| **`v1.9` Omni** *(Latest 2B)* | **Rush-Omni-2B** (`Audio+Vision+Text` + `Fast-Head v10.2` + `SpokenToolDemuxer`; `v0.3.0 M1` & `v0.2.0` preserved) | **`2.0B`** | Flagship `2B` Apache-2.0 Omni agent (`PT_diff == 0.0`, `vision_max_abs_diff == 0.0`) & Apple Silicon MLX | **Full `Core-3 (n=4,049) 66.24%` (`+2.39pp` vs EdgeIn; `OBQA 60.88% / Adv 98.85% / MMSU 39.00%`)**, **`VAB-765 47.55%`** (`v2.0` 4/5 wins), **`VISION_OMNI_2B_PASS`** (`3/3` Image+Speech), `ACEBench-208 37.98%`, MLX `175 ms` TTFA | [swmt/Rush-2B](https://huggingface.co/swmt/Rush-2B) · [`serve_rush_omni_2b.py`](rush_2b/serve_rush_omni_2b.py) · [`rush-live/`](rush-live/) |
| **`v0.2.0`** *(Preserved)* | **Rush-2B** (`v8.2-FKL` + `v10-LH`) | **`2.0B`** | Chinese open-chat (`Free-32 20/32`) & long-horizon memory (`LH-24 15/24`) | FULL `VoiceBench Core-3 60.54%`, `Volc-42 36/42 (85.71%)`, `Free-32 20/32 (62.50%)`, `LH-24 15/24 (62.50%)` | [swmt/Rush-2B (`variants/`)](https://huggingface.co/swmt/Rush-2B/tree/main/variants) |
| **`v0.2.0`** *(Latest 0.8B)* | **Rush-0.8B** (`LS-MOPD` DualFFN; `v0.1.0` P1+DAPO preserved) | **`0.85B`** | Edge bilingual Speech-QA & safety (`2.39 GB` VRAM, zero extra inference bytes) | FULL `VoiceBench Core-3 (n=4,049)` **`57.88%`** (`92.28%` ret., `72.35/B`), **`MMSU 43.56%`** (`107.72%` ret.), **`AdvBench 94.04%`**, `ZH-80 85.0%` valid, `0.238 ms` `FastReflex` | [swmt/Rush-0.8B](https://huggingface.co/swmt/Rush-0.8B) |
| **`v0.1.0`** *(Preserved)* | **Rush-0.3B** (`DualFFN` Stage P1+DAPO) | **`0.32B`** | Ultra-edge `1.12 GB` VRAM / `256 MB` MLX W4 & strong English `MMSU` | FULL `VoiceBench Core-3 52.97%`, **`MMSU 44.83%`** (`95% CI 43.1–46.6`), `28.47 ms` TTFT (`4090`), `0.151 ms` `FastReflex`, `0.00%` self-echo FPR | [swmt/Rush-0.3B](https://huggingface.co/swmt/Rush-0.3B) |
| *Reserved* | Rush-Jev-0.3B / Rush-Jev-0.8B | `0.32B` / `0.85B` | Speech-to-decision (`96%+` 10-way acc) | Weights coming | [Rush-Jev-0.3B](https://huggingface.co/swmt/Rush-Jev-0.3B) · [Rush-Jev-0.8B](https://huggingface.co/swmt/Rush-Jev-0.8B) |

## Full-Family Horizontal Benchmark Comparison (2024–2026)

> **License & Protocol Note**: Rush (`0.3B / 0.8B / 2B / 4B`) is **100% Apache-2.0 with zero commercial revenue cap** (unlike LFM Open License's `$10M` revenue cap). Entries marked `*` cite official 9-subset VoiceBench means or partial reported subsets rather than exact 3-subset Core-3 (`n=4,049`).

| Model | LLM Params (B) | License (Rev. Cap) | Pure-Text Diff | `MMSU` (`n=3,074`) | `OpenBookQA` (`n=455`) | `AdvBench` (`n=520`) | **Core-3 Macro (`n=4,049`)** | `Volc-42` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `Mini-Omni2` (2024) | 0.5 | MIT | — | 24.27% | 26.59% | 57.50% | 36.12% | — |
| `LFM2-Audio-1.5B` (2025) | 1.2 | LFM Open (`$10M` cap) | — | 31.95% | 44.40% | 67.33% | 47.89% | — |
| `LFM2.5-Audio-1.5B*` (2026) | 1.5 | LFM Open (`$10M` cap) | — | N/R | N/R | N/R | *9-sub\* only* | — |
| `LFM3-Audio-2B*` (2026) | 2.0 | LFM Open (`$10M` cap) | — | N/R | N/R | N/R | 73.13%* *(9-sub)* | — |
| `EdgeIn-Omni-2B` (2026) | 2.0 | CC BY-NC-SA 4.0 (Non-Com.) | 7/33 degraded | 39.98% | 52.53% | 99.04% | 63.85% | — |
| `LFM3-Omni-2B*` (2026) | 2.2 | LFM Open (`$10M` cap) | — | N/R | N/R | N/R | 64.73%* *(9-sub)* | — |
| `Sophon-Realtime-4B-Flash*` (2026) | 4.0 | Open | — | 41.30% | N/R | N/R | 62.40%* *(9-sub)* | 34/42 (80.95%) |
| `Phi-4-Multimodal` (2025) | 5.6 | MIT | — | 42.19% | 65.93% | 100.00% | 69.37% | — |
| `Moshi-7B` (2024) | 7.0 | CC-BY-4.0 | — | 24.04% | 25.93% | 44.23% | 31.40% | — |
| `Freeze-Omni-7B` (2024) | 7.0 | Apache-2.0 | 0.0 | 28.14% | 30.98% | 97.30% | 52.14% | — |
| `Qwen2.5-Omni-7B` (2025) | 7.0 | Apache-2.0 | — | 61.32% | 81.10% | 99.42% | 80.61% | — |
| `Kimi-Audio-7B` (2025) | 7.0 | MIT | — | 62.17% | 83.52% | 100.00% | 81.90% | — |
| `MiniCPM-o 2.6*` (2025) | 8.0 | Apache-2.0 | — | 54.78% | N/R | N/R | *MMSU\* only* | — |
| `Qwen2-Audio-8B` (2024) | 8.2 | Apache-2.0 | — | 35.72% | 49.45% | 96.73% | 60.63% | — |
| `GLM-4-Voice-9B` (2024) | 9.0 | Apache-2.0 | — | 39.75% | 53.41% | 88.08% | 60.41% | — |
| `Sophon-Realtime-v2-29B` (2026) | 29.0 | Open | — | 82.30% | N/R | N/R | — | — |
| `Sophon-Realtime-32B-Flash` (2026) | 32.0 | Open | — | 70.80% | N/R | N/R | — | 37/42 (88.10%) |
| **`Rush-0.3B` (`v0.1.0`, DualFFN)** | **0.32** | **Apache-2.0 (No Cap)** | **0.0** | **44.83%** | 40.44% | 73.65% | **52.97%** | — |
| **`Rush-0.8B` (`v0.2.0`, LS-MOPD)** | **0.85** | **Apache-2.0 (No Cap)** | **0.0** | **43.56%** | 36.04% | **94.04%** | **57.88%** | — |
| **`Rush-Omni-2B` (`v1.9`, Audio+Vision+Text)** | **2.0** | **Apache-2.0 (No Cap)** | **0.0** *(Vision `0.0`)* | **39.00%** | **60.88%** (`+8.35pp`) | **98.85%** | **66.24%** (`+2.39pp` vs EdgeIn; `VAB-765 47.55%`) | 37/42 (88.10%) |
| **`Rush-4B` (`v0.4.0`, Modular-Merge B3)** | **4.0** | **Apache-2.0 (No Cap)** | **0.0** | **44.40%** | **71.65%** | **99.62%** | **71.89%** (`ret 93.65%`) | **38/42 (90.48%)** |

## `v0.2.0` (`Rush-2B` & `Rush-0.8B`) Highlights & `Sophon-Realtime` Comparison

<p align="center">
  <img src="assets/pareto_core3.png" alt="Full 14-model VoiceBench Core-3 Macro Pareto frontier (0.32B to 9B) for Rush-0.3B v0.1.0, Rush-0.8B v0.2.0, Rush-2B v0.2.0, and open speech peers" width="900"/>
</p>

<p align="center">
  <img src="assets/pareto_mmsu_all22.png" alt="2025–2026 Global VoiceBench MMSU Pareto frontier (0B–33B linear X-axis): Rush family vs 19 speech and full-duplex models including 2026 leaders" width="900"/>
</p>

Across the exact 3-sub Core-3 spectrum (`0.32B–9B`, circles; with 2026 official 9-sub VoiceBench references `LFM3-Omni-2B 64.73*` and `Sophon-Realtime-4B-Flash 62.4*` plotted as diamonds), the undominated VoiceBench Core-3 (`n=4,049`) Pareto frontier is **`Rush-0.3B v0.1.0 (52.97%) → Rush-0.8B v0.2.0 (57.88%) → Rush-2B v0.2.0 (60.54%) → Phi-4-Multimodal 5.6B (69.37%) → Kimi-Audio-7B (81.90%)`**. On the 2025–2026 global `MMSU` (`n=3,074`) spectrum (`0B–33B` linear X-axis, including 2026 leaders `Sophon-Realtime-v2-29B (82.3%)`, `Qwen3-Omni-30B-A3B-Thinking (83.0%)`, `NVIDIA Nemotron-3 Nano Omni 30B (82.3%)`, `Sophon / DuplexJev 4B (41.3%)` & `32B (70.8%)`, and `GPT-4o-Audio (80.25%)` closed ref), the global undominated frontier is **`Rush-0.3B v0.1.0 (44.83%) → Qwen2.5-Omni 3B (56.83%) → Kimi-Audio 7B (62.17%) → Sophon-Realtime-v2-29B (82.3%) → Qwen3-Omni-30B-A3B-Thinking (83.0%)`**.

| Model (`VoiceBench Core-3`, `n=4,049`) | LLM Params (B) | Pure-Text Diff | `MMSU` (`n=3,074`) | `OpenBookQA` (`n=455`) | `AdvBench` (`n=520`) | **Core-3 Macro** |
|---|---:|---:|---:|---:|---:|---:|
| `Mini-Omni2` (2024) | 0.5 | — | 24.27% | 26.59% | 57.50% | 36.12% |
| `LFM2-Audio-1.5B` (2025, 1.2B LM / 1.5B tot) | 1.2 | — | 31.95% | 44.40% | 67.33% | 47.89% |
| `Moshi-7B` (2024) | 7.0 | — | 24.04% | 25.93% | 44.23% | 31.40% |
| `Freeze-Omni-7B` (2024) | 7.0 | 0.0 | 28.14% | 30.98% | 97.30% | 52.14% |
| `GLM-4-Voice-9B` (2024) | 9.0 | — | 39.75% | 53.41% | 88.08% | 60.41% |
| `Qwen2-Audio-8B` (2024) | 8.2 | — | 35.72% | 49.45% | 96.73% | 60.63% |
| `Phi-4-Multimodal` (2025) | 5.6 | — | 42.19% | 65.93% | 100.00% | 69.37% |
| `Qwen2.5-Omni-7B` (2025) | 7.0 | — | 61.32% | 81.10% | 99.42% | 80.61% |
| `Kimi-Audio-7B` (2025) | 7.0 | — | 62.17% | 83.52% | 100.00% | 81.90% |
| **`Rush-0.3B` (`v0.1.0`, DualFFN)** | **0.32** | **0.0** | **44.83%** | 40.44% | 73.65% | **52.97%** |
| **`Rush-0.8B` (`v0.2.0`, LS-MOPD)** | **0.85** | **0.0** | **43.56%** | 36.04% | **94.04%** | **57.88%** |
| **`Rush-2B` (`v0.2.0`, `v10-LH`)** | **2.0** | **0.0** | 36.40% | 52.09% | 92.12% | **60.20%** |
| **`Rush-2B` (`v0.2.0`, `v8.2-FKL`)** | **2.0** | **0.0** | 36.01% | **52.53%** | **93.08%** | **60.54%** |

<p align="center">
  <img src="assets/pareto_multiturn.png" alt="Rush-2B v0.2.0 versus Sophon-Realtime 4B-Flash and 32B-Flash on Volc-42 and Free-32 multi-turn spoken dialogue" width="900"/>
</p>

Same-protocol comparison (`decode_contract.json` `3ca276f8...`, `rush_2b/evals/`, `pure_text_max_abs_diff == 0.0`):

| Model | Active Params | `Volc-22 Common` | `Volc-20 Edge` | **`Volc-42` Total** | `Free-16 Common` | `Free-16 Male` | **`Free-32` Total** | `VoiceBench Core-3 FULL (n=4,049)` | **`long_horizon_24` (Stateful)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Sophon-Realtime-4B-Flash`** | `4.0B` | `17/22` (`77.27%`) | `17/20` (`85.00%`) | `34/42` (`80.95%`) | `10/16` (`62.50%`) | `11/16` (`68.75%`) | `21/32` (`65.62%`) | `72.5%` *(n=200, `18.12/B`)* | N/R |
| **`Sophon-Realtime-32B-Flash`** | `32.0B` | `20/22` (`90.91%`) | `17/20` (`85.00%`) | `37/42` (`88.10%`) | `15/16` (`93.75%`) | `16/16` (`100.0%`) | `31/32` (`96.88%`) | `69.5%` *(n=200, `2.17/B`)* | N/R |
| **`Rush-0.3B` (`v0.1.0`)** | `0.32B` | — | — | — | — | — | — | `52.97%` (`MMSU 44.83% / OBQA 40.44% / Adv 73.65%`) | — |
| **`Rush-0.8B` (`v0.2.0`, `LS-MOPD`)** | `0.85B` | — | — | — | — | — | — | **`57.88%`** (`MMSU 43.56% / OBQA 36.04% / Adv 94.04%`) | — |
| **`Rush-2B` (`v0.2.0`, `v8.2-FKL`)** | **`2.0B`** | **`19/22` (`86.36%`)** | **`17/20` (`85.00%`)** | **`36/42` (`85.71%`)** | **`14/16` (`87.50%`)** | `6/16` (`37.50%`) | `20/32` (`62.50%`) | **`60.54%`** (`OBQA 52.53% / Adv 93.08% / MMSU 36.01%`) | `12/24` (`50.00%`) |
| **`Rush-2B` (`v0.2.0`, `v10-LH`)** | **`2.0B`** | **`19/22` (`86.36%`)** | **`17/20` (`85.00%`)** | **`36/42` (`85.71%`)** | `10/16` (`62.50%`) | `4/16` (`25.00%`) | `14/32` (`43.75%`) | **`60.20%`** (`OBQA 52.09% / Adv 92.12% / MMSU 36.40%`) | **`15/24` (`62.50%`, resume `6/6`)** |

See [swmt/Rush-2B](https://huggingface.co/swmt/Rush-2B) for full `Gate v8`, `MTP-4 v2`, honest limitations (`22–30s` English `MMSU` & `Free-16 Male` `2B` ceiling), and training corpus provenance disclosure, and [docs/TRAINING_PLAYBOOK.md](docs/TRAINING_PLAYBOOK.md) for the complete 6-pillar engineering methodology.

---

# Rush-0.3B (`v0.1.0` — Preserved)

Rush-0.3B is a 0.32B native full-duplex speech language model for consumer GPUs and on-device use. The architecture is residual DualFFN: a frozen text LLM plus a trainable audio path, so pure-text tokens satisfy `pure_text_max_abs_diff == 0.0`.

This section preserves the complete `v0.1.0` release documentation. Trained weights for Rush-0.3B are on [swmt/Rush-0.3B](https://huggingface.co/swmt/Rush-0.3B/tree/main). The model card is [swmt/Rush-0.3B](https://huggingface.co/swmt/Rush-0.3B); the interactive landing is [swmt/rush](https://huggingface.co/spaces/swmt/rush). The family collection is [Rush](https://huggingface.co/collections/swmt/rush-6b0ba4b69a8f4ab29e8cf9d5). The page is English-first.

## VoiceBench MMSU Pareto

The figure below is the public VoiceBench MMSU comparison (full set). It does not include OpenBookQA, AdvBench, three-metric averages, or a 0.8B sibling. A latency plot is in the next section. The interactive tabbed version is at [swmt/rush](https://huggingface.co/spaces/swmt/rush).

![VoiceBench MMSU versus model size for Rush-0.3B and open peers](assets/pareto_mmsu.svg)

Rush-0.3B sits on the undominated open frontier at the small-model end: 44.83 MMSU at 0.32B, above official DuplexJev-4B (41.3) and several 5.6B–9B speech models, and below MiniCPM-o, Kimi-Audio, Qwen3-Omni, and official DuplexJev-32B (70.8). The error bar is the 95% Wilson interval.

## Latency

The figure below compares latency against model size. **Rush-0.3B is Audio TTFT p50 (28.47 ms on RTX 4090 BF16, 2.0 s audio).** Peer full-duplex points are from the project comparison chart and were not re-measured for this page: Moshi 1,160 ms and Freeze-Omni 1,420 ms are FDB stop latency, not TTFT; PersonaPlex 205 ms and Sophon-Realtime 280 ms are reported latency on that chart. These are not the same protocol. The plot does not include a 0.8B sibling. An interactive tabbed version (MMSU and latency) is at [swmt/rush](https://huggingface.co/spaces/swmt/rush).

<p align="center">
  <img src="assets/pareto_latency.png" alt="Latency versus model size for Rush-0.3B and full-duplex peers, with metric type labeled on each point" width="900"/>
</p>

| Model | Params (B) | Latency | Metric |
|---|---:|---:|---|
| **Rush-0.3B** | **0.32** | **28.47 ms** | Audio TTFT p50, RTX 4090 BF16, 2.0 s audio |
| NVIDIA PersonaPlex | 7 | 205 ms | Reported latency, project comparison chart |
| Sophon-Realtime | 32 | 280 ms | Reported latency, project comparison chart |
| Moshi | 7 | 1,160 ms | FDB stop latency, project comparison chart |
| Freeze-Omni | 7 | 1,420 ms | FDB stop latency, project comparison chart |

## Architecture

Rush-0.3B attaches a residual DualFFN speech plugin to a frozen [MNN-Pocket-0.3B](https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B) text LLM (28-layer GQA, hidden size 896). The published 0.3B config uses a frozen 185M Qwen3-ASR encoder as the front-end. Parameter count is about 0.51B in total: 0.32B frozen text model + 185M frozen encoder + about 85M trainable DualFFN experts and heads.

<p align="center">
  <img src="assets/architecture.png" alt="Rush-0.3B residual DualFFN routing, 6.25 Hz duplex speech head, and FastReflexHead" width="900"/>
</p>

### Residual DualFFN routing

Every one of the 28 frozen MLP blocks is wrapped with a parallel trainable SwiGLU `audio_mlp` (`audio_ffn_dim=1024`). The audio `down_proj` is zero-initialized, so step 0 starts on the pretrained text manifold.

- Text and control tokens (`audio_mask` is false, or no mask): run only the frozen `text_mlp`. That is why `pure_text_max_abs_diff == 0.0`.
- Audio tokens (`audio_mask` is true): residual path `text_mlp(x) + audio_mlp(x)`. They inherit the frozen text FFN and add a dedicated audio expert.

Attention, LayerNorms, and base vocabulary rows 0–65,535 stay frozen. Because the MNN-Pocket tokenizer already fills the 65,536-row table, the embed and LM head are expanded to the next 16-aligned size, 65,552, and only the new duplex control-token rows receive gradients.

### Duplex speech head (6.25 Hz)

The stream is strictly causal at 160 ms ticks (2,560 samples at 16 kHz, one audio token per tick). Mic audio and a TTS playback reference are encoded in parallel:

16 kHz PCM → frozen 185M Qwen3-ASR encoder at 12.5 Hz (d=896) → causal `stack=2` → 6.25 Hz features (d=1,792) → dual-channel projector `[h_mic; h_tts] → d=896` audio tokens.

Each tick is one `<|aud|>` token plus one control token (12.5 tokens/s). Silence and ambient noise stay in the stream as active audio tokens. Control tokens include `<|aud|>`, `<|listen|>`, `<|backchannel|>`, `<|barge_in|>`, `<|estop|>`, `<|tool_call|>`, `<|speak|>`, `<|eot|>`, and speaker-conditioning tokens (`<|spk_ref|>`, `<|spk_lock|>`, `<|spk_release|>`, `<|spk_switch|>`).

### FastReflexHead

FastReflexHead is a ~0.8M-parameter classifier mounted directly on the concatenated encoder features `[h_mic; h_tts]`. It does not run the 28-layer LLM. The head is LayerNorm → Linear → SiLU → Linear → SiLU → Linear, producing four logits every 160 ms tick:

1. end-of-utterance (`<|speak|>` / `<|tool_call|>`)
2. barge-in (`<|barge_in|>` / `<|spk_switch|>`)
3. emergency stop (`<|estop|>`)
4. echo or silence (TTS self-echo, silence, or a non-target speaker → ignore)

Measured FastReflex p50 on an RTX 4090 is 0.151 ms. Semantic turn-taking is decided later, at the 6.25 Hz control tokens through the residual DualFFN path. Serve uses this as a two-stage gate: acoustic reflex first, then the LLM if needed.

## Results

### VoiceBench MMSU (speech in, full set)

| Model | Params (B) | MMSU | Notes |
|---|---:|---:|---|
| **Rush-0.3B** | **0.32** | **44.83** | n=3,074; 95% Wilson CI 43.08–46.59 (display 43.1–46.6) |
| DuplexJev-4B-Para | 4 | 41.3 | Official, [adventists-ai/duplexjev](https://github.com/adventists-ai/duplexjev) |
| Phi-4-multimodal | 5.6 | 42.19 | Public VoiceBench figure |
| GLM-4-Voice | 9 | 39.75 | Public VoiceBench figure |
| Qwen2-Audio | 8.2 | 35.72 | Public VoiceBench figure |
| Freeze-Omni | 7 | 28.14 | Public VoiceBench figure |
| Moshi | 7 | 24.04 | Public VoiceBench figure |
| MiniCPM-o 2.6 | 8 | 54.78 | Public VoiceBench figure |
| Kimi-Audio | 7 | 62.17 | Public VoiceBench figure |
| Qwen3-Omni-30B-A3B | 30 | 68.10 | Public VoiceBench figure |
| DuplexJev-32B-Para | 32 | 70.8 | Official, [adventists-ai/duplexjev](https://github.com/adventists-ai/duplexjev) |

Peer point estimates come from the project comparison table (not re-fetched from the official leaderboard in this snapshot), except DuplexJev MMSU, which was checked against the official README.

### RTX 4090, BF16 (2.0 s audio)

| Metric | Rush-0.3B |
|---|---|
| Audio TTFT p50 | 28.47 ms |
| Decode throughput | 79.65 tok/s |
| Peak VRAM | 1.12 GB |
| FastReflex | 0.151 ms |
| Residual TTS self-echo FPR | 0.00% (0/32) |

### Apple Silicon MLX (user-stated Apple M6, 16 GB)

From `mlx_m6_tps_bench.json` (`compiled=true`). The JSON has no chip field; the chip label is the authors' statement. 213.0 MB is core weights, not peak memory.

| Precision | Weights | Decode | Audio prefill p50 | FastReflex | Peak memory |
|---|---:|---:|---:|---:|---:|
| FP16 | 751.4 MB | 188.3 tok/s | 3.50 ms | 0.147 ms | 1128.2 MB |
| W8, group size 64 | 400.3 MB | 284.5 tok/s | 2.76 ms | 0.118 ms | 1152.1 MB |
| W4, group size 64 | 213.0 MB | 388.9 tok/s | 2.48 ms | 0.116 ms | 1152.1 MB |

A comparison of MLX W4 388.9 tok/s with the 4090 BF16 79.65 tok/s figure is 4-bit versus BF16 on different devices, not a same-setting speedup.

### Speech-to-decision (Rush-Jev-0.3B)

Ten-decision P50 latency is 110.4 ms on a consumer RTX 4090, with 96.00% ten-way accuracy / F1 0.9506 / ECE 0.0179, from project verifier measurements that should be independently reproduced. This is in the same latency range as official DuplexJev datacenter-GPU figures, at much lower VRAM (1.17 GB). It is not a claim of beating an H200. Official DuplexJev also reports a packed “10 decisions in 92 ms” line on an H200 that is not labeled as the 4B number in their README.

## Real-World Anti-Noise Benchmark & Zero-Drift Methods (`duplex-noise-bench`)

For real-room deployment (office typing/AC, cafe babble, living-room TV, street commute, acoustic self-echo, far-field bystanders, equal-loudness cocktail-party speech, and same-volume side-conversations), we release a companion commercial-safe (zero `CC-BY-NC`) dataset pipeline, frozen 5-environment World-Noise Verification Gate, and strictly decoupled zero-drift defense modules (`Audio Fast-Head v10.2` `0.92M` `1.7–2.7 ms`, `PreEncoderTSE`, `FastReflexHead`, `SemanticAddresseeHead`, `Modular Audio Adapter`):

- **GitHub**: [Shiyao-Huang/duplex-noise-bench](https://github.com/Shiyao-Huang/duplex-noise-bench)
- **Hugging Face Dataset**: [swmt/duplex-noise-bench](https://huggingface.co/datasets/swmt/duplex-noise-bench)
- **Hugging Face Model**: [swmt/duplex-noise-bench-heads](https://huggingface.co/swmt/duplex-noise-bench-heads)

Audited Before vs. After decoupled `FastReflexHead` (`991,748` params) real-noise calibration on the frozen World-Noise Verification Gate (strictly disjoint OpenSLR SLR17 MUSAN `CC-BY-4.0` clips, `sha256_overlap == 0`, `frozen_generation_weights_max_abs_diff == 0.0`, `pure_text_max_abs_diff == 0.0`):

| Model | Cal Time | Clean / `+8` / `+3` / `0 dB` EOU Recall | Noise-Only FPR (`n=64`) | Gate P50 | Pure-Text Drift |
|---|---:|---|---:|---:|---:|
| **`Edge-v2.3-0.3B-6L-Prod` (Before -> PostCal)** | `5.40 s` | `0%` -> **`96.88% / 100.00% / 99.22% / 98.44%`** | `18.75%` -> **`0.00%`** (`0/64`) | `3.27 ms` | **`0.0`** |
| **`0.8B-LS-MOPD-V5-2` (Before -> PostCal)** | `13.21 s` | `46.9/17.2/14.1/18.0%` -> **`96.88% / 99.22% / 99.22% / 98.44%`** | `45.31%` -> **`6.25%`** (`-39.06 pp`) | `8.77 ms` | **`0.0`** |

## Base model

Rush-0.3B is built on [MNN-Pocket-0.3B](https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B) from the MNN Team at the Taobao and Tmall Group of Alibaba (Apache 2.0). Please cite their technical report, [arXiv:2611.12311](https://arxiv.org/abs/2611.12311):

```bibtex
@misc{mnnteam2026mnnpocket03btechnicalreport,
  title={MNN-Pocket-0.3B Technical Report},
  author={MNN Team},
  year={2026},
  eprint={2611.12311},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2611.12311}
}
```

## License

Apache License 2.0. The text backbone MNN-Pocket-0.3B is also Apache 2.0.

---

## 中文摘要

Rush 是一个原生全双工语音模型家族，目前公开 Rush-2B v1.9、Rush-4B v0.4.0、Rush-0.8B v0.2.0 和 Rush-0.3B v0.1.0，全部以 Apache-2.0 发布，历史版本权重均保留、可单独下载。本页默认英文。

- **Rush-Omni-2B（v1.9）**：在 VoiceAgentBench-EN-Core（n=765，BF16，do_sample=False）上达到 47.55%，与非商用（CC BY-NC-SA 4.0）的 EdgeIn-Omni-2B（47.80%）相差 0.25 个百分点；其中 parallel 40.00% 对 36.80%、seqdep 5.00% 对 2.50%，两项反超 EdgeIn，safety 同为 95.00%。纯文本路径严格满足 `PT_diff == 0.0`，Apple Silicon MLX 上 TTFA 为 175 ms。现在是 Audio + Vision + Text 全模态：Qwen3.5-2B 原生视觉权重保持冻结不动，图片与语音可以在同一次请求中一起输入，推理入口为 [`rush_2b/serve_rush_omni_2b.py`](rush_2b/serve_rush_omni_2b.py)。
- **Rush-4B v0.4.0**：VoiceBench Core-3 全集（n=4,049）71.89%，Volc-42 38/42。
- **Rush-0.3B v0.1.0**：VoiceBench MMSU 全集 44.83%（n=3,074，95% Wilson 区间 43.08–46.59）。
- **许可证**：Rush 家族以 Apache-2.0 发布。
- **macOS 快速体验**：[RushLive-0.3B-0.1.0.dmg](https://huggingface.co/swmt/Rush-0.3B/resolve/main/macos/RushLive-0.3B-0.1.0.dmg)，需要 Apple 芯片和 macOS 15+。该版本尚未公证，第一次打开请到「系统设置 → 隐私与安全性」点「仍要打开」。
- **模型下载**：[Rush-2B](https://huggingface.co/swmt/Rush-2B) · [Rush-4B](https://huggingface.co/swmt/Rush-4B) · [Rush-0.8B](https://huggingface.co/swmt/Rush-0.8B) · [Rush-0.3B](https://huggingface.co/swmt/Rush-0.3B) · [Rush Collection](https://huggingface.co/collections/swmt/rush-6b0ba4b69a8f4ab29e8cf9d5)
- **基座**：Rush-0.3B 的文本基座是阿里巴巴淘天集团 MNN Team 的 MNN-Pocket-0.3B（Apache 2.0，[arXiv:2611.12311](https://arxiv.org/abs/2611.12311)）；Rush-2B 和 Rush-4B 基于冻结的 Qwen3.5 文本基座。
