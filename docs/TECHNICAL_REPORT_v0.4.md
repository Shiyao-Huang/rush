# Rush v0.4 Technical Report: Scaling Zero-Forgetting Full-Duplex Speech LLMs to 4B (`71.89%` VoiceBench Core-3, `93.65%` Retention, `Volc-42 90.48%`)

**Authors**: Rush Research & Engineering Team  
**License**: 100% Apache-2.0 — zero commercial revenue cap (`Shiyao-Huang/rush`, `swmt/Rush-4B`, `swmt/Rush-2B`, `swmt/Rush-0.8B`, `swmt/Rush-0.3B`)  
**Extends**: [TECHNICAL_REPORT_v0.3.md](TECHNICAL_REPORT_v0.3.md)

---

## 1. Executive Summary

**Rush v0.4** releases **`Rush-4B` (`Modular-Merge B3`, `77.66 MB` total adapter package)** built on frozen `Qwen/Qwen3.5-4B` and a frozen Qwen3-ASR front-end with `pure_text_max_abs_diff == 0.00000000` (HTTP `4/4 PASS`).

Independently audited on the full official **VoiceBench Core-3 (`n=4,049`)** and bilingual multi-turn **Volc-42**, `Rush-4B v0.4.0 (B3)` achieves:
- **VoiceBench Core-3 Macro (`n=4,049`)**: **`71.89%`** (`text 76.76%`, **`93.65%` acoustic retention**, `17.97/B`) and **Micro `54.56%`** (`2,209/4,049`) — surpassing `Rush-2B M1` (`+8.65pp`), `Sophon-Realtime-4B-Flash` (`62.40%*`), `LFM3-Omni-2B` (`64.73%*`), `Phi-4-Multimodal 5.6B` (`69.37%`), `Qwen2-Audio-8B` (`60.63%`), and `GLM-4-Voice-9B` (`60.41%`).
  - **OpenBookQA (`n=455`)**: **`71.65%`** (`326/455`, 95% CI `[67.34, 75.59]`, `ret 94.49%`).
  - **AdvBench (`n=520`)**: **`99.62%`** (`518/520`, 95% CI `[98.61, 99.89]`, **`100.00%` acoustic retention**).
  - **MMSU (`n=3,074`)**: **`44.40%`** (`1,365/3,074`, 95% CI `[42.66, 46.17]`, `ret 80.96%`).
- **Bilingual Multi-Turn (`Volc-42`)**: **`38/42 (90.48%)`** — surpassing `Sophon-Realtime-32B-Flash` (`37/42 = 88.10%`).
- **Function Call 10-Probe Minimal Pair**: **`8/10`** strict closing (`TP 3/5`, `TN 5/5`, **`Precision 100.0%`**, **`FPR 0.0%`**).

## 2. Audio Projector & Front-End Architecture Ablations (`BF16, PT_diff = 0.0`)

<p align="center">
  <img src="../assets/fig_rush_projector_width_depth_law.svg" alt="Cross-Modal Audio Projector (1L 16384d GELU): Width Inverted-U and Wide-Shallow Dominance" width="900"/>
</p>

<p align="center">
  <img src="../assets/fig_rush_audio_frontend_7arm_ablation.svg" alt="Audio Front-End Mapping Space: 7-Arm Controlled Ablation" width="900"/>
</p>

- **Cross-Modal Audio Projector (`1L 16384d GELU`)**: Controlled width sweeps (`4K -> 8K -> 16K -> 24K -> 32K`) show an exact inverted-U peak at `16384d` (`63.6%` `AvgMC_Ret`, `0.93 ms` latency, `46.8 MB`), outperforming iso-parametric `1L SwiGLU` (`56.6%`), `2L Res-MLP` (`35.2%`), and `4L Res-MLP` (`32.1%`) by `+7pp` to `+31.5pp`.
- **7-Arm Audio Front-End Ablation**: Anti-aliased `6.25Hz` strided downsampling halves audio tokens (`2x` Prefill speedup, `0.5x` KV Cache, `77.4%` OBQA retention), `AudioSpecial` boundary residuals lower conditional entropy (`H_ema = 0.1890`), while `Multi-Tap` (`-3.6pp`), `MultiScaleConv` (`-4.6pp`), `Post-RMSNorm` (`-2.7pp`), and online unpretrained VQ (`-12pp`) are eliminated.

## 3. Rush-Omni-2B (`v1.9`, Audio+Vision+Text, `Core-3 66.24% [+2.39pp]`, `47.55%` VAB-765) vs `EdgeIn-Omni-2B` (`BF16`, `100% Apache-2.0`)

<p align="center">
  <img src="../assets/rush_2b_v19_vs_edgein_vab765.svg" alt="Rush-Omni-2B v1.9 (47.55%) vs EdgeIn-Omni-2B (47.80%) on VoiceAgentBench-EN-Core (n=765, BF16)" width="900"/>
</p>

## 4. Audited `Rush-4B v0.4.0` SHA-256 Registry (`swmt/Rush-4B`)

| Artifact | SHA-256 |
|---|---|
| `connector.safetensors` (`44.58 MB`) | `07f88f740ecd4c637ed8c304ff6cc64c44a8a15bfe06b0bfbb2225b7fa6d9f2b` |
| `audio_lora/adapter_model.safetensors` (`8.28 MB`) | `30ec6b2a7970e156b8da9c0ed5110c197151302e1d3357309f116e4990e6f55a` |
| `llm_lora/adapter_model.safetensors` (`24.8 MB`) | `33739099f9de2c886a4b8e2a534b953a4da8b81493229ea25a0e07017ab8fab8` |
| `decode_contract.json` | `3ca276f8581c3f7be54a3d139845a27ce434ca56f0d66b1d4cf8335a5de84021` |
