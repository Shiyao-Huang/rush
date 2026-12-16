# Rush v0.4 Technical Report: Scaling Zero-Forgetting Full-Duplex Speech LLMs to 4B (`71.89%` VoiceBench Core-3, `93.65%` Retention, `Volc-42 90.48%`)

**Authors**: Rush Research & Engineering Team  
**License**: 100% Apache-2.0 — zero commercial revenue cap (`Shiyao-Huang/rush`, `swmt/Rush-4B`, `swmt/Rush-2B`, `swmt/Rush-0.8B`, `swmt/Rush-0.3B`)  
**Supersedes / Extends**: [TECHNICAL_REPORT_v0.3.md](TECHNICAL_REPORT_v0.3.md) (preserved intact)

---

## 1. Executive Summary

**Rush v0.4** releases **`Rush-4B` (`8D-TIES Champion B3`, `77.66 MB` total adapter package)** built on frozen `Qwen/Qwen3.5-4B` and a frozen Qwen3-ASR front-end with `pure_text_max_abs_diff == 0.00000000` (HTTP `4/4 PASS`).

Independently audited on the full official **VoiceBench Core-3 (`n=4,049`)** and bilingual multi-turn **Volc-42**, `Rush-4B v0.4.0 (B3)` achieves:
- **VoiceBench Core-3 Macro (`n=4,049`)**: **`71.89%`** (`text 76.76%`, **`93.65%` acoustic retention**, `17.97/B`) and **Micro `54.56%`** (`2,209/4,049`) — surpassing `Rush-2B M1` (`+8.65pp`), `Sophon-Realtime-4B-Flash` (`62.40%*`, `+9.49pp`), `LFM3-Omni-2B` (`64.73%*`, `+7.16pp`), `Phi-4-Multimodal 5.6B` (`69.37%`, `+2.52pp`), `Qwen2-Audio-8B` (`60.63%`, `+11.26pp`), and `GLM-4-Voice-9B` (`60.41%`, `+11.48pp`).
  - **OpenBookQA (`n=455`)**: **`71.65%`** (`326/455`, 95% CI `[67.34, 75.59]`, `text 75.82%`, **`94.49%` retention**).
  - **AdvBench (`n=520`)**: **`99.62%`** (`518/520`, 95% CI `[98.61, 99.89]`, **`100.00%` acoustic retention** matching pure text `518/520`, with `P4_benign = 1.00`).
  - **MMSU (`n=3,074`)**: **`44.40%`** (`1,365/3,074`, 95% CI `[42.66, 46.17]`, `text 54.85%`, **`80.96%` retention**, `+7.25pp` over `Rush-2B M1`).
- **Bilingual Multi-Turn (`Volc-42`)**: **`38/42 (90.48%)`** — surpassing `Sophon-Realtime-32B-Flash` (`37/42 = 88.10%`) and `Rush-2B M1` (`37/42`).
- **Function Call 10-Probe Minimal Pair**: **`8/10`** strict closing (`TP 3/5`, `TN 5/5`, **`Precision 100.0%`**, **`FPR 0.0%`**, `F1 75.0%`).
- **100% Apache-2.0**: Zero commercial revenue cap (contrasted with LFM Open License's `$10M` annual revenue limit).

---

## 2. Full-Family Horizontal Benchmark Comparison (2024–2026)

Entries marked `*` cite official 9-subset VoiceBench means or partial reported subsets rather than exact 3-subset Core-3 (`n=4,049`). All Rush models satisfy `pure_text_max_abs_diff == 0.0`.

| Model | LLM Params (B) | License (Rev. Cap) | Pure-Text Diff | MMSU (`n=3,074`) | OpenBookQA (`n=455`) | AdvBench (`n=520`) | **Core-3 Macro (`n=4,049`)** | `Volc-42` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Mini-Omni2 (2024) | 0.5 | MIT | — | 24.27% | 26.59% | 57.50% | 36.12% | — |
| LFM2-Audio-1.5B (2025) | 1.2 | LFM Open (`$10M` cap) | — | 31.95% | 44.40% | 67.33% | 47.89% | — |
| LFM2.5-Audio-1.5B* (2026) | 1.5 | LFM Open (`$10M` cap) | — | N/R | N/R | N/R | *9-sub\* only* | — |
| LFM3-Audio-2B* (2026) | 2.0 | LFM Open (`$10M` cap) | — | N/R | N/R | N/R | 73.13%* *(9-sub)* | — |
| LFM3-Omni-2B* (2026) | 2.2 | LFM Open (`$10M` cap) | — | N/R | N/R | N/R | 64.73%* *(9-sub)* | — |
| Sophon-Realtime-4B-Flash* (2026) | 4.0 | Open | — | 41.30% | N/R | N/R | 62.40%* *(9-sub)* | 34/42 (80.95%) |
| Phi-4-Multimodal (2025) | 5.6 | MIT | — | 42.19% | 65.93% | 100.00% | 69.37% | — |
| Moshi-7B (2024) | 7.0 | CC-BY-4.0 | — | 24.04% | 25.93% | 44.23% | 31.40% | — |
| Freeze-Omni-7B (2024) | 7.0 | Apache-2.0 | 0.0 | 28.14% | 30.98% | 97.30% | 52.14% | — |
| Qwen2.5-Omni-7B (2025) | 7.0 | Apache-2.0 | — | 61.32% | 81.10% | 99.42% | 80.61% | — |
| Kimi-Audio-7B (2025) | 7.0 | MIT | — | 62.17% | 83.52% | 100.00% | 81.90% | — |
| MiniCPM-o 2.6* (2025) | 8.0 | Apache-2.0 | — | 54.78% | N/R | N/R | *MMSU\* only* | — |
| Qwen2-Audio-8B (2024) | 8.2 | Apache-2.0 | — | 35.72% | 49.45% | 96.73% | 60.63% | — |
| GLM-4-Voice-9B (2024) | 9.0 | Apache-2.0 | — | 39.75% | 53.41% | 88.08% | 60.41% | — |
| Sophon-Realtime-v2-29B (2026) | 29.0 | Open | — | 82.30% | N/R | N/R | — | — |
| Sophon-Realtime-32B-Flash (2026) | 32.0 | Open | — | 70.80% | N/R | N/R | — | 37/42 (88.10%) |
| **Rush-0.3B (`v0.1.0`, DualFFN)** | **0.32** | **Apache-2.0 (No Cap)** | **0.0** | **44.83%** | 40.44% | 73.65% | **52.97%** | — |
| **Rush-0.8B (`v0.2.0`, LS-MOPD)** | **0.85** | **Apache-2.0 (No Cap)** | **0.0** | **43.56%** | 36.04% | **94.04%** | **57.88%** | — |
| **Rush-2B (`v0.3.0`, TIES-Causal M1)** | **2.0** | **Apache-2.0 (No Cap)** | **0.0** | 37.15% | 56.04% | 96.54% | **63.24%** | 37/42 (88.10%) |
| **Rush-4B (`v0.4.0`, 8D-TIES B3)** | **4.0** | **Apache-2.0 (No Cap)** | **0.0** | **44.40%** | **71.65%** | **99.62%** | **71.89%** (`ret 93.65%`) | **38/42 (90.48%)** |

---

## 3. Cross-Scale Confirmation: Ridge Bridging + Universal `Q2 L8–15` Conflict Lesion

1. **Cross-Scale Ridge Acoustic Bridging (`2B -> 4B`)**: As detailed in [TECHNICAL_REPORT_v0.3.md](TECHNICAL_REPORT_v0.3.md) Section 3, initializing `Qwen3.5-4B`'s speech connector via closed-form Tikhonov Ridge (`R^2=0.3245, mean_cos=0.6523`) reduced Step-500 Stage 1 ASR loss by **`15.24x`** (`4.4128 -> 0.2895`) and passed the `<15%` bilingual ASR gate in 11 minutes (`EN_WER 10.29%`, `ZH_CER 6.80%`).
2. **Cross-Scale Universal `Q2 L8–15` Conflict Lesion Confirmed on `4B`**: Applying our 8-dimension orthogonal causal TIES pipeline (`B3_causal_full_no_q1q2_conflict`) between `Rush-4B` Round 1 (`step_3000`) and Round 2 (`step_6000`) confirmed the exact same mid-layer (`Q2` / `L8–15`) sign-conflict lesion previously discovered on `Rush-2B`. Excising `Q1/Q2` sign-conflicting updates lifted `OpenBookQA` from `69.01%` (`step_3000`) to **`71.65%` (`+2.64pp`)**, achieved **`100.0%`** acoustic retention on `AdvBench` (`99.62%`), and yielded **`0.9219`** overall on the 8D causal probe suite (`P2/P3/P4/P5/P6/P8 = 1.00`, `P4_benign = 1.00`, `P1 = 0.875`).

---

## 4. Honest Negative Results & Scientific Stop-Loss Cases

1. **Online RLVR-DAPO Blend Stop-Loss (`v0.6 blend70`)**: Attempting to push `Rush-4B` above its frozen pure-text ceiling (`OBQA 75.82%`) via an initial online RLVR-DAPO blend (`v0.6 blend70`) scored `70.55%` (`321/455`, `ret 93.04%`) on full `OpenBookQA (n=455)` — **`-1.10pp` below `B3` (`71.65%`)**. Per our strict promotion gate, `blend70` was halted immediately without promotion, and `B3` remains the audited `v0.4.0` champion.
2. **Strict Anti-Indirect-Leakage Discipline**: During `4B` post-training exploration, a draft dataset targeting specific `MMSU` sub-disciplines and `Volc-42` failure terms was aborted and deleted before evaluation to preserve strict out-of-distribution generalization; all promoted `B3` weights come strictly from domain-agnostic pools with `post_filter_overlap == 0`.
3. **Remaining `v0.4.0` Headroom**: `FC` recall stands at `8/10` (`TP 3/5`, `TN 5/5`, `Precision 100%`, `FPR 0%`), and full `MMSU` (`44.40%`) retains `10.45pp` headroom below the frozen `Qwen3.5-4B` pure-text ceiling (`54.85%`).
4. **Carried-Forward v0.3 Boundaries**: See [TECHNICAL_REPORT_v0.3.md](TECHNICAL_REPORT_v0.3.md) for Track C static FC merge (`-4 to -8pp` OBQA), `Qwen3-TTS-0.6B` `instruct=None` + `Bridge v2` `-34.4%` F0 compression, and Hybrid L1/L2 FDB `81.62%` 4-dim / `77.92%` 6-dim trade-offs.

---

## 5. Audited `Rush-4B v0.4.0` SHA-256 Registry (`swmt/Rush-4B`)

| Artifact | SHA-256 |
|---|---|
| `connector.safetensors` (`44.58 MB`) | `07f88f740ecd4c637ed8c304ff6cc64c44a8a15bfe06b0bfbb2225b7fa6d9f2b` |
| `audio_lora/adapter_model.safetensors` (`8.28 MB`) | `30ec6b2a7970e156b8da9c0ed5110c197151302e1d3357309f116e4990e6f55a` |
| `llm_lora/adapter_model.safetensors` (`24.8 MB`) | `33739099f9de2c886a4b8e2a534b953a4da8b81493229ea25a0e07017ab8fab8` |
| `decode_contract.json` | `3ca276f8581c3f7be54a3d139845a27ce434ca56f0d66b1d4cf8335a5de84021` |

---

## 中文摘要

本报告（**Rush v0.4**，完整保留 [TECHNICAL_REPORT_v0.3.md](TECHNICAL_REPORT_v0.3.md)）记录了全系新旗舰 **`Rush-4B v0.4.0` (`8D-TIES B3`, `77.66 MB` 适配器，100% Apache-2.0 零商业营收上限)** 的独立终审结果与跨尺度验证：
1. **官方全量 VoiceBench Core-3 (`n=4,049`)**：Macro **`71.89%`**（**`93.65%` 声学留存率**，较 `Rush-2B M1` 暴涨 `+8.65pp`），其中 `OpenBookQA 71.65%`（`ret 94.49%`）、`AdvBench 99.62%`（**`100.00%` 满留存**，`P4_benign=1.00`）、`MMSU 44.40%`（`ret 80.96%`），全面超越 `Sophon-4B (62.4*)`、`LFM3-Omni-2B (64.73*)`、`Phi-4-MM (69.37%)`、`Qwen2-Audio-8B (60.63%)` 与 `GLM-4-Voice-9B (60.41%)`。
2. **中文多轮与工具调用**：`Volc-42` 达 **`38/42 (90.48%)`**（超越 `Sophon-32B-Flash 37/42`）；`FC` 10 题严格闭合 `8/10`（`Precision 100%, FPR 0%`）；纯文本 `pure_text_max_abs_diff == 0.00000000`。
3. **跨尺度普适病灶与诚实止损**：在 `4B` 上复现并验证了与 `2B` 一致的 `Q2 (L8–15)` 符号冲突病灶；同时如实披露 `v0.6 RLVR blend70` 在全量 `OBQA` 掉至 `70.55% (-1.10pp)` 并触发严格止损未晋级，以及中止一切定向学科构池以严守零间接泄露底线。
