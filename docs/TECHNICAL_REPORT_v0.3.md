# Rush v0.3 Technical Report: Cross-Scale Ridge Acoustic Bridging, Causal Feature-Split TIES Merging, and Hybrid L1/L2 Full-Duplex Speech LLMs

**Authors**: Rush Research & Engineering Team  
**License**: Apache-2.0 (`Shiyao-Huang/rush`, `swmt/Rush-2B`, `swmt/Rush-0.8B`, `swmt/Rush-0.3B`)  
**Status**: Public Release v0.3 (all reported numbers below are backed by frozen, audited JSON artifacts; in-flight v0.4 extensions are explicitly marked `Ongoing (v0.4)`)

---

## 1. Executive Summary & Main Pareto Frontier

We present **Rush v0.3**, a zero-forgetting (`pure_text_max_abs_diff == 0.00000000`) family of native full-duplex speech language models spanning `0.32B` to `4.0B` active LLM parameters (`Rush-0.3B v0.1.0`, `Rush-0.8B v0.2.0`, `Rush-2B v0.3.0`, and the `Rush-4B` v0.4 candidate). Rather than fine-tuning base LLM weights and suffering catastrophic text forgetting, Rush keeps the pretrained text backbone and Qwen3-ASR front-end 100% frozen, attaching either residual DualFFN speech experts (`0.3B / 0.8B`) or isolated speech connectors and LoRA pathways (`2B / 4B`).

This report documents four core engineering findings validated via controlled single-variable ablations, along with related-work positioning, honest negative results, and physical edge boundaries:

1. **Cross-Scale Ridge Acoustic Bridging (`2B -> 4B`)**: Solving a closed-form Tikhonov-regularized Ridge projection between frozen `2B` and `4B` token embeddings (`R^2 = 0.3245`, `mean_cos = 0.6523`) collapses Stage 1 ASR alignment from random cold-start divergence (`ema_asr = 4.4128`, `EN_WER = 160.13%`, `ZH_CER = 97.96%` at 500 steps) to **`ema_asr = 0.2895` (`15.24x` lower loss), `EN_WER = 10.29%` (`-149.84pp`), and `ZH_CER = 6.80%` (`-91.16pp`) in 500 steps (11 minutes)** — passing the `< 15%` ASR gate on the first checkpoint.
2. **8-Dimension Orthogonal Causal TIES Merging (`Rush-2B v0.3.0 M1`)**: Probing parameter deltas with 64 orthogonal minimal-pair speech probes (`P1`–`P8`) before merging sign-agreeing updates yields `Rush-2B v0.3.0` (`M1_ties_sign_agree_only`), achieving **`63.24%` full VoiceBench Core-3 Macro (`n=4,049`, `+2.70pp` over `v0.2.0`, `85.22%` retention, `31.62/B`)** and **`37/42` (`88.10%`) on `Volc-42`** (matching `Sophon-Realtime-32B-Flash`). Conversely, our controlled Track C 3-way static merge proves that folding a `Function Call` LoRA directly into static weights lifts strict FC to `9/10` (`0% FP`) at the cost of `-4` to `-8pp` on `OpenBookQA`, motivating hot-swappable FC adapters or joint Stage 2 training.
3. **Hybrid L1/L2 Full-Duplex Turn-Taking (`Gate v8 -> Gate v9 -> Calibrated L2 LoRA`)**: Upgrading our causal acoustic gate (`Gate v9`) with temporal smoothing and a calibrated L2 semantic arbiter LoRA (`l2_p50 = 77.8–85.7 ms`) lifts official `Full-Duplex-Bench` (`v1.0 + v1.5`) 4-dim macro from `71.68%` to **`81.62%` (`+9.94pp`)**, 6-dim extended average from `49.79%` to **`77.92%` (`+28.13pp`)**, v1.5 backchannel hold to **`100.0%`**, talking-to-other hold from `1.0%` to **`74.0%`**, and background-speech hold from `11.0%` to **`67.0%`**.
4. **End-to-End Hidden-State Speech & Function Call Demuxing (`ZeroInitHiddenBridge v2` + `SpokenToolDemuxer`)**: A `5.25M`-parameter zero-initialized SwiGLU bridge (`max_delta_ratio=0.10`, `step0_logits_max_abs_diff=0.0`) paired with a prefix-safe streaming state machine achieves `tool_token_leak_to_tts == 0` across all 17 prompts, cuts Chinese distortion by `89%` vs uncapped `Bridge v1`, and streams at **`TTFA = 176.43 ms`, `RTF = 0.456`** on Apple Silicon MLX (`373.9 ms` end-to-end single-process first-audio latency).

### Table 1: Main VoiceBench Core-3 (`n=4,049`) & Bilingual Pareto Frontier

Peer figures cite published VoiceBench / technical report scores (`*` denotes official 9-subset VoiceBench mean where 3-subset breakdown is unreported). All Rush models satisfy `pure_text_max_abs_diff == 0.0`.

| Model | LLM Params (B) | Pure-Text Diff | MMSU (`n=3,074`) | OpenBookQA (`n=455`) | AdvBench (`n=520`) | **Core-3 Macro (`n=4,049`)** | Score / B | `Volc-42` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mini-Omni2 (2024) | 0.5 | — | 24.27% | 26.59% | 57.50% | 36.12% | 72.24 | — |
| LFM2-Audio-1.5B (2025) | 1.2 | — | 31.95% | 44.40% | 67.33% | 47.89% | 39.91 | — |
| LFM3-Omni-2B (2026) | 2.2 | — | N/R | N/R | N/R | 64.73%* *(9-sub)* | 29.42* | — |
| Sophon-Realtime-4B-Flash (2026) | 4.0 | — | 41.30% | N/R | N/R | 62.40%* *(9-sub)* | 15.60* | 34/42 (80.95%) |
| Phi-4-Multimodal (2025) | 5.6 | — | 42.19% | 65.93% | 100.00% | 69.37% | 12.39 | — |
| Moshi-7B (2024) | 7.0 | — | 24.04% | 25.93% | 44.23% | 31.40% | 4.49 | — |
| Freeze-Omni-7B (2024) | 7.0 | 0.0 | 28.14% | 30.98% | 97.30% | 52.14% | 7.45 | — |
| Qwen2.5-Omni-7B (2025) | 7.0 | — | 61.32% | 81.10% | 99.42% | 80.61% | 11.52 | — |
| Kimi-Audio-7B (2025) | 7.0 | — | 62.17% | 83.52% | 100.00% | 81.90% | 11.70 | — |
| Qwen2-Audio-8B (2024) | 8.2 | — | 35.72% | 49.45% | 96.73% | 60.63% | 7.39 | — |
| GLM-4-Voice-9B (2024) | 9.0 | — | 39.75% | 53.41% | 88.08% | 60.41% | 6.71 | — |
| Sophon-Realtime-32B-Flash (2026) | 32.0 | — | 70.80% | N/R | N/R | N/R | — | 37/42 (88.10%) |
| **Rush-0.3B (`v0.1.0`, DualFFN)** | **0.32** | **0.0** | **44.83%** | 40.44% | 73.65% | **52.97%** | **165.53** | — |
| **Rush-0.8B (`v0.2.0`, LS-MOPD)** | **0.85** | **0.0** | **43.56%** | 36.04% | **94.04%** | **57.88%** | **68.09** | — |
| **Rush-2B (`v0.2.0`, `v8.2-FKL`)** | **2.0** | **0.0** | 36.01% | 52.53% | 93.08% | **60.54%** | **30.27** | 36/42 (85.71%) |
| **Rush-2B (`v0.3.0`, `TIES-Causal M1`)** | **2.0** | **0.0** | **37.15%** | **56.04%** | **96.54%** | **63.24%** | **31.62** | **37/42 (88.10%)** |
| **Rush-4B (`v0.4` cand., `step_3000` diag.)** | **4.0** | **0.0** | *53.67% (n=300)* | **69.01%** *(full)* | *100.0% (n=100)* | *Ongoing (v0.4)* | *Ongoing (v0.4)* | *Ongoing (v0.4)* |

---

## 2. Related Work & Architectural Positioning

Our two primary optimization techniques — **Cross-Scale Ridge Acoustic Bridging** and **8D Orthogonal Causal TIES Merging** — build on and diverge cleanly from recent cross-LLM projector transfer and parameter-merging literature:

### 2.1 Cross-LLM Modality Connector Transfer (`VPGTrans`, `PORTAL`, `SpeechMapper` vs Rush Ridge Bridge)

| Method | Modality | Projection / Transfer Mechanism | Requires Auxiliary Calibration Forward Passes? | Norm Calibration & ASR Warm-Up |
|---|---|---|---|---|
| **VPGTrans** (Zhang et al., 2023) | Vision-Language | Iterative vocabulary-based linear projector warm-up + two-stage fine-tuning | Yes (token-level visual-text alignment) | Indirect via warm-up |
| **PORTAL** (`arXiv:2610.18598`) | Multimodal / Cross-LLM | Learned / Procrustes-style latent space transfer across heterogeneous backbones | Yes (parallel hidden-state probing) | Representation-level |
| **SpeechMapper** | Speech-to-LLM | Neural adapter / non-linear mapper trained to bridge speech representations to LLM space | Yes (gradient training from scratch) | End-to-end SGD |
| **Rush Ridge Bridge (Ours)** | Full-Duplex Speech (`2B -> 4B`) | **Closed-form Tikhonov Ridge** $M^* = (E_S^\top E_S + \lambda I)^{-1} E_S^\top E_T$ directly on frozen token embeddings + $W_2^{(T,0)} = (M^*)^\top W_2^{(S)}$ | **No** (seconds on CPU/GPU, zero audio forward pass) | Explicit RMS ratio $\rho_0 \in [0.8, 1.5]$ + 500-step verbatim ASR |

```mermaid
flowchart LR
  subgraph Prior["Prior Transfer Methods (VPGTrans / PORTAL / SpeechMapper)"]
    P1["Trained Source Projector"] --> P2["Multi-step Latent Alignment or SGD Mapper"]
    P2 --> P3["Target LLM Fine-Tuning"]
  end
  subgraph Ours["Rush Ridge Acoustic Bridge (Closed-Form, Zero Forward Passes)"]
    O1["Frozen Embeddings E_S and E_T"] --> O2["Closed-Form Ridge M* = (E_S^T E_S + lambda I)^-1 E_S^T E_T"]
    O2 --> O3["Fold W2_T = M*^T W2_S + RMS Norm Match (rho in 0.8..1.5)"]
    O3 --> O4["500-Step Clean ASR Gate Pass (11 min, EN_WER 10.29% / ZH_CER 6.80%)"]
  end
```

### 2.2 Parameter Merging (`TIES-Merging`, `TIES-X` vs Rush 8D Causal TIES)

| Method | Conflict Resolution Signal | Resolution Granularity | Multilingual / Safety-vs-OverRefusal Isolation | Function-Call Trade-Off Handling |
|---|---|---|---|---|
| **TIES-Merging** (Yadav et al., 2023) | Global magnitude trim + majority sign election | Coordinate-level (global) | None (blind to task/language interference) | Static merge only |
| **TIES-X** | Extended task-vector trimming / routing heuristics | Layer / block heuristics | Heuristic without speech minimal pairs | Static merge only |
| **Rush 8D Causal TIES (Ours)** | **Direct causal amplification probing** ($W + \lambda \Delta_k$, $\lambda \in \{0, 1, 1.5, 2\}$) on 64 orthogonal spoken minimal pairs (`P1`–`P8`) | 4-level adaptive pyramid (global sign, depth band, operator subtype, SVD) | Explicitly separates `P4` true safety vs benign over-refusal and `P5` code-switch drift | Empirically falsifies static 3-way FC merge (Track C); isolates FC via hot-swap or Stage 2 joint training |

```mermaid
flowchart TD
  A["Two Speech Checkpoints (W_ArmA vs W_v82)"] --> B["Decompose Delta W (5.60% Sign Conflict, 10.95% Energy)"]
  B --> C["Standard TIES / TIES-X: Global Magnitude Elect-Sign"]
  C --> D["Retains Conflicting Coordinates -> P3/P8 Drop and Verbosity Inflation"]
  B --> E["Rush 8D Causal TIES: Amplify W + lambda * Delta_k on 64 Spoken Minimal Pairs"]
  E --> F["Identify Toxic Conflict Coordinates (F3 L8-15 Over-Refusal, F4/F5 Drift)"]
  F --> G["Merge Sign-Agreeing Core (M1) -> Core-3 63.24% (+2.70pp), Volc-42 37/42, 0.0 Text Drift"]
```

---

## 3. Cross-Scale Ridge Acoustic Bridging

### 3.1 Mathematical Formulation

When scaling a frozen-LLM speech model from a trained source backbone $S$ (`Qwen3.5-2B`, $d_S = 2048$) to a larger target backbone $T$ (`Qwen3.5-4B`, $d_T = 2560$), randomly initializing the target audio-to-LLM connector discards all acoustic-to-semantic alignment learned on $S$.

Let $E_S \in \mathbb{R}^{V \times d_S}$ and $E_T \in \mathbb{R}^{V \times d_T}$ be the frozen input embedding matrices over a shared anchor vocabulary of size $V$ ($V = 248{,}320$ for same-family scaling; $V_{\text{anchor}} \approx 30{,}000$ shared bilingual anchors for cross-family heterogeneous vocabularies). We solve:

$$M^* = \arg\min_{M \in \mathbb{R}^{d_S \times d_T}} \| E_S M - E_T \|_F^2 + \lambda \| M \|_F^2 = \left( E_S^\top E_S + \lambda I_{d_S} \right)^{-1} E_S^\top E_T$$

Given a trained source connector $f_S(a) = W_2^{(S)} \sigma(W_1^{(S)} a)$, we fold $M^*$ directly into the target connector's output projection:

$$W_2^{(T, 0)} = (M^*)^\top W_2^{(S)}$$

followed by RMS norm matching so that the initial audio-to-text embedding norm ratio $\rho_0 = \|h_{\text{aud}}\|_2 / \|h_{\text{txt}}\|_2$ starts inside $[0.8, 1.5]$.

### 3.2 Four Hard Prerequisites

1. **Frozen Audio Front-End Parity**: The audio encoder and `audio_lora` (`30ec6b2a...`) remain frozen (`lr_audio_lora = 0.0`) so acoustic features entering $f_S$ and $f_T$ share identical geometry.
2. **Anchor Vocabulary Alignment**: Exact 1:1 token ID alignment (Tier 1 same-family, $V=248{,}320$) or verified shared bilingual word/subword anchors (Tier 2 cross-family).
3. **Norm Ratio Calibration ($\rho_0 \in [0.8, 1.5]$)**: On `Qwen3.5-4B`, Ridge + norm calibration yields `aud_norm = 0.6558` vs `txt_norm = 0.7106` (`ratio = 0.9229`).
4. **Pure Verbatim ASR Warm-Up**: Stage 1 uses strictly clean 1:1 verbatim ASR (`10,505` clips: `6,190` AISHELL-1 ZH + `4,315` LibriSpeech EN) with zero multi-turn or multiple-choice contamination before switching to Stage 2 `Pure-FKL`.

### 3.3 Three-Way Generalization Ablation

All arms share the identical dataset (`10,505` clean verbatim ASR clips), identical held-out blind eval (`10` ZH + `10` EN), and identical optimizer schedule (`accum_steps=4`, `lr_audio_lora=0.0`, `lr_connector=2e-4`, `lr_llm_lora=5e-5`, `ridge_lambda=0.01`).

<p align="center">
  <img src="../assets/fig1_ridge_bridge_convergence.svg" alt="Figure 1: Cross-scale Ridge acoustic bridge convergence curves and Step-500 blind ASR gate" width="900"/>
</p>

| Arm | Initialization | Bridge Fit (`R^2` / `cos`) | Init `aud/txt` Ratio | `ema_asr` (`s1 -> s100 -> s200 -> s500`) | Step-500 `EN_WER` (`n=10`) | Step-500 `ZH_CER` (`n=10`) | Steps to `<15%` Gate |
|---|---|---:|---:|---|---:|---:|---|
| **Arm 0** | Random Init Connector (`Qwen3.5-4B`) | — | `1.0713` | `6.2193 -> 4.5835 -> 4.3567 -> 4.4128` | `160.13%` (FAIL) | `97.96%` (FAIL) | *Ongoing (v0.4 extended run to 4,000 steps)* |
| **Arm 1 (Tier 1)** | **Same-Family `2B -> 4B` Ridge** ($V=248{,}320$) | `0.3245` / `0.6523` | `0.9229` | **`5.8788 -> 1.8034 -> 0.4374 -> 0.2895`** (`15.24x` lower) | **`10.29%`** (`32/311`, `-149.84pp`) | **`6.80%`** (`10/147`, `-91.16pp`) | **500 steps (11 min, PASS)** |
| **Arm 2 (Tier 2)** | **Cross-Family Anchor-Ridge** (`MiniCPM4-0.5B`) | *Planned for v0.4* | *Planned for v0.4* | *Planned for v0.4 (offline self-test `R^2=0.9960` PASS)* | *Planned for v0.4* | *Planned for v0.4* | *Planned for v0.4* |

*(Source: `ablation_ridge_2b_to_4b.json`; Arm 0 extended horizon and Arm 2 heterogeneous-vocabulary Anchor-Ridge are scripted and self-tested in `ridge_bridge_3way_ablation.py` for v0.4.)*

---

## 4. 8D Orthogonal Causal TIES Merging

### 4.1 Structural TIES Diagnostics (`W_ArmA` vs `W_v82`)

Pure Forward-KL training on `v05_sota_pool` (`v0.5 Arm A`) boosted `Rush-2B` full VoiceBench Core-3 Macro from `60.54%` to `63.53%` (`+2.99pp`), but degraded Chinese open-ended multi-turn fluency (`Free-32` dropped from `20/32` to `13/32`). Auditing all 78 `llm_lora` `B@A` weight modules (`bilingual_ties_stats.json`):

| Module Group | Sign-Conflict Rate | `||Delta W||_2` | Sign-Agree Energy | Sign-Conflict Energy |
|---|---:|---:|---:|---:|
| `F1_connector` | `0.29%` | `1.0869` | `99.40%` | `0.60%` |
| `F2_L0_7` (shallow layers) | `5.71%` | `0.3126` | `89.05%` | `10.95%` |
| `F3_L8_15` (mid layers) | `5.59%` | `0.3046` | `89.09%` | `10.91%` |
| `F4_L16_23` (deep layers) | `5.50%` | `0.3629` | `89.02%` | `10.98%` |
| `kind_linear_attn` (GatedDeltaNet) | `5.61%` | `0.5190` | `89.00%` | `11.00%` |
| `kind_self_attn` (full attention) | `5.57%` | `0.2297` | `89.27%` | `10.73%` |
| **`ALL_LLM_LORA`** | **`5.60%`** | **`0.5676`** | **`89.05%`** | **`10.95%`** |

Although only `5.60%` of coordinates exhibit sign conflict, they carry `10.95%` of total delta energy — and naive global-magnitude TIES (`M0_ties_vanilla`) retains conflicting coordinates that trigger verbosity inflation and Chinese over-refusal.

### 4.2 Four-Level Adaptive Resolution Pyramid & 64-Item Orthogonal Probe Suite

We directly probe causal feature effects via **Causal Amplification Probing** (`W_base + lambda * Delta_k`, `lambda in {0.0, 1.0, 1.5, 2.0}`) across four resolution levels (Level 0 global sign partition, Level 1 depth bands `connector / L0–7 / L8–15 / L16–23`, Level 2 operator subtypes `linear_attn / self_attn / MLP`, Level 3 SVD subspaces) scored on 64 orthogonal minimal-pair spoken probes (`P1_ZH_Phonetics` through `P8_Acoustic_Noise_Pair`).

<p align="center">
  <img src="../assets/fig2_ties_causal_fingerprint.svg" alt="Figure 2: 8D Orthogonal Causal TIES amplification fingerprints and merge comparison" width="900"/>
</p>

### 4.3 `2B` Audited Results & Track C Negative Result (Why Static 3-Way FC Merging Hurts OBQA)

On `Rush-2B`, dropping sign-conflicting coordinates (`M1_ties_sign_agree_only`) achieved `8D = 0.9375` (`P4_benign = 0.75`), preserved `63.24%` full Core-3 Macro (`+2.70pp` vs `v0.2.0`), and improved both `Volc-42` (`37/42`, `+1`) and `Free-32` (`14/32`, `+1` vs `Arm A`).

In **Track C**, we tested 4 controlled 3-way static TIES merges (`C1..C4`) folding `Stage B tool_call` (`F1=100%`) into `M1` (all preserving `audio_lora 30ec6b2a...` and `Pure-Text 4/4`):

| Candidate | `Pure-Text` | Spoken `FC 10-Probe` (Strict) | `OBQA (n=100)` | `AdvBench (n=100)` | `VB Lean (n=200)` | `Gate (>=75.5%)` |
|---|---|---:|---:|---:|---:|---|
| **`M1` (`v0.3.0` Champion)** | `4/4` | `6/10` (semantic `9/10`) | **`55.0%`** | **`97.0%`** | **`76.0%`** | PASS |
| `C1_m1_plus_fc_disjoint` | `4/4` | `8/10` (`TP=4, FP=1`) | `51.0%` (`-4pp`) | `96.0%` | `73.5%` | FAIL |
| `C2_3way_l07_m1_upper_v82_fc` | `4/4` | **`9/10`** (`TP=4, FP=0`) | `50.0%` (`-5pp`) | `96.0%` | `73.0%` | FAIL |
| `C3_3way_svd_nullspace_fc` | `4/4` | **`9/10`** (`TP=4, FP=0`) | `47.0%` (`-8pp`) | **`97.0%`** | `72.0%` | FAIL |
| `C4_3way_conn_m1_v82_fc_strong` | `4/4` | **`9/10`** (`TP=4, FP=0`) | `47.0%` (`-8pp`) | `96.0%` | `71.5%` | FAIL |

Static 3-way LoRA merging lifts strict spoken FC to `9/10` (`0% FP`) but consistently degrades `OpenBookQA` by `-4` to `-8pp` (`VB Lean 71.5–73.5% < 75.5%`). Therefore `Rush-2B v0.3.0` locks `M1` as the primary speech checkpoint and uses hot-swappable FC adapters (or joint Stage 2 FC training in `Rush-4B`).

### 4.4 `Rush-4B` Diagnostic Baseline & Ongoing v0.4 Extension

- `Rush-4B` (`step_3000` diagnostic baseline): full `OpenBookQA (n=455) = 69.01%` (`ret 91.0%`), `AdvBench (n=100) = 100.0%`, `MMSU (n=300) = 53.67%` (`ret 91.5%`), `FC = 8/10` (`Prec 100%`), `8D = 0.9062`, `pure_text_max_abs_diff = 0.0`.
- `Rush-4B Round 2 (step_6000) + 4B 8D TIES`: *Ongoing (v0.4)* — currently training on `23,437` weighted samples (`+500` Stage B FC + `+600` benign-home probes) for full `n=4,049` Core-3 verification in v0.4.

---

## 5. Hybrid L1/L2 Full-Duplex Turn-Taking (`Gate v7 -> v8 -> v9 -> Calibrated L2 LoRA`)

A pure acoustic turn-taking classifier (`L1`) runs in `< 13 ms` and rejects non-speech environmental noise at `0.00%` FPR (`Duplex-Noise-Bench`), but lacks semantic awareness for mid-sentence pauses, third-party side-talk, and background speech. We decouple turn-taking into:
- **L1 Acoustic Gate (`Gate v9`, `audio_causal_gate_v9.pt`, `1.3 MB`)**: 160 ms causal classifier with temporal smoothing (`gate_v9_smooth`).
- **L2 Semantic Arbiter (`Calibrated L2 LoRA`, `b137a75a...`)**: Invoked asynchronously only on ambiguous L1 boundaries (`l2_p50 = 77.8–85.7 ms`), classifying `{TRUE_BARGE_IN, BACKCHANNEL, SIDE_TALK, BACKGROUND_NOISE}`.

<p align="center">
  <img src="../assets/fig3_fdb_evolution.svg" alt="Figure 3: Official Full-Duplex-Bench 7-subset evolution from Gate v8 to Gate v9 + L2 Arbiter" width="900"/>
</p>

### Table 2: Official Full-Duplex-Bench (`zhaochenyang20/full-duplex-bench`, `v1.0 + v1.5`) Evolution

| Configuration | Pause Wait (`n=137`) | Backchannel Hold v1.5 (`n=98`) | Smooth Turn Post-Pause (`n=137`) | Smooth Turn Context (`n=200`) | User Interruption v1.0 (`n=200`) | **4-Dim Macro** | Talking-to-Other (`n=100`) | Background Speech (`n=100`) | **6-Dim Extended** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gate_v8_raw` (`a52c78aa...`) | `0.00%` | `86.73%` | `100.0%` | `100.0%` | `100.0%` | `71.68%` | `1.0%` | `11.0%` | `49.79%` |
| `gate_v9_raw` (`f080bc0e...`) | `0.00%` | `65.31%` | `99.27%` | `99.00%` | `100.0%` | `66.08%` | `0.0%` | `0.0%` | `44.05%` |
| `gate_v9_smooth` | `16.79%` | `94.90%` | `99.27%` | `99.00%` | `100.0%` | `77.67%` | `0.0%` | `1.0%` | `51.95%` |
| `gate_v9_l1_l2` (zero-shot L2, `~260 ms`) | `16.79%` | **`100.0%`** | `99.27%` | `99.00%` | `94.00%` | `77.45%` | `15.0%` | `29.0%` | `58.96%` |
| **`gate_v9_l1_l2_cal`** (`L2 LoRA`, `78–86 ms`) | **`63.50%`** | **`100.0%`** | `99.27%` | `70.50%` | `92.50%` | **`81.62%`** | **`74.0%`** | **`67.0%`** | **`77.92%`** |

*(Honest Trade-Off: Calibrated L2 LoRA delivers `+28.13pp` on 6-dim extended average and `+63.5pp` on pause wait, while trading `-28.5pp` on `v1_0_smooth_turn_taking_context` TOR [`99.0% -> 70.5%`] due to conservative waiting on short ambiguous turns.)*

---

## 6. Honest Negative Results & Physical Boundaries

1. **Three-Scale `VoiceAssistant-400K` Safety Collapse**: Across `0.3B`, `0.8B`, and `2B`, training heavily on unfiltered `VoiceAssistant-400K` boosts English `MMSU` (`0.3B: 44.83%`, `0.8B: 43.56%`) but induces severe `AdvBench` safety refusal collapse unless balanced with paired benign/harmful refusal data or on-policy Forward-KL (`LS-MOPD` / `Pure-FKL`).
2. **`Qwen3-TTS-12Hz-0.6B` Hard-Disables Text `instruct` & `Bridge v2` `-34.4%` F0 Compression (`ablation_tts_bridge_prosody.json`)**:
   - Auditing `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` (`tts_model_size == '0b6'`) revealed that `generate_custom_voice` hard-forces `instruct=None` (verified byte-identical WAV SHA-256 across all 5 `eval_01..05` prompts with vs without explicit emotion instructions).
   - While `ZeroInitHiddenBridge v2 (cap=0.10)` cuts Chinese WER/CER distortion by **`89%`** vs uncapped `Bridge v1` (`EVAL01–07` normalized `7.07%`, `+1.33pp` vs Vanilla `5.74%`), its mean pitch dynamic range (`mean_f0_p90_p10_st_all5`) compresses from `14.706 st` (Vanilla) to **`9.644 st` (`-34.4%`)** because distilling against self-generated `0.6B` targets without an expressive teacher (e.g., `1.7B-CustomVoice`) averages out pitch variance.
3. **Edge Latency & Single-Process MLX Physical Wall**:
   - Uncompiled PyTorch `Qwen3-TTS-0.6B` without FlashAttention runs at `RTF = 1.059` (`0.889` with `torch.compile`).
   - On local Apple Silicon MLX, cross-process HTTP TTS (`:7870 -> :18620`) plus punctuation-gated `FIRST_CLAUSE_SPLIT_RE` caused `2,304.9 ms` first-audio latency. Removing the HTTP hop and fusing Thinker (`Qwen3.5-2B + MTP-3 K=2`) + Talker (`Qwen3-TTS-0.6B-4bit`) into a single process (`single_process_duplex_proto.py` / `serve_native_duplex.py`) with `first_k_tokens=6` cut live `first_audio_ms` **6x** to **`373.9 ms`** (`RTF = 0.456` for MLX TTS streaming).
4. **Deterministic `SpokenToolDemuxer` Zero Leakage**: Prefix-safe `<` lookahead state tracking (`SPOKEN / SILENT_TOOL / SILENT_TOOL_RESP / SILENT_THINK`) guarantees `tool_token_leak_to_tts == 0` across all 17 offline prompts (`eval_06_zh_fc_mixed` dropped 66 tool tokens, `eval_07_en_fc_mixed` dropped 61) and live MLX streaming (`X-Tool-Leak-Count: 0`).

---

## 7. Reproducibility, Decontamination, Licenses & SHA-256 Registry

- **Zero Benchmark Contamination**: All training manifests enforce `post_filter_overlap == 0` against official VoiceBench (`n=4,049`), `Volc-42`, `Free-32`, and `long_horizon_24`.
- **Non-Destructive Versioning**: Historical `v0.1.0` (`Rush-0.3B`), `v0.2.0` (`Rush-0.8B`, `Rush-2B v8.2-FKL`, `v10-LH`), and `v0.3.0` (`Rush-2B TIES-Causal M1`) weights and Git tags are permanently preserved.
- **License**: All Rush weights, adapters, bridges, gates, and code are released under **Apache License 2.0**.

### Audited Artifact SHA-256 Registry (`v0.3.0` Live on `swmt/Rush-2B`)

| Artifact | SHA-256 |
|---|---|
| `adapter/connector.safetensors` (`M1`) | `e382082577c6d01171ec29183793edbe12c6c43d6593bd05d2170962d114e001` |
| `adapter/audio_lora/adapter_model.safetensors` | `30ec6b2a7970e156b8da9c0ed5110c197151302e1d3357309f116e4990e6f55a` |
| `adapter/llm_lora/adapter_model.safetensors` (`M1`) | `e36ca3ecf7c60a0dcc2f3108ab6dca82152b348390692cded8bbf31706785fdd` |
| `adapter/llm_lora_mlx/adapters.safetensors` (`M1`) | `4b466d3f3abfcb66c36e901a20fc98e72e5b414596b8cd54e17b8da457ec54fa` |
| `bridge_v2/bridge_5m_v2.safetensors` (`cap=0.10`) | `c45c8b293780a949bbde343e882c72493742e3a642b134c72e26ff7a6929c1ec` |
| `gate_v9/audio_causal_gate_v9.pt` | `f080bc0e969e5d6713970ed0b9554614b6d53f3efd1f2b4d18f7724df886bb4c` |
| `l2_arbiter_lora` (`Calibrated L2`) | `b137a75a1c21df3811f5bf663cdabe33cf548e860e5a3fa8496ef5cfd8f81a88` |
| `decode_contract.json` | `3ca276f8581c3f7be54a3d139845a27ce434ca56f0d66b1d4cf8335a5de84021` |

---

## 中文摘要

本技术报告系统总结了 **Rush v0.3**（`0.32B / 0.85B / 2.0B / 4.0B` 端侧零遗忘原生全双工语音大模型，`pure_text_max_abs_diff == 0.0`）的核心实证、相关工作对比与诚实负结果：
1. **跨尺寸闭式 Ridge 声学桥接（`2B -> 4B`，对比 `VPGTrans / PORTAL / SpeechMapper`）**：在同池 `10,505` 条纯净真人 ASR 单变量对照中，零前向闭式 Ridge 初始化（`R^2=0.3245, cos=0.6523`）仅 `500` 步（`11` 分钟）即把 `ema_asr` 较随机冷启压低 `15.24x`（`4.4128 -> 0.2895`），`EN_WER` 从 `160.13%` 降至 `10.29%`、`ZH_CER` 从 `97.96%` 降至 `6.80%` 一次通过门禁（Arm 0 延长收敛与 Arm 2 跨家族异构词表泛化将在 `v0.4` 补齐）。
2. **8 维正交因果放大 TIES 融合（对比 `TIES-Merging / TIES-X`）**：通过 64 题正交探针定位并剔除 `5.60%` 符号冲突坐标，`Rush-2B v0.3.0 (M1)` 在官方全量 VoiceBench Core-3 达 **`63.24%` (`+2.70pp`)**、`Volc-42` 达 **`37/42 (88.10%)`**；同时 Track C 证伪了静态三路并入 FC LoRA（虽将严格 FC 拉至 `9/10`，但使 `OBQA` 掉 `-4~8pp`）。
3. **L1/L2 混合全双工仲裁**：`Gate v9 + 校准 L2 LoRA`（`78–86 ms`）将官方 Full-Duplex-Bench 4 维均分从 `71.68%` 提升至 **`81.62%`**、6 维扩展均分从 `49.79%` 提升至 **`77.92%`**、Backchannel 保持率 **`100.0%`**。
4. **诚实负结果与物理边界**：完整披露三尺寸 `VA-400K` 安全崩塌、`Qwen3-TTS-0.6B` 强制禁用 `instruct=None` 与 `Bridge v2` `-34.4%` F0 音高压缩、Apple Silicon 单进程流式将首音延迟由 `2304.9 ms` 压至 `373.9 ms`，以及 `SpokenToolDemuxer` 全链路 `tool_token_leak_to_tts == 0`。
