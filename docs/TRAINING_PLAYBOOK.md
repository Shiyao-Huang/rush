# Methodology for Native Full-Duplex Speech LLMs: First Principles Backed by Rush (0.3B / 0.8B / 2B)

> **Structure**: Organized top-down around **6 universal engineering pillars** (*Architecture → Data → Training Objective → Cross-Skill Transfer → Real-Time System → Evaluation & Attribution*), with every principle grounded in controlled Rush (`0.3B / 0.8B / 2B`) ablations. High-density, side-by-side comparable, zero unexplained jargon.

---

## Overview: Six Pillars & Empirical Priority Rank

```mermaid
flowchart TD
    P1["1. Architecture: Freeze Text Brain + Decouple Acoustics<br/>(0.0 text forgetting + tiny external barge-in gate)"] --> P2["2. Data: Align Scale, Language & Audio Duration<br/>(Data-first sets the real ceiling)"]
    P2 --> P3["3. Objective: Match Loss to Model Scale<br/>(Small: DualFFN + noise RL · Mid/Large: Pure Forward-KL)"]
    P3 --> P4["4. Transfer: Exploit Subspace Orthogonality<br/>(diff-bridge zero-training cross-skill patch)"]
    P4 --> P5["5. System: 100% Train-Serve Isomorphism + Zero Cascade<br/>(Native audio cache + zero-copy barge-in rollback)"]
    P5 --> P6["6. Evaluation: 2-Min Error Autopsy -> Full Benchmark<br/>(Read raw errors first; fast-fail before GPU burn)"]
```

| Rank | Pillar | Universal Principle | Rush Empirical Proof |
| :---: | :--- | :--- | :--- |
| **S1** | **Data First** | Volume, language mix, and clip duration set the ceiling | `0.3B` (`400K` EN) hit `MMSU 44.83%`, beating `2B` (`26K` ZH-heavy, `36.01%`) |
| **S2** | **Objective Scaling Law** | For `≥2B` dialogue, own-backbone Pure Forward-KL (`rkl=0.0`) beats RL | `2B` Pure FKL beat `KL-Anchored DAPO` **4–0** (DAPO collapsed into 3-turn loops) |
| **S3** | **Train-Serve Isomorphism** | Share one prompt, windowing, and barge-in contract across train & serve | Eliminates silent OOD; **`+25.0pp`** on `long_horizon_24` |
| **A1** | **Zero-Forgetting Decoupling** | Freeze 100% of text weights + external tiny barge-in gate | **`0.0`** text drift; `340K`-param gate hits **`8.66ms`** & **`0.00%`** noise FPR |
| **A2** | **Orthogonal Skill Transfer** | Task and speech-routing subspaces are `~90°` orthogonal | `15.4MB` `diff-bridge` adds **`+9.7pp`** multi-step gain with **0 gradient steps** |
| **A3** | **Fast-Fail Attribution** | Gate 1-hour full evals behind a 2-minute raw-error autopsy | Caught 3 dead-end runs in `54s–2m`; separated real errors from grading myths |
| **B1** | **Lossless Edge Serving** | Keep W8 on speech adapters + speculative decode + TTS cache | Apple Silicon **`75.5 tok/s`** (`135.8` peak), **`165ms`** TTFT |

---

## Pillar 1 — Architecture: Decouple Modalities, Never Harm the Text Brain

### Universal Principles
1. **Zero Pure-Text Forgetting**: Freeze 100% of the text LLM backbone; attach speech only via a bypass (`LoRA` or parallel `DualFFN`). Disabling the bypass on text inputs guarantees **`0.0`** pure-text drift.
2. **Match Adapter Capacity to Data Scale**: Lightweight LoRA (`~25MB`) suffices for tens of thousands of chat turns; hundreds of thousands of long multi-domain clips require a dedicated parallel audio FFN (`DualFFN`).
3. **Separate Acoustic Triggers from Semantic Reasoning**: VAD, noise rejection, and barge-in are millisecond signal tasks—offload them to a tiny causal gate instead of the LLM.

### Rush Empirical Comparison

| Architectural Choice | Best Fit | Verified Result | Boundary |
| :--- | :--- | :--- | :--- |
| **Frozen LLM + `LoRA` (`24.8MB`)** | `2B` bilingual chat & instruction | `Core-3 60.54%` (> `9B` peer), `Volc-42 85.7%` (> `4B` commercial), `0.0` text drift | Insufficient capacity to absorb `25s` long EN lectures via fine-tuning alone |
| **Frozen LLM + `DualFFN`** | `0.3B / 0.8B` large-scale pretrain (and next-gen `2B`) | `0.3B` `MMSU 44.83%` (`144%` ret); `0.8B` `LS-MOPD` `Core-3 57.88%` in `16.6 min` | Requires large-scale speech pretraining corpus |
| **External Causal Gate (`340K` params)** | Any full-duplex voice agent | `Duplex-Noise-Bench` **`0.00%` noise FPR**, **`8.66ms`** P50, `10/10` backchannel pass | Handles turn-taking only; zero semantic interference |

---

## Pillar 2 — Data Engineering: Scale, Duration & Licensing First

### Universal Principles
1. **Align Three Axes to Deployment**: **Volume**, **language/speaker balance (male/female)**, and **duration distribution (`5s` chat vs `25s` academic)** must match real usage. Missing any axis creates a hard failure mode.
2. **Enforce Compliance in Code**: Block non-commercial (`CC-BY-NC`) sources and assert `0` overlap with held-out benchmarks inside the data packer from Day 1.

### Rush Controlled Evidence

| Axis | Under-Covered Run | Properly Covered Run | Measured Delta | Takeaway |
| :--- | :--- | :--- | :---: | :--- |
| **Long EN Academic Audio** | `2B` (`26K` mostly short ZH) | `0.3B` (`400K` EN Q&A) | `36.01%` vs **`44.83%`** (`MMSU`) | `6×` larger brain still loses without long EN audio |
| **Multi-Turn & Barge-In** | `2B` short-turn heavy | `+17.9K` commercial-safe multi-turn/barge-in | `LH-24`: `50.0%` → **`62.5%`** (`6/6` resume) | Long-horizon memory requires matched multi-turn trajectories |
| **Male Open-Ended Chat** | Fewer male open-chat turns | Frozen `2B` pure-text ceiling = `10/16` | Female `14/16` vs Male `6/16` | Always separate data gaps from base-model capacity ceilings |

---

## Pillar 3 — Training Objectives: Respect the Scale Law

### Universal Principles
1. **Mid/Large Models (`≥2B`) Multi-Turn Dialogue → Own-Backbone Pure Forward-KL (`rkl=0.0`)**: Distill soft logits from the frozen text brain to preserve nuance without repetition collapse.
2. **Small Models (`≤0.8B`) → Multi-Teacher `LS-MOPD` + Acoustic-Robustness RL (`Loss-Box DAPO`)**: Train language specialists separately and merge in minutes; use RL strictly for echo/noise robustness.
3. **Protect the Audio Encoder**: Never unfreeze `audio_lora + connector` on sparse 1-token targets.

### Rush Objective Ablation Matrix (Wins vs. Pitfalls)

| Objective | Scope | Verified Result | Verdict | Mechanism |
| :--- | :--- | :--- | :---: | :--- |
| **Pure Forward-KL (`rkl=0.0`)** | `2B` multi-turn | `LH-24 15/24` · `Volc-42 36/42` · `Free-Male 4/16` | ✅ **Tier S** | Transfers soft text nuance with zero loop collapse |
| **`LS-MOPD` Two-Teacher Merge** | `0.8B` EN + ZH | `Core-3 57.88%` (`MMSU 43.56%`) in `16.6 min` | ✅ **Tier A** | Merges EN/ZH experts with 0 extra inference bytes |
| **Acoustic `Loss-Box DAPO`** | `0.3B` noise/echo | Echo FPR `→ 0.00%`, noisy CER `-2.78pp` | ✅ **Tier B (`≤0.3B`)** | Effective on clear acoustic targets only |
| **Dialogue RL (`DPO / DAPO`)** | `2B` open multi-turn | Lost `4–0` to Pure FKL; `Free-Male` **`1/16`** | ❌ **Tier F** | Induces 3-turn repetition collapse on `2B` |
| **Reverse-KL (`2-Ep 0.5 RKL`)** | `2B` bilingual QA | `OpenBookQA` **`-7pp`** (`51%→44%`) | ❌ **Tier F** | Over-narrows distribution; erodes English QA |
| **Oversampled Small-Pool Hard CE** | `2B` `2.6K` EN MC | Format fixed, but **`17/30` blind `C` guesses** | ❌ **Tier F** | Forces token-0 guessing instead of reasoning |
| **Unfreezing Audio on 1-Token FKL** | `2B` short targets | `OpenBookQA` **`-7pp`**, History `1/10` | ❌ **Tier F** | Sparse gradients corrupt acoustic alignment |

---

## Pillar 4 — Cross-Skill Transfer: Orthogonal Modal Bridge (`diff-bridge`)

### Universal Principle
Task-skill weights ($\Delta W_{\text{skill}}$) and cross-modal speech-routing weights ($\Delta W_{\text{bridge}}$) live in **nearly orthogonal subspaces** (**`89.92°`**, $\cos = 0.00132$ on `0.8B`; **`89.65°`**, $\cos = 0.00611$ on `0.3B`). You can extract a **`15.4MB` (`r=32`)** bridge once and add it onto a brand-new text specialist on the same backbone with **zero training steps**:
$$W_{\text{speech\_skill}} = W_{\text{base}} + \alpha \Delta W_{\text{skill}} + \beta \Delta W_{\text{bridge}}$$

### Rush Inverted-U Verification (369-Task `grader v2`)

| Weight `β` | Variant Pass (`n=369`) | Intent Pass (`n=123`) | Multi-Step `l1_multi` | Boundary |
| :---: | :---: | :---: | :---: | :--- |
| `β = 0.00` (`DualFFN` baseline) | `71.54%` | `53.66%` | `50.0%` | Under-adapted long-range speech attention |
| **`β = 0.25` (Sweet Spot)** | **`72.63%`** (`v3`: **`72.90%`**) | **`56.10%`** (`v3`: **`56.91%`**) | **`59.7%` (`+9.7pp`)** | Zero-training gain; `15.4MB` r=32 patch hits `72.36%` |
| `β = 0.50` (Over-weighted) | `70.19%` | `52.03%` | `50.0%` | Perturbs refusal/call-count boundaries; same-backbone only |

---

## Pillar 5 — Real-Time System: Zero Cascade, Isomorphism & Edge Speed

### Universal Principles
1. **Zero `ASR → LLM` Cascade**: Keep the recent `1–3` turns in continuous native audio `KV/GatedDeltaNet` cache, compact older turns asynchronously, and roll back zero-copy on barge-in (`[INTERRUPTED]`).
2. **Single Source of Truth**: Train, serve, and eval all import one versioned `decode_contract.json` (`contract_sha256`).
3. **Edge Stack**: Lossless W8 speech adapters (4-bit PTQ drifts) + lightweight speculative decoding (`MTP`) + sentinel-guarded TTS caching.

### Rush System Measurements

| Component | Before / Pitfall | After | Measured Impact |
| :--- | :--- | :--- | :--- |
| **Multi-Turn Isomorphism** | Stateless serving | Shared contract + 3-turn native cache | `LH-24`: `37.5%` → **`62.5%` (`+25.0pp`)**, `150/150` exact parity |
| **Edge Quant & Decode** | Mixed 4-bit PTQ / AR | Lossless W8 MLX + `MTP-4 v2` | `aud_emb_l2_diff < 0.0007`; **`75.5 tok/s`** (`135.8` peak), `165ms` TTFT |
| **Voice Output** | Local `0.6B` TTS (`5.6–9.4s`) | Streaming text + sentinel TTS cache | Removes 6s edge stall (fast offline TTS remains an open bottleneck) |

---

## Pillar 6 — Evaluation & Attribution: Real Pain Points vs. False Alarms

### Universal Principles
1. **Measure the Frozen Pure-Text Ceiling First**: Know both accuracy and output habits (e.g., verbose LaTeX) before training Step 1.
2. **Read Raw Errors Before Theorizing**: Gate 1-hour full benchmarks behind a 2-minute 30-item autopsy.
3. **Independent Pre-Publish Audit**: Verify every README metric against raw JSONs, check `SHA256SUMS`, scan `0` leaks, and state weaknesses openly.

### Real Pain Points vs. False Alarms (Forensic Contrast)

| 🔥 Real Pain Points | 🧊 False Alarms |
| :--- | :--- |
| **Silent train-serve drift**: tiny contract diffs cost `25pp` | **Blaming `max_tokens=256` / regex**: auditing 20 `MMSU` errors showed **only `1/20 (5%)`** was a grading miss; **`15/20 (75%)`** were real hearing/reasoning errors |
| **Duration & speaker skew**: `5s` female clips don't cover `25s` EN lectures | **800-row micro-patches / prompt hacks**: whack-a-mole regressions on `2B` |
| **Unfreezing audio encoder on 1-token targets**: `-7pp` OBQA | **Cramming VAD/barge-in into the LLM**: `340K`-param gate hits `8.66ms` & `0%` noise FPR |
| **Slow local offline TTS**: `0.16s` LLM TTFT vs `5.6–9.4s` local TTS | **Expecting `2B` to match `32B` open chat**: frozen `2B` text caps at `10/16` on `Free-16 Male` |

---

## Appendix: 6-Step Execution Gate Checklist

| Step | Stage | Hard Pass Gate |
| :---: | :--- | :--- |
| **1** | **Lock Contract** | Identical `contract_sha256` across train / serve / eval |
| **2** | **Text Ceiling** | Frozen pure-text scores & style logged on all target benchmarks |
| **3** | **Data Gate** | `0` `CC-BY-NC`, `post_filter_overlap == 0`, 20 clips audited by ear |
| **4** | **Scale-Matched Train** | `≤0.8B` → `DualFFN + LS-MOPD`; `≥2B` → Pure FKL (`rkl=0.0`); `text_diff == 0.0` |
| **5** | **Two-Stage Eval** | 2-min autopsy (read raw errors) → edge parity → full `n=4,049` blind eval |
| **6** | **Release Audit** | README == raw JSONs + `SHA256` 100% OK + `0` leaks + honest limitations |
