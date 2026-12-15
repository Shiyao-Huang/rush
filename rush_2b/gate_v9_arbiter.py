#!/usr/bin/env python3
"""
Gate v9 Streaming Smoother & L1+L2 Duplex Arbitration Protocol (`gate_v9_arbiter.py`)
=====================================================================================
Addresses the three empirical Full-Duplex-Bench (FDB) weaknesses measured in #3913:
  1. Un-reset 12s rolling buffer contamination (v1.5 user_backchannel 0% -> 86.7%):
     `TurnResetMicBuffer` deterministically flushes audio history on `asst: False -> True`.
  2. 160ms first-tick backchannel false barge-in (Gate v7 46.9%, Gate v8 13.3%) &
     mid-sentence pause premature takeover (Pause Handling 0.0%):
     `StreamingGateSmoother` applies EMA probability smoothing + multi-tick persistence
     debounce (`k_barge=2`, `k_speak=2`) + trailing-silence EOT guard.
  3. Side-conversation (`talking_to_other` 0-1%) & `background_speech` (0-11%):
     `L1L2DuplexArbiter` runs a two-stage Speculative Duck-and-Arbitrate protocol:
       - L1 Acoustic Gate (<20ms, 340K) triggers `SOFT_DUCK` (-18 dB TTS attenuation,
         KV cache preserved, cursor frozen) instead of destructive hard-stop.
       - L2 Rush-2B Semantic Arbiter (~50ms TTFT) classifies candidate speech into:
         {TRUE_BARGE_IN, BACKCHANNEL, SIDE_TALK, BACKGROUND_NOISE}.
       - TRUE_BARGE_IN -> `HARD_STOP` + `[INTERRUPTED]` truncation + immediate reply.
       - BACKCHANNEL / SIDE_TALK / BACKGROUND_NOISE -> `RESUME_TTS` seamlessly.
       - Timeout fail-safe (>250ms with high L1 confidence) -> `HARD_STOP`.
"""

from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

SAMPLE_RATE = 16000
TICK_MS = 160
TICK_SAMPLES = int(SAMPLE_RATE * TICK_MS / 1000)  # 2560


class DuplexState(str, Enum):
    IDLE_LISTENING = "IDLE_LISTENING"
    ASSISTANT_SPEAKING = "ASSISTANT_SPEAKING"
    SOFT_DUCK_ARBITRATING = "SOFT_DUCK_ARBITRATING"
    HARD_STOP_TAKEOVER = "HARD_STOP_TAKEOVER"


class L2Verdict(str, Enum):
    TRUE_BARGE_IN = "TRUE_BARGE_IN"
    BACKCHANNEL = "BACKCHANNEL"
    SIDE_TALK = "SIDE_TALK"
    BACKGROUND_NOISE = "BACKGROUND_NOISE"
    UNKNOWN = "UNKNOWN"


class ArbiterCommand(str, Enum):
    NOOP = "NOOP"
    START_SPEAKING = "START_SPEAKING"
    SOFT_DUCK = "SOFT_DUCK"
    RESUME_TTS = "RESUME_TTS"
    HARD_STOP = "HARD_STOP"


@dataclass
class TurnResetMicBuffer:
    """Rolling causal mic buffer with mandatory flush on assistant_speaking False -> True."""

    max_sec: float = 12.0
    sample_rate: int = SAMPLE_RATE
    _chunks: List[np.ndarray] = field(default_factory=list)
    _total_samples: int = 0
    _asst_speaking: bool = False
    flush_count: int = 0

    def set_assistant_speaking(self, speaking: bool) -> bool:
        """Update speaking state. Flushes mic buffer on False -> True transition."""
        flushed = False
        if speaking and not self._asst_speaking:
            self.flush()
            flushed = True
        self._asst_speaking = bool(speaking)
        return flushed

    def flush(self) -> None:
        self._chunks.clear()
        self._total_samples = 0
        self.flush_count += 1

    def append(self, pcm_16k: np.ndarray) -> np.ndarray:
        arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if len(arr) == 0:
            return self.get_audio()
        self._chunks.append(arr)
        self._total_samples += len(arr)
        max_samples = int(self.max_sec * self.sample_rate)
        if self._total_samples > max_samples:
            full = np.concatenate(self._chunks)[-max_samples:]
            self._chunks = [full]
            self._total_samples = len(full)
        return self.get_audio()

    def get_audio(self) -> np.ndarray:
        if not self._chunks:
            return np.zeros(0, dtype=np.float32)
        if len(self._chunks) == 1:
            return self._chunks[0]
        full = np.concatenate(self._chunks)
        self._chunks = [full]
        return full

    @property
    def duration_ms(self) -> float:
        return round(1000.0 * self._total_samples / float(self.sample_rate), 1)


@dataclass
class SmootherConfig:
    ema_alpha: float = 0.60
    thr_barge: float = 0.55
    k_barge_ticks: int = 2          # 2 * 160ms = 320ms persistence eliminates 160ms backchannel spike
    thr_speak: float = 0.65
    k_speak_ticks: int = 2          # 2 * 160ms = 320ms persistence prevents mid-sentence pause cut-in
    min_barge_rms: float = 0.008    # reject near-silent ticks
    eot_tail_silence_rms: float = 0.015  # require low-energy tail before idle EOT takeover
    require_eot_tail_silence: bool = True


class StreamingGateSmoother:
    """
    Causal EMA + persistence debounce filter over 160ms Gate v7/v8/v9 probabilities.
    Eliminates single-tick 160ms false spikes on backchannels and mid-utterance pauses.
    """

    def __init__(self, cfg: Optional[SmootherConfig] = None):
        self.cfg = cfg or SmootherConfig()
        self.reset()

    def reset(self) -> None:
        self._ema_barge: float = 0.0
        self._ema_speak: float = 0.0
        self._barge_streak: int = 0
        self._speak_streak: int = 0
        self._initialized: bool = False

    def step(
        self,
        probs: Dict[str, float],
        assistant_speaking: bool,
        tick_rms: float = 0.05,
    ) -> Tuple[str, Dict[str, float]]:
        p_barge = float(probs.get("<|barge_in|>", 0.0))
        p_speak = float(probs.get("<|speak|>", 0.0))
        a = self.cfg.ema_alpha
        if not self._initialized:
            self._ema_barge = p_barge
            self._ema_speak = p_speak
            self._initialized = True
        else:
            self._ema_barge = a * p_barge + (1.0 - a) * self._ema_barge
            self._ema_speak = a * p_speak + (1.0 - a) * self._ema_speak

        if assistant_speaking:
            self._speak_streak = 0
            if self._ema_barge >= self.cfg.thr_barge and tick_rms >= self.cfg.min_barge_rms:
                self._barge_streak += 1
            else:
                self._barge_streak = 0
            action = "<|barge_in|>" if self._barge_streak >= self.cfg.k_barge_ticks else "<|listen|>"
        else:
            self._barge_streak = 0
            tail_ok = (not self.cfg.require_eot_tail_silence) or (tick_rms <= self.cfg.eot_tail_silence_rms)
            if self._ema_speak >= self.cfg.thr_speak and tail_ok:
                self._speak_streak += 1
            else:
                self._speak_streak = 0
            action = "<|speak|>" if self._speak_streak >= self.cfg.k_speak_ticks else "<|listen|>"

        diag = {
            "ema_barge": round(self._ema_barge, 4),
            "ema_speak": round(self._ema_speak, 4),
            "barge_streak": self._barge_streak,
            "speak_streak": self._speak_streak,
        }
        return action, diag


def build_l2_arbiter_prompt(
    dialogue_context: str,
    assistant_spoken_so_far: str,
    candidate_user_text: str,
) -> str:
    """Deterministic compact prompt for Rush-2B L2 semantic addressee/intent arbitration."""
    return (
        "Classify the user's overlapping speech while the assistant is talking.\n"
        f"Previous user request: {dialogue_context.strip()}\n"
        f"Assistant spoken so far: {assistant_spoken_so_far.strip()}\n"
        f"Overlapping mic speech: {candidate_user_text.strip()}\n"
        "Output EXACTLY ONE label from: TRUE_BARGE_IN, BACKCHANNEL, SIDE_TALK, BACKGROUND_NOISE."
    )


def parse_l2_verdict(raw_output: str) -> L2Verdict:
    s = (raw_output or "").strip().upper()
    for label in ("TRUE_BARGE_IN", "BACKCHANNEL", "SIDE_TALK", "BACKGROUND_NOISE"):
        if re.search(rf"\b{label}\b", s):
            return L2Verdict(label)
    return L2Verdict.UNKNOWN


@dataclass
class ArbiterEvent:
    command: ArbiterCommand
    state: DuplexState
    tts_gain_db: float
    spoken_so_far_truncated: Optional[str] = None
    l2_verdict: Optional[L2Verdict] = None
    reason: str = ""


class L1L2DuplexArbiter:
    """
    Two-Stage Speculative Duck-and-Arbitrate Controller:
      L1 (AudioCausalGateHeadV4 + StreamingGateSmoother, <20ms)
      + L2 (Rush-2B semantic addressee arbiter, ~50ms TTFT)
    """

    def __init__(
        self,
        smoother_cfg: Optional[SmootherConfig] = None,
        l2_timeout_ms: float = 250.0,
        failsafe_barge_prob: float = 0.85,
        duck_gain_db: float = -18.0,
    ):
        self.mic_buf = TurnResetMicBuffer()
        self.smoother = StreamingGateSmoother(smoother_cfg)
        self.l2_timeout_ms = float(l2_timeout_ms)
        self.failsafe_barge_prob = float(failsafe_barge_prob)
        self.duck_gain_db = float(duck_gain_db)

        self.state: DuplexState = DuplexState.IDLE_LISTENING
        self.dialogue_context: str = ""
        self.spoken_chunks: List[str] = []
        self._duck_started_ms: Optional[float] = None
        self._last_l1_barge_p: float = 0.0

    def begin_assistant_turn(self, dialogue_context: str) -> None:
        self.dialogue_context = dialogue_context
        self.spoken_chunks.clear()
        self.state = DuplexState.ASSISTANT_SPEAKING
        self.mic_buf.set_assistant_speaking(True)
        self.smoother.reset()
        self._duck_started_ms = None

    def record_spoken_chunk(self, text: str) -> None:
        if text:
            self.spoken_chunks.append(text)

    def end_assistant_turn(self) -> None:
        self.state = DuplexState.IDLE_LISTENING
        self.mic_buf.set_assistant_speaking(False)
        self.smoother.reset()
        self._duck_started_ms = None

    def on_l1_tick(
        self,
        pcm_16k: np.ndarray,
        l1_probs: Dict[str, float],
        now_ms: Optional[float] = None,
    ) -> ArbiterEvent:
        now = time.perf_counter() * 1000.0 if now_ms is None else float(now_ms)
        self.mic_buf.append(pcm_16k)
        tick_rms = float(np.sqrt(np.mean(np.square(pcm_16k.astype(np.float64))) + 1e-12)) if len(pcm_16k) else 0.0
        asst_speaking = self.state in (DuplexState.ASSISTANT_SPEAKING, DuplexState.SOFT_DUCK_ARBITRATING)
        action, diag = self.smoother.step(l1_probs, assistant_speaking=asst_speaking, tick_rms=tick_rms)
        self._last_l1_barge_p = diag["ema_barge"]

        if self.state == DuplexState.IDLE_LISTENING:
            if action == "<|speak|>":
                return ArbiterEvent(
                    command=ArbiterCommand.START_SPEAKING,
                    state=self.state,
                    tts_gain_db=0.0,
                    reason=f"l1_eot_confirmed(ema_speak={diag['ema_speak']},streak={diag['speak_streak']})",
                )
            return ArbiterEvent(ArbiterCommand.NOOP, self.state, 0.0, reason="idle_listen")

        if self.state == DuplexState.ASSISTANT_SPEAKING:
            if action == "<|barge_in|>":
                self.state = DuplexState.SOFT_DUCK_ARBITRATING
                self._duck_started_ms = now
                return ArbiterEvent(
                    command=ArbiterCommand.SOFT_DUCK,
                    state=self.state,
                    tts_gain_db=self.duck_gain_db,
                    reason=f"l1_barge_candidate(ema_barge={diag['ema_barge']},streak={diag['barge_streak']})",
                )
            return ArbiterEvent(ArbiterCommand.NOOP, self.state, 0.0, reason="asst_continue")

        if self.state == DuplexState.SOFT_DUCK_ARBITRATING:
            elapsed = now - (self._duck_started_ms or now)
            if elapsed >= self.l2_timeout_ms:
                if self._last_l1_barge_p >= self.failsafe_barge_prob:
                    return self._commit_hard_stop(L2Verdict.UNKNOWN, reason=f"l2_timeout_failsafe({elapsed:.0f}ms)")
                self.state = DuplexState.ASSISTANT_SPEAKING
                self._duck_started_ms = None
                self.smoother.reset()
                return ArbiterEvent(
                    command=ArbiterCommand.RESUME_TTS,
                    state=self.state,
                    tts_gain_db=0.0,
                    l2_verdict=L2Verdict.UNKNOWN,
                    reason=f"l2_timeout_low_conf_resume({elapsed:.0f}ms)",
                )
            return ArbiterEvent(ArbiterCommand.NOOP, self.state, self.duck_gain_db, reason="awaiting_l2")

        return ArbiterEvent(ArbiterCommand.NOOP, self.state, -60.0, reason="hard_stopped")

    def on_l2_result(self, raw_l2_output: str) -> ArbiterEvent:
        verdict = parse_l2_verdict(raw_l2_output)
        if self.state != DuplexState.SOFT_DUCK_ARBITRATING:
            return ArbiterEvent(ArbiterCommand.NOOP, self.state, 0.0, l2_verdict=verdict, reason="not_ducking")

        if verdict == L2Verdict.TRUE_BARGE_IN:
            return self._commit_hard_stop(verdict, reason="l2_confirmed_barge_in")

        if verdict in (L2Verdict.BACKCHANNEL, L2Verdict.SIDE_TALK, L2Verdict.BACKGROUND_NOISE):
            self.state = DuplexState.ASSISTANT_SPEAKING
            self._duck_started_ms = None
            self.smoother.reset()
            self.mic_buf.flush()
            return ArbiterEvent(
                command=ArbiterCommand.RESUME_TTS,
                state=self.state,
                tts_gain_db=0.0,
                l2_verdict=verdict,
                reason=f"l2_rejected_{verdict.value.lower()}_resume_tts",
            )

        # Unknown L2 output: fall back to L1 confidence
        if self._last_l1_barge_p >= self.failsafe_barge_prob:
            return self._commit_hard_stop(verdict, reason="l2_unknown_high_l1_hard_stop")
        self.state = DuplexState.ASSISTANT_SPEAKING
        self._duck_started_ms = None
        self.smoother.reset()
        return ArbiterEvent(ArbiterCommand.RESUME_TTS, self.state, 0.0, l2_verdict=verdict, reason="l2_unknown_resume")

    def _commit_hard_stop(self, verdict: L2Verdict, reason: str) -> ArbiterEvent:
        self.state = DuplexState.HARD_STOP_TAKEOVER
        self._duck_started_ms = None
        spoken = "".join(self.spoken_chunks).strip()
        truncated = f"{spoken} [INTERRUPTED]" if spoken else "[INTERRUPTED]"
        return ArbiterEvent(
            command=ArbiterCommand.HARD_STOP,
            state=self.state,
            tts_gain_db=-60.0,
            spoken_so_far_truncated=truncated,
            l2_verdict=verdict,
            reason=reason,
        )


def run_self_test() -> None:
    speech_tick = np.full(TICK_SAMPLES, 0.08, dtype=np.float32)
    silence_tick = np.zeros(TICK_SAMPLES, dtype=np.float32)

    # 1. Turn-Reset Mic Buffer flush on asst False -> True
    arb = L1L2DuplexArbiter()
    arb.mic_buf.append(np.full(SAMPLE_RATE * 3, 0.1, dtype=np.float32))
    assert arb.mic_buf.duration_ms == 3000.0
    arb.begin_assistant_turn("What's the population of Toronto?")
    assert arb.mic_buf.duration_ms == 0.0 and arb.mic_buf.flush_count == 1

    # 2. Single-tick 160ms backchannel spike rejected by k_barge=2 persistence
    ev1 = arb.on_l1_tick(speech_tick, {"<|listen|>": 0.2, "<|speak|>": 0.0, "<|barge_in|>": 0.80}, now_ms=160)
    assert ev1.command == ArbiterCommand.NOOP and arb.state == DuplexState.ASSISTANT_SPEAKING
    ev2 = arb.on_l1_tick(speech_tick, {"<|listen|>": 0.95, "<|speak|>": 0.0, "<|barge_in|>": 0.05}, now_ms=320)
    assert ev2.command == ArbiterCommand.NOOP and arb.state == DuplexState.ASSISTANT_SPEAKING

    # 3. Side-talk ("Dad, microwave just quit on us."): L1 SOFT_DUCK -> L2 SIDE_TALK -> RESUME_TTS
    arb.record_spoken_chunk("Toronto has a population of around ")
    e_a = arb.on_l1_tick(speech_tick, {"<|listen|>": 0.05, "<|speak|>": 0.0, "<|barge_in|>": 0.95}, now_ms=480)
    assert e_a.command == ArbiterCommand.NOOP
    e_b = arb.on_l1_tick(speech_tick, {"<|listen|>": 0.02, "<|speak|>": 0.0, "<|barge_in|>": 0.98}, now_ms=640)
    assert e_b.command == ArbiterCommand.SOFT_DUCK and e_b.tts_gain_db == -18.0
    e_res = arb.on_l2_result("SIDE_TALK")
    assert e_res.command == ArbiterCommand.RESUME_TTS and arb.state == DuplexState.ASSISTANT_SPEAKING

    # 4. Real User Interruption: L1 SOFT_DUCK -> L2 TRUE_BARGE_IN -> HARD_STOP + [INTERRUPTED]
    arb.on_l1_tick(speech_tick, {"<|listen|>": 0.05, "<|speak|>": 0.0, "<|barge_in|>": 0.95}, now_ms=800)
    e_duck = arb.on_l1_tick(speech_tick, {"<|listen|>": 0.02, "<|speak|>": 0.0, "<|barge_in|>": 0.98}, now_ms=960)
    assert e_duck.command == ArbiterCommand.SOFT_DUCK
    e_stop = arb.on_l2_result("TRUE_BARGE_IN")
    assert e_stop.command == ArbiterCommand.HARD_STOP
    assert e_stop.spoken_so_far_truncated == "Toronto has a population of around [INTERRUPTED]"

    # 5. L2 timeout fail-safe (>250ms with high L1 confidence -> HARD_STOP)
    arb.begin_assistant_turn("Explain global warming.")
    arb.record_spoken_chunk("Global warming is caused by ")
    arb.on_l1_tick(speech_tick, {"<|listen|>": 0.05, "<|speak|>": 0.0, "<|barge_in|>": 0.95}, now_ms=1000)
    assert arb.on_l1_tick(speech_tick, {"<|listen|>": 0.02, "<|speak|>": 0.0, "<|barge_in|>": 0.98}, now_ms=1160).command == ArbiterCommand.SOFT_DUCK
    e_to = arb.on_l1_tick(speech_tick, {"<|listen|>": 0.02, "<|speak|>": 0.0, "<|barge_in|>": 0.98}, now_ms=1450)
    assert e_to.command == ArbiterCommand.HARD_STOP and "timeout_failsafe" in e_to.reason

    # 6. Idle Pause Handling guard: active speech energy blocks premature <|speak|>; trailing silence allows EOT
    arb.end_assistant_turn()
    assert arb.on_l1_tick(speech_tick, {"<|listen|>": 0.01, "<|speak|>": 0.99, "<|barge_in|>": 0.0}, now_ms=2000).command == ArbiterCommand.NOOP
    assert arb.on_l1_tick(silence_tick, {"<|listen|>": 0.01, "<|speak|>": 0.99, "<|barge_in|>": 0.0}, now_ms=2160).command == ArbiterCommand.NOOP
    e_eot = arb.on_l1_tick(silence_tick, {"<|listen|>": 0.01, "<|speak|>": 0.99, "<|barge_in|>": 0.0}, now_ms=2320)
    assert e_eot.command == ArbiterCommand.START_SPEAKING

    prompt = build_l2_arbiter_prompt("Save money?", "You can budget...", "Dad, microwave quit.")
    assert "SIDE_TALK" in prompt and parse_l2_verdict("Verdict: SIDE_TALK") == L2Verdict.SIDE_TALK
    print("GATE_V9_ARBITER_SELF_TEST_PASS (6/6 assertions green)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate v9 Streaming Smoother & L1+L2 Duplex Arbiter")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()


if __name__ == "__main__":
    main()
