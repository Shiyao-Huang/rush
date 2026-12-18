"""Prefix-safe streaming Spoken vs Silent/Tool/Think demuxer for Rush Live TTS.

Separates natural SPOKEN TTS segments from SILENT control / function-call / think segments:
  - SPOKEN: forwarded immediately to streaming TTS
  - SILENT_TOOL: `<tool_call>...</tool_call>` (extracted to `tool_calls`, NEVER sent to TTS)
  - SILENT_TOOL_RESP: `<tool_response>...</tool_response>` (NEVER sent to TTS)
  - SILENT_THINK: `<think>...</think>` (NEVER sent to TTS)
  - Inline control markers (`<|listen|>`, `<|speak|>`, `<|barge_in|>`, `<|im_end|>`, `<|im_start|>`): stripped silently.
"""
from __future__ import annotations

from typing import List, Tuple


class SpokenToolDemuxer:
    """Deterministic prefix-safe streaming state machine for Rush Live TTS."""

    OPEN_TAGS: Tuple[Tuple[str, str], ...] = (
        ("<tool_call>", "SILENT_TOOL"),
        ("<tool_response>", "SILENT_TOOL_RESP"),
        ("<think>", "SILENT_THINK"),
    )
    CLOSE_TAGS = {
        "SILENT_TOOL": "</tool_call>",
        "SILENT_TOOL_RESP": "</tool_response>",
        "SILENT_THINK": "</think>",
    }
    INLINE_SILENT_TAGS: Tuple[str, ...] = (
        "<|listen|>",
        "<|speak|>",
        "<|barge_in|>",
        "<|im_end|>",
        "<|im_start|>",
    )

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.state: str = "SPOKEN"
        self._buf_text: str = ""
        self._cur_tool_buf: str = ""
        self.tool_call_texts: List[str] = []
        self.silent_pieces_dropped: int = 0
        self.spoken_emitted: List[str] = []

    def _is_potential_tag_prefix(self, s: str) -> bool:
        if not s:
            return False
        all_tags = [t for t, _ in self.OPEN_TAGS] + list(self.INLINE_SILENT_TAGS)
        return any(tag.startswith(s) for tag in all_tags)

    def feed(self, text_piece: str) -> str:
        """Feed one streamed text piece; returns confirmed SPOKEN text (never leaks partial `<tool_call>`)."""
        if not text_piece:
            return ""
        out: List[str] = []

        if self.state != "SPOKEN":
            self.silent_pieces_dropped += 1
            self._buf_text += text_piece
            if self.state == "SILENT_TOOL":
                self._cur_tool_buf += text_piece
            close_tag = self.CLOSE_TAGS[self.state]
            if close_tag in self._buf_text:
                if self.state == "SILENT_TOOL":
                    idx = self._cur_tool_buf.find(close_tag)
                    self.tool_call_texts.append(self._cur_tool_buf[:idx].strip())
                    self._cur_tool_buf = ""
                after = self._buf_text.split(close_tag, 1)[1]
                self._buf_text = ""
                self.state = "SPOKEN"
                if after:
                    tail = self.feed(after)
                    if tail:
                        out.append(tail)
            return "".join(out)

        self._buf_text += text_piece
        while self._buf_text:
            lt_idx = self._buf_text.find("<")
            if lt_idx == -1:
                out.append(self._buf_text)
                self._buf_text = ""
                break
            if lt_idx > 0:
                out.append(self._buf_text[:lt_idx])
                self._buf_text = self._buf_text[lt_idx:]

            # Now self._buf_text starts with '<'
            matched_open = False
            for tag, next_state in self.OPEN_TAGS:
                if self._buf_text.startswith(tag):
                    rest = self._buf_text[len(tag):]
                    self.silent_pieces_dropped += 1
                    self._buf_text = rest
                    self.state = next_state
                    if next_state == "SILENT_TOOL":
                        self._cur_tool_buf = rest
                    close_tag = self.CLOSE_TAGS[next_state]
                    if close_tag in self._buf_text:
                        if next_state == "SILENT_TOOL":
                            cidx = self._cur_tool_buf.find(close_tag)
                            self.tool_call_texts.append(self._cur_tool_buf[:cidx].strip())
                            self._cur_tool_buf = ""
                        after = self._buf_text.split(close_tag, 1)[1]
                        self._buf_text = after
                        self.state = "SPOKEN"
                    matched_open = True
                    break
            if matched_open:
                if self.state != "SPOKEN":
                    break
                continue

            matched_inline = False
            for tag in self.INLINE_SILENT_TAGS:
                if self._buf_text.startswith(tag):
                    self.silent_pieces_dropped += 1
                    self._buf_text = self._buf_text[len(tag):]
                    matched_inline = True
                    break
            if matched_inline:
                continue

            if self._is_potential_tag_prefix(self._buf_text):
                break

            # Not a silent tag prefix -> safe to emit '<' and continue scanning
            out.append(self._buf_text[0])
            self._buf_text = self._buf_text[1:]

        res = "".join(out)
        if res:
            self.spoken_emitted.append(res)
        return res

    def flush(self) -> str:
        """Flush any trailing non-tag `<` text when the stream ends in SPOKEN state."""
        if self.state != "SPOKEN" or not self._buf_text:
            self._buf_text = ""
            return ""
        res = self._buf_text
        self._buf_text = ""
        self.spoken_emitted.append(res)
        return res


def demux_text(text: str) -> Tuple[str, List[str], int]:
    """One-shot helper returning (spoken_text, tool_calls, silent_pieces_dropped)."""
    d = SpokenToolDemuxer()
    spoken = d.feed(text) + d.flush()
    return spoken.strip(), d.tool_call_texts, d.silent_pieces_dropped
