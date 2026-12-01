"""Thin wrapper over the HF fast tokenizer (no transformers import) + incremental detokenizer."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Tuple

from tokenizers import Tokenizer

from .paths import BASE_DIR, BASE_VOCAB


class RushTokenizer:
    def __init__(self, base_dir: Path = BASE_DIR, duplex_base: int = BASE_VOCAB,
                 chat: Tuple[str, str] = ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")) -> None:
        self.tok = Tokenizer.from_file(str(base_dir / "tokenizer.json"))
        self.special_ids = {int(i) for i, t in self.tok.get_added_tokens_decoder().items() if t.special}
        added = base_dir / "added_tokens.json"
        if added.exists():
            self.special_ids |= {int(v) for v in json.loads(added.read_text(encoding="utf-8")).values()}
        self.duplex_base = duplex_base
        self.chat = chat

    def encode(self, text: str) -> List[int]:
        return list(self.tok.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: Iterable[int]) -> str:
        keep = [int(i) for i in ids if int(i) < self.duplex_base and int(i) not in self.special_ids]
        return self.tok.decode(keep, skip_special_tokens=True)

    def chat_prompt(self, user_text: str) -> List[int]:
        """Qwen-style chat turn for the pure-text path (the base model's own format)."""
        text = f"{self.chat[0]}{user_text}{self.chat[1]}"
        return list(self.tok.encode(text, add_special_tokens=False).ids)


class StreamDetokenizer:
    """Emit stable text deltas from a growing token list (handles multi-token UTF-8 characters)."""

    def __init__(self, tok: RushTokenizer) -> None:
        self.tok = tok
        self.ids: List[int] = []
        self.emitted = ""

    def push(self, token_id: int) -> str:
        self.ids.append(int(token_id))
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        delta = text[len(self.emitted):] if text.startswith(self.emitted) else ""
        self.emitted = text
        return delta

    @property
    def text(self) -> str:
        return self.emitted
