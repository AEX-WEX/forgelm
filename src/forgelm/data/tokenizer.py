"""A from-scratch byte-level BPE tokenizer with no third-party dependencies.

Design
------
* Token ids ``0..255`` are raw UTF-8 bytes.
* Id ``256`` is the special ``<|endoftext|>`` token (no byte expansion).
* Merges are learned in order and assigned ids ``257, 258, ...``.
* Text is pre-tokenized with the GPT-2 regex *before* counting pairs, so merges
  never cross word/punctuation boundaries.
* Encoding is memoised per pre-token; decoding expands ids back to bytes and
  performs a UTF-8 decode.

This mirrors the byte-level BPE used by GPT-2 / Llama 3 style models and keeps
the whole training stack dependency-free and auditable.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from itertools import pairwise
from pathlib import Path
from typing import TextIO

EOS_TOKEN = "<|endoftext|>"
EOS_TOKEN_ID = 256
FIRST_MERGE_ID = 257

# GPT-2 style pre-tokenization pattern.
_PRETOKEN_RE = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+""")


def _pretokenize(text: str) -> list[str]:
    return _PRETOKEN_RE.findall(text)


def _merge_pair(ids: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    """Replace non-overlapping occurrences of ``pair`` in ``ids`` with ``new_id``."""

    out: list[int] = []
    i, n = 0, len(ids)
    a, b = pair
    while i < n:
        if i + 1 < n and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class ByteBPETokenizer:
    """Byte-level BPE tokenizer trained by :func:`train_bpe`."""

    def __init__(self, merges: Iterable[tuple[int, int]]) -> None:
        self.merges: list[tuple[int, int]] = [(int(a), int(b)) for a, b in merges]
        self.eos_token = EOS_TOKEN
        self.eos_token_id = EOS_TOKEN_ID
        self._ranks: dict[tuple[int, int], int] = {pair: i for i, pair in enumerate(self.merges)}
        self._token_bytes: list[bytes] = [bytes([i]) for i in range(256)]
        # EOS (256) has no byte representation.
        self._token_bytes.append(b"")
        for a, b in self.merges:
            self._token_bytes.append(self._token_bytes[a] + self._token_bytes[b])
        self._cache: dict[str, tuple[int, ...]] = {}

    # ------------------------------------------------------------------ properties
    @property
    def vocab_size(self) -> int:
        return FIRST_MERGE_ID + len(self.merges)

    def __len__(self) -> int:
        return self.vocab_size

    # ------------------------------------------------------------------ encoding
    def _encode_chunk(self, chunk: str) -> tuple[int, ...]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = tuple(chunk.encode("utf-8"))
        ranks = self._ranks
        while len(ids) >= 2:
            best_pair: tuple[int, int] | None = None
            best_rank = len(ranks) + 1
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            ids = _merge_pair(ids, best_pair, FIRST_MERGE_ID + best_rank)
        if len(self._cache) < 500_000:
            self._cache[chunk] = ids
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode text without interpreting special tokens."""

        out: list[int] = []
        for chunk in _pretokenize(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def encode(self, text: str, *, add_eos: bool = False, allow_special: bool = True) -> list[int]:
        """Encode text, recognising ``<|endoftext|>`` when ``allow_special`` is true."""

        if not allow_special or EOS_TOKEN not in text:
            ids = self.encode_ordinary(text)
        else:
            ids = []
            parts = text.split(EOS_TOKEN)
            for i, part in enumerate(parts):
                if part:
                    ids.extend(self.encode_ordinary(part))
                if i < len(parts) - 1:
                    ids.append(EOS_TOKEN_ID)
        if add_eos:
            ids.append(EOS_TOKEN_ID)
        return ids

    def encode_iter(self, docs: Iterable[str]) -> Iterable[list[int]]:
        for doc in docs:
            yield [*self.encode_ordinary(doc), EOS_TOKEN_ID]

    # ------------------------------------------------------------------ decoding
    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        return b"".join(self._token_bytes[i] for i in ids if i != EOS_TOKEN_ID)

    def decode(self, ids: Iterable[int]) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        payload = {
            "version": 1,
            "type": "byte_bpe",
            "eos_token": self.eos_token,
            "eos_token_id": self.eos_token_id,
            "vocab_size": self.vocab_size,
            "merges": [[a, b] for a, b in self.merges],
        }
        Path(path).write_text(json.dumps(payload, indent=1), encoding="utf-8")

    @classmethod
    def from_file(cls, path: str | Path) -> ByteBPETokenizer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("type") != "byte_bpe":
            raise ValueError(f"{path} is not a ForgeLM byte_bpe tokenizer")
        return cls([(int(a), int(b)) for a, b in payload["merges"]])


def train_bpe(
    text: str,
    vocab_size: int,
    *,
    min_frequency: int = 2,
    verbose: bool = False,
) -> ByteBPETokenizer:
    """Learn a byte-level BPE vocabulary from ``text``.

    Args:
        text: training corpus (a few MB is plenty to learn merges).
        vocab_size: target vocabulary size, including 256 byte tokens, the EOS
            token and all merges. Training may stop early if no pair reaches
            ``min_frequency``.
    """

    num_merges = vocab_size - FIRST_MERGE_ID
    if num_merges < 0:
        raise ValueError(f"vocab_size must be >= {FIRST_MERGE_ID}")

    # 1. Pre-tokenize and count unique chunks.
    chunk_counts: Counter[str] = Counter(_pretokenize(text))
    word_counts: dict[tuple[int, ...], int] = {}
    for chunk, freq in chunk_counts.items():
        ids = tuple(chunk.encode("utf-8"))
        word_counts[ids] = word_counts.get(ids, 0) + freq

    # 2. Initial pair statistics and inverted index (pair -> words containing it).
    pair_counts: Counter[tuple[int, int]] = Counter()
    pair_words: dict[tuple[int, int], set[tuple[int, ...]]] = {}
    for word, freq in word_counts.items():
        for pair in pairwise(word):
            pair_counts[pair] += freq
            pair_words.setdefault(pair, set()).add(word)

    merges: list[tuple[int, int]] = []
    for merge_idx in range(num_merges):
        if not pair_counts:
            break
        # Deterministic argmax: highest count, lexicographically smallest pair on ties.
        best_pair, best_count = min(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if best_count < min_frequency:
            break
        new_id = FIRST_MERGE_ID + merge_idx
        merges.append(best_pair)

        affected = list(pair_words.get(best_pair, ()))
        for word in affected:
            freq = word_counts.pop(word, 0)
            if freq == 0:
                continue
            # Remove old pair statistics for this word.
            for pair in pairwise(word):
                pair_counts[pair] -= freq
                if pair_counts[pair] <= 0:
                    del pair_counts[pair]
                words = pair_words.get(pair)
                if words is not None:
                    words.discard(word)
                    if not words:
                        del pair_words[pair]
            new_word = _merge_pair(word, best_pair, new_id)
            word_counts[new_word] = word_counts.get(new_word, 0) + freq
            for pair in pairwise(new_word):
                pair_counts[pair] += freq
                pair_words.setdefault(pair, set()).add(new_word)

        pair_counts.pop(best_pair, None)
        pair_words.pop(best_pair, None)
        if verbose and (merge_idx + 1) % 500 == 0:
            print(f"  merge {merge_idx + 1}/{num_merges}: {best_pair} -> {new_id} (count={best_count})")

    return ByteBPETokenizer(merges)


def tokenize_file(
    tokenizer: ByteBPETokenizer,
    text: str,
    out: TextIO | None = None,
) -> list[int]:
    """Convenience helper used by tests and notebooks."""

    ids = tokenizer.encode_ordinary(text)
    if out is not None:
        out.write(tokenizer.decode(ids))
    return ids
