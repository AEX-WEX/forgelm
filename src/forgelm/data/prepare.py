"""Prepare token shards for ForgeLM training.

Downloads a small public corpus, trains the byte-level BPE tokenizer, encodes
documents with ``<|endoftext|>`` separators and writes flat ``uint16``/``uint32``
token shards plus a ready-to-use ``tokenizer.json`` and ``meta.json``.

Usage::

    forgelm-prepare --dataset tinystories --out-dir data/tinystories --vocab-size 4096 --num-train-docs 20000
    forgelm-prepare --dataset tinyshakespeare --out-dir data/shakespeare --vocab-size 1024
    forgelm-prepare --dataset text --input-file my_corpus.txt --out-dir data/custom --vocab-size 2048
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
import urllib.request
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from forgelm.data.tokenizer import FIRST_MERGE_ID, ByteBPETokenizer, train_bpe
from forgelm.utils import get_logger

log = get_logger("forgelm.prepare")

SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
SUPPORTED_DATASETS = ("tinystories", "tinyshakespeare", "wikitext2", "text")


def _download(url: str, dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s -> %s", url, dest)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def _take(iterable: Iterable[Any], n: int) -> list[Any]:
    return list(itertools.islice(iterable, n)) if n >= 0 else list(iterable)


def load_raw_docs(
    dataset: str,
    *,
    num_train_docs: int = 20_000,
    num_val_docs: int = 500,
    input_file: str | None = None,
    raw_dir: Path | None = None,
) -> tuple[list[str], list[str]]:
    """Load ``(train_docs, val_docs)`` for a supported dataset."""

    dataset = dataset.lower()
    if dataset == "tinyshakespeare":
        assert raw_dir is not None
        path = _download(SHAKESPEARE_URL, raw_dir / "input.txt")
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        split = max(1, int(len(lines) * 0.9))
        return lines[:split], lines[split:]

    if dataset == "wikitext2":
        from datasets import load_dataset  # lazy: only needed for this dataset

        def _load(split: str) -> list[str]:
            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
            return [text for text in ds["text"] if text.strip()]

        return _load("train"), _load("validation")

    if dataset == "tinystories":
        from datasets import load_dataset

        def _stream(split: str, limit: int) -> list[str]:
            ds = load_dataset("roneneldan/TinyStories", split=split, streaming=True)
            return [str(row["text"]) for row in itertools.islice(ds, limit)]

        return _stream("train", num_train_docs), _stream("validation", num_val_docs)

    if dataset == "text":
        if not input_file:
            raise ValueError("--input-file is required for --dataset text")
        raw = Path(input_file).read_text(encoding="utf-8")
        cut = int(len(raw) * 0.95)
        train_text, val_text = raw[:cut], raw[cut:]
        return train_text.splitlines(), val_text.splitlines()

    raise ValueError(f"Unsupported dataset '{dataset}'. Choose from {SUPPORTED_DATASETS}")


def encode_docs(tokenizer: ByteBPETokenizer, docs: Iterable[str]) -> np.ndarray:
    """Encode documents with an EOS token after each document."""

    ids: list[int] = []
    extend = ids.extend
    eos = tokenizer.eos_token_id
    for doc in docs:
        extend(tokenizer.encode_ordinary(doc))
        ids.append(eos)
    dtype = np.uint16 if tokenizer.vocab_size <= np.iinfo(np.uint16).max else np.uint32
    return np.asarray(ids, dtype=dtype)


def prepare_dataset(
    *,
    dataset: str,
    out_dir: str | Path,
    vocab_size: int = 4096,
    num_train_docs: int = 20_000,
    num_val_docs: int = 500,
    tokenizer_sample_bytes: int = 4_000_000,
    min_frequency: int = 2,
    input_file: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the full preparation pipeline and return the metadata dict."""

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    train_docs, val_docs = load_raw_docs(
        dataset,
        num_train_docs=num_train_docs,
        num_val_docs=num_val_docs,
        input_file=input_file,
        raw_dir=out / "raw",
    )
    if not train_docs or not val_docs:
        raise RuntimeError("Dataset produced an empty train or validation split")
    log.info("Loaded %d train docs, %d val docs in %.1fs", len(train_docs), len(val_docs), time.time() - t0)

    # Train the tokenizer on a bounded sample of the training split.
    sample_parts: list[str] = []
    total = 0
    for doc in train_docs:
        sample_parts.append(doc)
        total += len(doc)
        if total >= tokenizer_sample_bytes:
            break
    sample_text = "\n".join(sample_parts)[:tokenizer_sample_bytes]
    log.info(
        "Training byte-level BPE tokenizer (target vocab=%d, sample=%.1f MB)",
        vocab_size,
        len(sample_text) / 1e6,
    )
    t1 = time.time()
    tokenizer = train_bpe(sample_text, vocab_size=vocab_size, min_frequency=min_frequency)
    log.info(
        "Tokenizer trained in %.1fs: vocab_size=%d (%d merges)",
        time.time() - t1,
        tokenizer.vocab_size,
        len(tokenizer.merges),
    )
    tokenizer_path = out / "tokenizer.json"
    tokenizer.save(tokenizer_path)

    t2 = time.time()
    train_ids = encode_docs(tokenizer, train_docs)
    val_ids = encode_docs(tokenizer, val_docs)
    if train_ids.dtype != val_ids.dtype:
        val_ids = val_ids.astype(train_ids.dtype)
    dtype = "uint16" if train_ids.dtype == np.uint16 else "uint32"
    # Round-trip sanity check on a short prefix.
    prefix = train_ids[: min(64, len(train_ids) - 1)]
    _ = tokenizer.decode(prefix.tolist())
    train_bin = out / "train.bin"
    val_bin = out / "val.bin"
    train_ids.tofile(train_bin)
    val_ids.tofile(val_bin)
    log.info(
        "Encoded %.2fM train tokens + %.2fM val tokens in %.1fs",
        len(train_ids) / 1e6,
        len(val_ids) / 1e6,
        time.time() - t2,
    )

    meta: dict[str, Any] = {
        "dataset": dataset,
        "created_at": datetime.now(UTC).isoformat(),
        "vocab_size": tokenizer.vocab_size,
        "eos_token_id": tokenizer.eos_token_id,
        "dtype": dtype,
        "num_train_docs": len(train_docs),
        "num_val_docs": len(val_docs),
        "num_train_tokens": len(train_ids),
        "num_val_tokens": len(val_ids),
        "tokenizer_path": str(tokenizer_path),
        "train_bin": str(train_bin),
        "val_bin": str(val_bin),
        "seed": seed,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("Wrote shards + metadata to %s (total %.1fs)", out, time.time() - t0)
    return meta


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare token shards for ForgeLM training")
    parser.add_argument("--dataset", choices=SUPPORTED_DATASETS, required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--num-train-docs", type=int, default=20_000)
    parser.add_argument("--num-val-docs", type=int, default=500)
    parser.add_argument("--tokenizer-sample-bytes", type=int, default=4_000_000)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--input-file", default=None, help="Text file for --dataset text")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.vocab_size < FIRST_MERGE_ID:
        raise SystemExit(f"--vocab-size must be >= {FIRST_MERGE_ID}")
    meta = prepare_dataset(
        dataset=args.dataset,
        out_dir=args.out_dir,
        vocab_size=args.vocab_size,
        num_train_docs=args.num_train_docs,
        num_val_docs=args.num_val_docs,
        tokenizer_sample_bytes=args.tokenizer_sample_bytes,
        min_frequency=args.min_frequency,
        input_file=args.input_file,
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
