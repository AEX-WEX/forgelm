from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from forgelm.data.dataset import PackedTokenDataset, eval_batch_indices, sample_batch_indices
from forgelm.data.tokenizer import ByteBPETokenizer, train_bpe


def test_bpe_roundtrip_and_special_tokens(tiny_tokenizer: tuple[ByteBPETokenizer, Path]) -> None:
    tokenizer, path = tiny_tokenizer
    assert tokenizer.vocab_size == 280
    assert tokenizer.eos_token_id == 256
    assert tokenizer.decode([256]) == ""

    samples = [
        "once upon a time there was a little girl",
        "The sun was warm and the flowers were bright!",
        "unseen words: zzz qqq 12345",
        "",
    ]
    for text in samples:
        ids = tokenizer.encode(text, allow_special=False)
        assert all(token < tokenizer.vocab_size for token in ids)
        assert tokenizer.decode(ids) == text

    loaded = ByteBPETokenizer.from_file(path)
    assert loaded.vocab_size == tokenizer.vocab_size
    text = "the flowers were bright"
    assert loaded.encode(text) == tokenizer.encode(text)
    # The trained merges actually compress repeated text.
    assert len(tokenizer.encode("the flowers")) < len(b"the flowers")


def test_bpe_special_token_handling(tiny_tokenizer: tuple[ByteBPETokenizer, Path]) -> None:
    tokenizer, _ = tiny_tokenizer
    text = "hello<|endoftext|>world"
    assert tokenizer.encode(text, allow_special=True) == [
        *tokenizer.encode("hello"),
        256,
        *tokenizer.encode("world"),
    ]
    # With allow_special=False the literal characters are encoded as ordinary bytes.
    ordinary = tokenizer.encode(text, allow_special=False)
    assert 256 not in ordinary
    assert tokenizer.decode(ordinary) == text
    # Other <|...|> strings are ordinary text, never special tokens.
    assert 256 not in tokenizer.encode("<|not-a-token|>", allow_special=True)
    # add_eos appends the EOS id (and decode drops it).
    ids = tokenizer.encode("hello", add_eos=True)
    assert ids[-1] == 256 and tokenizer.decode(ids) == "hello"


def test_bpe_training_is_deterministic() -> None:
    text = "banana bandana ananas banana" * 5
    a = train_bpe(text, vocab_size=262)
    b = train_bpe(text, vocab_size=262)
    assert a.merges == b.merges
    assert a.vocab_size == 262
    assert a.encode("banana bandana") == b.encode("banana bandana")


def test_bpe_validation() -> None:
    with pytest.raises(ValueError):
        train_bpe("some text", vocab_size=100)  # below 257
    empty = train_bpe("", vocab_size=260)
    assert empty.merges == [] and empty.vocab_size == 257


def test_packed_dataset_shapes_and_shift(tmp_path: Path) -> None:
    tokens = np.arange(1, 51, dtype=np.uint16)
    path = tmp_path / "tokens.bin"
    tokens.tofile(path)
    ds = PackedTokenDataset(path, seq_len=8)
    assert len(ds) == (50 - 1) // 8
    x, y = ds.get_batch([0, 2])
    assert x.shape == (2, 8) and y.shape == (2, 8)
    assert x[0].tolist() == list(range(1, 9))
    assert y[0].tolist() == list(range(2, 10))
    assert x[1].tolist() == list(range(17, 25))
    assert y[1].tolist() == list(range(18, 26))


def test_packed_dataset_errors(tmp_path: Path) -> None:
    path = tmp_path / "tokens.bin"
    np.arange(10, dtype=np.uint16).tofile(path)
    with pytest.raises(ValueError):
        PackedTokenDataset(path, seq_len=16)
    ds = PackedTokenDataset(path, seq_len=4)
    with pytest.raises(IndexError):
        ds.get_batch([3])
    with pytest.raises(ValueError):
        ds.get_batch(np.zeros((2, 2), dtype=np.int64))


def test_sample_batch_indices_properties() -> None:
    length = 1000
    kwargs = dict(global_batch_size=16, micro_batch_size=4, grad_accum_steps=2, dp_size=2, seed=42)
    dp0 = sample_batch_indices(length, step=3, dp_rank=0, **kwargs)
    dp1 = sample_batch_indices(length, step=3, dp_rank=1, **kwargs)
    assert dp0.shape == (2, 4) and dp1.shape == (2, 4)
    # Disjoint rows across DP ranks: the global batch has no duplicates.
    combined = np.concatenate([dp0.ravel(), dp1.ravel()])
    assert len(set(combined.tolist())) == 16
    # Deterministic for the same (seed, step).
    assert np.array_equal(dp0, sample_batch_indices(length, step=3, dp_rank=0, **kwargs))
    # Different steps draw different batches.
    other = sample_batch_indices(length, step=4, dp_rank=0, **kwargs)
    assert not np.array_equal(dp0, other)
    # Small datasets fall back to sampling with replacement.
    small = sample_batch_indices(3, step=0, dp_rank=0, **kwargs)
    assert small.shape == (2, 4)
    assert small.min() >= 0 and small.max() < 3


def test_sample_batch_indices_validation() -> None:
    with pytest.raises(ValueError):
        sample_batch_indices(
            100, global_batch_size=10, micro_batch_size=4, grad_accum_steps=2, step=0, seed=0
        )
    with pytest.raises(ValueError):
        sample_batch_indices(
            100,
            global_batch_size=8,
            micro_batch_size=4,
            grad_accum_steps=1,
            step=0,
            seed=0,
            dp_rank=2,
            dp_size=2,
        )


def test_eval_batch_indices_cover_distinct_rows() -> None:
    a = eval_batch_indices(20, batch_size=4, batch_idx=0, dp_rank=0, dp_size=2)
    b = eval_batch_indices(20, batch_size=4, batch_idx=0, dp_rank=1, dp_size=2)
    assert a.tolist() == [0, 1, 2, 3]
    assert b.tolist() == [4, 5, 6, 7]
    # Wraps around the dataset at the end.
    assert eval_batch_indices(20, batch_size=4, batch_idx=2, dp_rank=1, dp_size=2).tolist() == [0, 1, 2, 3]
    assert eval_batch_indices(20, batch_size=4, batch_idx=3, dp_rank=1, dp_size=2).tolist() == [8, 9, 10, 11]
