from __future__ import annotations

import math

import pytest
import torch

from forgelm.models.layers import allocate_kv_cache
from forgelm.models.transformer import GPTModel, build_model, compute_stage_layer_bounds
from forgelm.parallel.mappings import ParallelGroups
from forgelm.utils import count_parameters


def test_analytic_parameter_count_matches_model() -> None:
    from forgelm.config import ModelConfig

    configs = [
        dict(
            vocab_size=4096, d_model=384, n_layers=6, n_heads=6, n_kv_heads=2, d_ff=1024, tie_embeddings=True
        ),
        dict(
            vocab_size=1024, d_model=512, n_layers=4, n_heads=8, n_kv_heads=4, d_ff=1408, tie_embeddings=False
        ),
        dict(
            vocab_size=257, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=None, tie_embeddings=False
        ),
    ]
    for raw in configs:
        cfg = ModelConfig(**raw)  # type: ignore[arg-type]
        model = GPTModel(cfg)
        assert count_parameters(model) == cfg.num_parameters()


def test_forward_output_shapes_and_loss(model_config) -> None:
    torch.manual_seed(0)
    model = GPTModel(model_config)
    ids = torch.randint(0, model_config.vocab_size, (2, 12))
    out = model(ids, labels=ids)
    assert out.logits is not None and out.logits.shape == (2, 12, model_config.vocab_size)
    assert out.loss is not None and out.loss.ndim == 0
    assert math.isfinite(float(out.loss.detach()))
    # return_logits=False still returns logits when labels are absent.
    out_no_labels = model(ids, return_logits=False)
    assert out_no_labels.logits is not None
    out_fast = model(ids, labels=ids, return_logits=False)
    assert out_fast.logits is None and out_fast.loss is not None
    torch.testing.assert_close(out_fast.loss, out.loss)


def test_labels_with_ignore_index(model_config) -> None:
    torch.manual_seed(0)
    model = GPTModel(model_config)
    ids = torch.randint(0, model_config.vocab_size, (2, 8))
    labels = ids.clone()
    labels[:, :4] = -100
    loss = model(ids, labels=labels).loss
    assert loss is not None and math.isfinite(float(loss))
    # Masking everything yields NaN cross-entropy (documented behaviour of F.cross_entropy).
    all_masked = torch.full_like(labels, -100)
    loss_nan = model(ids, labels=all_masked).loss
    assert loss_nan is not None and math.isnan(float(loss_nan))


def test_causal_mask_prevents_future_leakage(model_config) -> None:
    torch.manual_seed(0)
    model = GPTModel(model_config).eval()
    ids = torch.randint(0, model_config.vocab_size, (1, 10))
    modified = ids.clone()
    modified[0, 6:] = (modified[0, 6:] + 3) % model_config.vocab_size
    with torch.no_grad():
        a = model(ids).logits
        b = model(modified).logits
    # Positions <= 5 cannot attend to tokens >= 6.
    torch.testing.assert_close(a[:, :6], b[:, :6], atol=1e-6, rtol=0.0)
    assert not torch.allclose(a[:, 6:], b[:, 6:])


def test_tie_embeddings_shares_weight() -> None:
    from forgelm.config import ModelConfig

    cfg = ModelConfig(
        vocab_size=128, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64, tie_embeddings=True
    )
    model = GPTModel(cfg)
    assert model.output_layer is not None and model.embedding is not None
    assert model.output_layer.weight is model.embedding.weight
    assert model.num_parameters() == cfg.num_parameters()

    cfg_untied = ModelConfig(
        vocab_size=128, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64, tie_embeddings=False
    )
    untied = GPTModel(cfg_untied)
    assert untied.output_layer is not None and untied.embedding is not None
    assert untied.output_layer.weight is not untied.embedding.weight
    assert untied.num_parameters() == cfg_untied.num_parameters()


def test_stage_layer_bounds() -> None:
    assert compute_stage_layer_bounds(6, 1, 0) == (0, 6)
    assert compute_stage_layer_bounds(6, 2, 0) == (0, 3)
    assert compute_stage_layer_bounds(6, 2, 1) == (3, 6)
    assert [compute_stage_layer_bounds(7, 3, r) for r in range(3)] == [(0, 3), (3, 5), (5, 7)]
    with pytest.raises(ValueError):
        compute_stage_layer_bounds(2, 4, 0)


def test_stage_state_dict_uses_global_layer_indices() -> None:
    from conftest import make_model_config

    cfg = make_model_config(tie_embeddings=False)
    groups = ParallelGroups(pp_size=2, pp_rank=1, global_rank=1, world_size=2)
    stage1 = build_model(cfg, groups)
    keys = set(stage1.state_dict().keys())
    assert "layers.1.input_layernorm.weight" in keys
    assert "layers.0.input_layernorm.weight" not in keys
    assert "embedding.weight" not in keys
    assert "output_layer.weight" in keys
    with pytest.raises(RuntimeError):
        stage1(torch.zeros(1, 4, dtype=torch.long))


def test_kv_cache_matches_full_forward(model_config) -> None:
    torch.manual_seed(0)
    model = GPTModel(model_config).eval()
    ids = torch.randint(0, model_config.vocab_size, (2, 9))
    cache = allocate_kv_cache(model.layers, 2, 20, device="cpu", dtype=torch.float32)
    with torch.no_grad():
        full = model(ids).logits
        prefill = model(ids[:, :5], start_pos=0, kv_cache=cache).logits
        step = model(ids[:, 5:6], start_pos=5, kv_cache=cache).logits
        rest = model(ids[:, 6:], start_pos=6, kv_cache=cache).logits
    torch.testing.assert_close(prefill, full[:, :5], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(step, full[:, 5:6], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(rest, full[:, 6:], atol=1e-5, rtol=1e-5)


def test_kv_cache_overflow_is_reported(model_config) -> None:
    model = GPTModel(model_config).eval()
    cache = allocate_kv_cache(model.layers, 1, 4, device="cpu", dtype=torch.float32)
    with pytest.raises(ValueError, match="overflow"), torch.no_grad():
        model(torch.zeros(1, 6, dtype=torch.long), kv_cache=cache)


def test_gradient_checkpointing_matches_plain() -> None:
    from forgelm.config import ModelConfig

    torch.manual_seed(0)
    base = dict(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=16)
    plain = GPTModel(ModelConfig(**base))
    ckpt = GPTModel(ModelConfig(**base, use_gradient_checkpointing=True))
    ckpt.load_state_dict(plain.state_dict())
    ids = torch.randint(0, 64, (2, 16))
    labels = torch.randint(0, 64, (2, 16))
    loss_a = plain(ids, labels=labels).loss
    loss_b = ckpt(ids, labels=labels).loss
    assert loss_a is not None and loss_b is not None
    loss_a.backward()
    loss_b.backward()
    torch.testing.assert_close(loss_a, loss_b)
    for (name_a, p_a), (name_b, p_b) in zip(plain.named_parameters(), ckpt.named_parameters(), strict=True):
        assert name_a == name_b
        assert p_a.grad is not None and p_b.grad is not None
        torch.testing.assert_close(p_a.grad, p_b.grad, atol=1e-5, rtol=1e-5)


def test_dropout_changes_training_but_not_eval() -> None:
    from forgelm.config import ModelConfig

    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=16, dropout=0.5
    )
    model = GPTModel(cfg)
    ids = torch.randint(0, 64, (2, 8))
    model.eval()
    with torch.no_grad():
        a = model(ids).logits
        b = model(ids).logits
    torch.testing.assert_close(a, b)
    model.train()
    torch.manual_seed(1)
    c = model(ids).logits
    torch.manual_seed(2)
    d = model(ids).logits
    assert not torch.allclose(c, d)
