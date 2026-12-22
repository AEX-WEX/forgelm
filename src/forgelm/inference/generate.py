"""Text generation with KV caching for exported ForgeLM checkpoints."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

import torch
import torch.nn.functional as F

from forgelm.config import ModelConfig
from forgelm.data.tokenizer import ByteBPETokenizer
from forgelm.models.layers import allocate_kv_cache
from forgelm.models.transformer import GPTModel
from forgelm.training.checkpoint import CONFIG_FILE, MODEL_FILE, TOKENIZER_FILE


def load_inference_model(
    model_dir: str | Path,
    *,
    device: str = "auto",
) -> tuple[GPTModel, ModelConfig, ByteBPETokenizer | None]:
    """Load an exported model directory (``model.pt`` + ``config.json`` [+ ``tokenizer.json``])."""

    model_dir = Path(model_dir)
    config_path = model_dir / CONFIG_FILE
    if not config_path.is_file():
        raise FileNotFoundError(f"config.json not found in {model_dir}")
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    model_dict = payload["model"] if "model" in payload and isinstance(payload["model"], dict) else payload
    model_cfg = ModelConfig.model_validate(model_dict)

    model_path = model_dir / MODEL_FILE
    if not model_path.is_file():
        raise FileNotFoundError(f"model.pt not found in {model_dir}")
    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

    model = GPTModel(model_cfg)
    model.load_state_dict(state, strict=True)
    model.eval()
    model.requires_grad_(False)

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(torch.device(device))

    tokenizer = None
    tok_path = model_dir / TOKENIZER_FILE
    if tok_path.is_file():
        tokenizer = ByteBPETokenizer.from_file(tok_path)
    return model, model_cfg, tokenizer


def sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample one token per row from ``logits`` of shape ``[B, V]``.

    ``temperature == 0`` selects the argmax. ``top_k`` is disabled when ``None``
    or ``<= 0``; ``top_p`` (nucleus) is disabled when ``None`` or ``>= 1``.
    """

    logits = logits.float()
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature

    if top_k is not None and top_k > 0:
        k = min(int(top_k), logits.shape[-1])
        kth = torch.topk(logits, k, dim=-1).values[:, -1].unsqueeze(-1)
        logits = torch.where(logits < kth, torch.full_like(logits, float("-inf")), logits)

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = probs.cumsum(dim=-1)
        # Keep tokens while the cumulative probability *before* them is below top_p.
        keep = (cum_probs - probs) <= top_p
        keep[..., 0] = True
        sorted_logits = sorted_logits.masked_fill(~keep, float("-inf"))
        filtered = torch.full_like(logits, float("-inf"))
        filtered.scatter_(-1, sorted_idx, sorted_logits)
        logits = filtered

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def generate(
    model: GPTModel,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int = 64,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_token_id: int | None = None,
    generator: torch.Generator | None = None,
    use_cache: bool = True,
) -> torch.Tensor:
    """Autoregressive generation returning ``[B, S + new_tokens]`` ids.

    With ``use_cache=True`` the prompt is prefilled once and each new token is
    decoded with a single forward step over a KV cache. With
    ``use_cache=False`` the full prefix is recomputed every step (useful for
    exact numerical verification against the cached path).
    """

    if input_ids.ndim != 2:
        raise ValueError("input_ids must have shape [batch, seq_len]")
    batch, prompt_len = input_ids.shape
    device = input_ids.device
    max_seq_len = model.config.max_seq_len
    if prompt_len < 1:
        raise ValueError("prompt must contain at least one token")
    if prompt_len + max_new_tokens > max_seq_len:
        raise ValueError(
            f"prompt ({prompt_len}) + max_new_tokens ({max_new_tokens}) exceeds max_seq_len ({max_seq_len})"
        )
    if max_new_tokens <= 0:
        return input_ids

    param_dtype = next(model.parameters()).dtype
    cache = None
    if use_cache:
        cache = allocate_kv_cache(
            model.layers,
            batch_size=batch,
            max_cache_len=prompt_len + max_new_tokens,
            device=device,
            dtype=param_dtype,
        )

    tokens = input_ids
    finished = torch.zeros(batch, dtype=torch.bool, device=device)
    if use_cache:
        assert cache is not None
        # Prefill the prompt once, then decode one token per step.
        out = model(input_ids, start_pos=0, kv_cache=cache, return_logits=False)
        assert out.logits is not None
        logits = out.logits[:, -1, :]
        position = prompt_len
        for step in range(max_new_tokens):
            next_token = sample_next_token(
                logits, temperature=temperature, top_k=top_k, top_p=top_p, generator=generator
            )
            tokens = torch.cat([tokens, next_token], dim=1)
            if eos_token_id is not None:
                finished |= next_token.squeeze(-1) == eos_token_id
                if bool(finished.all()):
                    break
            if step + 1 < max_new_tokens:
                out = model(next_token, start_pos=position, kv_cache=cache, return_logits=False)
                position += 1
                assert out.logits is not None
                logits = out.logits[:, -1, :]
    else:
        for _ in range(max_new_tokens):
            out = model(tokens, return_logits=False)
            assert out.logits is not None
            next_token = sample_next_token(
                out.logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p, generator=generator
            )
            tokens = torch.cat([tokens, next_token], dim=1)
            if eos_token_id is not None:
                finished |= next_token.squeeze(-1) == eos_token_id
                if bool(finished.all()):
                    break

    return tokens


@torch.no_grad()
def stream_generate(
    model: GPTModel,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int = 64,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_token_id: int | None = None,
    generator: torch.Generator | None = None,
) -> Iterator[int]:
    """Yield generated token ids one at a time for a single ``[1, S]`` prompt (KV cache)."""

    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("stream_generate expects input_ids of shape [1, seq_len]")
    prompt_len = input_ids.shape[1]
    max_seq_len = model.config.max_seq_len
    if prompt_len + max_new_tokens > max_seq_len:
        raise ValueError(
            f"prompt ({prompt_len}) + max_new_tokens ({max_new_tokens}) exceeds max_seq_len ({max_seq_len})"
        )
    if max_new_tokens <= 0:
        return

    param_dtype = next(model.parameters()).dtype
    device = input_ids.device
    cache = allocate_kv_cache(
        model.layers,
        batch_size=1,
        max_cache_len=prompt_len + max_new_tokens,
        device=device,
        dtype=param_dtype,
    )
    out = model(input_ids, start_pos=0, kv_cache=cache, return_logits=False)
    assert out.logits is not None
    position = prompt_len
    logits = out.logits[:, -1, :]

    for step in range(max_new_tokens):
        next_token = sample_next_token(
            logits, temperature=temperature, top_k=top_k, top_p=top_p, generator=generator
        )
        token_id = int(next_token.item())
        if eos_token_id is not None and token_id == eos_token_id:
            return
        yield token_id
        if step + 1 >= max_new_tokens:
            return
        out = model(next_token, start_pos=position, kv_cache=cache, return_logits=False)
        position += 1
        assert out.logits is not None
        logits = out.logits[:, -1, :]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate text with an exported ForgeLM model")
    parser.add_argument(
        "--model", required=True, help="Exported model directory (contains model.pt + config.json)"
    )
    parser.add_argument("--prompt", default="Once upon a time", help="Prompt text")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    model, model_cfg, tokenizer = load_inference_model(args.model, device=args.device)
    if tokenizer is None:
        raise SystemExit("No tokenizer.json found in the model directory")
    if model_cfg.vocab_size != tokenizer.vocab_size:
        raise SystemExit(
            f"Tokenizer vocab ({tokenizer.vocab_size}) does not match model vocab ({model_cfg.vocab_size})"
        )

    prompt_ids = tokenizer.encode(args.prompt, allow_special=True, add_eos=False)
    if not prompt_ids:
        prompt_ids = [tokenizer.eos_token_id]
    device = next(model.parameters()).device
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)

    for sample_idx in range(args.num_samples):
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        output = generate(
            model,
            input_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k if args.top_k > 0 else None,
            top_p=args.top_p if args.top_p < 1.0 else None,
            eos_token_id=tokenizer.eos_token_id,
            generator=generator,
        )
        text = tokenizer.decode(output[0].tolist())
        print(f"\n===== sample {sample_idx + 1} =====")
        print(text)


if __name__ == "__main__":
    main()
