"""Held-out evaluation of a LoRA SFT run: base model vs adapted model.

Reproduces the exact evaluation protocol used during SFT (same seed, same shuffle,
same 8 × batch-4 eval batches = 32 examples from Dolly-15k) so the base-model
loss and the adapter loss are directly comparable. Also reports the correlation
between this number and the trainer's ``best_eval_loss`` as a sanity check.

    python benchmarks/eval_sft.py --config configs/sft_smollm2_lora.yaml \
        --adapter runs/sft_smollm2_lora/best_adapter \
        --out benchmarks/results/sft_eval.json --md benchmarks/results/sft_eval.md
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

os.environ.setdefault("USE_HUB_KERNELS", "NO")


def _load_model(model_id: str, device: torch.device, precision: str) -> Any:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_id, attn_implementation="sdpa", use_kernels=False).to(
        device
    )
    model.config.use_cache = False
    return model


def _eval_loss(
    model: Any,
    eval_set: list[dict[str, list[int]]],
    tokenizer: Any,
    config: Any,
    device: torch.device,
    autocast_dtype: Any,
) -> float:
    from forgelm.sft.train_sft import collate_batch

    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for i in range(config.eval_batches):
            batch_items = eval_set[i * config.batch_size : (i + 1) * config.batch_size]
            if not batch_items:
                break
            batch = collate_batch(batch_items, int(tokenizer.pad_token_id))
            batch = {k: v.to(device) for k, v in batch.items()}
            ctx = (
                torch.autocast(device_type="cuda", dtype=autocast_dtype)
                if autocast_dtype is not None
                else contextlib.nullcontext()
            )
            with ctx:
                logits = model(**batch).logits
                loss = torch.nn.functional.cross_entropy(
                    logits[:, :-1, :].float().reshape(-1, logits.size(-1)),
                    batch["labels"][:, 1:].reshape(-1),
                    ignore_index=-100,
                )
            losses.append(float(loss.item()))
    return sum(losses) / max(1, len(losses))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/sft_smollm2_lora.yaml")
    parser.add_argument("--adapter", default="runs/sft_smollm2_lora/best_adapter")
    parser.add_argument("--out", default="benchmarks/results/sft_eval.json")
    parser.add_argument("--md", default="benchmarks/results/sft_eval.md")
    args = parser.parse_args(argv)

    from peft import PeftModel
    from transformers import AutoTokenizer

    from forgelm.sft.train_sft import SFTConfig, load_examples, resolve_device_dtype

    config = SFTConfig.from_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision, autocast_dtype, _ = resolve_device_dtype("fp32", device)  # fp32 eval for both models
    tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    _, eval_set = load_examples(config, tokenizer)

    base = _load_model(config.model_name_or_path, device, precision)
    base_loss = _eval_loss(base, eval_set, tokenizer, config, device, autocast_dtype)

    adapted = PeftModel.from_pretrained(base, args.adapter)
    adapted.eval()
    adapted_loss = _eval_loss(adapted, eval_set, tokenizer, config, device, autocast_dtype)

    n_eval_examples = min(len(eval_set), config.eval_batches * config.batch_size)
    payload: dict[str, Any] = {
        "created_at": datetime.now(UTC).isoformat(),
        "model": config.model_name_or_path,
        "dataset": config.dataset_name,
        "adapter": args.adapter,
        "eval_examples": n_eval_examples,
        "eval_protocol": f"{config.eval_batches} batches x batch_size {config.batch_size}, fp32, response-only cross-entropy",
        "base_eval_loss": round(base_loss, 4),
        "base_eval_perplexity": round(math.exp(min(base_loss, 20.0)), 3),
        "adapted_eval_loss": round(adapted_loss, 4),
        "adapted_eval_perplexity": round(math.exp(min(adapted_loss, 20.0)), 3),
        "delta_loss": round(adapted_loss - base_loss, 4),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    summary_path = Path(config.output_dir) / "summary.json"
    if summary_path.is_file():
        payload["trainer_reported_best_eval_loss"] = json.loads(summary_path.read_text(encoding="utf-8")).get(
            "best_eval_loss"
        )

    out_json = Path(args.out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md = [
        "# LoRA SFT held-out evaluation",
        "",
        f"- Model: `{payload['model']}` | dataset: `{payload['dataset']}` | adapter: `{payload['adapter']}`",
        f"- Protocol: {payload['eval_protocol']} ({payload['eval_examples']} examples)",
        "",
        "| model | eval loss | perplexity |",
        "|---|---:|---:|",
        f"| base (zero-shot) | {payload['base_eval_loss']:.4f} | {payload['base_eval_perplexity']:.2f} |",
        f"| + LoRA SFT adapter | {payload['adapted_eval_loss']:.4f} | {payload['adapted_eval_perplexity']:.2f} |",
        "",
        f"Δ loss = {payload['delta_loss']:+.4f} (negative is better).",
        "",
    ]
    if "trainer_reported_best_eval_loss" in payload:
        md.append(
            f"Trainer-reported best eval loss (bf16 autocast): {payload['trainer_reported_best_eval_loss']:.4f}"
        )
        md.append("")
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
