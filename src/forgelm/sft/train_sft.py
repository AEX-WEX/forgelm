"""LoRA supervised fine-tuning (SFT) for Hugging Face causal LMs.

Why this lives next to the from-scratch trainer: the screening role asks for
"fine-tuning and evaluation of LLMs" *and* deep PyTorch/Megatron skills. ForgeLM
therefore ships two complementary stacks:

* ``forgelm.train``  - from-scratch GPT training with TP / PP / DP written in
  raw PyTorch (what Megatron-LM does under the hood).
* ``forgelm.sft``    - practical LoRA fine-tuning of an existing open model
  (SmolLM2-135M-Instruct by default) with the Hugging Face + PEFT ecosystem.

The SFT loop is written out explicitly (no ``Trainer``) so every detail is
visible: response-only loss masking, gradient accumulation, cosine LR with
warm-up, bf16/fp16 mixed precision, gradient clipping, held-out evaluation,
best-adapter selection and before/after generations.

Usage::

    forgelm-sft --config configs/sft_smollm2_lora.yaml
    forgelm-sft --model HuggingFaceTB/SmolLM2-135M-Instruct --max-steps 80
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml

from forgelm.config import cosine_lr
from forgelm.utils import get_logger, set_seed

log = get_logger("forgelm.sft")

DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


@dataclass
class SFTConfig:
    """Hyper-parameters for :func:`run_sft`."""

    model_name_or_path: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    dataset_name: str = "databricks/databricks-dolly-15k"
    dataset_split: str = "train"
    output_dir: str = "runs/sft_smollm2_lora"
    max_steps: int = 120
    batch_size: int = 4
    grad_accum_steps: int = 4
    max_seq_len: int = 512
    lr: float = 2e-4
    min_lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_steps: int = 10
    grad_clip: float = 1.0
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(default_factory=lambda: list(DEFAULT_TARGET_MODULES))
    prompt_style: str = "chat"  # "chat" (apply_chat_template) or "alpaca"
    eval_size: int = 100
    eval_interval: int = 40
    eval_batches: int = 8
    max_train_examples: int | None = None
    seed: int = 42
    precision: str = "auto"  # auto | bf16 | fp16 | fp32
    gradient_checkpointing: bool = False
    merge_adapter: bool = True
    max_new_tokens: int = 96
    log_interval: int = 10

    @classmethod
    def from_yaml(cls, path: str | Path) -> SFTConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"SFT config {path} must be a YAML mapping")
        known = {f.name for f in cls.__dataclass_fields__.values()}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"Unknown SFT config keys: {unknown}")
        return cls(**raw)


# --------------------------------------------------------------------------- data
def _user_text(example: dict[str, Any]) -> str:
    instruction = str(example.get("instruction", "")).strip()
    context = str(example.get("context", "") or "").strip()
    if context:
        return f"{instruction}\n\n{context}"
    return instruction


def build_prompt(example: dict[str, Any], tokenizer: Any, prompt_style: str) -> str:
    """Render the prompt (everything before the assistant's response)."""

    user = _user_text(example)
    if prompt_style == "chat":
        messages = [{"role": "user", "content": user}]
        if getattr(tokenizer, "chat_template", None):
            return str(tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False))
        return f"<|user|>\n{user}\n<|assistant|>\n"
    if prompt_style == "alpaca":
        return f"### Instruction:\n{user}\n\n### Response:\n"
    raise ValueError(f"Unknown prompt_style: {prompt_style!r}")


def encode_example(
    example: dict[str, Any],
    tokenizer: Any,
    *,
    prompt_style: str,
    max_seq_len: int,
) -> dict[str, list[int]] | None:
    """Tokenize one example into ``input_ids`` and response-only ``labels``.

    Prompt tokens are masked to ``-100`` so the loss is computed only on the
    assistant's response (plus the end-of-turn token). Long prompts are
    truncated from the left so the response is never cut; examples whose
    response alone exceeds the context budget are skipped.
    """

    response = str(example.get("response", "")).strip()
    if not response:
        return None
    prompt_text = build_prompt(example, tokenizer, prompt_style)
    eos = tokenizer.eos_token or ""

    # Tokenize prompt and full conversation separately; with ChatML templates the
    # prompt is an exact prefix of the full sequence (boundaries fall on special
    # tokens). If a custom model's tokenizer breaks that invariant, fall back to
    # re-tokenizing the prompt prefix (labels are still response-only).
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    full_text = prompt_text + response + eos
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)

    budget = max_seq_len
    if len(full_ids) > budget:
        # Keep the response; truncate the prompt from the left.
        keep = budget - (len(full_ids) - len(prompt_ids))
        if keep <= 0:
            return None
        prompt_text = tokenizer.decode(prompt_ids[-keep:])
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        full_ids = tokenizer.encode(prompt_text + response + eos, add_special_tokens=False)
        if len(full_ids) > budget:
            full_ids = full_ids[:budget]
    if len(prompt_ids) >= len(full_ids):
        return None
    # Response-only labels: mask the prompt; a prefix mismatch can only happen
    # with exotic tokenizers, in which case we mask up to the common prefix.
    common = 0
    for a, b in zip(prompt_ids, full_ids, strict=False):
        if a != b:
            break
        common += 1
    labels = [-100] * min(common, len(prompt_ids)) + full_ids[min(common, len(prompt_ids)) :]
    return {"input_ids": full_ids, "labels": labels}


def collate_batch(batch: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, torch.Tensor]:
    """Right-pad a batch; padding positions get ``-100`` labels."""

    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids, labels, attention_mask = [], [], []
    for item in batch:
        ids = item["input_ids"]
        lab = item["labels"]
        pad = max_len - len(ids)
        input_ids.append(ids + [pad_token_id] * pad)
        labels.append(lab + [-100] * pad)
        attention_mask.append([1] * len(ids) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
    }


def load_examples(
    config: SFTConfig, tokenizer: Any
) -> tuple[list[dict[str, list[int]]], list[dict[str, list[int]]]]:
    """Download / load the dataset and split into (train, eval) encoded examples."""

    from datasets import load_dataset

    path = Path(config.dataset_name)
    if path.suffix in (".json", ".jsonl"):
        raw = load_dataset("json", data_files=str(path), split="train")
    elif config.dataset_split == "train":
        raw = load_dataset(config.dataset_name, split="train")
    else:
        raw = load_dataset(config.dataset_name, split=config.dataset_split)

    if config.max_train_examples is not None:
        # Keep a contiguous slice for the eval set at the end before truncation.
        raw = raw.select(range(min(len(raw), config.max_train_examples + config.eval_size)))

    encoded: list[dict[str, list[int]]] = []
    skipped = 0
    for example in raw:
        item = encode_example(
            example, tokenizer, prompt_style=config.prompt_style, max_seq_len=config.max_seq_len
        )
        if item is None:
            skipped += 1
            continue
        encoded.append(item)

    rng = random.Random(config.seed)
    rng.shuffle(encoded)
    n_eval = min(config.eval_size, max(1, len(encoded) // 10))
    eval_set = encoded[:n_eval]
    train_set = encoded[n_eval:]
    log.info(
        "Dataset %s: %d train / %d eval examples (%d skipped as too long)",
        config.dataset_name,
        len(train_set),
        len(eval_set),
        skipped,
    )
    return train_set, eval_set


# --------------------------------------------------------------------------- model / precision
def resolve_device_dtype(precision: str, device: torch.device) -> tuple[str, torch.dtype | None, bool]:
    """Return ``(precision, autocast_dtype, use_grad_scaler)``."""

    if precision == "auto":
        if device.type == "cuda":
            precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        else:
            precision = "fp32"
    if precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        log.warning("bf16 is not supported on %s; falling back to fp16", torch.cuda.get_device_name(device))
        precision = "fp16"
    if precision == "bf16":
        return precision, (torch.bfloat16 if device.type == "cuda" else None), False
    if precision == "fp16":
        return precision, (torch.float16 if device.type == "cuda" else None), device.type == "cuda"
    return "fp32", None, False


def _sample_answers(
    prompts: list[str],
    tokenizer: Any,
    model: Any,
    *,
    max_new_tokens: int,
) -> list[dict[str, str]]:
    """Greedy generations for fixed prompts (used for before/after comparisons)."""

    device = next(model.parameters()).device
    previous_use_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    out: list[dict[str, str]] = []
    try:
        for prompt in prompts:
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            new_tokens = generated[0, inputs["input_ids"].shape[1] :]
            out.append(
                {
                    "prompt": prompt,
                    "completion": tokenizer.decode(new_tokens, skip_special_tokens=True).strip(),
                }
            )
    finally:
        model.config.use_cache = previous_use_cache
    return out


def run_sft(config: SFTConfig) -> dict[str, Any]:
    """Fine-tune ``config.model_name_or_path`` with LoRA and return a summary dict."""

    # transformers >= 5 auto-downloads optional Hub "kernels" (Triton/CUDA
    # extensions) for supported layers. On Windows/Triton-less installs the
    # Liger kernel import fails hard; disable Hub kernels and use the plain
    # eager/SDPA PyTorch implementations instead.
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision, autocast_dtype, use_scaler = resolve_device_dtype(config.precision, device)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sft_config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")

    log.info("SFT | model=%s | device=%s | precision=%s", config.model_name_or_path, device, precision)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    train_set, eval_set = load_examples(config, tokenizer)
    if not train_set:
        raise RuntimeError("No training examples available after preprocessing")

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name_or_path, attn_implementation="sdpa", use_kernels=False
    ).to(device)
    model.config.use_cache = False
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.eval()

    # Before/after prompts: fixed questions, greedy decoding for reproducibility.
    sample_prompts_raw = [
        {
            "instruction": "Give me two tips for staying focused while studying.",
            "context": "",
            "response": "",
        },
        {
            "instruction": "Explain what a transformer model is in one sentence.",
            "context": "",
            "response": "",
        },
        {
            "instruction": "Turn the sentence into a polite request: Send me the report.",
            "context": "",
            "response": "",
        },
    ]
    prompts = [build_prompt(ex, tokenizer, config.prompt_style) for ex in sample_prompts_raw]
    log.info("Generating base-model samples...")
    base_samples = _sample_answers(prompts, tokenizer, model, max_new_tokens=config.max_new_tokens)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.lora_target_modules),
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    trainable = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in trainable)
    log.info(
        "LoRA r=%d alpha=%d | trainable %s / %s params (%.2f%%)",
        config.lora_r,
        config.lora_alpha,
        f"{trainable_params:,}",
        f"{total_params:,}",
        100.0 * trainable_params / total_params,
    )

    optimizer = torch.optim.AdamW(trainable, lr=config.lr, weight_decay=config.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    def autocast_ctx() -> Any:
        if autocast_dtype is not None:
            return torch.autocast(device_type="cuda", dtype=autocast_dtype)
        import contextlib

        return contextlib.nullcontext()

    def batch_loss(batch: dict[str, torch.Tensor]) -> torch.Tensor:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        logits = model(**batch).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = batch["labels"][:, 1:]
        return torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1),
            ignore_index=-100,
        )

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        losses: list[float] = []
        for i in range(min(config.eval_batches, math.ceil(len(eval_set) / config.batch_size))):
            batch = collate_batch(eval_set[i * config.batch_size : (i + 1) * config.batch_size], pad_id)
            with autocast_ctx():
                losses.append(float(batch_loss(batch).item()))
        model.train()
        return sum(losses) / max(1, len(losses))

    rng = random.Random(config.seed)
    order: list[int] = []
    cursor = 0
    metrics_path = out_dir / "metrics.jsonl"
    best_eval = float("inf")
    best_dir = out_dir / "best_adapter"
    trainable_tokens = 0
    started = time.perf_counter()
    last_log_time = started
    log_losses: list[float] = []

    model.train()
    for step in range(1, config.max_steps + 1):
        lr = cosine_lr(
            step - 1,
            lr=config.lr,
            min_lr=config.min_lr,
            warmup_steps=config.warmup_steps,
            max_steps=config.max_steps,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(config.grad_accum_steps):
            batch_items = []
            for _b in range(config.batch_size):
                if cursor >= len(order):
                    order = list(range(len(train_set)))
                    rng.shuffle(order)
                    cursor = 0
                batch_items.append(train_set[order[cursor]])
                cursor += 1
            batch = collate_batch(batch_items, pad_id)
            trainable_tokens += int((batch["labels"][:, 1:] != -100).sum().item())
            with autocast_ctx():
                loss = batch_loss(batch) / config.grad_accum_steps
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += float(loss.detach().item())
        if use_scaler:
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, config.grad_clip).item())
        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        log_losses.append(step_loss)

        if step == 1 or step % config.log_interval == 0 or step == config.max_steps:
            now = time.perf_counter()
            elapsed_total = now - started
            record: dict[str, Any] = {
                "step": step,
                "train/loss": step_loss,
                "train/lr": lr,
                "train/grad_norm": grad_norm,
                "perf/elapsed_s": elapsed_total,
                "perf/step_time_ms": 1000.0 * (now - last_log_time) / max(1, min(step, config.log_interval)),
                "tokens_seen": trainable_tokens,
            }
            if device.type == "cuda":
                record["perf/peak_mem_gb"] = torch.cuda.max_memory_allocated(device) / 2**30
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
            last_log_time = now
            log.info(
                "step %d/%d | loss %.4f | lr %.2e | gnorm %.2f | %.2fs elapsed | %s tokens",
                step,
                config.max_steps,
                step_loss,
                lr,
                grad_norm,
                elapsed_total,
                f"{trainable_tokens:,}",
            )

        if step % config.eval_interval == 0 or step == config.max_steps:
            eval_loss = evaluate()
            ppl = math.exp(min(eval_loss, 20.0))
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": step, "eval/loss": eval_loss, "eval/perplexity": ppl}) + "\n")
            log.info("eval @ step %d | loss %.4f | perplexity %.2f", step, eval_loss, ppl)
            if eval_loss < best_eval:
                best_eval = eval_loss
                model.save_pretrained(str(best_dir))
                log.info("New best adapter saved to %s", best_dir)

    train_seconds = time.perf_counter() - started
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Final generations with the adapted model.
    model.eval()
    adapted_samples = _sample_answers(prompts, tokenizer, model, max_new_tokens=config.max_new_tokens)
    sample_lines = []
    for base, adapted in zip(base_samples, adapted_samples, strict=False):
        sample_lines.append(
            f"PROMPT:\n{base['prompt']}\n--- BASE ---\n{base['completion']}\n--- LoRA-SFT ---\n{adapted['completion']}\n"
        )
    (out_dir / "samples.txt").write_text("\n".join(sample_lines), encoding="utf-8")

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(adapter_dir)
    merged_dir: str | None = None
    if config.merge_adapter:
        merged_path = out_dir / "merged"
        merged: Any = model.merge_and_unload()
        merged.save_pretrained(str(merged_path))
        tokenizer.save_pretrained(merged_path)
        merged_dir = str(merged_path)
        log.info("Merged model saved to %s", merged_path)

    final_loss = sum(log_losses[-10:]) / max(1, len(log_losses[-10:]))
    summary: dict[str, Any] = {
        "model": config.model_name_or_path,
        "dataset": config.dataset_name,
        "device": str(device),
        "precision": precision,
        "max_steps": config.max_steps,
        "batch_size": config.batch_size,
        "grad_accum_steps": config.grad_accum_steps,
        "effective_batch_size": config.batch_size * config.grad_accum_steps,
        "max_seq_len": config.max_seq_len,
        "lora_r": config.lora_r,
        "lora_alpha": config.lora_alpha,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_percent": 100.0 * trainable_params / total_params,
        "trainable_tokens": trainable_tokens,
        "train_seconds": train_seconds,
        "final_train_loss": final_loss,
        "best_eval_loss": best_eval,
        "best_eval_perplexity": math.exp(min(best_eval, 20.0)),
        "peak_mem_gb": (torch.cuda.max_memory_allocated(device) / 2**30) if device.type == "cuda" else None,
        "adapter_dir": str(adapter_dir),
        "merged_dir": merged_dir,
        "samples": {"base": base_samples, "adapted": adapted_samples},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info(
        "SFT complete | best eval loss %.4f | %.1fs | adapter=%s",
        best_eval,
        train_seconds,
        adapter_dir,
    )
    return summary


# --------------------------------------------------------------------------- CLI
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="forgelm-sft", description="LoRA supervised fine-tuning")
    parser.add_argument("--config", default=None, help="YAML file with SFTConfig keys")
    parser.add_argument("--model", default=None, help="HF model id or local path")
    parser.add_argument("--dataset", default=None, help="HF dataset id or local .json/.jsonl")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--gradient-checkpointing", action="store_true", default=None)
    parser.add_argument("--no-merge", action="store_true", help="Skip writing the merged fp32 weights")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    config = SFTConfig.from_yaml(args.config) if args.config else SFTConfig()
    overrides = {
        "model_name_or_path": args.model,
        "dataset_name": args.dataset,
        "output_dir": args.output_dir,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "max_seq_len": args.max_seq_len,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "precision": args.precision,
        "eval_interval": args.eval_interval,
        "max_train_examples": args.max_train_examples,
        "max_new_tokens": args.max_new_tokens,
        "log_interval": args.log_interval,
        "gradient_checkpointing": args.gradient_checkpointing,
    }
    for key, value in overrides.items():
        if value is not None:
            setattr(config, key, value)
    if args.no_merge:
        config.merge_adapter = False
    run_sft(config)


if __name__ == "__main__":
    main()
