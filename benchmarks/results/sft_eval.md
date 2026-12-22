# LoRA SFT held-out evaluation

- Model: `HuggingFaceTB/SmolLM2-135M-Instruct` | dataset: `databricks/databricks-dolly-15k` | adapter: `runs/sft_smollm2_lora/best_adapter`
- Protocol: 8 batches x batch_size 4, fp32, response-only cross-entropy (32 examples)

| model | eval loss | perplexity |
|---|---:|---:|
| base (zero-shot) | 2.2619 | 9.60 |
| + LoRA SFT adapter | 2.0847 | 8.04 |

Δ loss = -0.1773 (negative is better).

Trainer-reported best eval loss (bf16 autocast): 2.0862
