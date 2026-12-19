# Training

## Stages

| | Stage 1 | Stage 2 | Stage 3 |
| --- | --- | --- | --- |
| Models | Qwen2.5-VL-7B, Qwen2-VL-7B, Qwen2-VL-2B, Llama 3.2 11B Vision | Qwen2-VL-7B, Qwen2-VL-2B, Llama 3.2 11B Vision | Qwen2-VL-2B |
| LoRA rank / alpha | 16 / 16 | 16 / 16 | 8 / 32 (ROCO: 16 / 16) |
| LoRA targets | q, k, v (Qwen2.5-VL on MIMIC-CXR: all attention and MLP layers) | q, k, v | q, k, v, o, gate, up, down (ROCO: q, k, v) |
| Epochs | 10 | 10 | Unknown |
| Batch × accumulation | Unknown | 1 × 64 | Unknown |
| Prompt and decoding | From the shared recipe | From the shared recipe | Unknown |

"Qwen" is not one model: the base checkpoint changes with the dataset. The exact name is in each recipe.

The Stage 3 ROCO adapter was saved with the Stage 1 and 2 LoRA settings. Whether that was intended is unknown.

## How far to trust a setting

Each recipe ends with a `provenance` section:

- `confirmed`: read from the saved adapter, the experiment name, or code whose printed output survives.
- `inherited`: taken from the shared recipe. No record confirms it for this run. The scripts print a warning.
- `unknown`: no record. If the setting is needed, it is `null` and the run stops.
- `conflicts`: two records disagree.

Only `stage_2/qwen2_vl_7b_iu_xray.yaml` is confirmed throughout, apart from the base model revision, which no run recorded.

## Behaviour worth knowing

- **Checkpoint variants.** Unsloth publishes two 4-bit versions of most models. `-unsloth-bnb-4bit` leaves some layers unquantized and `-bnb-4bit` does not. Unsloth can silently swap one for the other, so the loader asks for the exact name.
- **Adapted layers.** With `q_proj`, `k_proj` and `v_proj` as targets, Llama is adapted in both its vision and language parts. Qwen2-VL is adapted in the language part only, because its vision layers use other names. Training prints the parameter count of each part.
- **Image size.** The scripts do not resize images. The Unsloth collator shrinks images wider than its limit and keeps the aspect ratio. For Qwen2-VL the limit is 512 pixels. For Llama it comes from the model configuration, and the value used in the original runs was not recorded.
- **Loss.** Padding and image tokens are ignored. The instruction is included in the loss, because response-only training is off by default.
- **Prompt order.** Training puts the instruction before the image and generation puts it after. The surviving code does the same, so this is preserved.
