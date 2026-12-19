# Reproduction status

| Step | Status |
| --- | --- |
| Recipes match the saved adapters (base model, rank, alpha, targets) | Compared with the 20 saved adapter configurations, which are not included here |
| Code passes the recipe to the training libraries | Tested with stand-ins for those libraries. CI also checks every recipe's training arguments against the real TRL |
| Training and generation on a GPU | Original experiments run on RTX 6000 Ada and A100, with the notebooks this code is based on |
| Generated reports match the original ones | Not tested |
| Evaluation metrics | Being verified. Not published |

No benchmark result is claimed in this repository.

## Limits

- Base model revisions were not recorded, so a checkpoint updated since then would change the result. Set `model.revision` to pin the model weights. Unsloth 2025.3.19 still loads the processor, including the chat template, from the latest version. An adapter does not record the revision it was trained on, so use the same one for training and generation.
- The recipes set temperature 1.5 and min-p 0.1. Everything else comes from each model's own generation defaults, which may have changed since the original runs. Qwen2-VL defaults to `top_k=1`, so its output is effectively greedy. Llama and Qwen2.5-VL sample, so their text can differ between machines and library versions even with a fixed seed.
- The original study lists are not available. See [data/README.md](../data/README.md).

## Adding a result

Report a number only with the recipe, the library versions, the dataset version and split, and the per-study scores it was averaged from. Per-study files from restricted datasets stay private.
