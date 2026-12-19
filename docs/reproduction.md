# Reproduction status

| Step | Status |
| --- | --- |
| Recipes match the saved adapters (base model, rank, alpha, targets) | Checked for all 20 experiments |
| Code passes the recipe to the training libraries | Tested with stand-ins for those libraries |
| Training and generation on a GPU | Not done |
| Generated reports match the original ones | Not tested |
| Evaluation metrics | Being verified. Not published |

No benchmark result is claimed in this repository.

## Limits

- Base model revisions were not recorded, so a checkpoint updated since then would change the result. Set `model.revision` to pin one.
- Generation samples at temperature 1.5 with min-p 0.1, combined with each model's own generation defaults. A fixed seed does not guarantee identical text across hardware or library versions.
- The original study lists are not available. See [data/README.md](../data/README.md).

## Adding a result

Report a number only with the recipe, the library versions, the dataset version and split, and the per-study scores it was averaged from. Per-study files from restricted datasets stay private.
