# Generation

`infer/generate.py` loads the base model, adds your trained adapter and writes one report per image to a CSV file with the columns `study_id,report`.

- **Input.** The test file has no report column, so the model sees only the image and the instruction.
- **Decoding.** The recipes set temperature 1.5 and min-p 0.1. Everything else comes from each model's own generation defaults. Qwen2-VL defaults to `top_k=1`, so its output is effectively greedy. Llama and Qwen2.5-VL sample, so their text can differ between machines and library versions even with a fixed seed.
- **Base model version.** The original runs did not record one. Set `model.revision` to pin the model weights. Unsloth 2025.3.19 still loads the processor, including the chat template, from the latest version.
- **Same version twice.** An adapter does not record the base model revision it was trained on, so use the same one for training and generation. Reusing the run's saved `config.yaml` does this for you.
