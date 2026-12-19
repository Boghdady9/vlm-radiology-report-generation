"""Generate reports from local images with a local adapter. No references are read."""

import csv
import gc

from train.finetune import arguments, config, load_model, manifest, read_image


def generate_one(model, processor, image, cfg):
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": cfg["instruction"]},
    ]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(image, prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
    tokens = model.generate(**inputs, **cfg["decoding"])
    answer = tokens[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(answer, skip_special_tokens=True)[0]


def main():
    args = arguments(training=False)
    cfg = config(args.config)
    rows = manifest(args.manifest, training=False)
    if args.check:
        print(f"Validated {len(rows)} image records. Adapter loading was skipped.")
        return
    if not (args.adapter / "adapter_config.json").is_file():
        raise ValueError("Expected a local PEFT adapter directory")
    if args.output.exists():
        raise FileExistsError("Choose a new output file")
    model, processor = load_model(args.adapter.resolve(), cfg["training"]["seed"])
    from unsloth import FastVisionModel
    import torch

    FastVisionModel.for_inference(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream, torch.inference_mode():
        writer = csv.writer(stream)
        writer.writerow(["study_id", "report"])
        for row in rows:
            with read_image(row) as image:
                report = generate_one(model, processor, image, cfg)
            writer.writerow([row["study_id"], report])
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
