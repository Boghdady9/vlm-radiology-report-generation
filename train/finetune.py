"""Train a local vision adapter with the recovered ten-epoch Qwen recipe."""

import argparse
import csv
import gc
from pathlib import Path

import yaml
from PIL import Image


def arguments(training):
    parser = argparse.ArgumentParser(description=__doc__ if training else "Generate reports locally")
    for flag in ["config", "manifest", "output"] + ([] if training else ["adapter"]):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Validate inputs without loading weights")
    return parser.parse_args()


def config(path):
    with path.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    for section in ("model", "instruction", "training", "lora", "decoding"):
        if not cfg.get(section):
            raise ValueError(f"Missing configuration section {section}")
    for section in ("training", "lora", "decoding"):
        for key, value in cfg[section].items():
            if value is None and key != "loftq_config":
                raise ValueError(f"Unconfirmed setting {section}.{key}")
    for key in ("seed", "per_device_train_batch_size", "num_train_epochs",
                "gradient_accumulation_steps"):
        if type(cfg["training"].get(key)) is not int or cfg["training"][key] <= 0:
            raise ValueError(f"Expected an explicit positive integer for training.{key}")
    return cfg


def manifest(path, training):
    """Accept relative paths under the manifest directory and one image per study."""
    root = path.resolve().parent
    fields = ["study_id", "image"] + (["report"] if training else [])
    rows, seen = [], set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != fields:
            raise ValueError(f"Expected exactly {fields}")
        for i, row in enumerate(reader, 2):
            if None in row or not all((row[k] or "").strip() for k in fields):
                raise ValueError(f"Blank or malformed record {i}")
            key = row["study_id"].strip()
            if key in seen:
                raise ValueError(f"Duplicate study ID at record {i}")
            seen.add(key)
            image = Path(row["image"])
            target = (root / image).resolve()
            if image.is_absolute() or not target.is_relative_to(root) or not target.is_file():
                raise ValueError(f"Invalid image path at record {i}")
            with Image.open(target) as source:
                source.verify()
            rows.append(dict(row, study_id=key, image=target))
    if not rows:
        raise ValueError("Empty manifest")
    return rows


def read_image(row):
    with Image.open(row["image"]) as image:
        return image.convert("RGB")


class Conversations:
    """Decode images on demand, preserving the training prompt order."""

    def __init__(self, rows, instruction):
        self.rows = rows
        self.instruction = instruction

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return {"messages": [
            {"role": "user", "content": [
                {"type": "text", "text": self.instruction},
                {"type": "image", "image": read_image(row)},
            ]},
            {"role": "assistant", "content": [
                {"type": "text", "text": row["report"]},
            ]},
        ]}


def load_model(name, seed):
    from unsloth import FastVisionModel
    import torch
    from transformers import set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for 4-bit training and generation")
    set_seed(seed)
    model, processor = FastVisionModel.from_pretrained(
        str(name), load_in_4bit=True, use_gradient_checkpointing="unsloth"
    )
    quant = getattr(model.config, "quantization_config", None)
    if hasattr(quant, "to_dict"):
        quant = quant.to_dict()
    if not isinstance(quant, dict) or quant.get("bnb_4bit_quant_type") != "nf4":
        raise RuntimeError("Could not verify NF4 quantization on the loaded model")
    return model, processor


def main():
    args = arguments(training=True)
    cfg = config(args.config)
    rows = manifest(args.manifest, training=True)
    if args.check:
        print(f"Validated {len(rows)} training records")
        return
    args.output.mkdir(parents=True, exist_ok=False)
    seed = cfg["training"]["seed"]
    model, processor = load_model(cfg["model"], seed)
    from unsloth import FastVisionModel, is_bf16_supported
    from unsloth.trainer import UnslothVisionDataCollator
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer
    import torch

    class ClearCache(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            gc.collect()
            torch.cuda.empty_cache()

    model = FastVisionModel.get_peft_model(model, random_state=seed, **cfg["lora"])
    FastVisionModel.for_training(model)
    bf16 = is_bf16_supported()
    settings = SFTConfig(
        **cfg["training"], output_dir=str(args.output / "checkpoints"),
        fp16=not bf16, bf16=bf16, report_to="none", remove_unused_columns=False,
        dataset_text_field="", dataset_kwargs={"skip_prepare_dataset": True},
    )
    trainer = SFTTrainer(
        model=model, tokenizer=processor, args=settings,
        data_collator=UnslothVisionDataCollator(model, processor),
        train_dataset=Conversations(rows, cfg["instruction"]), callbacks=[ClearCache()],
    )
    trainer.train()
    destination = args.output / "adapter"
    model.save_pretrained(str(destination))
    processor.save_pretrained(str(destination))
    (args.output / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")


if __name__ == "__main__":
    main()
