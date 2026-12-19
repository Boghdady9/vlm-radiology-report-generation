"""Load 4-bit vision-language models and attach LoRA adapters."""

import json
import re


def _require_nf4(model):
    """Inspect the layers: Unsloth writes "nf4" into the model config regardless."""
    layers = [m for m in model.modules() if type(m).__name__ == "Linear4bit"]
    if not layers or any(getattr(m.weight, "quant_type", None) != "nf4" for m in layers):
        raise RuntimeError("The loaded model is not NF4-quantized")


def load_model(name, seed, revision=None):
    """Load a base checkpoint in 4-bit NF4 by its exact name.

    Unsloth otherwise maps a general model name to a 4-bit variant of its choice.
    The revision pins the weights only: Unsloth loads the processor without one.
    """
    import torch
    from transformers import set_seed
    from unsloth import FastVisionModel

    if not torch.cuda.is_available():
        raise RuntimeError("An NVIDIA CUDA GPU is required")
    set_seed(seed)
    model, processor = FastVisionModel.from_pretrained(
        name, load_in_4bit=True, use_gradient_checkpointing="unsloth",
        use_exact_model_name=True, revision=revision)
    _require_nf4(model)
    return model, processor


def add_lora(model, lora, seed):
    """Attach new adapters. With 'auto', Unsloth selects attention and MLP layers in
    both the vision and language parts; with a list, PEFT matches module names."""
    from unsloth import FastVisionModel

    settings = {**lora, "target_modules": None if lora["target_modules"] == "auto" else lora["target_modules"]}
    return FastVisionModel.get_peft_model(
        model, random_state=seed, loftq_config=None, finetune_vision_layers=True,
        finetune_language_layers=True, finetune_attention_modules=True,
        finetune_mlp_modules=True, **settings)


def check_adapter(directory, base_name):
    """Fail early if the directory is not an adapter for this base checkpoint."""
    path = directory / "adapter_config.json"
    if not path.is_file():
        raise ValueError("Expected a local PEFT adapter directory")
    trained_on = json.loads(path.read_text(encoding="utf-8")).get("base_model_name_or_path") or ""
    if trained_on.lower() != base_name.lower():
        raise ValueError(f"The adapter was trained on {trained_on!r}, but the configuration names {base_name!r}")


def load_adapter(directory, model_settings, seed):
    """Load the base checkpoint, then the adapter.

    Loading the adapter path through Unsloth would ignore the pinned revision.
    """
    from peft import PeftModel
    from unsloth import FastVisionModel

    model, processor = load_model(model_settings["name"], seed, model_settings.get("revision"))
    model = PeftModel.from_pretrained(model, str(directory))
    FastVisionModel.for_inference(model)
    return model, processor


def adapted_parts(model):
    """Report trainable parameter counts for the vision and language parts."""
    counts = {"vision": 0, "language": 0}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            part = "vision" if re.search(r"visual|vision", name) else "language"
            counts = {**counts, part: counts[part] + parameter.numel()}
    return counts
