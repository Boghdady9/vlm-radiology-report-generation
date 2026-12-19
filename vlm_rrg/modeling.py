"""Load 4-bit vision-language models and attach LoRA adapters with Unsloth."""

import re


def _quantization(model):
    settings = getattr(model.config, "quantization_config", None)
    settings = settings.to_dict() if hasattr(settings, "to_dict") else settings
    return settings if isinstance(settings, dict) else {}


def load_model(name, seed, revision=None):
    """Load a base checkpoint or a saved adapter in 4-bit NF4.

    use_exact_model_name matters: Unsloth otherwise maps a plain "-bnb-4bit"
    checkpoint to its "-unsloth-bnb-4bit" variant, which quantizes fewer layers.
    """
    import torch
    from transformers import set_seed
    from unsloth import FastVisionModel

    if not torch.cuda.is_available():
        raise RuntimeError("An NVIDIA CUDA GPU is required")
    set_seed(seed)
    model, processor = FastVisionModel.from_pretrained(
        str(name), load_in_4bit=True, use_gradient_checkpointing="unsloth",
        use_exact_model_name=True, revision=revision)
    if _quantization(model).get("bnb_4bit_quant_type") != "nf4":
        raise RuntimeError("The loaded model is not NF4-quantized")
    return model, processor


def add_lora(model, lora, seed):
    """Attach adapters. With 'auto', Unsloth selects attention and MLP layers in
    both the vision and language parts; with a list, PEFT matches module names."""
    from unsloth import FastVisionModel

    settings = {**lora, "target_modules": None if lora["target_modules"] == "auto" else lora["target_modules"]}
    return FastVisionModel.get_peft_model(
        model, random_state=seed, loftq_config=None, finetune_vision_layers=True,
        finetune_language_layers=True, finetune_attention_modules=True,
        finetune_mlp_modules=True, **settings)


def adapted_parts(model):
    """Report trainable parameter counts for the vision and language parts."""
    counts = {"vision": 0, "language": 0}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            part = "vision" if re.search(r"visual|vision", name) else "language"
            counts = {**counts, part: counts[part] + parameter.numel()}
    return counts
