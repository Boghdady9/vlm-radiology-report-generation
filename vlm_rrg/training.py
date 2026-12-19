"""Supervised fine-tuning with TRL."""

import gc


def _clear_cache_callback():
    import torch
    from transformers import TrainerCallback

    class ClearCache(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            gc.collect()
            torch.cuda.empty_cache()

    return ClearCache()


def build_trainer(model, processor, dataset, training, checkpoint_dir):
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastVisionModel, is_bf16_supported
    from unsloth.trainer import UnslothVisionDataCollator

    FastVisionModel.for_training(model)
    bf16 = is_bf16_supported()
    arguments = SFTConfig(
        **training, output_dir=str(checkpoint_dir), bf16=bf16, fp16=not bf16,
        report_to="none", push_to_hub=False, remove_unused_columns=False,
        dataset_text_field="", dataset_kwargs={"skip_prepare_dataset": True})
    return SFTTrainer(
        model=model, tokenizer=processor, args=arguments, train_dataset=dataset,
        data_collator=UnslothVisionDataCollator(model, processor),
        callbacks=[_clear_cache_callback()])
