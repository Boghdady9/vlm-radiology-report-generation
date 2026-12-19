# Radiology report generation with vision-language models

Fine-tune Qwen2-VL, Qwen2.5-VL and Llama 3.2 Vision on radiology images and their reports, then generate a report from an image alone. Training uses QLoRA: the base model is frozen in 4-bit NF4 and only small LoRA adapters are trained.

This is research code. It is not a medical device and must not be used for clinical decisions.

## What is included

| | Status |
| --- | --- |
| Training and generation code | Included. Tested on CPU with synthetic data and stand-ins for the GPU libraries |
| Recipes for 20 experiments in three stages | Included in [configs/](configs). Settings with no surviving record are left empty |
| Original experiments | Run on NVIDIA RTX 6000 Ada and A100 GPUs, with the notebooks this code is based on |
| Evaluation code and results | Not included. They are still being verified |
| GPT-2 baseline | Not included. Its training settings and image encoder were not recorded |
| Datasets, reports and model weights | Not distributed. See [data/README.md](data/README.md) |

## Quick start

Check the code on any machine, without a GPU:

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -t . -s tests
```

Training and generation need Linux, Python 3.11 and an NVIDIA GPU. See [docs/environment.md](docs/environment.md).

```bash
python -m pip install -r requirements.txt

CFG=configs/stage_2/qwen2_vl_7b_iu_xray.yaml
DATA=/path/to/private/data     # train.csv and test.csv, described in data/README.md
RUN=/path/to/private/run       # must not exist yet

python -m train.finetune --config $CFG --manifest $DATA/train.csv --output $RUN
python -m infer.generate --config $RUN/config.yaml --manifest $DATA/test.csv \
  --adapter $RUN/adapter --output $RUN/generated_reports.csv
```

The output directory must be outside this repository. If you train on restricted data such as MIMIC-CXR, the adapter, the generated reports and the logs are restricted too. See [data/README.md](data/README.md).

Add `--check` to either command to validate the configuration and images without loading a model.

## Missing settings

Some settings of the original experiments were never recorded. They are `null` in the recipes, and a run stops until you choose a value:

```bash
python -m train.finetune --config configs/stage_1/qwen2_vl_2b_roco.yaml \
  --set training.per_device_train_batch_size=1 --set training.gradient_accumulation_steps=64 ...
```

The values you supply are saved with the run, so they are not mistaken for the original ones. [docs/training.md](docs/training.md) lists what is known for each stage.

## Layout

```
configs/    one recipe per experiment, grouped by stage
train/      training command
infer/      generation command
vlm_rrg/    shared code: configuration, data, models, training, generation
data/       input format and dataset access (no data)
docs/       environment, training and reproduction notes
tests/      CPU tests on synthetic data
```

## License

The code is under the [MIT License](LICENSE). Base models and datasets have their own terms.
