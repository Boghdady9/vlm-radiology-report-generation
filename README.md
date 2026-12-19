# Radiology report generation with vision-language models

Fine-tune a vision-language model on radiology images and their reports, then generate a report from an image alone.

This is research code. It is not a medical device and must not be used for clinical decisions.

## About the project

Writing radiology reports takes time and expertise. This project studies how open vision-language models can be adapted to draft them, on hardware with a single GPU.

Training uses QLoRA: the base model is frozen in 4-bit NF4 and only small LoRA adapters are trained.

| | |
| --- | --- |
| Models | Qwen2-VL (2B and 7B), Qwen2.5-VL (7B), Llama 3.2 Vision (11B) |
| Datasets | IU X-Ray, MIMIC-CXR, ROCO, and a merged set of X-ray, CT and MRI images |
| Experiments | 20 recipes in three stages, in [configs/](configs) |
| Libraries | Unsloth, TRL, Transformers, PEFT |
| Original hardware | NVIDIA RTX 6000 Ada and A100, with the notebooks this code is based on |

The repository contains code only. Datasets, reports and model weights are not distributed. The GPT-2 baseline is not included, because its training settings and image encoder were not recorded.

## Setup

Training and generation need Linux, Python 3.11 and an NVIDIA GPU. See [docs/environment.md](docs/environment.md).

```bash
git clone https://github.com/Boghdady9/vlm-radiology-report-generation.git
cd vlm-radiology-report-generation
python -m pip install -r requirements.txt
```

## How to run

### 1. Prepare the data

Get a dataset from its provider and create two CSV files next to the images, in a private directory outside this repository:

| File | Columns, in this order |
| --- | --- |
| `train.csv` | `study_id,image,report` |
| `test.csv` | `study_id,image` |

[data/README.md](data/README.md) has the dataset links and the full format.

### 2. Choose a recipe

```bash
CFG=configs/stage_2/qwen2_vl_7b_iu_xray.yaml
DATA=/path/to/private/data
RUN=/path/to/private/run       # must not exist yet
```

### 3. Check the inputs

This validates the recipe and the images without loading a model:

```bash
python -m train.finetune --config $CFG --manifest $DATA/train.csv --output $RUN --check
```

### 4. Train

```bash
python -m train.finetune --config $CFG --manifest $DATA/train.csv --output $RUN
```

The adapter is saved in `$RUN/adapter`, and the settings used in `$RUN/config.yaml`.

### 5. Generate reports

```bash
python -m infer.generate --config $RUN/config.yaml --manifest $DATA/test.csv \
  --adapter $RUN/adapter --output $RUN/generated_reports.csv
```

[docs/generation.md](docs/generation.md) explains the decoding settings.

If you train on restricted data such as MIMIC-CXR, the adapter, the generated reports and the logs are restricted too. Keep them private.

## Settings you must supply

Some settings of the original experiments were never recorded. They are `null` in the recipes, and a run stops until you choose a value:

```bash
python -m train.finetune --config configs/stage_1/qwen2_vl_2b_roco.yaml \
  --set training.per_device_train_batch_size=1 --set training.gradient_accumulation_steps=64 ...
```

The values you supply are saved with the run. [docs/training.md](docs/training.md) lists what is known for each stage.

## Tests

The tests run on any machine, without a GPU. They use synthetic data and stand-ins for the GPU libraries:

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -t . -s tests
```

## Layout

```
configs/    one recipe per experiment, grouped by stage
train/      training command
infer/      generation command
vlm_rrg/    shared code: configuration, data, models, training, generation
data/       input format and dataset access (no data)
docs/       environment, training and generation notes
tests/      CPU tests on synthetic data
```

## License

The code is under the [MIT License](LICENSE). Base models and datasets have their own terms.
