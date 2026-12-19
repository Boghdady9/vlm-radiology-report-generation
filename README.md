# Radiology report generation with vision-language models

Fine-tune a Qwen2-VL vision adapter on local images and reports, then generate text from images alone. This research code is intended for experiments, not clinical use.

## What this release covers

The ten-epoch recipe loads **Qwen2-VL-7B-Instruct** in 4-bit NF4. It trains rank-16 LoRA adapters with alpha 16 on the query, key and value projections. The seed is 3407. The notebook filename referred to 2B, but its model-loading call specified 7B. The executable call is the source of this configuration.

The scripts preserve the recorded training and inference prompt order, gradient accumulation, precision selection and generation parameters. Local CSV manifests replace the original dataset loader. Images are decoded as RGB without an explicit resize. Generation passes 128 new tokens as the limit, temperature 1.5 and min-p 0.1. The model generation configuration controls sampling, as in the source notebook.

This is a partial implementation. No dataset split, benchmark row or GPU reproduction is claimed. Other training variants and quantitative evaluation are outside this release. No pretrained adapters, medical records or example patient images are distributed.

## Local setup

Run commands from the repository root. Use an isolated Python 3.11 environment. For the CPU tests and manifest checks only, install the following packages.

```bash
python -m pip install PyYAML Pillow numpy
python -m unittest -v
```

Training and inference require an NVIDIA CUDA environment and access to the base model. Use a separate environment for the research stack.

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The first three dependency pins are recorded versions. The remaining pins are proposed for reconstruction. The full GPU environment has not been tested. Review historical dependencies before running them in an isolated environment. The CPU tests use synthetic inputs and a mock generator.

## Prepare the inputs

Keep all data and outputs in a private directory outside this checkout. Supply two UTF-8 CSV files. Use exactly these columns in order.

| File | Header | Contents |
| --- | --- | --- |
| train.csv | `study_id,image,report` | One training image and its target text per row |
| test.csv | `study_id,image` | One image per study, without reference text |

Use unique study IDs and paths to local PNG or JPEG files relative to the CSV directory. Quote fields containing commas or line breaks. Split studies before training and prevent patient overlap. The loader validates individual manifests. It does not infer splits, choose among multiple views or convert DICOM files.

Obtain each dataset from its provider under the applicable terms. [MIMIC-CXR](https://physionet.org/content/mimic-cxr/2.1.0/) requires credentialed access. Keep restricted data and derivatives in the authorized environment, including mixed datasets, checkpoints, generated text and logs. Do not include clinical material in issues or pull requests.

## Train and generate

Set the two paths for your environment. Use a fresh training output directory and a new prediction filename.

```bash
CFG=configs/qwen2_vl_7b_10epochs.yaml
DATA=/absolute/path/to/private/data
RUN=/absolute/path/to/private/run

python -m train.finetune --config "$CFG" --manifest "$DATA/train.csv" --output "$RUN" --check
python -m infer.generate --config "$CFG" --manifest "$DATA/test.csv" \
  --adapter "$RUN/adapter" --output "$RUN/generated_reports.csv" --check

python -m train.finetune --config "$CFG" --manifest "$DATA/train.csv" --output "$RUN"
python -m infer.generate --config "$RUN/config.yaml" --manifest "$DATA/test.csv" \
  --adapter "$RUN/adapter" --output "$RUN/generated_reports.csv"
```

The checks read the configuration and verify images without loading the adapter or downloading weights. Training saves the adapter, processor, configuration and most recent checkpoint. Inference writes `study_id,report` in manifest order. If generation is interrupted, the CSV may be incomplete. Check row counts and IDs before any downstream analysis.
