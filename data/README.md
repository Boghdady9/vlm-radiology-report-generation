# Data

No images, reports or study lists are stored here. Get each dataset from its provider:

| Dataset | Source | Access |
| --- | --- | --- |
| IU X-Ray | [Open-i, Indiana University](https://openi.nlm.nih.gov/faq) | Public |
| ROCO | [ROCO repository](https://github.com/razorx89/roco-dataset) | Public |
| MIMIC-CXR | [PhysioNet](https://physionet.org/content/mimic-cxr/) | Credentialed, under a data use agreement |
| Merged | A mix of X-ray, CT and MRI images | Cannot be rebuilt yet: its exact sources were not recorded |

## Input files

Put two UTF-8 CSV files next to the images, in a private directory outside this repository:

| File | Columns, in this order |
| --- | --- |
| `train.csv` | `study_id,image,report` |
| `test.csv` | `study_id,image` |

- Each row is one study with one image.
- `image` is a PNG or JPEG path relative to the CSV file.
- The test file must not have a report column. The loader rejects it, which keeps reference text away from generation.
- Split by patient before you create the files. The loader cannot detect patient overlap.

## Splits

The original train and test lists are not published. The surviving records identify test studies only by row number, not by the provider's study IDs. Scores from a new split are not directly comparable with the original experiments.

## Restricted data

MIMIC-CXR terms also cover what is derived from it. Keep adapters trained on it, generated reports, logs and mixed datasets in your authorized environment. Never attach them to an issue or pull request.
