# Environment

| Item | Value | Basis |
| --- | --- | --- |
| Unsloth | 2025.3.19 | Printed by the surviving training run |
| Transformers | 4.51.1 | Printed by the surviving training run |
| PyTorch | 2.6.0, CUDA 12.4 | Printed by the surviving training run |
| xFormers | 0.0.29.post3 | Printed by the surviving training run |
| GPU | One NVIDIA RTX 6000 Ada, 48 GB | Printed by the surviving training run |
| All other pins in `requirements.txt` | | Chosen to be compatible, not recorded |

The surviving run is Stage 2, Qwen2-VL-7B on IU X-Ray. The other runs used an RTX 6000 Ada or an A100. Which run used which GPU, and their library versions, were not recorded.

The pins resolve together for Linux and Python 3.11.

Downloading the base models requires access to Hugging Face. If a model asks for authentication, run `huggingface-cli login`. This code does not handle tokens itself and calls no upload function. The Hugging Face libraries read the token you saved. Set `HF_HUB_DISABLE_TELEMETRY=1` to turn off their usage statistics.
