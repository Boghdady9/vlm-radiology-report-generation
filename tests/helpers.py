"""Synthetic inputs and stand-ins for the GPU libraries."""

import contextlib
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs").glob("stage_*/*.yaml"))
RECOVERED = ROOT / "configs/stage_2/qwen2_vl_7b_iu_xray.yaml"
STAGE_1 = ROOT / "configs/stage_1/qwen2_5_vl_7b_mimic_cxr.yaml"
STAGE_3 = ROOT / "configs/stage_3/qwen2_vl_2b_iu_xray.yaml"


class WorkspaceTest(unittest.TestCase):
    """Give each test a directory holding one synthetic image."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)
        Image.new("L", (10, 8)).save(self.dir / "image.png")

    def manifest(self, text, name="manifest.csv"):
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return path


class Batch(dict):
    def to(self, device):
        return self


def fake_processor():
    processor = mock.Mock(return_value=Batch(input_ids=np.array([[1, 2]])))
    processor.apply_chat_template.return_value = "prompt"
    processor.batch_decode.return_value = ["synthetic report"]
    return processor


class Linear4bit:
    def __init__(self, quant_type):
        self.weight = types.SimpleNamespace(quant_type=quant_type)


def fake_model(quant_types=("nf4",)):
    model = mock.Mock()
    model.modules.return_value = [object(), *map(Linear4bit, quant_types)]
    model.generate.return_value = np.array([[1, 2, 3]])
    parameter = types.SimpleNamespace(requires_grad=True, numel=lambda: 5)
    frozen = types.SimpleNamespace(requires_grad=False, numel=lambda: 99)
    model.named_parameters.return_value = [
        ("visual.blocks.0.lora_A", parameter), ("model.layers.0.lora_A", parameter), ("model.embed", frozen)]
    return model


@contextlib.contextmanager
def fake_gpu_stack(model, processor, cuda=True):
    """Replace torch, transformers, trl and unsloth for the duration of a test."""
    unsloth = mock.MagicMock()
    unsloth.FastVisionModel.from_pretrained.return_value = (model, processor)
    unsloth.FastVisionModel.get_peft_model.return_value = model
    unsloth.is_bf16_supported.return_value = True
    torch, trl = mock.MagicMock(), mock.MagicMock()
    torch.cuda.is_available.return_value = cuda
    transformers = types.SimpleNamespace(set_seed=mock.Mock(), TrainerCallback=object)
    peft = mock.MagicMock()
    peft.PeftModel.from_pretrained.return_value = model
    modules = {"peft": peft, "torch": torch, "transformers": transformers, "trl": trl,
               "unsloth": unsloth, "unsloth.trainer": unsloth.trainer}
    with mock.patch.dict("sys.modules", modules):
        yield types.SimpleNamespace(peft=peft, torch=torch, transformers=transformers, trl=trl, unsloth=unsloth)
