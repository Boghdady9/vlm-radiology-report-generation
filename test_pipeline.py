"""CPU tests with synthetic records. Run from the repository root."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from infer.generate import generate_one
from train.finetune import Conversations, config, manifest

RECIPE = Path(__file__).parent / "configs/qwen2_vl_7b_10epochs.yaml"


class PipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "input.csv"
        Image.new("L", (10, 10)).save(self.path.with_name("test.png"))
        self.cfg = config(RECIPE)

    def test_training(self):
        self.path.write_text('study_id,image,report\n001,test.png,"word, word"\n')
        rows = manifest(self.path, True)
        self.assertEqual(rows[0]["study_id"], "001")
        user, assistant = Conversations(rows, "prompt")[0]["messages"]
        self.assertEqual(user["content"][0]["text"], "prompt")
        self.assertEqual(user["content"][1]["image"].mode, "RGB")
        self.assertEqual(assistant["content"][0]["text"], "word, word")
        with self.assertRaises(ValueError):
            manifest(self.path, False)

    def test_images_only(self):
        self.path.write_text("study_id,image\n1,test.png\n")
        self.assertEqual(len(manifest(self.path, False)), 1)
        with self.assertRaises(ValueError):
            manifest(self.path, True)

    def test_bad_inputs(self):
        for body in ("", "1,test.png\n1,test.png", "1,../test.png", ",test.png",
                     "1,missing.png", "1,test.png,extra"):
            self.path.write_text("study_id,image\n" + body)
            with self.subTest(body=body), self.assertRaises(ValueError):
                manifest(self.path, False)

    def test_unknown_training_value(self):
        self.cfg["training"]["num_train_epochs"] = None
        self.path.write_text(yaml.safe_dump(self.cfg))
        with self.assertRaises(ValueError):
            config(self.path)

    def test_decode_only_new_tokens(self):
        case = self

        class Inputs(dict):
            def to(self, device):
                return self

        class Processor:
            def apply_chat_template(self, messages, add_generation_prompt):
                case.assertTrue(add_generation_prompt)
                case.assertEqual(messages[0]["content"][0]["type"], "image")
                return "prompt"

            def __call__(self, image, prompt, **kwargs):
                return Inputs(input_ids=np.array([[1, 2]]))

            def batch_decode(self, tokens, skip_special_tokens):
                case.assertTrue(skip_special_tokens)
                case.assertEqual(tokens.tolist(), [[3]])
                return ["answer"]

        class Model:
            def generate(self, input_ids, **kwargs):
                case.assertEqual(kwargs, dict(max_new_tokens=128, temperature=1.5,
                                              min_p=0.1, use_cache=True))
                return np.array([[1, 2, 3]])

        self.assertEqual(generate_one(Model(), Processor(), None, self.cfg), "answer")


if __name__ == "__main__":
    unittest.main()
