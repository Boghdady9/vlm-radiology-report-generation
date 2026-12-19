"""Check every recipe against the real TRL and Transformers, when installed."""

import unittest

from tests.helpers import CONFIGS, WorkspaceTest
from vlm_rrg.config import load_config

try:
    from trl import SFTConfig
except ImportError:
    SFTConfig = None


@unittest.skipIf(SFTConfig is None, "TRL is not installed")
class TrainingArgumentsTest(WorkspaceTest):
    def test_recipes_are_accepted(self):
        for path in CONFIGS:
            with self.subTest(path=path.name):
                training = load_config(path)["training"]
                recorded = {key: value for key, value in training.items() if value is not None}
                arguments = SFTConfig(
                    **recorded, output_dir=str(self.dir), report_to="none", push_to_hub=False,
                    remove_unused_columns=False, dataset_text_field="",
                    dataset_kwargs={"skip_prepare_dataset": True})
                for key, value in recorded.items():
                    self.assertEqual(getattr(arguments, key), value)
