import unittest

import yaml

from tests.helpers import CONFIGS, RECOVERED, STAGE_1, STAGE_3, WorkspaceTest
from vlm_rrg.config import (INFERENCE_SECTIONS, SCHEMA, TRAINING_SECTIONS, ConfigError, load_config, require_resolved, unresolved, warnings_for)


class PublishedConfigsTest(unittest.TestCase):
    def test_every_config_is_valid_and_matches_its_path(self):
        self.assertEqual(len(CONFIGS), 20)
        for path in CONFIGS:
            with self.subTest(path=path.name):
                cfg = load_config(path)
                run = cfg["experiment"]
                self.assertEqual(path.parent.name, f"stage_{run['stage']}")
                self.assertEqual(path.stem, f"{run['model']}_{run['dataset']}")

    def test_null_settings_are_declared_unknown(self):
        for path in CONFIGS:
            cfg = load_config(path)
            unknown = cfg["provenance"]["unknown"]
            for name in unresolved(cfg, (*TRAINING_SECTIONS, "decoding")):
                with self.subTest(path=path.name, setting=name):
                    self.assertTrue(name in unknown or name.split(".")[0] in unknown)

    def test_every_setting_is_classified(self):
        for path in CONFIGS:
            cfg = load_config(path)
            listed = [n for k in ("confirmed", "inherited", "unknown") for n in cfg["provenance"].get(k, [])]
            for section, fields in SCHEMA.items():
                for key in fields:
                    hits = sum(name in (section, f"{section}.{key}") for name in listed)
                    with self.subTest(path=path.name, setting=f"{section}.{key}"):
                        self.assertEqual(hits, 1)

    def test_only_fully_recorded_recipes_run_without_input(self):
        ready = [p.parent.name for p in CONFIGS if not unresolved(load_config(p), TRAINING_SECTIONS)]
        self.assertEqual(set(ready), {"stage_2"})

    def test_recovered_recipe_needs_nothing(self):
        cfg = load_config(RECOVERED)
        require_resolved(cfg, (*TRAINING_SECTIONS, *INFERENCE_SECTIONS))
        self.assertNotIn("inherited", cfg["provenance"])

    def test_unknown_stage_settings_stop_the_run(self):
        with self.assertRaisesRegex(ConfigError, "per_device_train_batch_size"):
            require_resolved(load_config(STAGE_1), TRAINING_SECTIONS)
        with self.assertRaisesRegex(ConfigError, "num_train_epochs"):
            require_resolved(load_config(STAGE_3), TRAINING_SECTIONS)
        with self.assertRaisesRegex(ConfigError, "decoding.temperature"):
            require_resolved(load_config(STAGE_3), INFERENCE_SECTIONS)


class OverrideTest(unittest.TestCase):
    def test_override_is_applied_and_recorded(self):
        cfg = load_config(STAGE_1, ["training.per_device_train_batch_size=2",
                                    "training.gradient_accumulation_steps=4"])
        require_resolved(cfg, TRAINING_SECTIONS)
        self.assertEqual(cfg["overrides"], {"training.per_device_train_batch_size": 2,
                                            "training.gradient_accumulation_steps": 4})
        self.assertTrue(any("supplied by the caller" in m for m in warnings_for(cfg)))

    def test_text_values_stay_text(self):
        cfg = load_config(RECOVERED, ["model.revision=1234567", "prompt.instruction=[x"])
        self.assertEqual((cfg["model"]["revision"], cfg["prompt"]["instruction"]), ("1234567", "[x"))
        self.assertIsNone(load_config(RECOVERED, ["model.name=null"])["model"]["name"])

    def test_bad_overrides(self):
        for item in ("training.seed", "seed=1", "training.unknown=1", "provenance.unknown=x",
                     "training.seed=many", "training.seed=[1", "training.seed=true", "training.learning_rate=-1"):
            with self.subTest(item=item), self.assertRaises(ConfigError):
                load_config(RECOVERED, [item])


class StructureTest(WorkspaceTest):
    def assert_invalid(self, cfg):
        with self.assertRaises(ConfigError):
            load_config(self.manifest(yaml.safe_dump(cfg), "config.yaml"))

    def test_malformed_files(self):
        with self.assertRaises(ConfigError):
            load_config(self.manifest("a: [", "config.yaml"))
        valid = load_config(RECOVERED)
        self.assert_invalid(["not a mapping"])
        self.assert_invalid({**valid, "extra": {}})
        self.assert_invalid({k: v for k, v in valid.items() if k != "lora"})
        self.assert_invalid({**valid, "lora": {**valid["lora"], "rank": 1}})
        self.assert_invalid({**valid, "lora": {**valid["lora"], "target_modules": []}})

    def test_conflicts_are_reported(self):
        cfg = load_config(RECOVERED.parents[1] / "stage_3/qwen2_vl_2b_roco.yaml")
        self.assertTrue(any(m.startswith("Conflicting evidence") for m in warnings_for(cfg)))
