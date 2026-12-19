import contextlib
import io
from unittest import mock

import yaml

from infer import generate
from tests.helpers import RECOVERED, STAGE_1, STAGE_3, WorkspaceTest, fake_gpu_stack, fake_model, fake_processor
from train import finetune
from vlm_rrg.config import load_config
from vlm_rrg.generation import write_reports
from vlm_rrg.modeling import add_lora, load_model


class PipelineTest(WorkspaceTest):
    def setUp(self):
        super().setUp()
        self.train_csv = self.manifest("study_id,image,report\n1,image.png,ok\n", "train.csv")
        self.test_csv = self.manifest("study_id,image\n1,image.png\n2,image.png\n", "test.csv")
        self.run_dir = self.dir / "run"
        self.model, self.processor = fake_model(), fake_processor()
        self.errors = io.StringIO()

    def call(self, main, *argv):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(self.errors):
            main([str(a) for a in argv])
        return out.getvalue()

    def train_args(self, config=RECOVERED):
        return "--config", config, "--manifest", self.train_csv, "--output", self.run_dir

    def infer_args(self, output="out.csv", config=RECOVERED):
        return ("--config", config, "--manifest", self.test_csv, "--adapter", self.dir / "adapter",
                "--output", self.dir / output)

    def test_training_passes_the_recipe_to_the_libraries(self):
        with fake_gpu_stack(self.model, self.processor) as stack:
            output = self.call(finetune.main, *self.train_args())
        self.assertIn("'vision': 5, 'language': 5", output)
        cfg = load_config(RECOVERED)
        name, options = stack.unsloth.FastVisionModel.from_pretrained.call_args
        self.assertEqual(name, (cfg["model"]["name"],))
        self.assertTrue(options["load_in_4bit"] and options["use_exact_model_name"])
        settings = stack.trl.SFTConfig.call_args.kwargs
        self.assertEqual({k: settings[k] for k in cfg["training"]}, cfg["training"])
        self.assertEqual((settings["push_to_hub"], settings["report_to"]), (False, "none"))
        callback = stack.trl.SFTTrainer.call_args.kwargs["callbacks"][0]
        callback.on_step_end(None, None, None)
        stack.torch.cuda.empty_cache.assert_called_once()
        stack.trl.SFTTrainer.return_value.train.assert_called_once()
        self.model.push_to_hub.assert_not_called()
        saved = yaml.safe_load((self.run_dir / "config.yaml").read_text())
        self.assertEqual(saved, cfg)

    def test_auto_targets_become_none_and_lists_are_kept(self):
        with fake_gpu_stack(self.model, self.processor) as stack:
            for path, expected in ((STAGE_1, None), (RECOVERED, ["q_proj", "k_proj", "v_proj"])):
                add_lora(self.model, load_config(path)["lora"], 3407)
                options = stack.unsloth.FastVisionModel.get_peft_model.call_args.kwargs
                self.assertEqual(options["target_modules"], expected)

    def test_model_loading_guards(self):
        with fake_gpu_stack(self.model, self.processor, cuda=False), self.assertRaisesRegex(RuntimeError, "CUDA"):
            load_model("model", 1)
        with fake_gpu_stack(fake_model("fp4"), self.processor), self.assertRaisesRegex(RuntimeError, "NF4"):
            load_model("model", 1)

    def test_generation_decodes_only_new_tokens(self):
        (self.dir / "adapter").mkdir()
        (self.dir / "adapter/adapter_config.json").write_text("{}")
        with fake_gpu_stack(self.model, self.processor):
            self.call(generate.main, *self.infer_args())
        self.assertEqual(self.processor.batch_decode.call_args.args[0].tolist(), [[3]])
        options = self.model.generate.call_args.kwargs
        decoding = load_config(RECOVERED)["decoding"]
        self.assertEqual({k: options[k] for k in decoding}, decoding)
        self.assertEqual((self.dir / "out.csv").read_text().splitlines(),
                         ["study_id,report", "1,synthetic report", "2,synthetic report"])

    def test_interrupted_generation_leaves_no_final_file(self):
        rows = [{"study_id": "1", "image": self.dir / "image.png"}]
        with self.assertRaises(RuntimeError):
            write_reports(rows, mock.Mock(side_effect=RuntimeError("out of memory")), self.dir / "out.csv")
        self.assertFalse((self.dir / "out.csv").exists())

    def test_existing_output_is_kept(self):
        target = self.manifest("keep", "out.csv")
        with self.assertRaises(FileExistsError):
            write_reports([], mock.Mock(), target)
        self.assertEqual(target.read_text(), "keep")

    def test_check_needs_no_gpu_libraries(self):
        self.assertIn("1 training records", self.call(finetune.main, *self.train_args(), "--check"))
        self.assertIn("2 image records", self.call(generate.main, *self.infer_args(), "--check"))
        self.assertFalse(self.run_dir.exists())

    def test_command_line_errors(self):
        cases = [(finetune.main, self.train_args(STAGE_3), "num_train_epochs"),
                 (finetune.main, self.train_args(self.dir / "absent.yaml"), "absent.yaml"),
                 (generate.main, self.infer_args(), "PEFT adapter")]
        for main, argv, message in cases:
            with self.subTest(message=message), self.assertRaises(SystemExit):
                self.call(main, *argv)
            self.assertIn(message, self.errors.getvalue())
        (self.dir / "adapter").mkdir()
        (self.dir / "adapter/adapter_config.json").write_text("{}")
        with self.assertRaises(SystemExit):
            self.call(generate.main, *self.infer_args("test.csv"))
