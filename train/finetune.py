"""Fine-tune a vision-language model from a local manifest and a YAML recipe."""

import yaml

from vlm_rrg import cli
from vlm_rrg.config import TRAINING_SECTIONS
from vlm_rrg.data import ConversationDataset, read_manifest
from vlm_rrg.modeling import adapted_parts, add_lora, load_model
from vlm_rrg.training import build_trainer


def main(argv=None):
    parser = cli.base_parser(__doc__)
    args = parser.parse_args(argv)
    cfg = cli.resolved_config(parser, args, TRAINING_SECTIONS)
    rows = read_manifest(args.manifest, training=True)
    if args.check:
        print(f"Validated the configuration and {len(rows)} training records")
        return
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    seed = cfg["training"]["seed"]
    model, processor = load_model(cfg["model"]["name"], seed, cfg["model"].get("revision"))
    model = add_lora(model, cfg["lora"], seed)
    print(f"Trainable parameters: {adapted_parts(model)}")
    dataset = ConversationDataset(rows, cfg["prompt"])
    build_trainer(model, processor, dataset, cfg["training"], args.output / "checkpoints").train()
    model.save_pretrained(str(args.output / "adapter"))
    processor.save_pretrained(str(args.output / "adapter"))


if __name__ == "__main__":
    main()
