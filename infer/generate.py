"""Generate reports from local images with a local adapter. No reference text is read."""

from functools import partial
from pathlib import Path

from vlm_rrg import cli
from vlm_rrg.config import INFERENCE_SECTIONS
from vlm_rrg.data import read_manifest
from vlm_rrg.generation import generate_report, write_reports
from vlm_rrg.modeling import check_adapter, load_adapter


def main(argv=None):
    parser = cli.base_parser(__doc__)
    parser.add_argument("--adapter", type=Path, required=True, help="local PEFT adapter directory")
    args = parser.parse_args(argv)
    cfg = cli.resolved_config(parser, args, INFERENCE_SECTIONS)
    rows = read_manifest(args.manifest, training=False)
    if args.check:
        print(f"Validated the configuration and {len(rows)} image records; the adapter was not loaded")
        return
    if args.output.exists():
        parser.error("--output already exists")
    try:
        check_adapter(args.adapter, cfg["model"]["name"])
    except ValueError as error:
        parser.error(str(error))
    model, processor = load_adapter(args.adapter, cfg["model"], cfg["training"]["seed"])

    import torch

    generate = partial(generate_report, model, processor, prompt=cfg["prompt"], decoding=cfg["decoding"])
    with torch.inference_mode():
        write_reports(rows, generate, args.output)


if __name__ == "__main__":
    main()
