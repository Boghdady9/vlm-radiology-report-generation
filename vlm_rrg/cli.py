"""Options shared by the command-line scripts."""

import argparse
import sys
from pathlib import Path

from vlm_rrg.config import ConfigError, load_config, require_resolved, warnings_for


def base_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="supply or replace one setting; recorded in the saved configuration")
    parser.add_argument("--check", action="store_true", help="validate inputs without loading a model")
    return parser


def resolved_config(parser, args, sections):
    try:
        cfg = load_config(args.config, args.overrides)
        require_resolved(cfg, sections)
    except (ConfigError, OSError) as error:
        parser.error(str(error))
    for message in warnings_for(cfg):
        print(f"warning: {message}", file=sys.stderr)
    return cfg
