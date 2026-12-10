"""shashin command line.

Every subcommand lives in its own module under ``shashin.commands`` and registers
itself through ``add_parser(subparsers)``. Only ``apply --apply`` and ``undo --apply``
ever change the library.
"""
from __future__ import annotations

import argparse
import sys

from . import __version__
from ._plugins import import_all
from .config import Config


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="shashin",
        description="Organise a photo-set library: embeddings group the sets, "
                    "deterministic plans move the files (dry-run by default).")
    ap.add_argument("--config", help="config TOML (default: $SHASHIN_CONFIG, ./shashin.toml, "
                                     "~/.config/shashin/shashin.toml)")
    ap.add_argument("--version", action="version", version=f"shashin {__version__}")
    sub = ap.add_subparsers(dest="command", metavar="<command>")
    from . import commands
    for full in import_all(commands.__name__, commands.__path__):
        mod = sys.modules[full]
        if hasattr(mod, "add_parser"):
            mod.add_parser(sub)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        ap.print_help()
        return 2
    cfg = Config.load(args.config)
    return int(func(cfg, args) or 0)


if __name__ == "__main__":
    sys.exit(main())
