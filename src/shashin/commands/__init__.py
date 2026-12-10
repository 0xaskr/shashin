"""Subcommands. Each module defines ``add_parser(subparsers)``, which adds one
subcommand and sets ``func(cfg, args) -> int`` as its default. Modules are found
automatically; keep heavy imports inside ``func``."""
