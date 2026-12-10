"""shashin config: show the merged configuration."""
from __future__ import annotations

import json


def add_parser(sub) -> None:
    p = sub.add_parser("config", help="show the merged configuration")
    p.set_defaults(func=run)


def run(cfg, args) -> int:
    print(json.dumps({"source": cfg.source or "(defaults)", **cfg.to_dict()},
                     ensure_ascii=False, indent=1))
    return 0
