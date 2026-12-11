"""shashin undo: reverse an apply log. DRY-RUN BY DEFAULT."""
from __future__ import annotations

import os


def add_parser(sub) -> None:
    p = sub.add_parser(
        "undo", help="reverse an apply log (dry-run unless --apply; refuses when a file to "
                     "restore is missing or its original place is occupied)")
    p.add_argument("--log", help="apply log path (default <workdir>/plan/apply_log.jsonl)")
    p.add_argument("--run", help="reverse only the ops of one apply run id")
    p.add_argument("--kinds", help="comma-separated action kinds to reverse")
    p.add_argument("--apply", action="store_true",
                   help="really move the files back (default: dry run that changes nothing)")
    p.set_defaults(func=run)


def run(cfg, args) -> int:
    from ..plan.undo import undo

    log_path = args.log or os.path.join(cfg.work, "plan", "apply_log.jsonl")
    result = undo(cfg, log_path=log_path, apply=args.apply,
                  run=getattr(args, "run", None), kinds=getattr(args, "kinds", None))
    print(result.to_text(), end="")
    return 0 if result.ok else 2
