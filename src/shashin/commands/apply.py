"""shashin apply: run a reviewed plan. DRY-RUN BY DEFAULT."""
from __future__ import annotations

import os


def add_parser(sub) -> None:
    p = sub.add_parser(
        "apply", help="execute one kind of a reviewed plan (dry-run unless --apply; one "
                      "--kinds batch at a time, logged so undo can reverse it)")
    p.add_argument("--plan", help="plan directory (default <workdir>/plan)")
    p.add_argument("--kinds", help="comma-separated action kinds to execute "
                                   "(required with --apply, e.g. dup-exact,version-merge)")
    p.add_argument("--limit", type=int, default=0, help="execute at most N actions")
    p.add_argument("--apply", action="store_true",
                   help="really change files (default: dry run that changes nothing)")
    p.add_argument("--log", help="apply log path (default <plan>/apply_log.jsonl)")
    p.add_argument("--approved", metavar="FILE",
                   help="actions marked 'confirm' run only when their id is listed in FILE "
                        "(one id per line, '#' starts a comment)")
    p.add_argument("--accept", metavar="CHECK_ID", action="append", default=[],
                   help="accept one failed review invariant (repeatable; recorded in the log)")
    p.add_argument("--catalog", help="catalog path (default <workdir>/catalog.jsonl when "
                                     "present); apply checks the configured exclude list with it")
    p.set_defaults(func=run)


def run(cfg, args) -> int:
    from ..catalog import Catalog
    from ..plan.apply import read_approved, run as run_apply
    from ..plan.model import Plan

    plan_dir = args.plan or os.path.join(cfg.work, "plan")
    if not os.path.isdir(plan_dir):
        print(f"no plan directory at {plan_dir}")
        return 2
    plan = Plan.load(plan_dir)
    log_path = args.log or os.path.join(plan_dir, "apply_log.jsonl")
    approved = set()
    if args.approved:
        try:
            approved = read_approved(args.approved)
        except OSError as exc:
            print(f"cannot read the approvals file: {exc}")
            return 2
    catalog = None
    cat_path = args.catalog or Catalog.default_path(cfg)
    if os.path.isfile(cat_path):
        catalog = Catalog.load(cat_path)
    result = run_apply(cfg, plan, kinds=args.kinds, apply=args.apply,
                       limit=args.limit or None, log_path=log_path, plan_dir=plan_dir,
                       approved=approved, accept=args.accept or (), catalog=catalog)
    print(result.to_text(), end="")
    return 0 if result.ok else 2
