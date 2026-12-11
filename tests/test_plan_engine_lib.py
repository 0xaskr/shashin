"""Shared helpers for the plan-engine tests (synthetic tmp libraries only).

Deliberately pytest-free: the same test modules also run under the plain Windows
Python, where pytest is not installed (``scratch/planner/run_win_tests.py``).
"""
import json
import os
import shutil
import tempfile

from shashin.catalog import Catalog, MediaFile
from shashin.config import Config
from shashin.plan.model import Action, Op, Plan

LIB = "lib"
QUAR = "quar"

AI = "CoserA/AI"          # a folder the config excludes; every sandbox has one


def raisesthat(fn, exc, what=""):
    """Assert that ``fn`` raises ``exc``; return the exception."""
    try:
        fn()
    except exc as e:  # noqa: PERF203 - a tiny test helper
        return e
    raise AssertionError(f"expected {exc.__name__} {what}".strip())


def mkcat(rels, sizes=None, kinds=None, cfg=None):
    """A Catalog from relative paths; kind from the config's extensions."""
    cfg = cfg or Config()
    sizes = sizes or {}
    kinds = kinds or {}
    return Catalog(MediaFile(rel=r, kind=kinds.get(r) or cfg.kind_of(r),
                             size=sizes.get(r, 100)) for r in rels)


def act(ident, kind, ops, reason="test reason", folder="", severity="auto", data=None):
    return Action(id=ident, kind=kind, reason=reason, ops=list(ops), folder=folder,
                  severity=severity, data=data or {})


def mv(src, dst, src_area=LIB, dst_area=LIB, role="media", keeper=None, why=None,
       size=None):
    return Op("move", src, dst, src_area=src_area, dst_area=dst_area, role=role,
              keeper=keeper, why=why, size=size)


def rn(src, dst, role="media", keeper=None, why=None, size=None, tmp=False):
    return Op("rename", src, dst, role=role, keeper=keeper, why=why, size=size,
              tmp=tmp)


def mkdir(dst, area=LIB):
    return Op("mkdir", "", dst, dst_area=area, role="dir")


def rmdir(rel, area=LIB):
    return Op("rmdir", rel, rel, src_area=area, dst_area=area, role="dir")


def plan_of(actions, sort=False):
    p = Plan(actions=list(actions))
    if sort:
        p.sort()
    return p


def counts_meta(plan):
    return dict(plan.counts())


def plan_meta(plan, **extra):
    """A plan_meta dict with correct counts and the supplied extra keys."""
    meta = dict(plan.counts())
    meta.update(extra)
    return meta


def write_ok_report(plan_dir: str, plan: Plan | None = None, ok: bool = True,
                    failed=()) -> str:
    """Write the review report apply expects; a fake one for executor tests.

    ``failed`` lists invariant ids reported as FAIL (so the report is not ok).
    The hash is the real sha256 over plan.jsonl + plan_meta.json.
    """
    from shashin.plan.review import plan_hash
    plan_dir = os.path.abspath(plan_dir)
    if plan is not None:
        os.makedirs(plan_dir, exist_ok=True)
        plan.save(plan_dir)
    failed = list(failed)
    checks = [{"id": cid, "title": "", "status": "fail", "detail": "", "counts": {},
               "examples": []} for cid in failed]
    doc = {"ok": bool(ok and not failed), "checks": checks,
           "plan_sha256": plan_hash(plan_dir) or "",
           "passed": 11 - len(failed), "failed": len(failed), "n/a": 0,
           "checks_count": 11}
    path = os.path.join(plan_dir, "review_report.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    with open(os.path.join(plan_dir, "review_report.txt"), "w", encoding="utf-8") as f:
        f.write("fake review report for an executor test\n")
    return path


def write_approvals(path: str, ids) -> str:
    with open(path, "w", encoding="utf-8") as f:
        f.write("# actions the owner confirmed\n")
        for i in ids:
            f.write(f"{i}   # confirmed\n")
    return path


class Sandbox:
    """A throwaway library + quarantine + workdir under the system temp dir."""

    def __init__(self):
        self.root = tempfile.mkdtemp(prefix="shashin-plan-test-")
        self.lib = os.path.join(self.root, "library")
        self.quar = os.path.join(self.root, "quarantine")
        self.work = os.path.join(self.root, "work")
        for d in (self.lib, self.quar, self.work):
            os.makedirs(d, exist_ok=True)
        self.cfg = Config(library=self.lib, quarantine=self.quar, workdir=self.work)
        self.cfg.exclude = [AI]
        self.write(f"{AI}/keep.jpg", b"protected")

    # -- paths
    def base(self, area=LIB):
        return self.lib if area == LIB else self.quar

    def path(self, rel, area=LIB):
        return os.path.join(self.base(area), *rel.replace("\\", "/").split("/"))

    def plan_dir(self):
        return os.path.join(self.work, "plan")

    def log(self):
        return os.path.join(self.plan_dir(), "apply_log.jsonl")

    # -- content
    def write(self, rel, data=None, area=LIB):
        p = self.path(rel, area)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data if isinstance(data, bytes) else (rel + "\n").encode("utf-8"))
        return p

    def write_many(self, rels, area=LIB):
        for r in rels:
            self.write(r, area=area)

    def read(self, rel, area=LIB):
        with open(self.path(rel, area), "rb") as f:
            return f.read()

    def exists(self, rel, area=LIB):
        return os.path.exists(self.path(rel, area))

    # -- snapshots (case-sensitive names included)
    def files(self):
        out = {}
        for area, base in ((LIB, self.lib), (QUAR, self.quar)):
            for folder, _dirs, names in os.walk(base):
                for n in names:
                    p = os.path.join(folder, n)
                    rel = os.path.relpath(p, base).replace(os.sep, "/")
                    with open(p, "rb") as f:
                        out[(area, rel)] = f.read()
        return out

    def dirs(self):
        out = set()
        for area, base in ((LIB, self.lib), (QUAR, self.quar)):
            for folder, _dirs, _names in os.walk(base):
                rel = os.path.relpath(folder, base).replace(os.sep, "/")
                if rel != ".":
                    out.add((area, rel))
        return out

    def rels(self):
        return sorted(rel for (_area, rel) in self.files())

    def catalog(self):
        """Catalog of the files currently on disk (sizes and kinds from the config)."""
        files = [MediaFile(rel=rel, size=len(data), kind=self.cfg.kind_of(rel))
                 for (area, rel), data in self.files().items() if area == LIB]
        return Catalog(files)

    # -- apply gate
    def approve(self, plan, ok=True, failed=(), **extra):
        """Save the plan and a fake review report apply accepts."""
        meta = dict(plan.meta or {})
        meta.update(extra)
        plan.meta = meta
        return write_ok_report(self.plan_dir(), plan, ok=ok, failed=failed)

    def cleanup(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.cleanup()
        return False
