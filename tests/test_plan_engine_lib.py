"""Shared helpers for the plan-engine tests (synthetic tmp libraries only).

Deliberately pytest-free: the same test modules also run under the plain Windows
Python, where pytest is not installed (``scratch/planner/run_win_tests.py``).
"""
import os
import shutil
import tempfile

from shashin.catalog import Catalog, MediaFile
from shashin.config import Config
from shashin.plan.model import Action, Op, Plan

LIB = "lib"
QUAR = "quar"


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


def mv(src, dst, src_area=LIB, dst_area=LIB, role="media", keeper=None):
    return Op("move", src, dst, src_area=src_area, dst_area=dst_area, role=role,
              keeper=keeper)


def rn(src, dst, role="media", keeper=None):
    return Op("rename", src, dst, role=role, keeper=keeper)


def mkdir(dst, area=LIB):
    return Op("mkdir", "", dst, dst_area=area, role="dir")


def plan_of(actions, sort=False):
    p = Plan(actions=list(actions))
    if sort:
        p.sort()
    return p


def counts_meta(plan):
    return dict(plan.counts())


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

    # -- paths
    def base(self, area=LIB):
        return self.lib if area == LIB else self.quar

    def path(self, rel, area=LIB):
        return os.path.join(self.base(area), *rel.replace("\\", "/").split("/"))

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

    def cleanup(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.cleanup()
        return False
