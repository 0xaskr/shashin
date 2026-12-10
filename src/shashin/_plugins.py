"""Import every module of a package, so modules register themselves by being present.

Used by ``embed.backends``, ``cluster.algorithms`` and ``commands``. Adding a backend,
an algorithm or a subcommand means adding one file and nothing else. A module that
fails to import (missing optional dependency, or a half-written file during
development) is skipped with a warning instead of breaking every other command.
"""
from __future__ import annotations

import importlib
import pkgutil
import warnings


def import_all(pkg_name: str, pkg_path) -> list[str]:
    loaded = []
    for m in sorted(pkgutil.iter_modules(pkg_path), key=lambda m: m.name):
        if m.name.startswith("_"):
            continue
        full = f"{pkg_name}.{m.name}"
        try:
            importlib.import_module(full)
            loaded.append(full)
        except Exception as e:  # noqa: BLE001 - report and keep the rest usable
            warnings.warn(f"skipping {full}: {type(e).__name__}: {e}", RuntimeWarning, stacklevel=2)
    return loaded
