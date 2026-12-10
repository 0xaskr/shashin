"""Import every module of a package, so modules register themselves by being present.

Used by ``embed.backends``, ``cluster.algorithms`` and ``commands``. Adding a backend,
an algorithm or a subcommand means adding one file and nothing else.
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
        except ImportError as e:  # an optional dependency is missing at import time
            warnings.warn(f"skipping {full}: {e}", RuntimeWarning, stacklevel=2)
    return loaded
