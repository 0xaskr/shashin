"""shashin embed: embed catalog images with a backend (incremental).

Prints progress and a summary; the library itself is only read (image files) and
nothing is written outside ``<workdir>/embeddings/<name>/``.
"""
from __future__ import annotations

import os
import sys
import time


def add_parser(sub) -> None:
    p = sub.add_parser("embed", help="embed catalog images with an embedding backend (incremental)")
    p.add_argument("--backend", help="embedding backend (default: cfg.embed.backend)")
    p.add_argument("--model", help="model id or local path (default: the backend's)")
    p.add_argument("--name", help="embedding-set name under <workdir>/embeddings/ "
                                  "(default: backend name, plus a model slug when non-default)")
    p.add_argument("--folder", help="only images under this library-relative folder")
    p.add_argument("--limit", type=int, help="embed at most N images after filtering")
    p.add_argument("--list", action="store_true", help="list available backends and their default models")
    p.set_defaults(func=run)


def run(cfg, args) -> int:
    from ..embed import available, get_backend

    if args.list:
        print(f"{'backend':16} {'default model':50} modalities")
        for name in available():
            b = get_backend(cfg, name)
            print(f"{name:16} {(b.model_id or '-'):50} {','.join(b.modalities)}")
        return 0

    from ..catalog import Catalog
    from ..embed.base import EmbeddingSet
    from ..embed.runner import embed_catalog

    if args.model:
        cfg.embed.model = args.model
    backend = get_backend(cfg, args.backend)

    cat_path = Catalog.default_path(cfg)
    if not os.path.exists(cat_path):
        print(f"embed: no catalog at {cat_path}; run 'shashin scan' first", file=sys.stderr)
        return 1
    cat = Catalog.load(cat_path)

    from ..tiers import require_excludes
    try:  # a typo in `exclude` must not silently embed the excluded folder
        require_excludes(cfg, cat)
    except ValueError as e:
        print(f"embed: {e}", file=sys.stderr)
        return 1

    rels = None
    if args.folder:
        from .. import paths as P
        folder = P.rel(args.folder)
        rels = [f.rel for f in cat if f.kind == "image" and P.is_under(f.rel, folder)]
        if not rels:
            print(f"embed: no catalog images under '{folder}'", file=sys.stderr)
            return 1

    print(f"backend {backend.name}, model {backend.model_id}, {len(cat)} catalog files")
    t0 = time.time()
    state = {"last": 0.0}

    def progress(done: int, total: int) -> None:
        now = time.time()
        if done >= total or now - state["last"] >= 2.0:
            state["last"] = now
            rate = done / max(now - t0, 1e-6)
            print(f"  {done}/{total}  {rate:.1f} img/s", flush=True)

    try:  # load before decoding anything, so a bad model fails fast
        backend.load()
    except Exception as e:  # noqa: BLE001 - report the reason instead of a traceback
        print(f"embed: cannot load backend '{backend.name}': {type(e).__name__}: {e}", file=sys.stderr)
        return 1

    es: EmbeddingSet
    try:
        es = embed_catalog(cfg, cat, backend, name=args.name, rels=rels,
                           limit=args.limit, progress=progress)
    except RuntimeError as e:  # e.g. a dead DataLoader worker; the checkpoint is kept
        print(f"\nembed: {e}", file=sys.stderr)
        return 1
    folder = EmbeddingSet.dir_for(cfg, es.meta.get("name") or backend.name)
    elapsed = time.time() - t0
    rate = es.meta.get("count", 0) / max(elapsed, 1e-6)
    if es.meta.get("derived_name"):
        print(f"\nnote: no complete '{es.meta.get('base_name')}' set found, so this subset run was "
              f"written to the derived name '{es.meta.get('name')}' and marked partial "
              f"(meta.partial=true). Rerun without --folder/--limit to build the complete set.")
    elif es.meta.get("merged"):
        print(f"\nnote: subset merged into the existing complete '{es.meta.get('name')}' set; "
              f"all other rows were kept.")
    print(f"\n{es.meta.get('count', 0)} images -> {folder}")
    print(f"  embedded {es.meta.get('embedded', 0)}, reused {es.meta.get('reused', 0)}, "
          f"failed {es.meta.get('failed', 0)}, dim {backend.dim}")
    print(f"  {elapsed:.1f}s, {rate:.1f} img/s")
    if es.meta.get("legacy_reuse"):
        print("  note: rows were reused from a set built before the preprocessing key existed")
    return 0
