"""shashin photos: which files are versions of one photograph, and which one to keep.

Builds the photograph grouping from the evidence that already exists (the earlier
scan's verified pairs and the catalog's full-content hashes), optionally verifies the
candidate pairs the earlier scan never looked at, optionally measures missing quality
metrics, and writes ``<workdir>/photos/groups.csv`` and ``kept_apart.csv``.

Read-only: it reads library files to verify or measure them and writes only into the
work directory (and the catalog, when new quality metrics are added).
"""
from __future__ import annotations

import os
from collections import Counter


def add_parser(sub) -> None:
    p = sub.add_parser(
        "photos",
        help="group files that are versions of one photograph and rank the best version; "
             "writes <workdir>/photos/groups.csv + kept_apart.csv")
    p.add_argument("--from-legacy", action="store_true",
                   help="use the earlier verified pairs only (default when --verify-new is absent)")
    p.add_argument("--verify-new", action="store_true",
                   help="also verify candidate pairs from the embeddings that the earlier scan never covered")
    p.add_argument("--quality", action="store_true",
                   help="measure quality metrics for group members that have none yet")
    p.add_argument("--workers", type=int, default=4,
                   help="processes for --verify-new and threads for --quality (default 4)")
    p.add_argument("--k", type=int, default=50,
                   help="SSCD neighbours per file when forming candidate pairs (default 50)")
    p.add_argument("--limit", type=int, default=0, help="verify at most N new pairs (0 = all)")
    p.add_argument("--catalog", help="catalog path (default <workdir>/catalog.jsonl)")
    p.add_argument("--out", help="output folder (default <workdir>/photos)")
    p.set_defaults(func=run)


def run(cfg, args) -> int:
    from .. import paths as P
    from ..catalog import Catalog
    from ..photos.base import PhotoGroups
    from ..photos.candidates import candidate_pairs
    from ..photos.groups import build_groups
    from ..photos.legacy_import import load_legacy_verdicts
    from ..photos.quality import fill_quality
    from ..photos.verify import verify_many

    cat_path = args.catalog or Catalog.default_path(cfg)
    if not os.path.exists(cat_path):
        print(f"no catalog at {cat_path}; run 'shashin scan' or 'shashin import-legacy' first")
        return 2
    cat = Catalog.load(cat_path)
    n_img = sum(1 for f in cat if f.kind == "image")
    exclude = [e for e in (cfg.exclude or ()) if e]
    n_excl = sum(1 for f in cat if f.kind == "image" and any(P.is_under(f.rel, e) for e in exclude))
    print(f"catalog: {len(cat)} files, {n_img} images, {n_excl} images in excluded folders")

    stats = Counter()
    verdicts: list = []

    # 1. the earlier run's verified pairs: the baseline needs no re-verification
    legacy = []
    if cfg.legacy_dir:
        legacy_stats: Counter = Counter()
        legacy = load_legacy_verdicts(cfg, cfg.legacy_dir, stats=legacy_stats)
        if legacy_stats["rows"]:
            print(f"legacy pairs: {legacy_stats['rows']} rows, "
                  f"{legacy_stats['excluded_pairs']} in excluded folders dropped, "
                  f"{len(legacy)} usable")
        else:
            print(f"legacy pairs: none found under {cfg.legacy_dir}")
    verdicts.extend(legacy)

    # 2. optionally verify the candidate pairs the earlier scan never looked at
    if args.verify_new:
        from ..embed.base import EmbeddingSet
        emb_dir = EmbeddingSet.dir_for(cfg, "sscd-legacy")
        if not os.path.isdir(emb_dir):
            print(f"no embeddings at {emb_dir}; run 'shashin import-legacy' first")
            return 2
        emb = EmbeddingSet.load(emb_dir)
        covered = {(min(a, b), max(a, b)) for a, b, _v in legacy}
        kw = dict(k=args.k, exclude=cfg.exclude,
                  device=getattr(cfg.embed, "device", "auto"))
        try:
            cands = candidate_pairs(emb, cfg.photos.candidate_cosine, **kw)
        except Exception as e:  # noqa: BLE001 - a busy GPU must not stop the run
            print(f"  candidate search on '{kw['device']}' failed ({type(e).__name__}: {e}); "
                  f"retrying on CPU")
            kw["device"] = "cpu"
            cands = candidate_pairs(emb, cfg.photos.candidate_cosine, **kw)
        new = [(a, b) for a, b, _c in cands if (min(a, b), max(a, b)) not in covered]
        # byte-identical files are already known to be the same photograph: the full
        # hash proves it, so verifying them would only cost time
        imgs = {f.rel: f for f in cat if f.kind == "image"}
        to_verify: list[tuple[str, str]] = []
        identical = missing = 0
        for a, b in new:
            fa, fb = imgs.get(a), imgs.get(b)
            if fa is None or fb is None:
                missing += 1
            elif fa.hash and fa.hash == fb.hash:
                identical += 1
            else:
                to_verify.append((a, b))
        print(f"candidates: {len(cands)} pairs at cosine >= {cfg.photos.candidate_cosine}, "
              f"{len(new)} not covered by legacy")
        print(f"  {identical} already byte-identical (full hash), {missing} with a member "
              f"not in the catalog, {len(to_verify)} to verify")
        if args.limit:
            to_verify = to_verify[:args.limit]
        if to_verify:
            got = verify_many(cfg, to_verify, workers=max(1, args.workers))
            rel = Counter(v.relation for _a, _b, v in got)
            print(f"verified {len(got)} new pairs: "
                  + ", ".join(f"{k} {rel[k]}" for k in sorted(rel)))
            verdicts.extend(got)
        else:
            print("  nothing new to verify")

    # 3. optional quality measurement for the members that have no metrics yet
    pg = build_groups(cfg, cat, verdicts, stats=stats)
    if args.quality:
        members = [r for ms in pg.multi().values() for r in ms]
        qstats = Counter()
        fill_quality(cfg, cat, members, workers=max(1, args.workers), stats=qstats)
        print(f"quality: {qstats['filled']} measured, {qstats['already']} already had metrics, "
              f"{qstats['error']} errors")
        if qstats["filled"]:
            cat.save(cat_path)
            print(f"catalog updated -> {cat_path}")
            stats = Counter()
            pg = build_groups(cfg, cat, verdicts, stats=stats)

    # 4. write and report
    out = args.out or PhotoGroups.dir_for(cfg)
    pg.save(out)
    multi = pg.multi()
    n_kept_apart = Counter(row.get("relation", "") for row in pg.kept_apart)
    print(f"same edges used: {stats['same_edges']}, exact-hash groups: {stats['exact_groups']}")
    print(f"groups: {stats['groups']} ({len(multi)} with >= 2 files, "
          f"{stats['files_in_multi']} files in them)")
    print(f"kept apart: crop {n_kept_apart.get('same', 0)}, edit {n_kept_apart.get('edit', 0)}, "
          f"different {n_kept_apart.get('different', 0)}")
    if stats["missing_pair_members"] or stats["error_pairs"]:
        print(f"skipped pairs: {stats['missing_pair_members']} with a member that is not "
              f"a catalog image, {stats['error_pairs']} without a usable verdict")
    print(f"-> {out}")
    return 0
