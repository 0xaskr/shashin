"""shashin affinity: per-image user-folder match for download/collection images.

Read-only with respect to the library; writes ``calibration.json``,
``image_match.csv``, ``folder_affinity.csv`` and ``pair_affinity.csv`` under
``<workdir>/affinity/<NAME>/``. The builder uses this to gate moves of D/C originals
by image-level and folder-pair evidence instead of by the (sometimes over-merged)
cluster they happen to sit in.
"""
from __future__ import annotations

import os


def add_parser(sub) -> None:
    p = sub.add_parser("affinity",
                       help="calibrate + tabulate per-image and per-folder-pair "
                            "user-folder affinity for download/collection images")
    p.add_argument("--embeddings", metavar="NAME", required=True,
                   help="embedding set under <workdir>/embeddings/ (e.g. embeddinggemma2)")
    p.add_argument("--fpr", type=float, default=0.02,
                   help="allowed share of negative pairs above tau for the image match "
                        "(default 0.02)")
    p.add_argument("--k", type=int, default=50,
                   help="kNN neighbours in the user-only index (default 50)")
    p.add_argument("--clustering", default="final", metavar="NAME",
                   help="clustering that supplies the (D/C part, U folder) pairs "
                        "(default: final; use final3)")
    p.add_argument("--pair-fpr", type=float, default=0.01,
                   help="FPR the pair-score threshold is calibrated to (default 0.01)")
    p.add_argument("--pair-seed", type=int, default=0,
                   help="seed of the pair calibration halves/subsamples (default 0)")
    p.add_argument("--pair-min-images", type=int, default=8,
                   help="only U folders with at least this many images are used for "
                        "pair calibration (default 8)")
    p.add_argument("--out", metavar="DIR",
                   help="report directory (default <workdir>/affinity/<embeddings>)")
    p.set_defaults(func=run)


def run(cfg, args) -> int:
    from ..catalog import Catalog
    from ..cluster.affinity import build_affinity, summary_text, write_affinity
    from ..cluster.constraints import load_photo_groups
    from ..embed.base import EmbeddingSet

    emb_dir = EmbeddingSet.dir_for(cfg, args.embeddings)
    if not os.path.isdir(emb_dir):
        print(f"affinity: no embedding set at {emb_dir}")
        return 2
    from ..embed.runner import load_complete
    try:
        emb = load_complete(cfg, args.embeddings)
    except ValueError as e:
        print(f"affinity: {e}")
        return 2
    cat = Catalog.load(Catalog.default_path(cfg))
    groups = load_photo_groups(cfg, cat)
    print(f"embeddings {args.embeddings}: {len(emb)} rows, {int(emb.ok.sum())} valid; "
          f"{len(groups)} images in verified photograph groups")
    try:
        result = build_affinity(cfg, emb, cat, groups, fpr=args.fpr, k=args.k,
                                clustering_name=args.clustering,
                                pair_fpr=args.pair_fpr, pair_seed=args.pair_seed,
                                pair_min_images=args.pair_min_images)
    except ValueError as e:
        print(f"affinity: {e}")
        return 2
    out = args.out or os.path.join(cfg.work, "affinity", args.embeddings)
    files = write_affinity(result, out)
    print(summary_text(result))
    print(f"report -> {out}/ ({len(files)} files)")
    return 0
