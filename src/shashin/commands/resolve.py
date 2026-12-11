"""shashin resolve: decide the residual D/C folder parts by script evidence."""
from __future__ import annotations

import os


def add_parser(sub) -> None:
    p = sub.add_parser(
        "resolve",
        help="decide D/C folder parts that the clustering cannot place: identity / auto / "
             "confirm / stay / new, with a calibrated error rate")
    p.add_argument("--clustering", default="final3", metavar="NAME",
                   help="saved clustering under <workdir>/clusterings/ (default: final3)")
    p.add_argument("--embeddings", metavar="NAME", required=True,
                   help="embedding set the pair score uses (e.g. embeddinggemma2)")
    p.add_argument("--precision", type=float, default=0.97,
                   help="calibrated precision target for auto decisions (default 0.97)")
    p.add_argument("--margin", type=float, default=0.05,
                   help="minimum probability margin over the second candidate for auto")
    p.add_argument("--pair-fpr", type=float, default=0.01,
                   help="FPR of the embedding pair-score thresholds (default 0.01)")
    p.add_argument("--seed", type=int, default=0,
                   help="seed of the U-folder holdout (default 0)")
    p.add_argument("--out", metavar="DIR",
                   help="report directory (default <workdir>/resolve/<clustering>)")
    p.set_defaults(func=run)


def run(cfg, args) -> int:
    from ..catalog import Catalog
    from ..cluster.resolve import build_resolve, summary_text, write_resolve
    from ..embed.base import EmbeddingSet
    from ..embed.runner import load_complete

    emb_dir = EmbeddingSet.dir_for(cfg, args.embeddings)
    if not os.path.isdir(emb_dir):
        print(f"resolve: no embedding set at {emb_dir}")
        return 2
    try:
        emb = load_complete(cfg, args.embeddings)
    except ValueError as e:
        print(f"resolve: {e}")
        return 2
    cat = Catalog.load(Catalog.default_path(cfg))
    try:
        result = build_resolve(cfg, emb, cat, clustering_name=args.clustering,
                               precision=args.precision, margin=args.margin,
                               pair_fpr=args.pair_fpr, seed=args.seed)
    except (ValueError, FileNotFoundError) as e:
        print(f"resolve: {e}")
        return 2
    out = args.out or os.path.join(cfg.work, "resolve", args.clustering)
    files = write_resolve(result, out)
    examples = ()
    if args.clustering == "final3":
        examples = ((493, "collection part"), (193, "red cluster"))
    print(summary_text(result, examples=examples))
    print(f"report -> {out}/ ({len(files)} files)")
    return 0
