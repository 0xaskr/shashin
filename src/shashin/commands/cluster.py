"""shashin cluster: run one clusterer on one embedding set and save the sets.

The result is a ``Clustering`` under ``<workdir>/clusterings/<name>/``; nothing in
the library is touched. ``--set`` overrides a ``[cluster]`` option for this run only,
which is how parameter sweeps are driven by ``shashin evaluate``.
"""
from __future__ import annotations

import os


def add_parser(sub) -> None:
    p = sub.add_parser("cluster", help="cluster one embedding set into photo sets")
    p.add_argument("--embeddings", metavar="NAME",
                   help="embedding set under <workdir>/embeddings/ (e.g. dinov2-448)")
    p.add_argument("--algo", default="graph", help="clusterer name (default: graph)")
    p.add_argument("--name", metavar="OUT",
                   help="saved clustering name (default: <embeddings>-<algo>)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a [cluster] option for this run (repeatable)")
    p.add_argument("--list", action="store_true", help="list clusterers and their options")
    p.set_defaults(func=run)


# --------------------------------------------------------------- shared helpers
def available() -> dict[str, type]:
    """Registered clusterers, importing the built-ins (no heavy imports there)."""
    from ..cluster import base
    from ..cluster import algorithms  # noqa: F401  (registers graph/hdbscan/agglo)
    return dict(base._REGISTRY)


def known_options(name: str) -> dict[str, object]:
    """Every option ``name`` reads, with its default."""
    cls = available()[name]
    if hasattr(cls, "known_options"):
        return dict(cls.known_options())
    return {}


def typed(text: str, default):
    """Parse a command-line option value the same type as its default."""
    text = text.strip()
    if isinstance(default, bool):
        low = text.casefold()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"expected true/false, got {text!r}")
    if isinstance(default, int):
        return int(text)
    if isinstance(default, float):
        return float(text)
    return text


def parse_overrides(pairs: list[str], known: dict[str, object]) -> dict:
    """``["knn=40", "mutual=true"]`` -> validated ``{key: value}``."""
    out: dict = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"--set needs KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if key not in known:
            raise ValueError(f"unknown option {key!r}; known: {', '.join(sorted(known))}")
        try:
            out[key] = typed(value, known[key])
        except ValueError as e:
            raise ValueError(f"--set {item!r}: {e}") from None
    return out


def sweep_combos(sweeps: list[str], known: dict[str, object]) -> list[dict]:
    """Cartesian product of ``KEY=v1,v2`` sweeps, each combo a ``{key: value}`` dict."""
    import itertools
    axes: list[tuple[str, list]] = []
    for item in sweeps:
        if "=" not in item:
            raise ValueError(f"--sweep needs KEY=v1,v2[,v3], got {item!r}")
        key, values = item.split("=", 1)
        key = key.strip()
        if key not in known:
            raise ValueError(f"unknown option {key!r}; known: {', '.join(sorted(known))}")
        try:
            parsed = [typed(v, known[key]) for v in values.split(",") if v.strip() != ""]
        except ValueError as e:
            raise ValueError(f"--sweep {item!r}: {e}") from None
        axes.append((key, parsed))
    if not axes:
        return [{}]
    combo = [dict(zip((k for k, _ in axes), vals)) for vals in itertools.product(*(v for _, v in axes))]
    return combo


def combo_name(combo: dict) -> str:
    if not combo:
        return "default"
    return " ".join(f"{k}={v}" for k, v in combo.items())


def apply_overrides(cfg, overrides: dict) -> None:
    for key, value in overrides.items():
        setattr(cfg.cluster, key, value)


def _print_options(name: str) -> None:
    opts = known_options(name)
    print(f"  {name:10} " + "  ".join(f"{k}={v!r}" for k, v in opts.items()))


def run(cfg, args) -> int:
    if args.list:
        for name in sorted(available()):
            _print_options(name)
        return 0
    if not args.embeddings:
        print("cluster: --embeddings NAME is required (or --list)")
        return 2
    from ..catalog import Catalog
    from ..cluster.base import Clustering, get_clusterer
    from ..cluster.constraints import load_photo_groups
    from ..embed.base import EmbeddingSet

    emb_dir = EmbeddingSet.dir_for(cfg, args.embeddings)
    if not os.path.isdir(emb_dir):
        print(f"cluster: no embedding set at {emb_dir}")
        return 2
    if args.algo not in available():
        print(f"cluster: unknown algo {args.algo!r}; available: {', '.join(sorted(available()))}")
        return 2
    cat = Catalog.load(Catalog.default_path(cfg))
    emb = EmbeddingSet.load(emb_dir)
    cc = get_clusterer(cfg, args.algo)
    try:
        overrides = parse_overrides(args.set, cc.known_options())
    except ValueError as e:
        print(f"cluster: {e}")
        return 2
    apply_overrides(cfg, overrides)
    groups = load_photo_groups(cfg, cat)

    missing = sum(1 for p in emb.paths if cat.get(p) is None)
    print(f"embeddings {args.embeddings}: {len(emb)} rows, {int(emb.ok.sum())} valid, "
          f"{missing} not in catalog")
    print(f"algo {args.algo}: " + "  ".join(f"{k}={v!r}" for k, v in cc.params().items()))
    cl = cc.fit(emb, cat, groups)

    out = args.name or f"{args.embeddings}-{args.algo}"
    path = Clustering.dir_for(cfg, out)
    cl.save(path)
    m = cl.meta
    print(f"{m.get('clustered_images', 0)} images -> {m.get('units', 0)} photographs -> "
          f"{m.get('clusters', 0)} sets, {m.get('noise_units', 0)} noise units "
          f"({m.get('noise_rate', 0):.1%}) in {m.get('seconds', 0)}s")
    if "edges" in m:
        print(f"graph edges {m['edges']}  community {m.get('community', '')}")
    if "identity_units" in m:
        print(f"identity: {m['identity_units']} photographs with several versions; "
              f"{m.get('skipped', 0)} images skipped (excluded or unreadable)")
    print(f"clustering -> {path}")
    return 0
