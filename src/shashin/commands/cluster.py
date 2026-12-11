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
    p.add_argument("--fuse", metavar="NAMES",
                   help="fuse these embedding sets (comma separated, e.g. dinov2,siglip) into "
                        "one L2-normalised concatenation and cluster that instead")
    p.add_argument("--fused-name", metavar="NAME",
                   help="name of the created fused embedding set (default fused-<initials>)")
    p.add_argument("--algo", default="graph", help="clusterer name (default: graph)")
    p.add_argument("--name", metavar="OUT",
                   help="saved clustering name (default: <embeddings>-<algo>)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a [cluster] option for this run (repeatable)")
    p.add_argument("--owner-must-link", action="store_true",
                   help="C1: force each owner (U) leaf folder into one unit "
                        "(graph option owner_must_link)")
    p.add_argument("--holdout", type=float, metavar="FRACTION",
                   help="hide this seeded share of each owner folder from the must-link "
                        "(graph option holdout; use --holdout 0.2, evaluate with the same split)")
    p.add_argument("--holdout-seed", type=int, metavar="N",
                   help="seed of the --holdout split (graph option holdout_seed)")
    p.add_argument("--list", action="store_true", help="list clusterers and their options")
    p.set_defaults(func=run)


# --------------------------------------------------------------- shared helpers
def available() -> dict[str, type]:
    """Registered clusterers, importing the built-ins (no heavy imports there)."""
    from ..cluster.base import available_clusterers
    return available_clusterers()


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


def _stamp(path: str, **counts) -> dict:
    """Path plus mtime (and counts) so a saved clustering records its inputs."""
    out = {"path": path}
    try:
        out["mtime"] = int(os.path.getmtime(path))
    except OSError:
        out["mtime"] = None
    out.update(counts)
    return out


def inputs_meta(cfg, cat, emb, emb_name: str, groups: dict[str, str]) -> dict:
    """The embedding set and the catalog / photos-group stamps a clustering was built from."""
    from ..catalog import Catalog
    cat_path = Catalog.default_path(cfg)
    groups_path = os.path.join(cfg.work, "photos", "groups.csv")
    groups_meta = (_stamp(groups_path, images=len(groups))
                   if os.path.exists(groups_path) else None)
    return {
        "embeddings": {
            "name": emb_name,
            "rows": len(emb),
            "valid": int(emb.ok.sum()),
            "backend": emb.meta.get("backend"),
            "model": emb.meta.get("model"),
            "dim": int(emb.vectors.shape[1]) if emb.vectors.ndim == 2 else 0,
            "created": emb.meta.get("created"),
        },
        "catalog": _stamp(cat_path, files=len(cat)),
        "photo_groups": groups_meta,
    }


def run(cfg, args) -> int:
    if args.list:
        for name in sorted(available()):
            _print_options(name)
        return 0
    if not args.embeddings and not args.fuse:
        print("cluster: --embeddings NAME or --fuse SETS is required (or --list)")
        return 2
    from ..catalog import Catalog
    from ..cluster.base import Clustering, get_clusterer
    from ..cluster.constraints import load_photo_groups
    from ..embed.base import EmbeddingSet

    if args.algo not in available():
        print(f"cluster: unknown algo {args.algo!r}; available: {', '.join(sorted(available()))}")
        return 2
    if args.fuse:
        from ..cluster.fuse import build_fused, short_name
        names = [x.strip() for x in args.fuse.split(",") if x.strip()]
        if len(names) < 2:
            print("cluster: --fuse needs at least two embedding sets")
            return 2
        set_name = args.fused_name or f"fused-{short_name(names)}"
        emb = build_fused(cfg, names, set_name)
        emb_name = set_name
        print(f"fused {', '.join(names)} -> {emb_name}: {len(emb)} images, "
              f"dim {emb.meta.get('dim')}, {int(emb.ok.sum())} valid")
    else:
        emb_dir = EmbeddingSet.dir_for(cfg, args.embeddings)
        if not os.path.isdir(emb_dir):
            print(f"cluster: no embedding set at {emb_dir}")
            return 2
        from ..embed.runner import load_complete
        try:
            emb = load_complete(cfg, args.embeddings)
        except ValueError as e:
            print(f"cluster: {e}")
            return 2
        emb_name = args.embeddings
    cat = Catalog.load(Catalog.default_path(cfg))
    cc = get_clusterer(cfg, args.algo)
    known = cc.known_options()
    try:
        overrides = parse_overrides(args.set, known)
    except ValueError as e:
        print(f"cluster: {e}")
        return 2
    cli: dict = {}
    if args.owner_must_link:
        cli["owner_must_link"] = True
    if args.holdout is not None:
        cli["holdout"] = float(args.holdout)
    if args.holdout_seed is not None:
        cli["holdout_seed"] = int(args.holdout_seed)
    for key in cli:
        if key not in known:
            print(f"cluster: this flag needs the graph clusterer's '{key}' option; "
                  f"{args.algo} does not have it")
            return 2
    apply_overrides(cfg, {**overrides, **cli})
    groups = load_photo_groups(cfg, cat)

    missing = sum(1 for p in emb.paths if cat.get(p) is None)
    print(f"embeddings {emb_name}: {len(emb)} rows, {int(emb.ok.sum())} valid, "
          f"{missing} not in catalog")
    print(f"algo {args.algo}: " + "  ".join(f"{k}={v!r}" for k, v in cc.params().items()))
    cl = cc.fit(emb, cat, groups)
    cl.meta["inputs"] = inputs_meta(cfg, cat, emb, emb_name, groups)

    out = args.name or f"{emb_name}-{args.algo}"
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
    if m.get("owner_must_link"):
        print(f"owner must-link: {m.get('must_link_folders', 0)} U leaf folders -> one unit each; "
              f"holdout {m.get('holdout', 0):.0%} ({m.get('holdout_images', 0)} images)")
    print(f"clustering -> {path}")
    return 0
