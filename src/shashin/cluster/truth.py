"""Ground-truth sets taken from the owner's own folders.

The owner's user folders (tier U) are the only place where a *set* is labelled by a
human. A leaf user folder that holds enough photographs and is not known to hold
several sets is taken as one true set. Everything else (downloads, collections,
excluded folders, folders too small to judge) is *unlabelled*: it is what clustering
has to pull together, and evaluation never penalises it either way.

The folder tier and the ``multi_set_dirs.txt`` knowledge come from ``shashin.tiers``;
this module only turns them into labels. Real folder names never enter the
repository: they live in the work directory artefacts that ``evaluate`` writes.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .. import paths as P
from ..tiers import C, D, X, Tiers, TierContext

MIN_TRUTH = 5          # fewer photographs in a folder is not enough evidence for a set


@dataclass
class Truth:
    """Labels from the owner's folders.

    ``label_of`` maps a relative path to the label of its true set (the folder it was
    labelled from); ``sets`` maps every label to its member paths. ``unlabeled`` maps
    the remaining images to the reason they cannot be judged (a tier or a U-folder
    case), which the cross-folder evaluation uses to tell downloads from collections.
    """

    label_of: dict[str, str] = field(default_factory=dict)
    sets: dict[str, list[str]] = field(default_factory=dict)
    unlabeled: dict[str, str] = field(default_factory=dict)
    reason_of_folder: dict[str, str] = field(default_factory=dict)
    folder_tier: dict[str, str] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------- views
    @property
    def labelled(self) -> set[str]:
        return set(self.label_of)

    def labels(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.sets.items()}

    def unlabeled_of_tier(self, tier: str) -> dict[str, str]:
        """Unlabelled images whose folder has this tier (D/C are the unlabelled masses)."""
        return {r: why for r, why in self.unlabeled.items() if self.folder_tier.get(P.parent(r)) == tier}

    def summary(self) -> str:
        m = self.meta
        counts = Counter(self.unlabeled.values())
        parts = [f"{len(self.sets)} truth sets ({m.get('labelled_images', 0)} images)"]
        parts += [f"{why}: {n}" for why, n in sorted(counts.items())]
        return "; ".join(parts)


def folder_tiers(cfg, catalog) -> tuple[Tiers, TierContext]:
    """Tiers and their catalog context for one library (cheap, no file access)."""
    ctx = TierContext.load(cfg, catalog)
    return Tiers(cfg, ctx), ctx


def truth_sets(cfg, catalog, tiers: Tiers | None = None, ctx: TierContext | None = None,
               min_images: int = MIN_TRUTH, include_parents: bool = True,
               split_days_gap: int | None = None) -> Truth:
    """Build the truth from user folders.

    Rules, in order:

    * excluded (X) folders and everything in them are not labelled;
    * a **leaf** user folder with at least ``min_images`` images is one true set;
    * a user folder that holds subfolders of its own (tier U) is a multi-set container:
      its own images are not labelled, the subfolders are judged on their own;
    * a user folder that only has download/collection subfolders (a download of the
      same set put inside the owner's set folder) is still one set: its images are
      labelled when ``include_parents`` (the default);
    * a folder listed in ``multi_set_dirs.txt`` is never labelled.

    Downloads (D) and collections (C) are reported as unlabelled, with their tier, so
    clustering can be checked on what it manages to pull into a labelled set.

    ``split_days_gap`` adds a second, stricter reading: a folder whose photographs
    fall into more than one capture-day group (days more than ``split_days_gap`` apart)
    is split into one truth set per group, because by the project's definition one set
    is one shoot. Images without a real capture time cannot be placed in a group and
    become unlabelled (reason ``no-time``) in that mode.
    """
    if tiers is None:
        tiers = Tiers(cfg, ctx) if ctx is not None else folder_tiers(cfg, catalog)[0]
    if ctx is None:
        ctx = TierContext.load(cfg, catalog)
    by_folder: dict[str, int] = Counter(f.folder for f in catalog.images())
    multi = {P.key(d) for d in ctx.multi_set}
    folders = sorted(by_folder)

    # folders that are (strict) ancestors of a folder of their own tier U
    has_u_child: set[str] = set()
    for d in folders:
        if tiers.of(d) == "U":
            has_u_child.update(P.ancestors(d + "/x")[:-1])

    out = Truth()
    for d in folders:
        n = by_folder[d]
        tier = tiers.of(d)
        out.folder_tier[d] = tier
        if not d:
            why = "root"
        elif tier == X or tiers.excluded(d):
            why = "excluded"
        elif tier == D:
            why = "download"
        elif tier == C:
            why = "collection"
        elif P.key(d) in multi:
            why = "multi-set"
        elif d not in ctx.parents:                       # leaf user folder
            why = "" if n >= min_images else "small"
        elif d in has_u_child:                           # user multi-set container
            why = "parent-has-sets"
        elif include_parents and n >= min_images:        # U folder with only D/C children
            why = ""
        elif n < min_images:
            why = "small"
        else:
            why = "parent"
        out.reason_of_folder[d] = why
        rels = sorted(f.rel for f in catalog.images(d))
        if why:
            for r in rels:
                out.unlabeled[r] = why
        else:
            out.sets[d] = rels
            for r in rels:
                out.label_of[r] = d

    if split_days_gap is not None:
        _split_days(out, int(split_days_gap), catalog)

    counts = Counter(out.unlabeled.values())
    out.meta = {
        "min_images": min_images,
        "include_parents": include_parents,
        "split_days_gap": split_days_gap,
        "labelled_sets": len(out.sets),
        "labelled_images": len(out.label_of),
        "unlabelled_images": len(out.unlabeled),
        "unlabelled": dict(sorted(counts.items())),
        "multi_set_folders": len(ctx.multi_set),
    }
    if catalog is not None:
        out.meta.update(_day_spread(cfg, catalog, out))
    return out


def _day_spread(cfg, catalog, truth: Truth) -> dict:
    """How many truth sets span several capture-day groups (a recall driver)."""
    from .constraints import day_groups, day_ordinal, parse_taken
    gap = int(getattr(getattr(cfg, "cluster", None), "max_day_gap", 2)) if cfg is not None else 2
    multi = 0
    for rels in truth.sets.values():
        days = set()
        for r in rels:
            f = catalog.get(r)
            d = day_ordinal(parse_taken(f.taken if f else ""))
            if d >= 0:
                days.add(d)
        if len(set(day_groups(days, gap).values())) > 1:
            multi += 1
    return {"max_day_gap": gap, "multi_day_sets": multi}


def _split_days(truth: Truth, gap: int, catalog) -> None:
    """Split labelled folders by capture-day group (one set = one shoot)."""
    from .constraints import day_groups, day_ordinal, parse_taken

    sets: dict[str, list[str]] = {}
    label_of: dict[str, str] = {}
    unlabeled = dict(truth.unlabeled)
    for label, rels in truth.sets.items():
        day = {}
        for r in rels:
            f = catalog.get(r) if catalog is not None else None
            day[r] = day_ordinal(parse_taken(f.taken if f else ""))
        timed = {r: d for r, d in day.items() if d >= 0}
        groups = day_groups(timed.values(), gap)
        split = len(set(groups.values())) > 1
        for r, d in day.items():
            if d < 0:
                if split:
                    unlabeled[r] = "no-time"
                else:
                    label_of[r] = label
                    sets.setdefault(label, []).append(r)
            else:
                hit = label if groups[d] == 0 else f"{label}#{groups[d]}"
                label_of[r] = hit
                sets.setdefault(hit, []).append(r)
    truth.sets = {k: sorted(v) for k, v in sets.items()}
    truth.label_of = label_of
    truth.unlabeled = unlabeled


def load_truth(cfg, catalog, min_images: int = MIN_TRUTH, include_parents: bool = True,
               split_days_gap: int | None = None) -> Truth:
    """``truth_sets`` with the catalog's tier context (the usual entry point)."""
    from ..catalog import Catalog
    if catalog is None:
        catalog = Catalog.load(Catalog.default_path(cfg))
    return truth_sets(cfg, catalog, min_images=min_images, include_parents=include_parents,
                      split_days_gap=split_days_gap)
