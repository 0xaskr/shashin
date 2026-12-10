"""Decisions: where every set and every photograph ends up.

Inputs are the facts produced by the other packages:

* the catalog (files, folders) and the folder tiers (U user / D download /
  C collection / X excluded);
* ``PhotoGroups`` — verified versions of one photograph, with the best version;
* a ``Clustering`` — embedding clusters = sets, possibly spread over folders.

Rules (user decisions, in priority order):

1. Target of a set: an existing **user** folder that holds a fair share of the set
   (``claim_share`` of the set's photographs, or ``owner_share`` of the folder's
   own photographs lie in the set) > an existing **download** folder by the same
   test > a **new** English-named folder under the coser. Collections are sources
   only and never targets; excluded folders are never touched.
2. Inside a set, every photograph keeps exactly one file, the best version, in the
   target. Other copies in download/collection folders go to quarantine. Copies in
   *other user folders* are never moved; they are reported.
3. Photographs of the set missing from the target move in (the best version).
4. A source folder whose media all leave is *absorbed*; its leftovers are listed
   for cleanup. One that keeps media (other sets, noise) is *partial* and reported.
5. Links that rest on embeddings alone (no shared verified photograph between the
   source folder and the target) are marked ``confirm`` for the user.

Pure planning: no file access. Ordering, numbering and op generation are done by
``shashin.plan.builder`` from these decisions.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable

from . import paths as P
from .tiers import C, D, RANK, U, X

CLAIM_SHARE = 0.30     # a folder holding this share of a set's photographs can be its target
OWNER_SHARE = 0.80     # ... or a folder whose own photographs lie this much in the set
MIN_CLAIM = 3          # never claim on fewer photographs than this


@dataclass
class SetDecision:
    cluster: int
    target: str                       # final folder (relative)
    target_mode: str                  # user | download | new | none
    photographs: list[str]            # photograph ids in the set
    bring: dict[str, str] = field(default_factory=dict)        # rel to move in -> photograph id
    redundant: dict[str, str] = field(default_factory=dict)    # rel to quarantine -> keeper rel (current path)
    replace: dict[str, str] = field(default_factory=dict)      # better rel moving in -> target rel it replaces
    untouched: dict[str, str] = field(default_factory=dict)    # rel left in another user folder -> why
    sources: dict[str, int] = field(default_factory=dict)      # source folder -> files leaving it
    evidence: dict[str, str] = field(default_factory=dict)     # source folder -> verified | embedding
    label: str = ""
    why: str = ""

    @property
    def severity(self) -> str:
        if self.target_mode == "new" or any(v == "embedding" for v in self.evidence.values()):
            return "confirm"
        return "auto"


@dataclass
class FolderFate:
    folder: str
    tier: str
    state: str                        # target | absorbed | partial | untouched
    leaving: int = 0
    staying: int = 0
    targets: dict[str, int] = field(default_factory=dict)


@dataclass
class Decisions:
    sets: list[SetDecision]
    folders: dict[str, FolderFate]
    review: list[dict]

    def by_target(self) -> dict[str, list[SetDecision]]:
        d: dict[str, list[SetDecision]] = defaultdict(list)
        for s in self.sets:
            d[s.target].append(s)
        return dict(d)


# --------------------------------------------------------------------------- helpers
def photo_id(groups, rel: str) -> str:
    """Photograph id: the verified group, or the file itself when it has no versions."""
    if groups is None:
        return rel
    return groups.group_of.get(rel, rel)


def best_of(groups, rels: list[str]) -> str:
    """Best-ranked file among copies (PhotoGroups.rank: 0 = keeper)."""
    if groups is None:
        return sorted(rels)[0]
    return min(rels, key=lambda r: (groups.rank.get(r, 1 << 20), r))


def default_coser_of(tiers) -> Callable[[str], str]:
    """Coser folder for a member folder: the first path component when it is a user
    folder, else the longest user top-level name it starts with ('CoserA - set' ->
    'CoserA'), else the first component."""
    tops = sorted((t for t in tiers.ctx.top_folders if tiers.of(t) == U), key=len, reverse=True)

    def coser_of(folder: str) -> str:
        top = P.parts(folder)[0] if folder else ""
        if tiers.of(top) == U:
            return top
        low = top.casefold()
        for t in tops:
            if low.startswith(t.casefold()):
                return t
        return top
    return coser_of


# --------------------------------------------------------------------------- core
class Decider:
    def __init__(self, cat, tiers, groups=None, clustering=None,
                 label_fn: Callable[[list[str]], str | None] | None = None,
                 coser_of: Callable[[str], str] | None = None,
                 claim_share: float = CLAIM_SHARE, owner_share: float = OWNER_SHARE,
                 min_claim: int = MIN_CLAIM):
        self.cat, self.tiers, self.groups, self.clustering = cat, tiers, groups, clustering
        self.label_fn = label_fn or (lambda rels: None)
        self.coser_of = coser_of or default_coser_of(tiers)
        self.claim_share, self.owner_share, self.min_claim = claim_share, owner_share, min_claim
        self.review: list[dict] = []

    # photographs held by a folder (distinct ids)
    def _folder_photos(self) -> dict[str, set[str]]:
        fp: dict[str, set[str]] = defaultdict(set)
        for f in self.cat:
            if f.kind == "image" and self.tiers.of(f.folder) != X:
                fp[f.folder].add(photo_id(self.groups, f.rel))
        return fp

    def _copies(self) -> dict[str, list[str]]:
        cp: dict[str, list[str]] = defaultdict(list)
        for f in self.cat:
            if f.kind == "image" and self.tiers.of(f.folder) != X:
                cp[photo_id(self.groups, f.rel)].append(f.rel)
        return cp

    def choose_target(self, photos: set[str], folder_photos, holders) -> tuple[str, str, str]:
        """(target folder, mode, why) for a set given as photograph ids."""
        n = len(photos)
        best = None
        for folder in holders:
            t = self.tiers.of(folder)
            if t not in (U, D):
                continue
            held = len(photos & folder_photos[folder])
            own = len(folder_photos[folder])
            if held < min(self.min_claim, n):
                continue
            claims = held >= self.claim_share * n or (own and held >= self.owner_share * own)
            if not claims:
                continue
            # user before download, then the folder holding more of the set, then the
            # deeper (more specific) folder; the name only breaks exact ties
            key = (RANK[t], held, len(P.parts(folder)), folder)
            if best is None or key > best[0]:
                best = (key, folder, t, held, own)
        if best:
            _, folder, t, held, own = best
            return folder, ("user" if t == U else "download"), \
                f"holds {held} of the set's {n} photographs ({own} of its own)"
        return "", "new", "no user or download folder holds a fair share of the set"

    def decide(self) -> Decisions:
        cat, groups = self.cat, self.groups
        folder_photos = self._folder_photos()
        copies = self._copies()
        sets: list[SetDecision] = []
        cl = self.clustering
        clusters = cl.clusters if cl is not None else []
        claimed: dict[str, str] = {}          # photograph id -> target (first set wins)
        for c in sorted(clusters, key=lambda c: (-c.size, c.id)):
            members = [r for r in c.members if r in cat and self.tiers.of(P.parent(r)) != X]
            photos = {photo_id(groups, r) for r in members}
            photos -= set(claimed)
            if len(photos) < 2:
                continue
            # every copy of every photograph belongs to the set, also copies the
            # embedding left out (identity is stronger evidence than similarity)
            all_rels = sorted({r for p in photos for r in copies.get(p, [p])})
            holders = Counter(P.parent(r) for r in all_rels)
            target, mode, why = self.choose_target(photos, folder_photos, holders)
            label = ""
            if mode == "new":
                label = (self.label_fn(all_rels) or "").strip()
                if not label:
                    self.review.append({"category": "set-needs-name", "where": max(holders, key=holders.get),
                                        "detail": f"cluster {c.id}: {len(photos)} photographs in "
                                                  f"{len(holders)} folders, no user/download home and no label",
                                        "advice": "name the set or leave it in place"})
                    continue
                coser = self.coser_of(max(holders, key=lambda f: (holders[f], f)))
                target = P.join(coser, label)
            d = SetDecision(cluster=c.id, target=target, target_mode=mode,
                            photographs=sorted(photos), label=label, why=why)
            self._fill(d, photos, copies)
            for p in photos:
                claimed[p] = target
            sets.append(d)
        dec = Decisions(sets, self._fates(sets), self.review)
        return dec

    def _fill(self, d: SetDecision, photos: set[str], copies: dict[str, list[str]]) -> None:
        tiers, groups = self.tiers, self.groups
        tkey = P.key(d.target)
        shared_by_src: Counter = Counter()
        for p in sorted(photos):
            rels = copies.get(p, [p])
            in_target = [r for r in rels if P.key(P.parent(r)) == tkey]
            others = [r for r in rels if P.key(P.parent(r)) != tkey]
            best = best_of(groups, rels)
            movable = [r for r in others if tiers.of(P.parent(r)) in (D, C)]
            for r in others:
                if tiers.of(P.parent(r)) == U:
                    d.untouched[r] = ("another user folder holds a copy" if in_target or len(rels) > 1
                                      else "set member inside another user folder")
            if in_target:
                keep_t = best_of(groups, in_target)
                for r in movable:
                    shared_by_src[P.parent(r)] += 1
                if best in movable:
                    # a better version lives outside: it takes the target copy's place
                    d.replace[best] = keep_t
                    d.redundant[keep_t] = best
                    for r in in_target:
                        if r != keep_t:
                            d.redundant[r] = best
                    for r in movable:
                        if r != best:
                            d.redundant[r] = best
                else:
                    for r in in_target:
                        if r != keep_t:
                            d.redundant[r] = keep_t
                    for r in movable:
                        d.redundant[r] = keep_t
            else:
                if not movable:
                    continue                      # only in other user folders: untouched
                take = best if best in movable else best_of(groups, movable)
                d.bring[take] = p
                for r in movable:
                    if r != take:
                        d.redundant[r] = take
                if len(rels) > 1:
                    for r in movable:
                        shared_by_src[P.parent(r)] += 1
        for r in list(d.bring) + list(d.redundant) + list(d.replace):
            f = P.parent(r)
            if P.key(f) != tkey:
                d.sources[f] = d.sources.get(f, 0) + 1
        # a source is linked to the set by a verified photograph it shares with
        # another holder, or only by embedding similarity (needs confirmation)
        for f in d.sources:
            d.evidence[f] = "verified" if shared_by_src[f] else "embedding"

    def _fates(self, sets: list[SetDecision]) -> dict[str, FolderFate]:
        leaving: dict[str, Counter] = defaultdict(Counter)
        for s in sets:
            for r in list(s.bring) + list(s.replace):
                leaving[P.parent(r)][s.target] += 1
            for r in s.redundant:
                if P.key(P.parent(r)) != P.key(s.target):
                    leaving[P.parent(r)]["(quarantine)"] += 1
        targets = {P.key(s.target) for s in sets}
        fates = {}
        for folder in sorted(self.cat.by_folder):
            t = self.tiers.of(folder)
            imgs = [f for f in self.cat.by_folder[folder] if f.kind == "image"]
            n_leave = sum(leaving[folder].values())
            if P.key(folder) in targets:
                state = "target"
            elif n_leave and n_leave >= len(imgs):
                state = "absorbed"
            elif n_leave:
                state = "partial"
            else:
                state = "untouched"
            if state != "untouched" or P.key(folder) in targets:
                fates[folder] = FolderFate(folder, t, state, n_leave, len(imgs) - n_leave,
                                           dict(leaving[folder]))
        return fates
