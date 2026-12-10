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

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Iterable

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
    #: multi-file photographs no set claimed: one kept version per folder, the
    #: redundant download/collection copies listed for quarantine (target_mode "stay")
    loose: list[SetDecision] = field(default_factory=list)
    #: top-level download folder -> coser folder it belongs under (its name is kept)
    relocate: dict[str, str] = field(default_factory=dict)

    def by_target(self) -> dict[str, list[SetDecision]]:
        d: dict[str, list[SetDecision]] = defaultdict(list)
        for s in list(self.sets) + list(self.loose):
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
                 min_claim: int = MIN_CLAIM, skip_targets: Iterable[str] = ()):
        self.cat, self.tiers, self.groups, self.clustering = cat, tiers, groups, clustering
        self.label_fn = label_fn or (lambda rels: None)
        self.coser_of = coser_of or default_coser_of(tiers)
        self.claim_share, self.owner_share, self.min_claim = claim_share, owner_share, min_claim
        # folders a garbled-name check found to be byte-identical duplicates: they
        # are quarantined, so no set may choose one as its target
        self.skip_targets = {P.key(f) for f in (skip_targets or ())}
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
            if P.key(folder) in self.skip_targets:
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
        loose = self._loose(copies, claimed)
        fates = self._fates(list(sets) + list(loose))
        relocate = self._relocate(fates)
        self._split_suggestions()
        return Decisions(sets, fates, self.review, loose, relocate)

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
            u_by_folder: dict[str, list[str]] = defaultdict(list)
            for r in others:
                if tiers.of(P.parent(r)) == U:
                    d.untouched[r] = ("another user folder holds a copy" if in_target or len(rels) > 1
                                      else "set member inside another user folder")
                    if P.key(P.parent(r)) != tkey:
                        u_by_folder[P.parent(r)].append(r)
            # two versions of one photograph inside one user folder leave that
            # folder with two versions; keep the better one there and quarantine
            # the other. Nothing is pulled out of the folder into the target.
            for folder, rs in sorted(u_by_folder.items()):
                if len(rs) < 2:
                    continue
                local = best_of(groups, rs)
                for r in rs:
                    if r != local:
                        d.redundant[r] = local
                        d.untouched.pop(r, None)
                self.review.append({
                    "category": "duplicates-in-user-folder", "where": folder,
                    "detail": f"{len(rs)} versions of one photograph in a user folder; "
                              f"kept {P.name(local)}, the others go to quarantine",
                    "advice": "the folder keeps one version; quarantine is reversible"})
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

    # ------------------------------------------------------------------ loose
    def _loose(self, copies: dict[str, list[str]], claimed: dict[str, str]) -> list[SetDecision]:
        """Photographs with several files that no set claimed.

        They still must not leave two versions of one photograph in one folder.
        A user (U) folder wins as the place to keep: a better version from D/C
        replaces the worse user-folder copy, other D/C copies become redundant.
        A better copy in *another* user folder is never moved (rule: never take
        an image out of a U folder); it is reported instead. With no U copy the
        best copy stays where it is and the other D/C copies are redundant.
        """
        groups = self.groups
        if groups is None:
            return []
        out: list[SetDecision] = []
        cat = self.cat
        for gid, members in sorted(groups.multi().items()):
            if gid in claimed:
                continue
            rels = [r for r in members
                    if r in cat and cat[r].kind == "image"
                    and self.tiers.of(P.parent(r)) != X]
            if len(rels) < 2:
                continue
            rels = sorted(rels)
            best = best_of(groups, rels)
            users = [r for r in rels if self.tiers.of(P.parent(r)) == U]
            dcs = [r for r in rels if self.tiers.of(P.parent(r)) in (D, C)]
            d = SetDecision(cluster=-1, target="", target_mode="stay",
                            photographs=[gid],
                            why="photograph with several versions, no set claimed it")
            if users:
                keep_t = best_of(groups, users)
                target = P.parent(keep_t)
                tkey = P.key(target)
                in_target = [r for r in users if P.key(P.parent(r)) == tkey]
                keep_t = best_of(groups, in_target)
                d.target = target
                for r in in_target:
                    if r != keep_t:
                        d.redundant[r] = best
                for r in dcs:
                    if r != best:
                        d.redundant[r] = best
                if best in dcs:
                    # a better copy outside the user folders replaces the target copy
                    d.replace[best] = keep_t
                    d.redundant[keep_t] = best
                elif P.key(P.parent(best)) != tkey:
                    # the best version lives in another user folder: leave it there
                    d.untouched[best] = "the best version lives in another user folder"
                else:
                    for r in in_target:
                        if r != keep_t:
                            d.redundant[r] = best
                other_u: dict[str, list[str]] = defaultdict(list)
                for r in users:
                    if P.key(P.parent(r)) != tkey:
                        d.untouched[r] = "another user folder holds a copy"
                        other_u[P.parent(r)].append(r)
                # keep one version per user folder: the better one there stays
                for folder, rs in sorted(other_u.items()):
                    if len(rs) < 2:
                        continue
                    local = best_of(groups, rs)
                    for r in rs:
                        if r != local:
                            d.redundant[r] = local
                            d.untouched.pop(r, None)
                    self.review.append({
                        "category": "duplicates-in-user-folder", "where": folder,
                        "detail": f"{len(rs)} versions of one loose photograph in a user "
                                  f"folder; kept {P.name(local)}",
                        "advice": "the folder keeps one version; quarantine is reversible"})
            else:
                # no user copy: the best copy stays, the others are redundant
                d.target = P.parent(best)
                for r in rels:
                    if r != best:
                        d.redundant[r] = best
            tkey = P.key(d.target)
            for r in list(d.replace) + list(d.redundant):
                f = P.parent(r)
                if P.key(f) != tkey:
                    d.sources[f] = d.sources.get(f, 0) + 1
            for f in d.sources:
                d.evidence[f] = "verified"
            out.append(d)
        return out

    # --------------------------------------------------------------- relocate
    def _relocate(self, fates: dict[str, FolderFate]) -> dict[str, str]:
        """Top-level download folders that name an existing coser.

        A publisher-named folder at the library top level ("CoserA - set") is a
        download that belongs under the coser's folder; it moves there with its
        name kept. An absorbed folder is not relocated (nothing is left to move).
        """
        tiers = self.tiers
        cfg = tiers.cfg
        top_rx = cfg.rx["download_top"]
        user_tops = sorted((t for t in tiers.ctx.top_folders if tiers.of(t) == U),
                           key=len, reverse=True)
        existing = {P.key(f) for f in self.cat.folders()}
        out: dict[str, str] = {}
        for folder in sorted(tiers.ctx.top_folders):
            if P.parts(folder) != [folder] or tiers.of(folder) != D:
                continue
            fate = fates.get(folder)
            if fate is not None and fate.state == "absorbed":
                continue
            low = folder.casefold()
            coser = ""
            for t in user_tops:
                tl = t.casefold()
                if tl != low and len(tl) >= 4 and low.startswith(tl) and low[len(tl)] in " _-[(":
                    coser = t
                    break
            if not coser:
                continue
            if not (tiers.extends_coser(folder) or top_rx.search(folder)):
                continue
            dst = P.join(coser, P.name(folder))
            if P.key(dst) in existing:
                self.review.append({"category": "relocate-conflict", "where": folder,
                                    "detail": f"belongs under {coser!r} but {dst!r} already exists",
                                    "advice": "move or merge the two folders by hand"})
                continue
            out[folder] = coser
        return out

    # ------------------------------------------------------- split suggestion
    def _split_suggestions(self) -> None:
        """A folder whose images split into several embedding clusters may be two sets.

        This is always a review item: deciding that two groups of photos are two
        sets is a content judgement, so the plan never acts on it.
        """
        cl = self.clustering
        if cl is None:
            return
        min_c = getattr(self.tiers.cfg.cluster, "min_cluster", 3)
        per: dict[str, Counter] = defaultdict(Counter)
        for f in self.cat:
            if f.kind != "image" or self.tiers.of(f.folder) == X:
                continue
            cid = cl.assign.get(f.rel, -1)
            if cid >= 0:
                per[f.folder][cid] += 1
        for folder, counts in sorted(per.items()):
            if self.tiers.of(folder) == C:
                continue                      # a collection is expected to hold several sets
            images = [f for f in self.cat.by_folder.get(folder, []) if f.kind == "image"]
            total = len(images)
            threshold = max(min_c, int(math.ceil(0.10 * total)))
            big = {cid: n for cid, n in counts.items() if n >= threshold}
            if len(big) < 2:
                continue
            clusters = []
            for cid in sorted(big, key=lambda c: (-big[c], c)):
                days = sorted({f.day for f in images
                               if f.day and cl.assign.get(f.rel, -1) == cid})
                clusters.append({"cluster": cid, "images": big[cid],
                                 "day_first": days[0] if days else "",
                                 "day_last": days[-1] if days else ""})
            span = "; ".join(
                f"cluster {c['cluster']}: {c['images']} images"
                + (f", {c['day_first']}..{c['day_last']}" if c["day_first"] else "")
                for c in clusters)
            self.review.append({
                "category": "split-suggestion", "where": folder,
                "detail": f"{total} images fall into {len(big)} clusters: {span}",
                "advice": "look at the folder: it may hold several sets; the plan does "
                          "not split it automatically",
                "data": {"folder": folder, "images": total, "clusters": clusters}})

    def _fates(self, sets: list[SetDecision]) -> dict[str, FolderFate]:
        leaving: dict[str, Counter] = defaultdict(Counter)
        for s in sets:
            for r in list(s.bring) + list(s.replace):
                leaving[P.parent(r)][s.target] += 1
            for r in s.redundant:
                if P.key(P.parent(r)) != P.key(s.target):
                    leaving[P.parent(r)]["(quarantine)"] += 1
        targets = {P.key(s.target) for s in sets if s.target_mode != "stay"}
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
