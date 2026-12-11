"""Decisions: where every set and every photograph ends up.

Inputs are the facts produced by the other packages:

* the catalog (files, folders) and the folder tiers (U user / D download /
  C collection / X excluded);
* ``PhotoGroups`` — verified versions of one photograph, with the best version;
* a ``Clustering`` — embedding clusters = sets, possibly spread over folders.

Rules (user decisions, in priority order):

1. Target of a set: an existing **user** folder that holds a fair share of the
   set (``claim_share`` of the set's photographs, or ``owner_share`` of the
   folder's own photographs lie in the set) > an existing **download** folder by
   the same test > a **new** ASCII-named folder under the coser (nested under the
   character folder when the set's members mostly come from one). Collections and
   excluded folders are never targets; a top-level download is a source only. A
   download subfolder placed by the owner directly inside a user folder outranks
   its parent for its own set, and no folder is chosen when another candidate is
   its subfolder holding more of the set.
2. Inside a set, every photograph keeps exactly one file, the best version, in the
   target. Other copies in download/collection folders go to quarantine. Copies in
   *other user folders* are never moved; they are reported (``untouched``).
3. Photographs of the set missing from the target move in (the best version). A
   target file is never replaced by a byte-identical copy or one with the same rank.
4. A source folder whose media all leave is *absorbed*; leftovers go to a cleanup
   list. A download/collection folder whose images mostly (``WRAPPER``) go to one
   target follows that target with its remaining images and its videos. Any other
   folder that keeps media is ``partial`` and gets a review item.
5. Links that rest on embeddings alone (no chain of shared verified photographs
   between the source folder and the target) are marked ``confirm`` for the user.
6. A folder outside ``multi_set`` whose leaving files go to several targets is not
   moved at all; it gets a ``folder-split-by-clustering`` review item.

Pure planning: no file access. Ordering, numbering and op generation are done by
``shashin.plan.builder`` from these decisions.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Callable, Iterable

from . import paths as P
from .tiers import C, D, RANK, U, X

CLAIM_SHARE = 0.30     # a folder holding this share of a set's photographs can be its target
OWNER_SHARE = 0.80     # ... or a folder whose own photographs lie this much in the set
MIN_CLAIM = 3          # never claim on fewer photographs than this
WRAPPER = 0.90         # share of a source folder's images that makes the rest follow
SPLIT_SHARE = 0.10     # a target needs this share of a folder's leaving files (M8)
DUP_USER_SHARE = 0.90  # two user folders sharing this share of the smaller one are duplicates
CHARACTER_SHARE = 0.60  # members mostly under one character folder -> nest the new set there


@dataclass
class SetDecision:
    cluster: int
    target: str                       # final folder (relative)
    target_mode: str                  # user | download | new | none
    photographs: list[str]            # photograph ids in the set
    bring: dict[str, str] = field(default_factory=dict)        # rel to move in -> photograph id
    bring_media: dict[str, str] = field(default_factory=dict)  # rel (image or video) -> reason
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
    #: non-media files of absorbed folders, for the cleanup batch
    cleanup: list[str] = field(default_factory=list)
    #: folders the plan will create (their names are already ASCII and unique)
    new_folders: list[str] = field(default_factory=list)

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


def rank_of(groups, rel: str) -> int:
    if groups is None:
        return 0
    return groups.rank.get(rel, 1 << 20)


def _hash(cat, rel: str) -> str:
    f = cat.get(rel)
    return (f.hash or "") if f is not None else ""


def _naming():
    try:
        from . import naming  # lazy: the naming package may still be landing
        return naming
    except Exception:  # noqa: BLE001
        return None


def new_folder_name(label: str) -> str:
    """An ASCII, Windows-safe folder name from a set label ('' label -> '')."""
    label = (label or "").strip()
    if not label:
        return ""
    nm = _naming()
    if nm is not None:
        try:
            safe = nm.safe_name(label)
            ascii_name = nm.ascii_folder_name(safe)
            if ascii_name:
                return ascii_name.replace("/", "_").strip()
        except Exception:  # noqa: BLE001
            pass
    import re
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", label)
    s = s.encode("ascii", "ignore").decode()
    s = re.sub(r"\s+", " ", s).strip(" ._-")
    return s or "set"


def default_coser_of(tiers) -> Callable[[str], str]:
    """Coser folder for a member folder: a *user* top-level folder, or ''.

    'CoserA - set' -> 'CoserA' when a user top-level folder 'CoserA' exists; a
    publisher or collection top level never becomes a coser (the set needs a home).
    """
    tops = sorted((t for t in tiers.ctx.top_folders if tiers.of(t) == U), key=len, reverse=True)

    def coser_of(folder: str) -> str:
        top = P.parts(folder)[0] if folder else ""
        if top and tiers.of(top) == U:
            return top
        low = top.casefold()
        for t in tops:
            tl = t.casefold()
            if tl != low and low.startswith(tl):
                return t
        return ""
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
        self.new_folders: list[str] = []
        self.cleanup: list[str] = []
        self._new_keys: set[str] = set()
        self._existing_keys: set[str] = set()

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

    # ------------------------------------------------------------------ target
    def choose_target(self, photos: set[str], folder_photos, holders) -> tuple[str, str, str]:
        """(target folder, mode, why) for a set given as photograph ids."""
        n = len(photos)
        need = min(self.min_claim, n)
        cands = []
        for folder in holders:
            t = self.tiers.of(folder)
            if t not in (U, D):
                continue
            if P.key(folder) in self.skip_targets:
                continue
            if t == D and len(P.parts(folder)) <= 1:
                continue                       # M6: a top-level download is a source only
            held = len(photos & folder_photos[folder])
            own = len(folder_photos[folder])
            claims = held >= self.claim_share * n or (own and held >= self.owner_share * own)
            placed = (t == D and len(P.parts(folder)) >= 3
                      and self.tiers.of(P.parent(folder)) == U)
            if not claims and not (t == U and held >= need):
                continue
            cands.append({"folder": folder, "tier": t, "held": held, "own": own,
                          "claims": claims, "rank": RANK[U] if placed else RANK[t]})
        # M3: never a proper ancestor of another candidate that holds more of the set
        cands = [c for c in cands
                 if not any(o is not c and o["held"] > c["held"]
                            and P.is_under(o["folder"], c["folder"])
                            and P.key(o["folder"]) != P.key(c["folder"])
                            for o in cands)]
        # M2: a user folder holding at least MIN_CLAIM photographs beats a download
        # that only claims through owner_share
        user_cands = [c for c in cands if c["tier"] == U and c["held"] >= need]
        if user_cands:
            floor = self.claim_share * n
            cands = [c for c in cands
                     if not (c["tier"] == D and not c["claims"] and c["held"] < floor)]
        if cands:
            best = max(cands, key=lambda c: (c["rank"], c["held"],
                                             len(P.parts(c["folder"])), c["folder"]))
            folder = best["folder"]
            mode = "user" if best["tier"] == U else "download"
            return folder, mode, (f"holds {best['held']} of the set's {n} photographs "
                                  f"({best['own']} of its own)")
        return "", "new", "no user or download folder holds a fair share of the set"

    # ------------------------------------------------------------------ walking
    def decide(self) -> Decisions:
        cat, groups = self.cat, self.groups
        self._existing_keys = {P.key(f) for f in cat.folders()}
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
                target = self._new_target(label, all_rels, holders)
                if not target:
                    continue
            d = SetDecision(cluster=c.id, target=target, target_mode=mode,
                            photographs=sorted(photos), label=label, why=why)
            self._fill(d, photos, copies)
            d.evidence = self._evidence(d, photos, copies, folder_photos, holders)
            for p in photos:
                claimed[p] = target
            sets.append(d)
        loose = self._loose(copies, claimed)
        self._report_untouched(sets, loose)
        self._folder_splits(sets, loose)
        self._follow_media(sets)
        self._duplicate_user_folders(folder_photos)
        all_decisions = list(sets) + list(loose)
        fates = self._fates(all_decisions)
        relocate = self._relocate(fates)
        self._split_suggestions()
        return Decisions(sets, fates, self.review, loose, relocate,
                         cleanup=self.cleanup, new_folders=self.new_folders)

    # ------------------------------------------------------------------ new home
    def _new_target(self, label: str, rels: list[str], holders: Counter) -> str:
        name = new_folder_name(label)
        if not name:
            self.review.append({"category": "set-needs-name",
                                "where": max(holders, key=holders.get) if holders else "",
                                "detail": "a set with no user/download home and no usable label",
                                "advice": "name the set or leave it in place"})
            return ""
        coser = self.coser_of(max(holders, key=lambda f: (holders[f], f))) if holders else ""
        if not coser:
            self.review.append({"category": "set-needs-home",
                                "where": max(holders, key=holders.get) if holders else "",
                                "detail": "the set has no user top-level folder to live under",
                                "advice": "create or rename the coser folder, or name the set "
                                          "by hand"})
            return ""
        parent = coser
        character = self._character_folder(rels, coser)
        if character:
            parent = character
        cand = P.join(parent, name)
        if self._target_taken(cand):
            month = self._shoot_month(rels)
            alt = P.join(parent, f"{name}_{month}") if month else ""
            if alt and not self._target_taken(alt):
                cand = alt
            else:
                self.review.append({"category": "new-folder-collision", "where": cand,
                                    "detail": f"the new folder name {P.name(cand)!r} is already "
                                              f"taken (case-insensitively)",
                                    "advice": "give the set a distinct label and re-run"})
                return ""
        self._new_keys.add(P.key(cand))
        self.new_folders.append(cand)
        return cand

    def _target_taken(self, folder: str) -> bool:
        return P.key(folder) in self._existing_keys or P.key(folder) in self._new_keys

    def _character_folder(self, rels: list[str], coser: str) -> str:
        """The character folder most of the set's members live under, if any."""
        if not rels:
            return ""
        counts: Counter = Counter()
        for r in rels:
            parts = P.parts(r)
            if len(parts) >= 3 and parts[0].casefold() == coser.casefold():
                counts["/".join(parts[:2])] += 1
        if not counts:
            return ""
        folder, n = counts.most_common(1)[0]
        if n < CHARACTER_SHARE * len(rels):
            return ""
        if P.key(folder) not in self._existing_keys:
            return ""
        if self.tiers.of(folder) != U:
            return ""
        return folder

    def _shoot_month(self, rels: list[str]) -> str:
        months = Counter()
        for r in rels:
            f = self.cat.get(r)
            day = (f.taken[:7] if f is not None else "") or ""
            if len(day) == 7:
                months[day] += 1
        return months.most_common(1)[0][0] if months else ""

    # ------------------------------------------------------------------ per photo
    def _fill(self, d: SetDecision, photos: set[str], copies: dict[str, list[str]]) -> None:
        tiers, groups, cat = self.tiers, self.groups, self.cat
        tkey = P.key(d.target)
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
            # two versions inside one user folder would leave it with two versions:
            # keep the better one there and quarantine the other (reversible)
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
                same_copy = (best in movable and self._same_copy(best, keep_t))
                if best in movable and not same_copy:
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
                    # byte-identical or equal-rank copy: never swap the owner's file,
                    # and never quarantine the recorded keeper (invariant 5)
                    for r in in_target:
                        if r != keep_t and self._can_quarantine(r):
                            d.redundant[r] = keep_t
                    for r in movable:
                        if self._is_keeper(r):
                            d.untouched[r] = ("byte-identical copy of the target file; "
                                              "left in place")
                            continue
                        if r != keep_t and self._can_quarantine(r):
                            d.redundant[r] = keep_t
            else:
                if not movable:
                    continue                      # only in other user folders: untouched
                take = best if best in movable else best_of(groups, movable)
                d.bring[take] = p
                for r in movable:
                    if r != take:
                        d.redundant[r] = take
        self._recompute_sources(d)

    def _same_copy(self, a: str, b: str) -> bool:
        ha, hb = _hash(self.cat, a), _hash(self.cat, b)
        if ha and hb:
            return ha == hb
        return rank_of(self.groups, a) == rank_of(self.groups, b)

    def _is_keeper(self, rel: str) -> bool:
        if self.groups is None:
            return False
        gid = self.groups.group_of.get(rel)
        return gid is not None and self.groups.keeper.get(gid) == rel

    def _can_quarantine(self, rel: str) -> bool:
        """Never quarantine the recorded best version: invariant 5 keeps it in the library."""
        return not self._is_keeper(rel)

    @staticmethod
    def _recompute_sources(d: SetDecision) -> None:
        tkey = P.key(d.target)
        d.sources = {}
        for r in list(d.bring) + list(d.bring_media) + list(d.replace) + list(d.redundant):
            f = P.parent(r)
            if P.key(f) != tkey:
                d.sources[f] = d.sources.get(f, 0) + 1

    # ------------------------------------------------------------------ evidence
    def _evidence(self, d: SetDecision, photos: set[str], copies, folder_photos,
                  holders: Counter) -> dict[str, str]:
        """Source folders connected to the target through shared photograph groups."""
        graph: dict[str, set[str]] = defaultdict(set)
        folder_key: dict[str, str] = {}
        for p in photos:
            rels = [r for r in copies.get(p, [p])
                    if self.tiers.of(P.parent(r)) != X]
            folders = sorted({P.parent(r) for r in rels})
            for f in folders:
                folder_key[P.key(f)] = f
                graph[f]
            for i, a in enumerate(folders):
                for b in folders[i + 1:]:
                    graph[a].add(b)
                    graph[b].add(a)
        target_key = P.key(d.target)
        root = ""
        for f in graph:
            if P.key(f) == target_key:
                root = f
                break
        if not root and holders:
            # a new folder: the largest holder is the root of the set
            top = max(holders, key=lambda f: (holders[f], f))
            root = folder_key.get(P.key(top), top if top in graph else "")
        seen = set()
        if root:
            todo = deque([root])
            seen.add(P.key(root))
            while todo:
                cur = todo.popleft()
                for nxt in graph.get(cur, ()):  # noqa: B007
                    if P.key(nxt) not in seen:
                        seen.add(P.key(nxt))
                        todo.append(nxt)
        out: dict[str, str] = {}
        for f in d.sources:
            out[f] = "verified" if P.key(f) in seen else "embedding"
        return out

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
                target = P.parent(best_of(groups, users))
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
                if best in dcs and not self._same_copy(best, keep_t):
                    d.replace[best] = keep_t
                    d.redundant[keep_t] = best
                elif best in dcs:
                    if self._can_quarantine(best):
                        d.redundant[best] = keep_t
                    else:
                        d.untouched[best] = ("byte-identical copy of the user-folder "
                                             "copy; left in place")
                elif P.key(P.parent(best)) != tkey:
                    d.untouched[best] = "the best version lives in another user folder"
                other_u: dict[str, list[str]] = defaultdict(list)
                for r in users:
                    if P.key(P.parent(r)) != tkey:
                        d.untouched[r] = "another user folder holds a copy"
                        other_u[P.parent(r)].append(r)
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
                d.target = P.parent(best)
                for r in rels:
                    if r != best:
                        d.redundant[r] = best
            self._recompute_sources(d)
            out.append(d)
        return out

    # ------------------------------------------------------------------ reports
    def _report_untouched(self, sets: list[SetDecision], loose: list[SetDecision]) -> None:
        """M2: every copy left in another user folder is reported."""
        for d in list(sets) + list(loose):
            per_folder: Counter = Counter(P.parent(r) for r in d.untouched)
            for folder, n in sorted(per_folder.items()):
                category = ("set-split-across-user-folders"
                            if n >= min(self.min_claim, len(d.photographs))
                            else "copy-in-other-user-folder")
                self.review.append({
                    "category": category, "where": folder,
                    "detail": f"{n} photograph(s) of a set targeted at {d.target!r} "
                              f"stay in this user folder (copies in user folders are never "
                              f"moved)",
                    "advice": "decide by hand whether these belong to the set or are a "
                              "second copy of it"})

    def _folder_splits(self, sets: list[SetDecision], loose: list[SetDecision]) -> None:
        """M8: a folder outside multi_set sending files to several targets stays put."""
        multi = {P.key(x) for x in getattr(self.tiers.ctx, "multi_set", set())}
        dest: dict[str, Counter] = defaultdict(Counter)
        for d in list(sets):
            if d.target_mode == "stay":
                continue
            for r in list(d.bring) + list(d.replace):
                dest[P.parent(r)][d.target] += 1
        flagged = set()
        for folder, counts in sorted(dest.items()):
            t = self.tiers.of(folder)
            if t not in (D, C) or P.key(folder) in multi:
                continue
            total = sum(counts.values())
            if total < 3:
                continue
            big = {target: n for target, n in counts.items()
                   if n >= max(2, math.ceil(SPLIT_SHARE * total))}
            if len(big) < 2:
                continue
            flagged.add(P.key(folder))
            self.review.append({
                "category": "folder-split-by-clustering", "where": folder,
                "detail": f"{total} file(s) would go to {len(big)} targets: "
                          + ", ".join(f"{n} -> {t}" for t, n in big.items()),
                "advice": "the clustering split one folder between several sets; none of its "
                          "files are moved until the owner decides"})
        if not flagged:
            return
        # "none of its files move" includes quarantine: a flagged folder keeps every
        # copy where it is, so no other set may quarantine one of them either
        for d in list(sets) + list(loose):
            for mapping in (d.bring, d.bring_media, d.replace, d.redundant):
                for r in [r for r in mapping if P.key(P.parent(r)) in flagged]:
                    mapping.pop(r, None)
            self._recompute_sources(d)

    def _follow_media(self, sets: list[SetDecision]) -> None:
        """B1: a source folder that feeds one target almost entirely follows it."""
        multi = {P.key(x) for x in getattr(self.tiers.ctx, "multi_set", set())}
        leaving: dict[str, str] = {}
        for d in sets:
            if d.target_mode == "stay":
                continue
            for r in list(d.bring) + list(d.replace):
                leaving[P.rel(r)] = d.target
        by_folder: dict[str, Counter] = defaultdict(Counter)
        for rel, target in leaving.items():
            by_folder[P.parent(rel)][target] += 1
        followed: set[str] = set()
        for folder in sorted(by_folder):
            if P.key(folder) in multi:
                continue
            tier = self.tiers.of(folder)
            if tier not in (D, C):
                continue
            files = self.cat.by_folder.get(folder, [])
            images = [f for f in files if f.kind == "image"]
            if not images:
                continue
            counts = by_folder[folder]
            target, n_top = counts.most_common(1)[0]
            if n_top < WRAPPER * len(images):
                continue
            cands = [d for d in sets if P.key(d.target) == P.key(target)]
            if not cands:
                continue
            d = max(cands, key=lambda s: (len(s.photographs), s.target))
            followed.add(P.key(folder))
            for f in files:
                if f.kind == "video" and f.rel not in leaving and f.rel not in d.bring_media:
                    d.bring_media[f.rel] = "folder follows its set (video keeps its name)"
                elif f.kind == "image" and f.rel not in leaving \
                        and f.rel not in d.bring and f.rel not in d.replace \
                        and f.rel not in d.redundant and f.rel not in d.bring_media:
                    d.bring_media[f.rel] = "folder follows its set (leftover image)"
                elif f.kind not in ("image", "video", "sidecar") \
                        and f.rel not in self.cleanup:
                    self.cleanup.append(f.rel)
            self._recompute_sources(d)
        # partial folders (some media leave, some stay) are reported, never silently kept
        for folder in sorted(by_folder):
            if P.key(folder) in followed:
                continue
            tier = self.tiers.of(folder)
            if tier not in (D, C):
                continue
            files = self.cat.by_folder.get(folder, [])
            media = [f for f in files if f.kind in ("image", "video")]
            n_leave = sum(1 for f in media if f.rel in leaving)
            if media and n_leave and n_leave < len(media):
                self.review.append({
                    "category": "partial-leftover", "where": folder,
                    "detail": f"{n_leave} of {len(media)} media files leave, "
                              f"{len(media) - n_leave} stay behind",
                    "advice": "look at the leftovers: they may belong to another set or be "
                              "noise the owner wants to keep"})

    def _duplicate_user_folders(self, folder_photos: dict[str, set[str]]) -> None:
        """M4: two user folders holding the same photographs are reported, not touched."""
        photos: dict[str, list[str]] = defaultdict(list)
        for folder, ids in folder_photos.items():
            if self.tiers.of(folder) != U:
                continue
            for p in ids:
                photos[p].append(folder)
        shared: Counter = Counter()
        for p, folders in photos.items():
            folders = sorted(folders)
            for i, a in enumerate(folders):
                for b in folders[i + 1:]:
                    shared[(a, b)] += 1
        for (a, b), n in sorted(shared.items()):
            smaller = min(len(folder_photos[a]), len(folder_photos[b]))
            if smaller < self.min_claim:
                continue
            if n >= DUP_USER_SHARE * smaller:
                self.review.append({
                    "category": "duplicate-user-folders", "where": a,
                    "detail": f"{n} of {smaller} photographs are also in {b!r} "
                              f"(a second user folder)",
                    "advice": "decide by hand which folder to keep; the plan moves nothing"})

    # ------------------------------------------------------------------ fates
    def _fates(self, sets: list[SetDecision]) -> dict[str, FolderFate]:
        leaving: dict[str, Counter] = defaultdict(Counter)
        for s in sets:
            for r in list(s.bring) + list(s.bring_media) + list(s.replace):
                leaving[P.parent(r)][s.target] += 1
            for r in s.redundant:
                if P.key(P.parent(r)) != P.key(s.target):
                    leaving[P.parent(r)]["(quarantine)"] += 1
        targets = {P.key(s.target) for s in sets if s.target_mode != "stay"}
        fates = {}
        for folder in sorted(self.cat.by_folder):
            if self.tiers.of(folder) == X:
                continue
            files = self.cat.by_folder[folder]
            n_media = sum(1 for f in files if f.kind in ("image", "video"))
            n_leave = sum(leaving[folder].values())
            if P.key(folder) in targets:
                state = "target"
            elif n_leave and n_leave >= n_media:
                state = "absorbed"
            elif n_leave:
                state = "partial"
            else:
                state = "untouched"
            if state != "untouched" or P.key(folder) in targets:
                fates[folder] = FolderFate(folder, self.tiers.of(folder), state,
                                           n_leave, n_media - n_leave,
                                           dict(leaving[folder]))
        return fates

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
