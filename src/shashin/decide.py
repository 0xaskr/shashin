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

import csv
import json
import math
import os
import re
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
AFFINITY_TOP1_SHARE = 0.50   # folder gate: the target must be this share of the source's images
AFFINITY_TOP1_RATIO = 2      # ... and hold twice as many as the runner-up


# --------------------------------------------------------------------------- coser
def user_tops(tiers) -> list[str]:
    """User top-level folders (cosers), longest first (a token match is longest-first)."""
    return sorted((t for t in tiers.ctx.top_folders if tiers.of(t) == U),
                  key=lambda t: (-len(t), t))


def _token_in(name: str, token: str) -> bool:
    """``token`` appears in ``name`` as a whole token (case-insensitive)."""
    if not token:
        return False
    low = name.casefold()
    tl = token.casefold()
    start = 0
    while True:
        i = low.find(tl, start)
        if i < 0:
            return False
        before = low[i - 1] if i > 0 else ""
        after = low[i + len(tl)] if i + len(tl) < len(low) else ""
        if not (before.isalnum() and before.isascii()) and \
                not (after.isalnum() and after.isascii()):
            return True
        start = i + 1


def match_user_top(tiers, name: str) -> str:
    """The user top-level folder whose name appears as a token in ``name``, or ''."""
    for t in user_tops(tiers):
        if t.casefold() == name.casefold():
            return t
        if _token_in(name, t):
            return t
    return ""


def coser_of_folder(tiers, folder: str) -> str:
    """The coser a folder belongs to, for the cluster partition.

    A user top-level folder is its own coser; a download/collection top-level whose
    name contains a user top-level name as a whole token is that coser; anything
    else is its own top-level folder.
    """
    top = P.parts(folder)[0] if folder else ""
    if not top:
        return ""
    if tiers.of(top) == U:
        return top
    if tiers.of(top) in (D, C):
        matched = match_user_top(tiers, top)
        if matched:
            return matched
    return top


@dataclass
class Affinity:
    """Calibrated folder/image affinity used to gate moves into user folders.

    Built from ``folder_affinity.csv``, ``image_match.csv``, ``pair_affinity.csv``
    and ``calibration.json`` written by ``shashin.cluster``. Absent data means no gate.
    """

    tau: float = 1.0
    folders: dict[str, dict] = field(default_factory=dict)   # key(folder) -> row
    images: dict[str, dict] = field(default_factory=dict)    # rel -> row
    #: (key(source folder part), cluster id as str, key(U target)) -> row
    pairs: dict[tuple[str, str, str], dict] = field(default_factory=dict)

    PAIR_FOLDER = ("folder", "part", "folder_part", "source_folder", "download_folder",
                   "dc_folder", "source")
    PAIR_CLUSTER = ("cluster", "cluster_id", "clusterid", "set", "set_id")
    PAIR_TARGET = ("target", "u_target", "target_folder", "u_folder", "user_folder")
    PAIR_METRICS = frozenset({"score", "threshold", "verdict", "second_target",
                              "margin", "second", "top2"})

    @classmethod
    def _pair_key(cls, row: dict, columns: list[str]):
        def pick(names):
            for n in names:
                for col in columns:
                    if col.strip().lower() == n and str(row.get(col) or "").strip():
                        return str(row[col]).strip()
            return ""
        folder = pick(cls.PAIR_FOLDER)
        cluster = pick(cls.PAIR_CLUSTER)
        target = pick(cls.PAIR_TARGET)
        if folder and cluster and target:
            return (P.key(P.rel(folder)), cluster, P.key(P.rel(target)))
        if len(columns) == 3:
            return (P.key(P.rel(str(row.get(columns[0]) or ""))),
                    str(row.get(columns[1]) or "").strip(),
                    P.key(P.rel(str(row.get(columns[2]) or ""))))
        # last resort: the three columns that are neither metrics nor empty
        rest = [c for c in columns if c.strip().lower() not in cls.PAIR_METRICS]
        if len(rest) >= 3:
            return (P.key(P.rel(str(row.get(rest[0]) or ""))),
                    str(row.get(rest[1]) or "").strip(),
                    P.key(P.rel(str(row.get(rest[2]) or ""))))
        return None

    @classmethod
    def load(cls, folder: str) -> "Affinity":
        aff = cls()
        cal = os.path.join(folder, "calibration.json")
        if os.path.isfile(cal):
            with open(cal, encoding="utf-8") as fh:
                data = json.load(fh)
            try:
                aff.tau = float(data.get("tau") or 1.0)
            except (TypeError, ValueError):
                aff.tau = 1.0
        fpath = os.path.join(folder, "folder_affinity.csv")
        if os.path.isfile(fpath):
            with open(fpath, newline="", encoding="utf-8-sig") as fh:
                for row in csv.DictReader(fh):
                    rel = P.rel(str(row.get("folder") or ""))
                    if rel:
                        aff.folders[P.key(rel)] = row
        ipath = os.path.join(folder, "image_match.csv")
        if os.path.isfile(ipath):
            with open(ipath, newline="", encoding="utf-8-sig") as fh:
                for row in csv.DictReader(fh):
                    rel = P.rel(str(row.get("rel") or ""))
                    if rel:
                        aff.images[rel] = row
        ppath = os.path.join(folder, "pair_affinity.csv")
        if os.path.isfile(ppath):
            with open(ppath, newline="", encoding="utf-8-sig") as fh:
                reader = csv.DictReader(fh)
                columns = list(reader.fieldnames or [])
                for row in reader:
                    key = cls._pair_key(row, columns)
                    if key and key[0] and key[2]:
                        aff.pairs[key] = row
        return aff


def _float(row: dict, name: str, default: float = 0.0) -> float:
    try:
        return float(row.get(name) or default)
    except (TypeError, ValueError):
        return default


def _int(row: dict, name: str, default: int = 0) -> int:
    try:
        return int(float(row.get(name) or default))
    except (TypeError, ValueError):
        return default


def _truthy(value) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


@dataclass
class Resolve:
    """Owner-approved resolutions of residual clustering errors (``resolve.csv``).

    One row per (D/C source folder part, cluster); it takes precedence over
    ``pair_affinity`` and the image/folder affinity gate for the parts it covers.
    """

    rows: dict[tuple[str, str], dict] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str) -> "Resolve":
        out = cls()
        with open(os.path.expanduser(path), newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                folder = P.rel(str(row.get("source_folder") or ""))
                cluster = str(row.get("cluster") or "").strip()
                if folder and cluster:
                    out.rows[(P.key(folder), cluster)] = row
        return out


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
    #: pair affinity said "strong": move, but the owner should confirm
    force_confirm: bool = False
    #: resolve.csv decides the severity for a covered part ("auto"/"confirm")
    severity_override: str = ""

    @property
    def severity(self) -> str:
        if self.severity_override:
            return self.severity_override
        if (self.target_mode == "new" or self.force_confirm
                or any(v == "embedding" for v in self.evidence.values())):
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
    #: clusters that mixed two or more cosers and were split into separate sets
    split_clusters: int = 0
    #: affinity gate statistics (files left in place, sets affected, tau)
    affinity_stats: dict = field(default_factory=dict)
    #: resolve.csv statistics (verdict counts per part)
    resolve_stats: dict = field(default_factory=dict)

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

    'CoserA - set' -> 'CoserA' when a user top-level folder 'CoserA' exists, also
    when the download name carries a prefix; a publisher or collection top level
    with no user name in it never becomes a coser (the set needs a home).
    """

    def coser_of(folder: str) -> str:
        top = P.parts(folder)[0] if folder else ""
        if not top:
            return ""
        if tiers.of(top) == U:
            return top
        return match_user_top(tiers, top)
    return coser_of


# --------------------------------------------------------------------------- core
class Decider:
    def __init__(self, cat, tiers, groups=None, clustering=None,
                 label_fn: Callable[[list[str]], str | None] | None = None,
                 coser_of: Callable[[str], str] | None = None,
                 claim_share: float = CLAIM_SHARE, owner_share: float = OWNER_SHARE,
                 min_claim: int = MIN_CLAIM, skip_targets: Iterable[str] = (),
                 affinity: "Affinity | None" = None, resolve: "Resolve | None" = None):
        self.cat, self.tiers, self.groups, self.clustering = cat, tiers, groups, clustering
        self.label_fn = label_fn or (lambda rels: None)
        self.coser_of = coser_of or default_coser_of(tiers)
        self.claim_share, self.owner_share, self.min_claim = claim_share, owner_share, min_claim
        # folders a garbled-name check found to be byte-identical duplicates: they
        # are quarantined, so no set may choose one as its target
        self.skip_targets = {P.key(f) for f in (skip_targets or ())}
        self.affinity = affinity
        self.resolve = resolve
        self.resolve_stats: dict = {}
        self.review: list[dict] = []
        self.new_folders: list[str] = []
        self.cleanup: list[str] = []
        self.split_clusters = 0
        self.affinity_stats: dict = {}
        self._new_keys: set[str] = set()
        self._existing_keys: set[str] = set()

    # photographs held by a folder (distinct ids)
    def _is_advert(self, rel: str) -> bool:
        """Advert/QR images are quarantined by the audit, never a set member."""
        try:
            patterns = self.tiers.cfg.ad_rx
        except Exception:  # noqa: BLE001 - a hand-made Tiers in a test
            return False
        return any(rx.search(P.name(rel)) for rx in patterns)

    def _folder_photos(self) -> dict[str, set[str]]:
        fp: dict[str, set[str]] = defaultdict(set)
        for f in self.cat:
            if f.kind == "image" and self.tiers.of(f.folder) != X \
                    and not self._is_advert(f.rel):
                fp[f.folder].add(photo_id(self.groups, f.rel))
        return fp

    def _copies(self) -> dict[str, list[str]]:
        cp: dict[str, list[str]] = defaultdict(list)
        for f in self.cat:
            if f.kind == "image" and self.tiers.of(f.folder) != X \
                    and not self._is_advert(f.rel):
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
            members = [r for r in c.members if r in cat
                       and self.tiers.of(P.parent(r)) != X
                       and not self._is_advert(r)]
            if not members:
                continue
            # item 9: a cluster must never merge two cosers. Split by coser first;
            # each part is decided (and targeted) on its own.
            parts: dict[str, list[str]] = defaultdict(list)
            for r in members:
                parts[self.coser_of_folder(P.parent(r))].append(r)
            if len(parts) > 1:
                self.split_clusters += 1
            for coser_key in sorted(parts, key=lambda k: (-len(parts[k]), k)):
                part_members = parts[coser_key]
                photos = {photo_id(groups, r) for r in part_members}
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
        self._apply_resolve(sets, copies, folder_photos)
        self._report_untouched(sets, loose)
        self._folder_splits(sets, loose)
        self._apply_affinity(sets)
        self._follow_media(sets)
        self._duplicate_user_folders(folder_photos)
        self._dedupe_same_folder_versions(sets, loose, copies)
        all_decisions = list(sets) + list(loose)
        fates = self._fates(all_decisions)
        relocate = self._relocate(fates)
        self._split_suggestions()
        return Decisions(sets, fates, self.review, loose, relocate,
                         cleanup=self.cleanup, new_folders=self.new_folders,
                         split_clusters=self.split_clusters,
                         affinity_stats=self.affinity_stats,
                         resolve_stats=self.resolve_stats)

    def coser_of_folder(self, folder: str) -> str:
        """The coser of a folder under the shared rule (user/D/C token match)."""
        return coser_of_folder(self.tiers, folder)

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
                    and self.tiers.of(P.parent(r)) != X
                    and not self._is_advert(r)]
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
        # "none of its files move [to another set's target]" includes the per-image
        # moves into targets, but not the duplicate quarantine that keeps one version
        # per folder (invariant 5 needs that inside a user folder too). A stripped
        # replacement must drop both halves of the pair: the target copy stays where
        # it is, so it can also not be quarantined as "replaced".
        for d in list(sets) + list(loose):
            for better in [k for k in d.replace if P.key(P.parent(k)) in flagged]:
                replaced = d.replace.pop(better, None)
                if replaced:
                    d.redundant.pop(P.rel(replaced), None)
            for mapping in (d.bring, d.bring_media):
                for r in [r for r in mapping if P.key(P.parent(r)) in flagged]:
                    mapping.pop(r, None)
            self._recompute_sources(d)

    def _shared_verified_photos(self, folder: str, target_key: str, d: SetDecision) -> int:
        """Photographs of the set with verified copies both in ``folder`` and the target."""
        if self.groups is None:
            return self.min_claim if d.evidence.get(folder) == "verified" else 0
        fkey = P.key(folder)
        n = 0
        for p in d.photographs:
            parts = self.groups.members.get(p) or ()
            keys = {P.key(P.parent(r)) for r in parts}
            if fkey in keys and target_key in keys:
                n += 1
        return n

    def _identity_partner_in(self, rel: str, target_key: str) -> bool:
        """A verified version of this photograph already lives in the target folder."""
        if self.groups is None:
            return False
        gid = self.groups.group_of.get(P.rel(rel))
        if gid is None:
            return False
        for r in self.groups.members.get(gid) or ():
            if P.rel(r) != P.rel(rel) and P.key(P.parent(r)) == target_key:
                return True
        return False

    def _same_coser(self, a: str, b: str) -> bool:
        return coser_of_folder(self.tiers, a).casefold() == \
            coser_of_folder(self.tiers, b).casefold()

    def _affinity_allows(self, rel: str, folder: str, target_key: str,
                         d: SetDecision, collection: bool, tau: float) -> bool:
        if self.affinity is None:
            return True
        # identity is stronger than affinity, in both gates
        if self._identity_partner_in(rel, target_key):
            return True
        if not collection:
            need = min(self.min_claim, len(d.photographs))
            if self._shared_verified_photos(folder, target_key, d) >= need:
                return True
            row = self.affinity.folders.get(P.key(folder))
            if not row:
                return False
            top1 = P.key(str(row.get("top1_folder") or ""))
            share = _float(row, "top1_share")
            n1 = _int(row, "top1_n")
            n2 = _int(row, "top2_n")
            same_coser = _truthy(row.get("same_coser_top1", "1"))
            return (top1 == target_key and share >= AFFINITY_TOP1_SHARE
                    and n1 >= AFFINITY_TOP1_RATIO * n2 and same_coser)
        row = self.affinity.images.get(P.rel(rel))
        if not row:
            return False
        best = str(row.get("best_u_folder") or "")
        cos = _float(row, "best_cos")
        if P.key(best) == target_key and cos >= tau and self._same_coser(best, folder):
            return True
        return False

    def _pair_row(self, d: SetDecision, folder: str,
                  target_key: str) -> dict | None:
        """The ``pair_affinity`` row for (source folder part, cluster, U target)."""
        if self.affinity is None or not self.affinity.pairs:
            return None
        fkey = P.key(folder)
        for ckey in (str(d.cluster), str(P.key(str(d.cluster)))):
            row = self.affinity.pairs.get((fkey, ckey, target_key))
            if row is not None:
                return row
        return None

    def _apply_affinity(self, sets: list[SetDecision]) -> None:
        """Item 10/11: gate D/C moves into user targets.

        Precedence per source file: a ``pair_affinity`` row (identity | strong |
        weak) governs; without a row the folder/image affinity gate applies
        (single-set folder gate, per-image gate for collection/multi-set sources).
        A weak source part stays where it is and is reported.
        """
        self.affinity_stats = {"enabled": self.affinity is not None}
        if self.affinity is None:
            return
        multi = {P.key(x) for x in getattr(self.tiers.ctx, "multi_set", set())}
        agg: dict[tuple, dict] = {}
        pair_agg: dict[tuple, dict] = {}
        pair_counts: Counter = Counter()
        left = 0
        affected: set[int] = set()
        for d in sets:
            if d.target_mode != "user":
                continue
            tkey = P.key(d.target)
            items = []
            for name in ("bring", "replace", "bring_media"):
                for rel in list(getattr(d, name)):
                    items.append((name, P.rel(rel)))
            for name, rel in sorted(items):
                folder = P.parent(rel)
                tier = self.tiers.of(folder)
                if tier not in (D, C):
                    continue
                if self._resolve_row(d, folder) is not None:
                    continue                    # resolve.csv takes precedence
                prow = self._pair_row(d, folder, tkey)
                if prow is not None:
                    verdict = str(prow.get("verdict") or "").strip().lower()
                    pair_counts[verdict] += 1
                    if verdict == "identity":
                        continue
                    if verdict == "strong":
                        d.force_confirm = True
                        continue
                    # weak (or an unknown verdict): the part stays where it is
                    key = (P.key(folder), str(d.cluster), tkey,
                           P.key(str(prow.get("second_target") or "")))
                    if key not in pair_agg:
                        pair_agg[key] = {"folder": folder, "target": d.target,
                                         "cluster": d.cluster, "count": 0,
                                         "example": rel, "row": prow}
                    pair_agg[key]["count"] += 1
                else:
                    collection = tier == C or P.key(folder) in multi
                    if self._affinity_allows(rel, folder, tkey, d, collection,
                                             float(self.affinity.tau)):
                        continue
                    key = (P.key(folder), tkey, collection)
                    if key not in agg:
                        row = (self.affinity.images.get(rel) if collection
                               else self.affinity.folders.get(P.key(folder))) or {}
                        agg[key] = {"folder": folder, "target": d.target, "count": 0,
                                    "example": rel, "row": row,
                                    "collection": collection}
                    agg[key]["count"] += 1
                mapping = getattr(d, name)
                if name == "replace":
                    replaced = mapping.pop(rel, None)
                    if replaced:
                        d.redundant.pop(P.rel(replaced), None)
                else:
                    mapping.pop(rel, None)
                self._recompute_sources(d)
                left += 1
                affected.add(id(d))
        for key in sorted(pair_agg, key=lambda k: (k[0], k[1], k[2], k[3])):
            info = pair_agg[key]
            row = info["row"]
            score = _float(row, "score")
            threshold = _float(row, "threshold")
            second = str(row.get("second_target") or "")
            self.review.append({
                "category": "weak-set-match", "where": info["folder"],
                "detail": (f"{info['count']} file(s) of cluster {info['cluster']} would "
                           f"move to {info['target']!r} but pair affinity is weak "
                           f"(score {score:.4f} < threshold {threshold:.4f}, second "
                           f"{second!r})"),
                "advice": "the set may share only a colour/costume style with this folder; "
                          "check by eye before moving anything",
                "data": {"target": info["target"], "cluster": info["cluster"],
                         "count": info["count"], "example": info["example"],
                         "score": score, "threshold": threshold,
                         "verdict": str(row.get("verdict") or ""),
                         "second_target": second,
                         "second_score": _float(row, "second_score"),
                         "margin": _float(row, "margin"),
                         "n": _int(row, "n")}})
        for key in sorted(agg, key=lambda k: (k[0], k[1], k[2])):
            info = agg[key]
            row = info["row"]
            detail = (f"{info['count']} file(s) would move to {info['target']!r} but the "
                      f"affinity gate is weak")
            if row:
                detail += (f" (top1 {row.get('top1_folder', '')!r} share "
                           f"{row.get('top1_share', '')}, {row.get('top1_n', '')} vs "
                           f"{row.get('top2_n', '')})")
            self.review.append({
                "category": "weak-folder-match", "where": info["folder"],
                "detail": detail,
                "advice": "the folder may belong to another coser/set; review the match "
                          "before moving anything",
                "data": {"target": info["target"], "count": info["count"],
                         "example": info["example"],
                         "collection": info["collection"],
                         "top1_folder": row.get("top1_folder", ""),
                         "top1_share": row.get("top1_share", ""),
                         "top1_n": row.get("top1_n", ""),
                         "top2_folder": row.get("top2_folder", ""),
                         "top2_n": row.get("top2_n", ""),
                         "best_u_folder": row.get("best_u_folder", ""),
                         "best_cos": row.get("best_cos", "")}})
        self.affinity_stats = {"enabled": True, "tau": float(self.affinity.tau),
                               "files_left": left, "sets_affected": len(affected),
                               "folders_flagged": len(agg),
                               "pair_rows": len(self.affinity.pairs),
                               "pair": dict(pair_counts),
                               "weak_set_match": len(pair_agg),
                               "pair_sets_weak": len({k[1] for k in pair_agg})}

    # --------------------------------------------------------------- resolve.csv
    def _resolve_row(self, d: SetDecision, folder: str) -> dict | None:
        if self.resolve is None:
            return None
        return self.resolve.rows.get((P.key(folder), str(d.cluster)))

    def _part_photos(self, d: SetDecision, folder: str, copies) -> set[str]:
        fkey = P.key(folder)
        return {p for p in d.photographs
                if any(P.key(P.parent(r)) == fkey for r in copies.get(p, []))}

    def _strip_part(self, d: SetDecision, folder: str) -> None:
        fkey = P.key(folder)
        for name in ("bring", "bring_media"):
            mapping = getattr(d, name)
            for r in [r for r in mapping if P.key(P.parent(P.rel(r))) == fkey]:
                mapping.pop(r, None)
        for better in [k for k in d.replace if P.key(P.parent(P.rel(k))) == fkey]:
            replaced = d.replace.pop(better, None)
            if replaced:
                d.redundant.pop(P.rel(replaced), None)
        for better, replaced in list(d.replace.items()):
            if P.key(P.parent(P.rel(replaced))) == fkey:
                d.replace.pop(better, None)
                d.redundant.pop(P.rel(replaced), None)
        # owner rule: byte-identical copies and lower versions are quarantined whether
        # or not the set moves -- keep d.redundant entries (invariant 5/dup rule)
        for r in [r for r in d.untouched if P.key(P.parent(P.rel(r))) == fkey]:
            d.untouched.pop(r, None)
        self._recompute_sources(d)

    def _split_part(self, d: SetDecision, part_photos: set[str], target: str, copies,
                    folder_photos, mode: str = "user", label: str = "") -> SetDecision:
        rels = {P.rel(r) for p in part_photos for r in copies.get(p, [p])}
        rels |= {P.rel(r) for r in d.bring
                 if photo_id(self.groups, P.rel(r)) in part_photos}
        d.photographs = [p for p in d.photographs if p not in part_photos]
        for name in ("bring", "bring_media"):
            mapping = getattr(d, name)
            for r in [r for r in mapping
                      if P.rel(r) in rels
                      or photo_id(self.groups, P.rel(r)) in part_photos]:
                mapping.pop(r, None)
        for better in [k for k in d.replace
                       if P.rel(k) in rels
                       or photo_id(self.groups, P.rel(k)) in part_photos]:
            replaced = d.replace.pop(better, None)
            if replaced:
                d.redundant.pop(P.rel(replaced), None)
        for r in [r for r in d.redundant
                  if P.rel(r) in rels or photo_id(self.groups, P.rel(r)) in part_photos]:
            d.redundant.pop(r, None)
        for r in [r for r in d.untouched if P.rel(r) in rels]:
            d.untouched.pop(r, None)
        self._recompute_sources(d)
        nd = SetDecision(cluster=d.cluster, target=target, target_mode=mode,
                         photographs=sorted(part_photos), label=label,
                         why=d.why)
        self._fill(nd, set(part_photos), copies)
        all_rels = sorted({r for p in part_photos for r in copies.get(p, [p])})
        holders = Counter(P.parent(r) for r in all_rels)
        nd.evidence = self._evidence(nd, set(part_photos), copies, folder_photos, holders)
        return nd

    def _resolve_images(self, folder: str, photos: Iterable[str], copies) -> int:
        fkey = P.key(folder)
        return sum(1 for p in photos for r in copies.get(p, [])
                   if P.key(P.parent(r)) == fkey)

    def _resolve_problem(self, d: SetDecision, row: dict, final: str,
                         part_photos: set[str], dc_sources: set[str]) -> str:
        """Why a resolve row cannot be applied safely ('' = it can)."""
        verdict = str(row.get("verdict") or "").strip().lower()
        if verdict == "new":
            return ""
        if verdict not in ("identity", "auto", "confirm", "stay"):
            return "unknown-verdict"
        if not final:
            return "final-target-missing"
        if not part_photos:
            return "part-already-claimed"
        if P.key(final) != P.key(d.target):
            if P.key(final) not in self._existing_keys:
                return "final-target-missing-folder"
            if P.key(final) in dc_sources:
                return "target-is-dir-op-source"
        return ""

    def _apply_resolve(self, sets: list[SetDecision], copies, folder_photos) -> None:
        """Owner-approved residual-clustering resolutions (``--resolve``).

        Takes precedence over pair_affinity and the image/folder gate for the parts it
        covers: identity/auto move (auto), confirm moves (confirm), stay keeps the
        part where it is with a ``weak-set-match`` item, new builds a new folder. A row
        the builder cannot apply safely leaves the part where it is, with a review
        item. Rows that match no decided part fall back to pair/affinity.
        """
        if self.resolve is None:
            self.resolve_stats = {"enabled": False}
            return
        counts: Counter = Counter()
        images: Counter = Counter()
        unusable: dict[str, dict] = {}
        seen: set[tuple[str, str]] = set()
        dc_sources = {P.key(f) for d in sets for f in d.sources
                      if self.tiers.of(f) in (D, C)}
        out: list[SetDecision] = []
        for d in sets:
            if d.target_mode == "stay":
                out.append(d)
                continue
            for folder in sorted(list(d.sources)):
                if self.tiers.of(folder) not in (D, C):
                    continue
                row = self._resolve_row(d, folder)
                if row is None:
                    continue
                seen.add((P.key(folder), str(d.cluster)))
                if folder not in d.sources:       # an earlier part split removed it
                    continue
                verdict = str(row.get("verdict") or "").strip().lower()
                final = P.rel(str(row.get("final_target") or ""))
                evidence = str(row.get("evidence") or "")
                part_photos = self._part_photos(d, folder, copies)
                n_img = self._resolve_images(folder, part_photos, copies)
                problem = self._resolve_problem(d, row, final, part_photos, dc_sources)
                if problem:
                    info = unusable.setdefault(problem, {"parts": 0, "images": 0})
                    info["parts"] += 1
                    info["images"] += n_img
                    self._strip_part(d, folder)
                    self.review.append({
                        "category": "resolve-unusable", "where": folder,
                        "detail": (f"resolve row for cluster {d.cluster} cannot be "
                                   f"applied ({problem}); the part stays where it is "
                                   f"({evidence or 'no evidence text'})"),
                        "advice": "fix the resolve row (target/part) before the next run",
                        "data": {"cluster": d.cluster, "verdict": verdict,
                                 "final_target": final, "reason": problem,
                                 "n": _int(row, "n"), "evidence": evidence,
                                 "prob": row.get("prob"),
                                 "second_target": row.get("second_target")}})
                    continue
                counts[verdict] += 1
                images[verdict] += n_img
                if verdict == "stay":
                    self._strip_part(d, folder)
                    self.review.append({
                        "category": "weak-set-match", "where": folder,
                        "detail": (f"resolve: the part of cluster {d.cluster} stays where it "
                                   f"is ({evidence or 'no evidence text'})"),
                        "advice": "residual clustering error: the owner evidence says this "
                                  "part does not belong to the target",
                        "data": {"cluster": d.cluster, "target": d.target,
                                 "final_target": final, "evidence": evidence,
                                 "verdict": verdict, "prob": row.get("prob"),
                                 "second_target": row.get("second_target"),
                                 "second_prob": row.get("second_prob")}})
                    continue
                if verdict == "new":
                    part_rels = sorted({r for p in part_photos
                                        for r in copies.get(p, [p])})
                    label = (self.label_fn(part_rels) or "").strip()
                    target = self._new_target(
                        label, part_rels, Counter(P.parent(r) for r in part_rels))
                    if not target:
                        self._strip_part(d, folder)
                        continue
                    nd = self._split_part(d, part_photos, target, copies, folder_photos,
                                          mode="new", label=label)
                    nd.severity_override = "confirm"
                    out.append(nd)
                elif verdict in ("identity", "auto", "confirm"):
                    if P.key(final) == P.key(d.target):
                        d.severity_override = "confirm" if verdict == "confirm" else "auto"
                        continue
                    nd = self._split_part(d, part_photos, final, copies, folder_photos)
                    nd.severity_override = "confirm" if verdict == "confirm" else "auto"
                    out.append(nd)
            out.append(d)
        sets[:] = out
        uncovered_parts = 0
        uncovered_images = 0
        uncovered_verdicts: Counter = Counter()
        for key, row in self.resolve.rows.items():
            if key in seen:
                continue
            uncovered_parts += 1
            uncovered_images += _int(row, "n")
            uncovered_verdicts[str(row.get("verdict") or "").strip().lower()] += 1
        unknown = {str(r.get("verdict") or "").strip().lower()
                   for r in getattr(self.resolve, "rows", {}).values()}
        self.resolve_stats = {
            "enabled": True,
            "total_rows": len(self.resolve.rows),
            "parts": dict(counts),
            "images": dict(images),
            "applied_parts": sum(counts.values()),
            "applied_images": sum(images.values()),
            "unusable": {k: dict(v) for k, v in unusable.items()},
            "unusable_parts": sum(v["parts"] for v in unusable.values()),
            "unusable_images": sum(v["images"] for v in unusable.values()),
            "uncovered": {"parts": uncovered_parts, "images": uncovered_images,
                          "verdicts": dict(uncovered_verdicts)},
            "verdicts_present": sorted(unknown or ()),
        }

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
                if self._is_advert(f.rel):
                    continue                    # the audit quarantines adverts (batch 1)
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

    def _dedupe_same_folder_versions(self, sets: list[SetDecision],
                                     loose: list[SetDecision], copies) -> None:
        """Invariant 5 even in folders no set targets: one version per photograph.

        A "stay" resolve part (or a part no set wants) can leave two versions of one
        photograph in the same folder; quarantine the worse copies with the best one
        as keeper, like the duplicate-in-user-folder rule does for target folders.
        """
        targets = {P.key(d.target) for d in sets if d.target_mode != "stay"}
        mapped: set[str] = set()
        for d in list(sets) + list(loose):
            mapped |= {P.rel(r) for name in ("bring", "bring_media", "replace",
                                             "redundant", "untouched")
                       for r in getattr(d, name)}
        by_rel: dict[str, str] = {}
        for p, rels in copies.items():
            for r in rels:
                by_rel[P.rel(r)] = p
        by_folder: dict[tuple[str, str], list[str]] = defaultdict(list)
        for rel, p in by_rel.items():
            folder = P.parent(rel)
            if self.tiers.of(folder) not in (U, D, C):
                continue
            if P.key(folder) in targets:
                continue                    # target plans already keep one version
            by_folder[(P.key(folder), p)].append(rel)
        extra: dict[str, SetDecision] = {}
        for (_, p), rels in sorted(by_folder.items()):
            rels = sorted(rels)
            if len(rels) < 2:
                continue
            keeper = min(rels, key=lambda r: (rank_of(self.groups, r), r))
            for r in rels:
                if r == keeper or r in mapped:
                    continue
                folder = P.parent(r)
                d = extra.get(P.key(folder))
                if d is None:
                    d = SetDecision(cluster=-1, target=folder, target_mode="stay",
                                    photographs=[])
                    extra[P.key(folder)] = d
                    loose.append(d)
                d.redundant[r] = keeper
                mapped.add(r)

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
