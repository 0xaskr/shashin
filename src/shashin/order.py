"""Series-aware order analysis and renumbering of one folder of a photo set.

A folder is often several series concatenated: a main-camera set plus a phone
selfie series that restarts its numbering, or two shoots saved under the same
naming scheme. Sorting such a folder by the trailing number interleaves the
series, which is the classic mechanical mistake. This module ports the validated
v3 planner and keeps its behaviour:

1. strip a uniform running prefix, then parse ``<family><separator><index>``;
2. inside a family, duplicate indices mean several series. They are separated by
   camera class (EXIF model plus aspect bucket) or, in prefixed folders, by the
   index restarting in prefix order;
3. each series is judged on its own: browse order versus index order;
4. the gate: if browse order follows real capture time and the index contradicts
   it, browse order is kept (batch-written EXIF is detected and ignored);
5. series stay contiguous blocks in their current block order, and loose files
   keep their position before or after the blocks.

Real capture time is checked first because bulk renamers rewrite
DateTimeOriginal for a whole folder within seconds; such timestamps only repeat
the processing order and judging that same order with them would be circular.

The album primitives from the earlier ``album_analysis`` script (natural sort,
Kendall tau, number extraction, series segmentation, capture blocks) are kept as
pure helpers; the tests in ``test_order.py`` cover them.
"""
from __future__ import annotations

import collections
import os
import re
from dataclasses import dataclass, field
from datetime import datetime

GATE_TAU = 0.90          # browse order this correlated with real time is trusted
GATE_MARGIN = 0.05       # ... and must beat the index order by this much
MIN_SERIES = 3           # a family this small is loose files, not a series

PREFIX = re.compile(r"^(\d{2,5})[_\-\s.]+(?=\S)")
TAIL = re.compile(r"^(?P<fam>.*?)[_\-\s(（]*?(?P<idx>\d{1,4})\)?$")
_RUNNING = re.compile(r"^\d{1,5}[_\-\s.]+")

# --- album_analysis primitives ------------------------------------------------
NUM_PATTERNS = [
    (re.compile(r"^(\d{1,4})[_\-.\s]"), "leading"),       # 01_foo.jpg
    (re.compile(r"^(\d{1,4})$"), "bare"),                 # 7.jpg
    (re.compile(r"\((\d{1,4})\)$"), "parenthesised"),     # Name (14).jpg
    (re.compile(r"[_\-\s](\d{1,4})$"), "trailing"),       # Name_14.jpg
    (re.compile(r"(\d{1,4})$"), "suffix-digits"),         # name14.jpg
]
VERSION_SUFFIX = re.compile(r"[_\-\s]+v\d{1,2}$", re.IGNORECASE)
FAMILY_RE = re.compile(r"^(.*?)[_\-\s(（]*\d")
RESTART_TO = 2       # a series restarts when the number drops to this or lower ...
RESTART_FROM = 4     # ... from a previous value at least this large
MIN_SEGMENT = 5      # smallest block that counts as a set
GAP_DAYS = 30        # capture-date gap that separates two shoots
MAX_TAU_N = 1500     # cap for the O(n^2) rank work


@dataclass(frozen=True)
class OrderResult:
    """Outcome of :func:`analyze` for one folder.

    ``order`` is the list to use: the fixed order when ``decision == "fix"``,
    browse order otherwise. ``series`` holds ``(label, files, day, kind)``,
    ``decisions`` holds ``(label, verdict, tau_browse, tau_index, mechanism)``.
    """

    order: list[str]
    decision: str
    series: list[tuple[str, int, str, str]] = field(default_factory=list)
    decisions: list[tuple[str, str, float | None, float | None, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    has_prefix: bool = False
    index: dict[str, int] = field(default_factory=dict)


# ================================================================ pure helpers
def natural_key(name: str):
    """Sort key that orders '2' before '10' (human/natural order)."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def to_ranks(values) -> list[int]:
    """Map sortable values (ints, datetimes) to 0-based ranks; ties share a rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0] * len(values)
    pos = 0
    while pos < len(order):
        end = pos
        while end + 1 < len(order) and values[order[end + 1]] == values[order[pos]]:
            end += 1
        for k in range(pos, end + 1):
            ranks[order[k]] = pos
        pos = end + 1
    return ranks


def kendall_tau(order_a, order_b) -> float:
    """Rank correlation of two orderings of the same items, in [-1, 1].

    Both inputs are ranked first, so ints and datetimes share one code path.
    Ties on either side contribute nothing.
    """
    n = len(order_a)
    if n < 2:
        return 1.0
    ra, rb = to_ranks(order_a), to_ranks(order_b)
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            da, db = ra[i] - ra[j], rb[i] - rb[j]
            if da == 0 or db == 0:
                continue
            if (da > 0) == (db > 0):
                conc += 1
            else:
                disc += 1
    total = conc + disc
    return (conc - disc) / total if total else 1.0


def clean_stem(stem: str) -> str:
    """Drop a version marker: 'Bunny_38_v1' is item 38, not item 1."""
    return VERSION_SUFFIX.sub("", stem.strip())


def extract_number(stem: str):
    """The publisher number of a stem and where it sits, or ``(None, 'none')``."""
    s = clean_stem(stem)
    for rx, kind in NUM_PATTERNS:
        m = rx.search(s)
        if m:
            try:
                return int(m.group(1)), kind
            except ValueError:
                continue
    return None, "none"


def family_of(stem: str) -> str:
    """Alphabetic family before the first number: 'Bunny_37' -> 'Bunny'."""
    m = FAMILY_RE.match(clean_stem(stem))
    if not m:
        return ""
    fam = m.group(1).strip(" _-.()（）")
    return fam if len(fam) >= 2 else ""


def segment_positions(seq):
    """Split a browse-ordered number sequence into series at each restart.

    A drop to a small number starts a new series only if the next numbered item
    does not continue the current series (it must not exceed the current
    series' maximum). A lone duplicate such as '1' inside 1..29, 30..39
    therefore stays part of one series. Unknown numbers (None) stay with the
    open series.
    """
    segs = [[]]
    prev = None
    cur_max = None
    for pos, n in enumerate(seq):
        if (n is not None and prev is not None and cur_max is not None
                and n <= RESTART_TO and prev >= RESTART_FROM):
            nxt = next((m for m in seq[pos + 1:] if m is not None), None)
            if nxt is not None and nxt <= cur_max:
                segs.append([])
                cur_max = None
        segs[-1].append(pos)
        if n is not None:
            prev = n
            cur_max = n if cur_max is None else max(cur_max, n)
    return [s for s in segs if s]


def known_in(seg, seq) -> list[int]:
    """Positions of a segment that carry a known number."""
    return [p for p in seg if seq[p] is not None]


def composition_check(seq, segs):
    """True when the sequence is several genuine series, not a shuffle.

    Requires 2..12 series of at least :data:`MIN_SEGMENT` numbered items
    covering at least 80 % of the numbered items, and each series internally
    increasing (tau >= 0.8). Without the internal check a random shuffle would
    look like composition.
    """
    known_total = sum(1 for n in seq if n is not None)
    if known_total == 0:
        return False, []
    long_segs = [s for s in segs if len(known_in(s, seq)) >= MIN_SEGMENT]
    covered = sum(len(known_in(s, seq)) for s in long_segs)
    if not (2 <= len(long_segs) <= 12 and covered >= 0.8 * known_total):
        return False, long_segs
    for s in long_segs:
        k = known_in(s, seq)
        if kendall_tau(k, [seq[p] for p in k]) < 0.8:
            return False, long_segs
    return True, long_segs


def parse_exif(s: str):
    """Parse an EXIF-style ('2023:09:12 10:11:40') timestamp, or None."""
    if not s:
        return None
    try:
        return datetime.strptime(s.strip()[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None


def capture_blocks(pairs):
    """``[(datetime, row_index)]`` -> blocks split at gaps of at least GAP_DAYS."""
    if not pairs:
        return []
    pairs = sorted(pairs)
    blocks = [[pairs[0][1]]]
    for (t0, _), (t1, i1) in zip(pairs, pairs[1:]):
        if (t1 - t0).days >= GAP_DAYS:
            blocks.append([])
        blocks[-1].append(i1)
    return blocks


# ================================================================ v3 planner
def _ts(s):
    """Parse a capture timestamp in EXIF or catalog ('YYYY-MM-DD ...') form."""
    if not s:
        return None
    s = s.strip()
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s[:19], fmt)
        except (ValueError, TypeError):
            continue
    return None


def real_capture_times(dts) -> bool:
    """Do these timestamps look like a real shoot rather than a batch write?

    Bulk renamers and exporters rewrite DateTimeOriginal for a whole folder
    within a second or two (seen: 134 files inside 60 s). Such times only
    repeat the order the tool processed the files in, so using them to judge
    that same order would be circular.
    """
    ts = [t for t in (_ts(s) for s in dts) if t]
    if len(ts) < max(3, 0.8 * len(dts)):
        return False
    if len(set(ts)) < 0.8 * len(ts):
        return False
    span = (max(ts) - min(ts)).total_seconds()
    return span >= max(60.0, 2.0 * len(ts))


def camera_class(meta) -> tuple:
    """Camera+aspect bucket used to tell two series of one family apart."""
    w, h = meta.get("w") or 0, meta.get("h") or 0
    model = (meta.get("model") or "").strip()
    if meta.get("ext") == ".gif":
        return ("gif", "anim")
    if not w or not h:
        bucket = "?"
    else:
        r = max(w, h) / min(w, h)
        bucket = "wide" if r >= 1.45 else "narrow"
    return (model, bucket)


def split_prefix(stems) -> tuple[bool, list[str], list[int | None]]:
    """Return ``(has_prefix, remainder stems, prefix numbers)`` for a folder.

    A uniform running prefix is at least 80 % of the stems (and six stems),
    zero-padded numbers followed by a separator, dense and consecutive in
    number, while the remainder still carries a number of its own.
    """
    nums, rest = [], []
    for s in stems:
        m = PREFIX.match(s)
        if m:
            nums.append(int(m.group(1)))
            rest.append(s[m.end():])
        else:
            nums.append(None)
            rest.append(s)
    known = sorted(n for n in nums if n is not None)
    if len(known) < 0.8 * len(stems) or len(known) < 6:
        return False, list(stems), nums
    span = known[-1] - known[0] + 1
    dense = len(set(known)) >= 0.95 * len(known) and span <= 1.3 * len(known)
    inner = sum(1 for r in rest if re.search(r"\d", r)) >= 0.8 * len(rest)
    if dense and inner:
        return True, rest, nums
    return False, list(stems), nums


def parse(stem: str):
    """Parse ``<family><separator><trailing index>``; ``('', None)`` when none."""
    s = stem.strip()
    s = re.sub(r"[_\-\s]+(v\d{1,2}|min)$", "", s, flags=re.I)
    m = TAIL.match(s)
    if not m:
        return "", None
    fam = m.group("fam").strip(" _-.(（")
    return fam.lower(), int(m.group("idx"))


def meaningful_family(fam: str) -> bool:
    """Does this family name identify a real photo set?

    Filenames carry two different kinds of trailing number. "Bunny_01" names a
    set; "1 (14).jpg" is just download numbering, and treating its "1" as a set
    name would create a folder called "1". A family qualifies when it contains
    a letter (Latin or CJK), or when it is a multi-digit set code such as
    "000" or "2023_5_1". A bare single digit never qualifies.
    """
    f = fam.strip()
    if not f:
        return False
    if any(ch.isalpha() for ch in f):
        return True
    digits = re.sub(r"[^0-9]", "", f)
    return len(digits) >= 2


def _tau(xs, ys) -> float:
    if len(xs) < 3:
        return 1.0
    return kendall_tau(xs, ys)


def analyze(names, meta, cfg=None) -> OrderResult:
    """Series-aware order of one folder's image names.

    ``names`` are file names (no folders). ``meta`` maps a name to a dict with
    optional ``w``, ``h``, ``model``, ``dt`` (capture time) and ``ext``.
    ``cfg`` is optional; its ``cfg.order`` thresholds are used when given and
    the module defaults (the same values) otherwise.
    """
    cfg_order = getattr(cfg, "order", None)
    gate_tau = getattr(cfg_order, "gate_tau", GATE_TAU)
    gate_margin = getattr(cfg_order, "gate_margin", GATE_MARGIN)
    min_series = getattr(cfg_order, "min_series", MIN_SERIES)

    browse = sorted(names, key=natural_key)
    pos = {n: i for i, n in enumerate(browse)}
    stems = [os.path.splitext(n)[0] for n in browse]
    has_prefix, rest, _ = split_prefix(stems)
    fam_of, idx_of = {}, {}
    for n, r in zip(browse, rest):
        fam, idx = parse(r)
        if idx is not None:
            fam_of[n], idx_of[n] = fam, idx
    fams: dict[str, list[str]] = collections.defaultdict(list)
    for n in browse:
        if n in idx_of:
            fams[fam_of[n]].append(n)
    loose = [n for n in browse if n not in idx_of]
    for f in [f for f, v in fams.items() if len(v) < min_series]:
        loose.extend(fams.pop(f))
    loose.sort(key=pos.get)

    series, notes, ambiguous = [], [], False
    for fam, members in fams.items():
        idxs = [idx_of[n] for n in members]
        if len(set(idxs)) == len(idxs):
            series.append(("idx", fam, members))
            continue
        # duplicate indices: try camera classes
        byc: dict[tuple, list[str]] = collections.defaultdict(list)
        for n in members:
            byc[camera_class(meta.get(n, {}))].append(n)
        if len(byc) >= 2 and all(len({idx_of[n] for n in v}) == len(v) for v in byc.values()):
            for c, v in byc.items():
                series.append(("class", f"{fam}|{c[0] or '-'}|{c[1]}", v))
            continue
        if has_prefix:
            runs, cur, seen = [], [], set()
            for n in members:                       # members are in prefix order
                if idx_of[n] in seen:
                    runs.append(cur)
                    cur, seen = [], set()
                cur.append(n)
                seen.add(idx_of[n])
            runs.append(cur)
            big = [r for r in runs if len(r) >= min_series]
            if len(big) >= 2 and sum(len(r) for r in big) >= 0.9 * len(members):
                for k, r in enumerate(big, 1):
                    series.append(("run", f"{fam}|run{k}", r))
                for r in runs:
                    if len(r) < min_series:
                        loose.extend(r)          # stray extras keep their place
                loose.sort(key=pos.get)
                continue
        ambiguous = True
        notes.append(f"family '{fam}' repeats indices and no camera class or "
                     f"index restart separates them")
        series.append(("ambiguous", fam, members))

    decisions, fixed = [], {}
    for kind, label, members in series:
        cur = sorted(members, key=pos.get)
        exp = sorted(members, key=lambda n: (idx_of[n], natural_key(n)))
        if kind == "ambiguous" or cur == exp:
            fixed[label] = cur
            decisions.append((label, "ok" if cur == exp else "ambiguous", None, None, ""))
            continue
        # How did the current order arise? Two mechanical errors are certain:
        # the index sorted as text (1, 10, 11, 2 ...) and a reversed sort.
        lexi = sorted(members, key=lambda n: (str(idx_of[n]), natural_key(n)))
        mech = "lexicographic" if cur == lexi else "reversed" if cur == exp[::-1] else ""
        tau_cur = tau_idx = None
        real = real_capture_times([meta.get(n, {}).get("dt") or "" for n in members])
        if real:
            t = {n: meta[n]["dt"] for n in members if meta.get(n, {}).get("dt")}
            ds = sorted(t, key=pos.get)
            tau_cur = _tau(list(range(len(ds))), [t[n] for n in ds])
            di = sorted(t, key=lambda n: (idx_of[n], natural_key(n)))
            tau_idx = _tau(list(range(len(di))), [t[n] for n in di])
        if real and tau_cur >= gate_tau and tau_cur > tau_idx + gate_margin:
            # current order follows real capture time, the index does not
            verdict = "gated"
        elif mech:
            verdict = "fix"
        elif real and tau_idx >= gate_tau:
            mech = "index confirmed by capture time"
            verdict = "fix"
        else:
            verdict = "review"
        fixed[label] = exp if verdict == "fix" else cur
        decisions.append((label, verdict, tau_cur, tau_idx, mech))

    blocks = sorted(series, key=lambda s: min(pos[n] for n in s[2]))
    first = min((min(pos[n] for n in s[2]) for s in series), default=len(browse))
    before = [n for n in loose if pos[n] < first]
    after = [n for n in loose if pos[n] >= first]
    order = before + [n for s in blocks for n in fixed[s[1]]] + after
    kinds = {d[1] for d in decisions}
    decision = ("fix" if "fix" in kinds else
                "ambiguous" if ambiguous else
                "review" if "review" in kinds else
                "gated" if "gated" in kinds else "ok")
    if decision == "fix" and order == browse:
        decision = "ok"
    if decision != "fix":
        order = browse
    # several same-class series from different days = several shoots
    shoots = []
    for kind, label, members in series:
        days = collections.Counter((meta.get(n, {}).get("dt") or "")[:10] for n in members)
        day = days.most_common(1)[0][0] if days else ""
        shoots.append((label, len(members), day, kind))
    return OrderResult(order=order, decision=decision, series=shoots,
                       decisions=decisions, notes=notes, has_prefix=has_prefix,
                       index=idx_of)


def strip_running_prefix(name: str) -> str:
    """Remove a bulk-rename running prefix such as '0424_' from a file name."""
    base = os.path.basename(name.replace("\\", "/"))
    return _RUNNING.sub("", base, count=1) or base


def renumber(order, digits: int | None = None, strip_prefix: bool = True) -> dict[str, str]:
    """Map an ordered list of file names to ``NNN_<stem><ext>`` names.

    ``NNN`` runs 1..n and is zero-padded to ``max(digits or 3, len(str(n)))``;
    callers pass ``cfg.plan.prefix_digits``. With ``strip_prefix`` an existing
    running prefix is dropped first, so re-numbering a renumbered folder does
    not stack prefixes.
    """
    width = max(int(digits) if digits else 3, len(str(len(order))))
    out: dict[str, str] = {}
    for pos, old in enumerate(order, 1):
        base = os.path.basename(old.replace("\\", "/"))
        stem, ext = os.path.splitext(base)
        core = (strip_running_prefix(stem) if strip_prefix else stem) or stem
        out[old] = f"{pos:0{width}d}_{core}{ext}"
    return out
