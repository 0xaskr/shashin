# Review: builder (decide.py, plan/builder.py, plan/report.py, commands/plan.py, pair_affinity and --resolve readers)

Reviewer: `review`. Written 2026-12-11 19:55. Read-only: no GPU (`CUDA_VISIBLE_DEVICES=""`), plans written only to `/tmp`,
nothing written to the library, the quarantine root or `~/shashin-work`. Real names appear only in
`scratch/review/out/`; this report uses counts and masked shapes.

## What was reviewed

The code moved twice during the review. The findings below are against **855036d** (16:51). It is byte-identical
to my `/tmp/rv_wc7` snapshot (0 differing .py files), and the current `~/shashin-work/plan/r4-base` (16:26:27) is
byte-identical to my rebuild from it.

| file (855036d) | mtime (12-11) | lines |
|---|---|---|
| src/shashin/decide.py | 12:59:29 | 1429 |
| src/shashin/plan/builder.py | 16:22:36 | 2358 |
| src/shashin/plan/report.py | 09:24:34 | 143 |
| src/shashin/commands/plan.py | 13:01:34 | 333 |
| src/shashin/cluster/affinity.py (pair_affinity writer) | 11:43:13 | 818 |
| src/shashin/cluster/resolve.py (resolve.csv writer, 855036d version) | - | - |
| src/shashin/plan/review.py (context) | 09:38:39 | 1014 |
| tests: test_builder_basics 01:47:44, _cli 09:32:15, _e2e 00:51:47, _kinds 16:03:40, _lib 11:50:00, _model 01:50:01, _round2 16:23:10, _vonam 15:36:40; test_decide 12-10 23:05:13, _findings 13:04:51, _loose 00:40:36, _pair 11:15:53, _resolve 13:02:34, _round2 09:55:25 | | |

**Not reviewed:** the uncommitted edits made after 855036d (decide.py 19:43:46, builder.py 19:44:10,
commands/plan.py 18:51:00, resolve.py 18:37:13). Lead's `plan/r5` (19:41) comes from them and still fails
checks 5 and 9 (see B1).

Tests: 114 builder/decide tests pass in 0.7 s on c2bc164. The full suite passes on 855036d (460 passed, 4 skipped).
Plans are deterministic: two rebuilds with PYTHONHASHSEED 1 and 2 gave identical plan.jsonl files.

Fixed during the review:
- c2bc164 (the commit I was asked to review) fails required checks 4 and 9 on the real data:
  - check 4: 384 sidecars end away from their media;
  - check 9: 54 order problems.
- Cause: when two members of a target share a basename, `_order_members` builds `by_name`, which collapses them.
  One member is then planned twice (a move followed by a rename), and its sidecar only follows the first op.
- 855036d fixes this with the `dup_names` guard (builder.py:701-714) and adds
  test_builder_round2.py:221. The base plan then passes 11/11.
- I could not reproduce the 15:18 r4-base, which reported 11/11 with 58,609 ops, from c2bc164. My c2bc164
  rebuild has 59,014 ops and fails, so that first r4-base was built from other code.

## Owner rules on the base plan (r4-base = 855036d, `--clustering final3 --affinity embeddinggemma2`, no --resolve)

| rule | result |
|---|---|
| excluded AI folder untouched | check 3 passes, 0 ops. A resolve row that names the AI folder as `final_target` also produces 0 ops (tamper test). |
| target priority user > download > new | 617 sets go to user folders, 189 to download folders, 47 to download folders placed under a user folder, 85 to new folders. 8 download targets have a user folder holding ≥ min(3,n) of their photographs. In all 8 the download folder sits directly under a user folder and holds more of the set. Consistent with `choose_target`. |
| best version kept | check 5 passes. 0 video groups lose their best-quality copy (p117). |
| merged set leaves nothing, or the leftover is reported | check 8 passes. 91 D/C folders are partly moved, and every one has a review item. |
| order gate, no interleaving | 0 newly interleaved series (p119). The time sort inside blocks remains: see M2. |
| no collision suffixes | check 10: 0 suffixes. 0 `collision` items (V3 fixed). |
| conflicts on the post-execution state | check 1: 0 refused. The 1 simulation-refused, 2 relocate-conflict and 23 unit-not-empty items are reported. |
| digiKam labels | not a version preference (consistent). The labels of quarantined copies are not carried over or reported: see M3. |
| encrypted archives | 42 ENCRYPTED and 1 PARTIAL archive: 0 ops, every one has a review item. They are all missing from review_items.json: see M4. |
| new folders ASCII | check 10: 0 non-ASCII new folders. |
| videos keep their names | 0 video names change; 529 untouched, 19 moved with the name kept, 562 quarantined. video_name_twins.csv has 0 rows (V2 fixed). |

## Vonam probes re-run against 855036d

| id | then | now |
|---|---|---|
| V1 hub keeper | 21 hub swaps, 12 rating changes | **fixed**: 0 hub swaps, 0 groups whose best copy is quarantined. 12 D-tier video copies with a rating are still quarantined while the kept copy has none (part of M3). |
| V2 twin rule | 264 same-name pairs matched, 220 false | **fixed**: twins come only from dups.csv; 0 twins, 0 renamed videos. |
| V3 keeper planned twice | 5-12 false collisions | **fixed**: 0 collision items. |
| O1 order | 9 folders interleaved; check 9 circular | interleaving **fixed** (0); check 9 now gets the pre-order series (1,462). The reordering of `ok` folders remains: **M2**. |
| O2 prefix strip | 41 only-number losses, 179 years, 39 of 106 folders not dense | **mostly fixed**: 0 years, 4 only-number losses, 8 of 60 folders not dense (m2). |
| N1 note-text identity | latent | unchanged (m3). |
| V4, V5, V6 | | not re-checked (outside these files). |

## Blocker

### B1. `--resolve` plans fail required checks 5 and 9 and can target collection folders
- **Measured:**
  - 855036d with `resolve/final3.v3`: 9/11 pass. Check 5 fails in 5 folders (two versions of a photograph in one
    folder). Check 9 fails in 3 folders. With `final3.v2` the result was the same pattern (check 5: 10 folders).
  - Lead's `plan/r5` (uncommitted code) still fails check 5 (2 folders) and check 9 (1 folder). In the v3 plan
    and in r5, check 9 reports the same 29-file folder, which gets the number 003 twice.
- **Mechanism (a), verified:** `_strip_part` (decide.py:1102-1120) runs for a `stay` row and for a `new` part
  without a name. It deletes the part's `bring` and `redundant` entries.
  - In the base plan, one copy of the photograph left the folder and the other was quarantined as a lower version.
  - With the part stripped, both copies stay and the D/C folder ends up with two versions.
  - 2 of the 5 v3 failures have this shape: the base plan had one `set-merge` out and one `version-merge` to quar.
- **Mechanism (b), verified:** `_apply_resolve` (decide.py:1181, 1213-1219) accepts any `final_target`.
  `_split_part` then builds a set with `mode="user"` (decide.py:1122-1123) whatever the folder's tier.
  - Of the v3 rows, 100 target a D folder (90 confirm, 10 auto) and 34 a C folder (29 confirm, 5 auto).
  - In the v3 plan, 131 files from elsewhere move into 12 collection folders, 40 of them in `auto` actions
    (18 set-merge, 22 version-merge).
    Another 856 files are renumbered in place inside C folders. The base plan has 0 of either.
  - This breaks rule 1: collections are never targets, and a top-level D folder is a source only.
  - The other 3 check-5 failures are C folders named as `final_target` by a confirm row: both versions are
    renumbered in place.
  - r5 has 0 such ops. I cannot tell whether that is a code fix or a different resolve file.
- **Mechanism (c), verified by a tamper test:** I wrote a /tmp copy of resolve.csv whose `final_target` names a
  folder that does not exist. The plan creates that folder and moves 52 files into it with severity `auto`.
  Nothing checks that the target exists or that it is a user folder.
- **Fix:**
  - In `_apply_resolve`, accept a `final_target` only if it exists in the catalog, has tier U (or is a D folder
    placed under U, as `choose_target` allows) and is not excluded. Turn any other row into a review item.
  - In `_strip_part`, keep the per-folder deduplication for the photographs that stay. Keep the best local copy
    and keep the others as `redundant` with the local keeper, respecting `_can_quarantine`. A simpler option is to
    re-run `_fill` for the part with the folder itself as a `stay` target.
  - Add tests to test_decide_resolve.py:
    - a stay part with two versions in the stayed folder;
    - a `final_target` in a C folder and in a D folder;
    - a `final_target` that does not exist;
    - an end-to-end plan with a resolve file that passes 11/11.
  - Find the cause of the duplicated number 003 (it is not in the base plan). Unverified.

## Majors

### M1. One resolve row's `auto` overrides confirmation for the whole set (rule 10)
- decide.py:1215 sets `d.severity_override = "auto"` for an `auto` or `identity` row whose `final_target`
  equals the set's target. `severity` (decide.py:262) returns the override before it looks at `evidence`
  or `force_confirm`. Two things follow:
  - Another source of the same set that is embedding-only and has no resolve row also becomes `auto`.
  - The last row visited wins (`sorted(d.sources)`), so a `confirm` part can be downgraded by an `auto` part
    of the same set.
- **Measured** (p158):
  - v2: 9 sets downgraded (4 hold a covered confirm part, 5 an uncovered embedding-only source). For 3 of them
    the target action ends `auto`; 12 brought files come from those parts.
  - v3: 10 sets downgraded, 9 target actions end `auto`, 0 brought files from those parts.
  - I did not count their `replace`/`redundant` entries.
- **Fix:** let the override only raise severity. Severity is `confirm` when any covered part says confirm or
  any uncovered source is embedding-only. Use `auto` only when every source is covered by auto/identity rows or
  is verified.

### M2. Time sort reorders 232 folders whose order gate says `ok`; check 9 cannot see it
- builder.py:741-755: when `_all_real_times` holds, every block is sorted by capture time, including blocks
  whose `order.analyze` verdict is `ok`. An `ok` verdict means the publisher index confirms the current order.
- **Measured** (p171, r4-base): 232 renumbered folders with verdict `ok` change the order of their own images.
  - Median Kendall tau between the old and the new order is 0.06. In 187 folders it is below 0.5, so the
    order is effectively shuffled.
  - In 197 of the 232, capture time disagrees with the current (index) order: tau below 0.3.
  - `order.real_capture_times` calls those times real in 229 of 232.
  - The new `NNN_` numbers make the shuffled order permanent.
- review.py `_check_order` only checks "order is kept" for `KEEP_ORDER` decisions, so check 9 passes.
- This follows task-builder.md:70 ("sort by time"). It conflicts with the order gate (lines 73-75) and with the
  legacy lesson that capture times are not proof of order. **Needs a lead/owner decision.**
- **Recommended fix:**
  - Sort by time only for loose files without an index, and for blocks whose analyze verdict is `gated`.
  - Keep the index/browse order for `ok`.
  - Add a check-9 sub-check: for a renumbered folder with verdict `ok`, the target's own images keep their
    relative order.

### M3. digiKam labels on replaced and quarantined copies disappear from the library without a review item
- `replace` and `redundant` quarantine a copy together with its .xmp (`with_sidecar`). The incoming or
  surviving copy keeps only its own sidecar.
- **Measured** (p169/p172, r4-base). Read from .xmp only: rating, colour, pick and digiKam/lr/dc tag bags.
  "Lost" means the value is on no surviving copy.
  - **43 user-folder images** lose their pick label and/or tags. In 42 of them the owner's copy is replaced by a
    better version in its own folder.
  - 110 D/C copies lose pick labels and/or tags; 1 loses a rating.
  - 12 D-tier video copies lose their rating (p131).
  - 112 labelled quarantined images lose nothing.
- Rule 3 makes labels no version preference, so the keeper choice is correct. But the owner's labels leave the
  library silently. They stay recoverable from quarantine, but no review item mentions them.
- **Fix:**
  - At minimum, add a `labels-on-quarantined-copy` review item that lists the image and the lost fields.
  - Better, for a `replace` into a user folder: when the incoming copy has no sidecar, keep the user copy's
    .xmp under the incoming stem and quarantine only the media file. With two sidecars, report the conflict.

### M4. review_items.json hides every encrypted-archive, leftover and weak-match item
- report.py:29-37 and 137: the items are sorted by `CONFIRM_FIRST` and cut at 200. `split-suggestion`, which is
  advisory, ranks before `archive-encrypted`.
- In r4-base the 185 split suggestions fill the list: only 200 of 666 items are shown. These categories are
  shown 0 times:
  - archive-encrypted 42, archive-partial 1;
  - partial-leftover 84, weak-set-match 59;
  - uncertain-version-rank 42, set-needs-name 37, copy-in-other-user-folder 36;
  - video-in-user-folder 28, folder-split-by-clustering 27, shared-sidecar 35;
  - and others.
- Two owner rules depend on the owner seeing these items ("the leftover is reported", "encrypted archives are
  marked unverified"). The full list exists only in review.jsonl.
- **Fix:**
  - Cap per category (for example 20 each) instead of globally.
  - Move `split-suggestion` to the end.
  - Always write the per-category totals next to the items.

## Minors

### m1. pair_affinity.csv and resolve.csv are not tied to a clustering
- `Affinity.load` (decide.py:189-197) and `Resolve.load` (decide.py:230-238) key rows by
  (folder, cluster id) and never compare them with `--clustering`.
- pair_affinity.csv carries no clustering stamp at all. Its calibration.json has no `clustering` key, and the
  writer's default is `final` (commands/affinity.py:25).
- **Measured:**
  - pair_affinity parts fit `final3` exactly (453/453) but `final` only 2/453 and `final2` 10/453.
  - resolve.csv parts fit `final3` 978/978, `final` 4/978 and `final2` 56/978.
  - A run with another clustering would apply verdicts to the wrong parts without any warning. This is latent:
    every run so far used final3.
- **Fix:**
  - Write the clustering name and the assign.csv digest next to both CSVs.
  - Refuse, or ignore with a printed warning, when they differ from `--clustering`.
  - Also drop a row whose `n` differs from the part size.

### m2. O2 residue
- 4 images still lose their only number.
- 8 of the 60 folders whose prefix is stripped do not have a dense running prefix.
- **Fix:** skip the strip when the remainder of the stem has no digit, and strip only numbers that belong to the
  detected run.

### m3. N1 unchanged
- `_identical` and `_identical_folder` (builder.py:1709-1731) still treat `sibling_conflict` from fixes.csv as
  proof of identity when a hash is missing.
- Latent: both duplicate folders currently go through decide, as 74 dup-exact moves and as 2 dup-exact plus
  56 version-merge moves.

### m4. Resolve tests are thin
- test_decide_resolve.py has 6 tests. None covers a mixed-severity set, a stay part holding two versions,
  a D/C or missing target, or an end-to-end run. See B1 and M1.

## Probes
`scratch/review/`: p141-p182 for this review, plus the re-run vonam probes p117, p119, p124, p125, p129, p130,
p131 and p116 (patched for the new `_video_dst(..., name=)` keyword).
- p148/p158: in-memory decision hooks.
- p151: op diff between two plans.
- p153: trace of the c2bc164 sidecar breakage.
- p157/p176/p177: check-5 shapes of the resolve plans.
- p160/p161: resolve tamper test (/tmp only).
- p163: O2. p168/p174: target priority. p169/p172: digiKam labels. p171: time sort.
