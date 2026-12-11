# Review: video, order, naming and their commands

Reviewer: `review`. Written 2026-12-11 11:50 (+08:00). Everything was read-only on the library and `~/shashin-work`.
I started no GPU jobs. Frame checks decoded frames on the CPU with OpenCV. Every plan I rebuilt was written under
`/tmp` only. Real file names appear only in `scratch/review/out/p10*–p13*.json`. Probes are `p100`–`p132`.

## Files reviewed (local mtime)

| file | mtime |
|---|---|
| src/shashin/video/dedup.py, meta.py, frames.py, `__init__.py` | 00:12:28 / 00:11:23 / 00:48:30 / 00:48:43 |
| src/shashin/order.py | 00:36:58 |
| src/shashin/naming.py | 00:43:02 |
| src/shashin/commands/video.py, order.py, names.py | 00:16:28 / 00:15:47 / 00:16:06 |
| tests/test_video.py, test_order.py, test_naming.py | 00:48:55 / 00:24:08 / 00:25:34 |
| src/shashin/plan/builder.py (the code that uses these modules) | 10:12 and 10:42 snapshots; changed again at 11:45 (see below) |
| src/shashin/plan/review.py (check 9) | 09:38:39 |
| data: `video/dups.csv` 00:58, `names/fixes.csv`, plans `builder-check`, `r2-*`, `r2-final-plain` (10:38) | |

- The video, order and naming tests pass: 69 passed (10:42 snapshot).
- builder.py changed at 11:45, after my runs. The change sends the hub-swap destination through `_video_dst` and
  adds an rmdir guard. I have not re-run the probes on it.
- builder.py line numbers in this report refer to the 10:42 snapshot. In the 11:45 file they are:
  - V1: the keeper at 749, the hub swap at 759;
  - O1: `_all_real_times` at 522 and its call at 582, `_blocks(ordered)` at 979;
  - V2: the twin rule at about 1086–1100;
  - O2: `_strip_prefix` at 294;
  - N1: `_identical` at 1513, `_notes_identical` at 2015.

## The question: are the "308 of 359 dropped video moves" duplicates that video/dedup misses?

**No.** video/dedup misses no duplicates. I also could not reproduce the 308/359 figure.

### What the plans contain

- I checked four saved plans and three rebuilds:
  - saved: `builder-check`, `r2-baseline`, `r2-sscd`, `r2-builder`;
  - rebuilt: the working copy at 10:12 with affinity, at 10:42 without affinity, and committed HEAD `bc7a160`.
- Every plan moves 38–54 videos along with their sets.
- In every plan, 5–12 of those moves are dropped. `video_name_twins.csv` has 0 rows and there are no
  `video-name-collision` items.
- I could not find a 308 or a 359 in any plan output or team note.

### The dropped moves

- All 12 dropped moves (5 without affinity) involve pairs that dedup already found. All of them are `metadata-only`.
- The drop happens because the builder plans the same file twice (V3). In the end, every one of these files sits
  where it should.

### Does dedup miss duplicates? Every check came back clean

- **Same-name pairs in different folders.** There are 5,032 such pairs (57 shared names, mostly generic camera
  numbering). 44 are in dups.csv. Outside dups.csv:
  - 3,015 differ in duration by more than 5 s;
  - 1,188 have a different aspect;
  - 618 differ by 1–5 s;
  - 167 have the same aspect and a duration within 1 s. I frame-checked all 167 at 10/50/90 % and none matched. The
    worst-point SSIM is at most 0.345 and the pHash distance is at least 26, so these are clearly different videos.
- **Equal payloads under another extension or with a bigger size difference.** There are 0 such pairs beyond
  dups.csv. This uses the sampled payload fingerprint and the full payload hash.
- **dedup's own re-encode band (same aspect, |Δduration| ≤ 0.1 s).** I re-checked all 1,391 candidate pairs that are
  not in a duplicate group, using a mid-frame pHash prefilter (≤ 12) and then dedup's own `compare`. 17 came close
  and 0 matched, so dups.csv is complete for that band.
- **Outside the band.** All 13,989 same-aspect pairs with 0.1 s < |Δduration| ≤ 1 s gave 0 matches, and so did the
  15 pairs whose aspect differs by less than 3 %.

So "same name and about the same duration" is not evidence of a duplicate in this library. If a builder version
dropped 308 moves as twins, most of those twins were different videos (V2).

## Blockers

None.

## Majors

### V1. dup-video replaces 21 user-folder videos with payload-identical download/collection copies, and the user's own sidecar goes to quarantine

- **Where:**
  - builder.py:732-735 (10:42 snapshot). Line 732 computes a keeper that ranks by tier (`RANK`). Lines 734-735 then
    overwrite it with `max(members, key=(votes, path))`, so the tier never counts. The variable is even called
    `best_tier`.
  - The votes come from dedup.py:69-77. For equal quality (same pixels and bitrate) the pair keeps its first file. In
    `metadata-only` groups that is the smaller file (dedup.py:236), which usually means the one with less metadata.
  - builder.py:742-753: when the keeper is D/C and a user (U) copy exists, the keeper takes the U copy's place and
    the U copy goes to quarantine.
- **Verified (p113, p117, p129, p130):**
  - 255 of the 260 duplicate groups are quality ties, so the keeper is effectively chosen by path string.
  - The plan makes 21 hub swaps:
    - 12 `metadata-only`, where the incoming D copy is smaller than the user's. The media payload is identical.
    - 9 `identical`, from C copies with the same bytes.
  - In all 21, the two .xmp sidecars differ, and the user's sidecar goes to quarantine. In 12 of the 21, the
    digiKam rating at the user's path changes to the incoming copy's value. The user's value survives on another
    copy of the group (p131), but no longer at that path.
- **Why it matters:** the media is identical, so the swap gains nothing. It changes a user folder's file and its
  labels, and it puts 21 confirm items in front of the owner.
- **Fix:**
  - Delete lines 734-735. Line 732 alone is not enough because it still ranks votes before tier.
  - For `identical` and `metadata-only` groups, rank by tier first: always keep a U copy when one exists, since
    quality cannot differ there. For re-encodes, rank by `quality_rank`, then tier.
  - Only a strictly better re-encode should justify a hub swap. Even then, keep the user's sidecar next to the
    incoming file, or flag the sidecar difference.
  - Test: a U copy and a D copy with an equal payload, where the D copy is smaller, keep the U copy and quarantine
    nothing in the U folder.

### V2. The builder's "twin" rule is not evidence of a duplicate: 220 of the 247 same-name pairs it would match are different videos

- **Where:** builder.py:1064-1078, `_video_dst`. An occupant that stays is called a twin, and the incoming video is
  left in place unmoved, when the two have the same size **or a duration within ±1.0 s**. The rule ignores aspect,
  frames and dups.csv.
- **Verified (p103, p110, p111):**
  - Applied to all same-name pairs in different folders, the rule matches 264 pairs.
  - 17 same-size and 27 same-duration matches are real duplicates, and all of those are already in dups.csv.
  - 220 same-duration matches are not duplicates. 167 of them were frame-checked and differ, and the rest differ in
    aspect.
  - None of the plans I built hits the rule (0 twins), because no surviving name collision is left. The rule is the
    only path that drops a video move as a "name collision at the target", so it is the likely source of the
    reported 308. Not reproduced.
- **Consequence when it fires:**
  - A different video is left behind. Its folder then cannot be absorbed (leftover or confirm), and the owner is
    told "the dedup should probably have caught" it, which is false.
  - The ±1 s window is 10 times dedup's own `duration_tol`.
- **Fix:**
  - Decide twins by dups.csv membership. If the pair is in a duplicate group, dup-video already handles it, so plan
    nothing.
  - Otherwise treat it as a different video and use the existing `<label>_<name>` rename.
  - Drop the size and duration heuristics.

### O1. The builder's time sort skips the order gate, interleaves series, and review check 9 cannot see it

- **Where:**
  - builder.py:568-571 (`_order_members`). When every member has a "real" capture time (`_all_real_times`,
    builder.py:508-526, which has its own rules and differs from `order.real_capture_times`), the folder is sorted
    by capture time. analyze's verdict is ignored unless it is review, gated or ambiguous.
  - builder.py:956-963: the series handed to the review are `_blocks(ordered)`, runs by source folder cut from the
    **final** order. Each block is contiguous by construction.
  - review.py:811-818 then checks those same runs for contiguity, so check 9 can never fail on interleaving. The
    check is circular.
- **Verified (p112, p119, p129) on the 10:42 rebuild:**
  - 47 renumbered folders hold at least 2 analyze series among their own images. In 9 of them the plan interleaves
    those series. All 9 are time-sorted, and their browse order today is not interleaved. Runs versus series:
    10/3, 10/2, 10/2, 7/6, 5/3, 4/3, 4/2, 3/2, 3/2.
  - This is the main-camera plus phone-selfie case that order.py:3-8 exists to protect, and owner rule 8 forbids it.
  - Across folders, 56 of the 131 multi-source targets interleave the blocks of their source folders, 54 of them by
    time. The docstring calls this intended, but nothing checks it against the series.
  - In 252 folders whose analyze verdict is `ok` (browse order = index order), the final order differs from browse
    order because of the time sort. I did not measure how far it moves.
- **Fix:**
  - Sort by time only inside one analyze series. Keep series as contiguous blocks in their current block order,
    which is what order.analyze does.
  - Use `order.real_capture_times` instead of a second definition.
  - Pass the review the series computed *before* ordering: analyze's labels per member, plus one block per source
    folder.
  - Add a check-9 test where the plan interleaves two series and the check fails.

## Minors

- **N1. Name-fix identity is read from note text (a latent bug; today's data is not affected).**
  - **Where:**
    - builder.py:1995-1998, `_notes_identical`: true whenever the note contains "byte-identical" and not
      "no content hashes". naming.py:649-652 always writes "*X of Y hashed media byte-identical*", even for "0 of 40".
    - builder.py:1493-1501, `_identical`: two files count as identical when they have the same size, no hashes, and
      **any** non-empty `sibling_conflict`, even a plain "exists: file 'x'".
  - **Verified (p132):**
    - The synthetic note "58 vs 60 files, 50 same names, 40 same size, 0 of 40 hashed … byte-identical" returns
      `True`.
    - Two different same-size files with a conflict note count as identical.
  - **Real data (p128):**
    - The 2 folders that `duplicate_folder_fixes` marks are genuine copies. For the 74-file folder I hashed both
      sides. For the 58-file folder, naming hashed all 58 files under their decoded names; two of the raw inner names
      are themselves garbled, which is why `_same_tree` (raw names) says False.
    - There are no file rows with conflicts.
  - **Fix:**
    - Have naming write structured columns (`same_names`, `same_size`, `hashed`, `identical`).
    - Count a folder as identical only when all counts equal the file count.
    - For files, require equal content hashes, computing them on demand as naming.py:608-627 already does.

- **V3. A hub-swap keeper is planned twice and produces false "collision" items.** builder.py:745 claims only the
  user copy, not the incoming keeper. The set-video pass then claims the keeper and plans a second move from its
  original path. `_conflicts` drops it as "occupied by a file that does not move".
  - This gives 12 review items with affinity (5 without) saying "not moved; resolve by hand", and marks those
    set-merge actions `confirm`. In every case the file is already in its final place (p109, p112, p122).
  - Fix: claim the keeper in `_plan_video_duplicates`, or have the set pass start from `file_after`.
  - The 11:45 change routes the hub destination through `_video_dst` but still does not claim the keeper. Not
    re-verified.
- **O2. The running-prefix strip is unconditional.** `_strip_prefix` (builder.py:280-283, `^\d{2,5}[_\-\s.]+`) runs
  on every member of every renumbered folder, not only where `order.split_prefix` finds a uniform running prefix.
  - 41 images lose their only number, the publisher's index (shape `99-a` → `999_a`).
  - 179 lose the year of a date-like stem (`2023-05-01_…` → `001_05-01_…`).
  - Only 67 of the 106 folders with a strip have a dense running prefix (p124, p125).
  - Fix: strip only for source folders where `split_prefix` returns `has_prefix`.
- **V4. `meta._frame_size` compares mixed units.** meta.py:131 compares the raw 16.16 product `w*h` with
  `best[0]*best[1]`, which has already been shifted. With two sized video tracks it picks the wrong one. No library
  file has two sized tracks (p124), so this has no effect today. Fix: compare the shifted values.
- **V5. dups.csv is not stamped.** dups.csv (00:58) predates the 09:23 catalog, and `plan` loads it without any check.
  It happens to be complete: 0 members are missing from the catalog. Write the catalog stamp into the CSV header or a
  sidecar meta file, and warn on a mismatch (the same issue as cluster.md's stamp minor).
- **V6. The keeper reason is wrong for ties.** dedup.py:76 reports "equal resolution, higher bitrate" when the
  bitrates are equal. This is fixed together with V1.

## Checked and fine

- **dedup completeness:** see the question above. 0 misses were found by frames or payload.
- **metadata-only classification:** across all 918 pairs, the copies differ only in other moov bytes (748) or in
  udta/meta/XMP boxes (170). None differs in duration, edit list, track matrix (rotation), display size or track
  count (p120).
- **Versions:** in 0 duplicate groups does every best-quality copy go to quarantine while a worse one stays (p117).
- **Labels:** 562 video copies go to quarantine. 547 of their sidecars hold no rating, label or tags. The other 15
  have the same values on a surviving copy (p131).
- **Same-folder duplicates in user folders:** 247 metadata-only and 18 re-encode copies are quarantined inside one U
  folder with a U keeper. 28 copies in other user folders are only flagged (`video-in-user-folder`).
- **order.analyze:** the series split (family, camera class, prefix restart), the gate (τ 0.90 / margin 0.05) and the
  batch-EXIF detection match the docstring, and `commands/order.py` renumbers only `fix` folders. The problem is in
  how the builder uses it (O1).
- **naming:** `names/fixes.csv` holds 10 rows, all high confidence. Safe names, reserved names, ASCII folders and the
  path budget are covered by the tests. I did not re-derive the decodes.
