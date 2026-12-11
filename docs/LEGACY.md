# Legacy: what the earlier scripts found

Before `shashin` the same work was a workspace of small scripts: 96 files (73 Python
tools, 22 WSL shell wrappers, 1 Node helper) applied to a frozen read-only scan of the
library. The scan covered 73,007 files: 36,528 media files (35,418 images, 1,110 videos,
215.5 GiB), 36,413 XMP sidecars, 45 top-level folders and 827 folders that hold images.
Nothing in the library was changed by any of them. The scripts wrote their evidence into a
directory of CSVs and JSON files (`inventory.csv`, `out/*.csv`, `out/*/summary.json`), a
reviewable plan and an executor with an undo log.

The project then grew into this package because the rule-based approach kept breaking (see
[Why the redesign](#why-the-redesign)). This document records the phases in order, the
lessons that changed the design, and where every legacy script went.

Banked numbers below name the artifact they come from. All of them were recomputed from
those files when this document was written; the earlier narrative report (`REPORT.md`) is
partly older and is quoted only where it agrees with its own artifacts.

## 1. The phases in order

### 1.1 Inventory scan

`scan_images.py`: a multiprocess walk recording size, dimensions, EXIF (capture time,
camera, software), dHash/pHash/centre-crop dHash and a 16x16 grey template. 36,528 media
files, 0 unreadable, image payload 162.47 GiB, video 53.04 GiB. Source: `inventory.csv`,
`out/stage1_summary.json`, `REPORT.md` tables.

### 1.2 Exact duplicates

Stage 1 used a sampled hash (first and last 64 KiB plus size) and found 691 image groups
with 727 redundant files, 2.93 GiB, plus 2,565 near-duplicate clusters covering 6,108
files (`out/stage1_summary.json`). Because the sampled hash can call two files equal that
differ only in the middle, `full_hash.py` re-hashed every candidate in full before anything
was quarantined: the 691 image groups were confirmed (727 redundant files) and 38 video
groups with 47 redundant files, 1.91 GiB, were found (`out/full_hash.csv`).

### 1.3 SSCD embeddings and candidate pairs

`embed_sscd.py` embedded every image with SSCD (self-supervised copy detection, 512-d,
short side 288 px then centre crop so crops still overlap). All 35,418 images embedded, 0
failed. `cluster_photos.py` then did a blocked GPU matrix multiplication: cosine >= 0.82
produced 9,932 pairs, and a union-find pass made 2,794 photo clusters over 6,590 files.
Counting shared photographs between folders gave 122 album relations in 36 album
families, largest 22 (`out/clusters/cluster_summary.json`).

### 1.4 Geometric verification

An SSCD cluster is a *candidate*, not a photograph: it also catches neighbouring burst
frames and AI edits. `make_pairs.py` wrote every non-byte-equal pair inside a cluster;
`pair_classify.py` registered each pair with ORB + RANSAC (a similarity transform, so
crops and rescales align), then compared detail inside the overlap on an 8x8 grid. Of 4,225
verified pairs: 3,548 `same` (re-encode/crop/rescale — a true version), 518 `edit`
(retouch, censor bar, watermark, AI change), 159 `different` (another frame). 14
hand-labelled calibration pairs were all classified correctly. Contact sheets of the
boundary cases were rendered for visual review (`out/pairs/pairs_out.csv`,
`out/pairs/calib_out.csv`, `out/pairs/sheets/`).

### 1.5 Quality and upscale detection

`quality_probe.py` measured detail with a multi-scale round-trip residual: downscale by 2^k
and back, and compare the change with the image gradient. An image that was upscaled has no
detail above its true Nyquist frequency, so the residual collapses; the first scale where it
does not gives a lower bound on the true sampling scale (and so an upper bound on how much
the file was enlarged). Secondary signals: high-frequency energy, scale-robust
sharpness, JPEG blockiness, bit rate, JPEG quality, uniform borders, watermark band. 6,590
images probed, 0 errors. The Windows run was GIL-bound, so `quality_wsl.py` runs the same
probe as a pool of Linux processes.

The motivating find: files declaring 4002x6000 while carrying the detail of a ~500 px
image at 0.45 bpp. Ranking versions by pixel count keeps those over a 748 px lossless
original — exactly backwards. A synthetic 2–4x upscale + recompress moved the detail
metric from about 0.43 to 0.17–0.23 while the pixel count rose.

### 1.6 Album structure and order

`album_analysis.py` examined 827 folders. Verdicts: `ok` 638, `exif-order-differs` 186
(capture times disagree with browse order — weak evidence, never acted on), 2
`composition-series` and 1 `shuffled-vs-numbering`. It proposed 61 splits: 57 by
capture-gap, 2 by name-family, 2 by numbering restart; capture-gap splits were marked low
confidence (`out/album_summary.json`, `out/album_split_proposals.csv`).

`album_structure_v2.py` v1's blind spot: many folders had been bulk-renamed with a running
prefix, which hid the real structure. It strips the prefix, parses `<family><index>`, and
found 964 sets. Folder verdicts: single-set 733, single-set+renumbered 48,
multi-set+renumbered 19, single-set+renumbered+order-broken 18, multi-set 4,
multi-set+renumbered+order-broken 3, single-set+order-broken 2; 55 families needed an
order fix (`out/v2/album_structure.csv`, `out/v2/album_sets.csv`,
`out/v2/order_fixes.csv`).

### 1.7 Plan v1 and executor

`build_plan.py` turned the analyses into an executable plan: 2,794 photo-version merges, 48
low-confidence splits, 3 confident splits, 14 format fixes and 1 archive quarantine; 3,796
redundant versions, 15.04 GB (`out/plan/plan_summary.json`). `apply_plan.py` and
`undo_plan.py` built the safety model that survives today: dry-run by default; nothing
deleted (redundant files are moved into a quarantine tree that mirrors their relative
path); sources must be inside the library; an existing destination is never overwritten; an
XMP sidecar always travels with its image; every operation is logged before it executes;
one category of action is applied at a time; `--apply` without a category list is refused.
A disposable sandbox self-test covered dry-run, apply, refusal and undo (`test_apply_undo.py`,
24 checks).

### 1.8 Review passes and the v2 plan

Five independent review passes (`review_results*.py`) and two reviews of the plan looked at
the post-plan library instead of trusting the pipeline. Typical findings: union-find
chaining (two photographs grouped through a third, similar one); AI edits and burst frames
inside one cluster; v1's merge direction (towards the biggest folder) collapsing the
owner's per-outfit structure and leaving singletons behind; collision suffixes showing that
one rename interleaved two series; name+size matching claiming archives were not extracted
when content matching disagreed; folder tiers misclassified; digiKam pick labels that the
plan would have moved to the wrong copy; a shared sidecar.

Those findings produced plan v2 (`build_plan_v2.py`): 2,323 photographs with versions;
4,060 verified `same` edges; 510 AI pairs, 208 edited pairs, 156 different-frame pairs and
13 crop variants kept apart; 89 exact-duplicate actions; 2,234 version merges; 13.18 GiB
of redundant image versions plus 1.91 GiB of duplicate video; 93 sets split out; 27 sets
that need a name; 50 sets renumbered; 14 format fixes; 1 archive quarantine. The plan held
8,881 actions / 17,741 file operations; the dry run found 0 conflicts
(`out/v2/plan/summary.json`, `REPORT.md` §1, §9). The review list had 980 items: 510
AI-variant, 208 edited-variant, 156 near-but-different, 42 encrypted-archive, 27
set-needs-name, 13 crop-variant, 12 split-leftover, 6 name-problem, 3 junk-macosx, 1
format-unknown, 1 digiKam rescan, 1 shared-sidecar (`out/v2/plan/review.csv`).

### 1.9 Plan v3 rules (specified, not executed)

More probes (`survey_v3*.py`, `v3_probe*.py`) turned the review findings into rules:

- `v3_lib.py`: folder tiers U (owner-named) / D (download-named) / C (collection) / AI;
  photographs are connected components of verified `same` edges plus byte-identical files;
  folder overlap is counted in photographs, not files.
- `v3_units.py`: 1,155 units, each a folder or one set inside a multi-set folder; each ends
  in exactly one place (modes: self 724, stay 217, absorb 94, new 73, relocate 29, split
  13, source 5; tiers U 513 / D 287 / C 355). 73 new English-named folders; 196 sets stay
  in collections until the owner names them (`out/v3/units.csv`).
- `v3_order.py`: strip the running prefix, split duplicate indices into series by camera
  class/aspect ratio or by index restart, then gate the result: if browse order already
  follows capture time and the publisher index contradicts it, keep the browse order. Of
  20 flagged folders, 6 were fixed, 7 went to review and 7 needed no change.
- `v3_name_fix.py`: 10 high-confidence mojibake repairs (6 directories, 4 files) by
  re-encoding the name with the code page that produced the garbage and decoding with the
  one that should have been used (`out/v3/name_fixes.csv`).
- `v3_video_frames.py`: 23 video placements decided with high confidence after frame
  comparison; `video_near_dup.py` found 2,245 video candidate pairs of which 919 have an
  identical `mdat` payload (only metadata differs).

`out/v3/PLAN_SPEC.md` fixes the plan format and the post-plan invariants (conservation,
sidecars, keeper rules, direction, completeness, order, names, summary numbers). The plan
builder and invariants now live in `shashin.plan` (`builder.py`, `ops.py`, `simulate.py`,
`review.py`); the legacy workspace itself never produced a v3 plan — v2 was the last plan
produced there.

### 1.10 The three audits (ported to `shashin.audit`)

- **Format vs extension** (`format_audit.py`): magic-byte sniffing of 36,573 files found 15
  mismatches — 10 `.png` files that are really JPEG, 4 `.jpg` files that are really PNG,
  and 1 `.part` file with an unknown container. Only the 14 with a known real container can
  be renamed; the `.part` file needs a human (`out/format_audit.csv`).
- **Archives whose content is already in the library** (`archive_audit.py`,
  `archive_verify.py`): 43 archives (38 RAR, 5 ZIP, 17.4 GiB). Name+size+CRC32 matching
  said all 43 were not extracted (0 matches) — wrong, because re-compressed copies have
  different sizes. SSCD verification of the only unencrypted archive matched all 648 media
  members above the cosine threshold and called it CONTAINED. 42 archives are
  password-protected and were marked ENCRYPTED (about 16.75 GiB). Section 3 explains why
  the CONTAINED verdict does not survive a stricter reading.
- **Advert images**: 15 advert/QR images named by a filename timestamp pattern, spread over
  several downloads; they should be quarantined and kept out of every merge
  (`out/v2/plan/summary.json` review items, plan batch `ad-quarantine`).

## 2. Lessons: bugs found, and the rule that replaced them

| symptom | cause | rule now encoded in `shashin` |
|---|---|---|
| cross-folder photo overlap silently zero | scripts ran under WSL but inventory paths were Windows paths; `os.path.dirname("C:\\x\\y")` is `""` on POSIX | split paths explicitly, or normalise once at the boundary (`paths.rel`, `Root.to_rel`); library-relative paths inside |
| joins silently empty | a mix of `/mnt/c/...` and `C:\...` path forms in one pipeline | one path form at the boundary; the catalog stores only relative paths |
| a log "looked fine" but parsed as mojibake | PowerShell 5.1 `*>` redirect writes UTF-16LE, the reader assumed UTF-8 | set `PYTHONIOENCODING=utf-8` and have tools write their own UTF-8 files; never rely on shell redirection for data |
| order validation was circular | exporters/renamers rewrote `DateTimeOriginal` for a whole folder within a second or two (134 files inside 60 s) | `real_capture_times` gate: burst-written timestamps are not order evidence |
| sorting a folder by trailing number interleaved two series (1,1,2,2,...) | one folder held several shoots with restarting numbers; v2 even emitted `__ord` collision suffixes | split into series first (camera class/aspect, index restart), gate on capture time, then renumber; temporary names only inside one action |
| two files wanted one destination name | rename plan collided, and `free()` suffixed names (`__sp`, `__mv`) | order operations so collisions cannot happen; no collision suffixes in final names |
| a single-set folder judged a collection (and vice versa) | dump words like "subscription", "level" also occur in single-set titles; a numbered leaf under an owner folder is the owner's outfit, not a download | weak markers count only when the folder is structurally multi-set; tiers U/D/C/X; collections are sources only |
| best version chosen was an upscale | ranking by declared pixel count | compare detail against the group's best (a residual far below best is demoted regardless of pixels), then frame completeness, pixels, bit rate, size |
| duplicate called identical from a sampled hash | hash covered only the ends plus size | full-content blake2b of candidates before quarantine; byte equality is the only quarantine proof |
| one cluster mixed unrelated photographs | single-link union-find chains A~B~C when A and C are not similar | no merging on similarity alone: verified `same` edges only, pairwise geometric verification |
| burst frames and AI edits lost as "duplicates" | an SSCD candidate cluster is not one photograph | classify each pair `same` / `edit` / `different`; only `same` joins |
| merge shrank the collection instead of completing it | v1 merged towards the folder that held the most files; the destination followed the plan, not the owner | decide the target per set (user > download > new, collections never targets), bring missing photographs in, one destination per file |
| a tighter crop treated as a lower version | a crop can be its own composition; a watermark-removal crop may have more pixels than the uncropped original | keep crop pairs apart when the tighter crop has more pixels and the aspect ratio differs |
| video "not a duplicate" although frames are identical | byte hash includes metadata the tagger rewrote | parse MP4/QuickTime atoms and hash only `mdat`; metadata-different copies are duplicates |
| video dimensions read wrong | `tkhd` layout depends on version: the body after version/flags is 20 B for v0 and 32 B for v1, then 16.16 width/height | read version/flags first, never assume a fixed offset |
| 7zz extraction produced no media | an `-i!*.jpg` include filter matched nothing for entries under a folder ("No files to process") | extract the whole archive; keep stdin closed (`DEVNULL`) so 7zz cannot swallow the driver |
| archives declared "not extracted" although identical images exist | matching by file name and size; re-compressed copies differ in size, and names lie | verify content (SSCD, geometric check), not names |
| a contained archive almost quarantined | SSCD similarity 1.0 was reported as "pixel identical" although it is a score | `CONTAINED` requires byte equality of every non-directory member (size + CRC32/hash); junk list only; a nested archive makes it PARTIAL; section 3 |
| quarantine would have moved labelled copies | digiKam pick/rating stayed with the dropped copy; one sidecar was shared by two media files | labels are not a version preference (owner decision) but are carried to the keeper; a shared sidecar is reported for manual splitting |
| XMP sidecars separated from their image | renames and format fixes touched only media | a sidecar op always follows its media op with the same destination stem; format fix keeps the sidecar name |
| two folders looked identical but were not | invisible private-use characters (e.g. a forbidden trailing space encoded as U+F028) and NFC/case differences | collision keys are NFC + casefold; mojibake/private-use names are decoded first and reported, never auto-deleted |
| a random shuffle was read as two series | a low rank correlation alone was treated as structure | composition requires internally increasing series of at least `MIN_SEGMENT` items covering >= 80%, and adjacent descents are printed for review |
| splits by capture gap were acted on | long gaps are only weak evidence | capture-gap splits stay review items |
| new folder named from an internal code (`a`, `000`, `2023 5 1`) | publisher file names carry no readable set label | never create a folder from such a code; report it (`set-needs-name`) |
| AI-generated folder mixed into merges | it is a collection in its own right (owner decision) | excluded in config: never scanned into results, never a source or target |
| report numbers drifted from artifacts | narrative written by hand | reports read every number from the artifacts; plan summaries are recomputed by the invariant checks |

## 3. The archive case that fixed the CONTAINED rule

The one archive the earlier pipeline called CONTAINED holds 648 media entries. The SSCD
check gave every member a cosine >= 0.82 against some library file and the report called
506 of them "pixel identical". A later probe re-opened the archive and compared it with the
library file the SSCD check had matched each member to:

| measure | result |
|---|---|
| members | 648 |
| members with the same size as the matched library file | 0 |
| member file name equals the matched library file name | 96 |
| decoded pixels identical | 356 |
| decoded pixels differ | 292 (252 of them with the same dimensions) |
| SSCD score >= 0.999 | 506 (= 356 pixel-identical + 150 re-encoded) |

Where the bytes differ, the difference for the 356 pixel-identical members is metadata: the
archive member starts with a short EXIF block and no XMP/ICC/Photoshop segment, the library
copy adds several kilobytes of metadata, and the compressed data after it is unchanged (the
tail bytes are equal). The other 292 are re-encoded: their compressed image data differs
too, which is why they are not even pixel-identical. So the old
report's "506 pixel identical" was the SSCD score >= 0.999, not a pixel comparison; the
real pixel count is 356, and 292 members are re-encoded versions. Byte equality: 0 of 648.

`shashin.audit` therefore defines **CONTAINED = every non-directory member, of any file
type, is byte-identical to a library file (same size and same CRC32 or content hash)**.
Only OS/packaging droppings on a small explicit junk list (`Thumbs.db`, `desktop.ini`,
`.DS_Store`, `__MACOSX/`) are ignored, and a nested archive member makes the archive
PARTIAL even when its bytes exist in the library, because its own content is not verified
as files. The audit is the evidence for moving the archive's actual bytes into quarantine;
a similarity score proves the same scene, not the same file, and a pixel match alone still
leaves metadata-only differences. Under this rule the archive is PARTIAL and **must not be
quarantined** — the plan's `archive-quarantine` batch may move 0 archives, not 1. A future
content-based check may report "visually contained" as a weaker verdict, but it must never
authorize quarantine.

## 4. Why the redesign

The rule-based pipeline could not keep up with the library. Every new folder produced a new
case, and each case wanted another name rule: bulk-rename prefixes, collection dumps,
numbered owner folders, multi-shoot folders, mixed downloads, unnamed sets, AI edits. The
rules also interacted badly — a change that fixed one case broke another, which is why the
analysis went through five review passes and the plan through two, and a third design (v3)
was under way before any plan was executed. Two
concrete measurements show the limit of name rules: `album_structure_v2.py` could see 964
sets from names, while content clustering found 2,794 candidate photograph groups and 122
relations between folders; and the review found 510 AI edits and 156 burst-frame pairs that
*look* like near-duplicates but are not.

What survived is the split this package is built on:

- **Semantic grouping goes to embeddings.** "Is this the same set/photo?" is a question
  about content. A pluggable image embedding (DINOv2, SigLIP, SSCD for copy detection, …)
  answers it across folders, renames, crops and re-encodes; the owner's existing folders
  are the ground truth for evaluating a clustering.
- **Deterministic decisions stay in scripts.** Byte equality, full-content hashes, pairwise
  geometric verification, quality ranking, order evidence, folder tiers, name decoding and
  every plan invariant are exact, cheap and auditable. These are what a plan may act on.
- **A plan, not a pile of actions.** Targets and keepers are decided per set/photo, the
  whole plan is simulated and checked against explicit invariants (no loss, sidecars,
  direction, order, names), one category is applied at a time, redundant files go to a
  mirroring quarantine tree (nothing is deleted) and every operation can be undone.

The audits are deliberately on the deterministic side: magic bytes for formats, byte
equality for archives, config regexes for adverts. They answer "may this file move?" — not
"does this look the same?".

## 5. Where each legacy script went

Status at hand-over of the port (2026-12-11, v0.1): `ported` = the behaviour exists in a
package module, `to port` = still missing at hand-over, `obsolete` = one-off investigation
or environment glue with no place in the package. See `docs/ARCHITECTURE.md` for the
packages.

| legacy script(s) | what it did | new module | status |
|---|---|---|---|
| `scan_images.py` | library walk, size/EXIF/perceptual hashes | `catalog.py`, `legacy.py` importer | ported |
| `full_hash.py` | full blake2b for duplicate candidates | `hashing.py` | ported |
| `analyze_stage1.py` | exact/near-duplicate clustering, folder profiles | `hashing.py`, `photos/`, `cluster/` | ported |
| `embed_sscd.py`, `validate_sscd.py`, `validate_draft.py` | SSCD embeddings and their validation | `embed/backends/sscd.py`, `embed/images.py` | ported |
| `cluster_photos.py` | blocked cosine search, photo clusters, album overlap | `index.py`, `cluster/` | ported |
| `make_pairs.py`, `pair_classify.py` | candidate pairs, ORB+RANSAC verification | `photos/candidates.py`, `photos/verify.py`, `photos/groups.py` | ported |
| `pair_sheets.py`, `v3_sheet.py` | contact sheets for humans | — (review aid) | obsolete |
| `quality_probe.py`, `quality_wsl.py` | detail/upscale metrics, keeper ranking | `photos/quality.py` | ported |
| `video_meta.py`, `video_near_dup.py`, `v3_video_frames.py` | MP4 atom metadata, `mdat` fingerprints, frame comparison | `video/meta.py`, `video/dedup.py`, `video/frames.py` | ported |
| `album_analysis.py`, `album_structure_v2.py`, `order_mismatches.py`, `inspect_order*.py`, `test_album_analysis.py` | composition/series detection, order evidence | `order.py` (+ tests) | ported |
| `v3_order.py`, `v3_order_check.py`, `test_v3_core.py` | series-aware ordering and the capture-time gate | `order.py` (+ tests) | ported |
| `v3_lib.py`, `v3_units.py`, `v3_units_check.py`, `v3_tier_check.py` | tiers, units, target rules | `tiers.py`, `decide.py` | ported |
| `v3_name_fix.py`, `v3_naming_input.py` | mojibake decoding, English set labels | `naming.py`, `commands/names.py` | ported |
| `extract_labels.py`, `survey_xmp.py` | digiKam labels/ratings from XMP sidecars | sidecars travel with the plan; pick labels are not a version preference, so the importer was not needed | to port |
| `build_plan.py`, `build_plan_v2.py`, `audit_plan.py`, `review_v2_plan*.py` | plan building, invariants, post-plan review | `plan/builder.py`, `plan/ops.py`, `plan/simulate.py`, `plan/review.py` | ported |
| `apply_plan.py`, `undo_plan.py`, `test_apply_undo.py` | executor, undo, sandbox self-test | `plan/apply.py`, `plan/undo.py`, commands | ported |
| `format_audit.py`, `archive_audit.py`, `archive_verify.py`, advert rule | extension vs container, archive redundancy, adverts | `audit.py`, `commands/audit.py` | ported |
| `build_report.py`, `build_report_v2.py` | report generation | `plan/report.py` (plan report data; the legacy prose report is not regenerated) | partly ported |
| `survey_v3*.py`, `v3_probe*.py`, `v3_series*.py`, `v3_dt_probe.py`, `v3_misfiled.py`, `v3_frag_survey.py`, `inspect_digikam.py`, `dsh_doc_search.js` | one-off investigations whose findings are in this document | — | obsolete |
| `wsl_*.sh` (22 files), `bootstrap_uv.py`, `out/run_quality.ps1` | WSL/GPU environment setup and run wrappers | — | obsolete |
