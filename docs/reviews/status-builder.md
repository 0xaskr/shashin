# builder status (handoff)

State: **green.** `bash dev/check.sh` → **468 passed, 1 warning; cli: ok**. `bash dev/privacy_check.sh` → `privacy: ok`.
Real build `~/shashin-work/plan/r5` is the current one: **11/11 invariants PASS**. Actions 885, ops 54,525, quarantine 6,560 files / 31.346 GiB, review 797, resolve applied 569/978 parts (unusable 0, uncovered 398 → pair/affinity fallback).

## Done (with tests)
- **r5 check 5 fix** (`two versions in one folder`): resolve `stay`/`new` no longer throw away per-folder dedupe — `_strip_part` keeps `d.redundant`; added `_dedupe_same_folder_versions` pass for folders no set targets (invariant 5 kept even for stay parts). Tests: `tests/test_decide_resolve.py::test_resolve_stay_still_quarantines_a_lower_version` (+ full suite).
- **r5 check 9 fix** (`duplicate prefix`): straggler renumbering (`_fix_straggler_names`), path-limit name fitting (`_fit_member_name`) and the duplicate-member-name guard. All 11 pass on real data.
- **B1(a)** — same as the check-5 fix above: a resolve stay/new part keeps its lower-version/byte-identical quarantine. Done with test.
- Previously landed and tested: B1 (follow media), M14 report identity, M3 order-as-is, order residual (M8 pair consistency), empty-shell rmdir ops, `why` on all quarantine ops (0 missing), `confirm` column, video twins/renames (V1/V2/V3), O1 series blocks, O2 prefix/year, `--affinity` (folder + per-image + `pair_affinity.csv`), `--resolve` reader with precedence and `plan_meta["resolve"]` stats/tests, advert-in-set fix, rmdir parent/dir-op rules.

## Not done (review items from `scratch/team/reviews/builder.md`)
- **B1(b)**: final_target is still accepted when it is any existing non-source folder; no U-only / non-excluded / D-under-U validation yet, and the review category is still `resolve-unusable`, not `resolve-target-rejected`.
- **B1(c)**: tamper tests partially only — `final-target-missing` is tested; nonexistent-target / C-target / excluded-target cases are not.
- **M1**: an auto/identity row can still set `severity_override="auto"` on a same-target part (should only be able to raise); "strictest part wins" is only partly true.
- **M2**: `ok` folders are still ordered by series blocks, not kept in exact browse/index order; time sorting not restricted to `fix`-with-real-times only. (232-folder comparison not measured.)
- **M3**: no `labels-on-quarantined-copy` item (no digiKam label/tag/rating field is loaded by the current photo/catalog model).
- **M4**: `review_items.json` truncation/ordering not changed.
- Minor: clustering name/stamps are not written into resolve/pair rows in `plan_meta`.

## r4-base → r5 quarantine drop
r4-base 7,042 files vs r5 6,560 (−482); per reason: dup-exact 306→366 (**+60**), version-merge 5,585→5,043 (**−542**), dup-video / ad-quarantine unchanged.
- The pre-fix r5 drop (to 6,050) was **`_strip_part` dropping `d.redundant`** for resolve stay/new parts; fixed (B1(a)) → dup-exact +60 and most version-merge restored.
- The remaining −542 is legitimate: resolve `new`/retarget moves the two versions of one photograph into **different target folders**, so they are no longer "two versions in one folder" and no version-merge is needed; check 5 passes.

## Next
1. Finish B1(b)/(c) + M1 + M2, then M3/M4 if cluster exposes labels / report writes all items.
2. Rebuild: `cd shashin-proj && PYTHONPATH=src ~/shashin-env/venv/bin/python -m shashin plan --clustering final3 --affinity ~/shashin-work/affinity/embeddinggemma2 --resolve ~/shashin-work/resolve/final3/resolve.csv --out ~/shashin-work/plan/r5`
3. Gate: `bash dev/check.sh` (must stay green) and `bash dev/privacy_check.sh`.
