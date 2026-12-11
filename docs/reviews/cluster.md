# Cluster review: truth, evaluation, constraints, graph, affinity

Reviewer: `review`. Written 2026-12-11 10:10 (+08:00). Read-only on the library and the project. I started no GPU
jobs: every rebuild below ran on CPU (`CUDA_VISIBLE_DEVICES=""`, numpy kNN) in memory, and nothing was written to
`~/shashin-work`. I read the developer's results under `~/shashin-work/eval/` and `clusterings/final/`. Folder
names stay in `scratch/review/out/p9*_*.json`.

## Files reviewed (mtime, local; the 09:46 snapshot `/tmp/rv_wc3`)

| file | mtime |
|---|---|
| src/shashin/cluster/truth.py | 12-11 00:14:30 |
| src/shashin/cluster/evaluate.py | 12-11 09:15:48 |
| src/shashin/cluster/constraints.py, base.py | 12-11 00:41:05 |
| src/shashin/cluster/affinity.py | 12-11 09:41:11 |
| src/shashin/cluster/fuse.py | 12-11 09:15:16 (changed again 09:57:42, to `load_complete`) |
| src/shashin/cluster/algorithms/graph.py, hdbscan.py / _common.py / agglo.py | 00:08:57 / 00:14:30 / 12-10 23:45:38 |
| src/shashin/commands/cluster.py / evaluate.py / affinity.py | 09:16:43 / 12-10 23:57:31 / – (all changed again 09:57:42, E4 fix) |
| src/shashin/tiers.py, index.py (context) | 01:22:48 |
| tests/test_cluster.py / test_cluster_evaluate.py / test_cluster_affinity.py | 09:19:23 / 09:17:58 / 09:39:26 |
| results: `eval/r2-sweep/*.csv` 09:18–09:26, `eval/final` and `clusterings/final` 09:26, `affinity/{siglip,embeddinggemma2}` 09:43 | |

- The cluster, evaluate and affinity tests give 41 passed on CPU.
- The probes are `p90`–`p98`.

## The question: does the evaluation truth follow "one leaf folder = one set"?

**Mostly, yes.** By default (`--split-days` off) every owner leaf folder with at least 5 images is one set: 389 of
the 451 owner (U) image-leaf folders, 14,264 images. Downloads, collections and the excluded folder are unlabelled
and never count as mistakes. Photograph groups count once.

There are four deviations from the rule (p90, p94):

| deviation | folders | images | finding |
|---|---|---|---|
| U leaves listed in `multi_set_dirs.txt`, unlabelled as "multi-set" | 11 | 846 | C3 |
| owner `<coser> -NNN- <set>` folders tiered D | 3 of 88 | 65 | C2 |
| U leaves below `min_images` 5 (sizes 1–4) | 51 | 112 | minor |
| non-leaf U folders labelled by `include_parents` (their only image subfolders are D) | 9 | 150 | minor |

**The clusterer does not follow the rule** (C1), and that is the largest gap between the evaluation and the
result.

## The results so far

- `final` is graph/Leiden with knn 20, min_similarity 0.5, resolution 4, max_day_gap 2 and mutual kNN. Its meta
  does not name the embedding set. I infer `embeddinggemma2` because the matching `final_probe.csv` row has
  identical numbers and my CPU rebuild on gemma agrees with it (ARI 0.965).
- Scored on 14,214 items (14,414 labelled images): B³ P 0.914 / R 0.718 / F1 0.804, ARI 0.732, noise 1.7%, 1,076
  clusters.
- The folder-independent identity check puts 1,737 of 1,751 scattered copies (99.2%) in their user-folder
  partner's cluster, and 95.3% in a cluster whose majority folder is the partner's.
- Model ranking from the r2 sweep (best B³ F1 in any table): gemma 0.81 > siglip 0.77 > fused
  dino+siglip+gemma 0.73 > fused dino+siglip 0.68 > dinov2 0.56. The fused sets were swept only up to resolution 2,
  but at resolution 2 gemma alone (0.80) still beats them.

## Blockers

None found.

## Majors

### C1. The time gate splits the owner's multi-shoot folders, which caps recall at 0.914 and works against the one-folder rule

- **Where:**
  - constraints.py:97-100 and _common.py:93-94 drop kNN edges whose capture days are more than 2 days apart.
  - constraints.py:250-272 (`split_by_time`, called from `finalize`) cuts every cluster where the sorted days jump
    by more than the gap.
  - Nothing exempts images of one owner folder. The only folder signal is `folder_prior`, a +0.05 edge weight.
- **Verified (p94, p95, p96):**
  - 100 of the 398 truth sets have real capture times in more than one 2-day group, with 939 images outside each
    set's main day group. The median span is 23 days and the maximum 2,064.
  - With the time cut, B³ recall is capped at **0.914** even if everything else were perfect.
  - In `final`, only 16 of those 100 folders sit mostly in one cluster (clusters to cover 90%:
    `{1: 16, 2: 56, 3: 20, 4+: 8}`).
  - CPU rebuilds at the final parameters:

    | run | B³ P | B³ R | B³ F1 | identity: same cluster / majority folder | D/C attached to labelled clusters |
    |---|---|---|---|---|---|
    | time gate on (as `final`) | 0.912 | 0.720 | 0.804 | 0.992 / 0.946 | 5,451 |
    | time gate off | 0.832 | 0.796 | 0.814 | 0.997 / **0.822** | 7,911 |
    | gate on, owner-leaf units take their folder's main day | **0.923** | **0.788** | **0.850** | 0.993 / **0.952** | 5,311 |

  - Switching the gate off joins 75 of the 100 multi-shoot folders, but it merges different shoots in D/C. The
    identity majority-folder share falls from 0.946 to 0.822. Exempting only the inside of owner leaf folders keeps
    the gate's benefit for D/C images and is better on every column.
- **Consequence:** the sweeps (all at `max_day_gap` 2) tune knn and resolution against a recall gap that is mostly
  this rule conflict. By trace, the builder receives the 84 owner folders split into several sets. I did not
  measure what the plan does with them.
- **Fix:**
  - Make an owner (U) leaf folder a must-link: either one unit group with the folder's main day, or exempt pairs
    within one U leaf from both the edge gate and `split_by_time`. Keep the gate between folders and for D/C
    images.
  - Because U membership then shapes the prediction, B³ on U images becomes partly circular. Judge such runs by the
    identity links, the cross-folder view and affinity agreement, which are folder-independent.
  - Add the exemption as a sweep option.

### C2. 3 of the owner's `<coser> -NNN- <set>` folders are tiered D, so the truth drops them and the plan moves files out

- **Where:** tiers.py:112-113. `download_strong` (config.py:59-61) matches inside the set title of 3 of the 88
  `-NNN-` folders, so those 3 are D under a U parent. The owner has decided these are user folders.
- **Verified (p94, p98):**
  - The other 85 are U and 78 of them are labelled.
  - The 3 D folders are unlabelled ("download", 65 images).
  - In the builder-check plan, set-merge renames 55 of their images in place and **moves 10 of them into another
    folder**. The builder's own rule is "never take an image out of a U folder" (decide.py `_loose` docstring), but
    these three folders are treated as sources. The check plan predates the decision, but
    tiers.py is unchanged since 01:22, so the current code tiers them the same way.
- **Fix:** add a user marker that is checked before `download_strong` (for example `TierCfg.user_strong`, empty by
  default) and set it to the `-NNN-` shape in the local config, following the TierCfg docstring rule that
  owner-specific markers belong in the local config. Add a test where a `-NNN-` title containing a download marker
  stays U.

### C3. `multi_set_dirs.txt` removes 11 owner leaf folders (846 images) from the truth, against the owner's rule

- **Where:**
  - truth.py:119-120 (`P.key(d) in multi` → "multi-set").
  - The list is the legacy `~/shashin-work/multi_set_dirs.txt` (12-10 22:42, 25 lines, 26 entries: 11 U, 11 C,
    4 D).
- **Verified (p90, p94):**
  - The 11 U leaves hold 846 images, 5.9% of the labelled total.
  - In `final`, 6 of the 11 have 2–3 clusters holding at least 20% of the folder each, and 5 sit mostly in one
    cluster (largest share 0.71–1.0).
  - Some may hold several shoots, and C1 would cut those anyway.
- **Fix:** under the owner's decision, label these leaves too (one set each). Alternatively, have the owner confirm
  the U entries of the list. Either way, print the count of U leaves the list removes in the truth summary. The C and
  D entries are unlabelled anyway.

### C4. The `min_similarity` sweep has no effect for gemma and siglip, and the final edge floor of 0.5 is below a random pair

- **Where:** _common.py:92 (`keep = s >= min_sim`). The r2 sweeps use `min_similarity` 0.45–0.65 for every model.
- **Verified (p82, p94, r2-sweep):**
  - kNN-20 neighbour cosines start at p1 0.811 (gemma) and 0.815 (siglip). Only 0.07% and 0.06% fall below 0.65.
  - Random pairs average 0.726 (gemma) and 0.763 (siglip), with p99 0.848 and 0.879.
  - The gemma and siglip sweep tables hold 15 combos each.
    - gemma: all 5 min_similarity values give identical rows (307,142 edges), so there are 3 distinct results, one
      per resolution.
    - siglip: 0.45–0.60 give identical rows (284,428 edges). Only 0.65 removes 4 edges and changes the result
      slightly.
    - Together, 21 of the 30 runs repeat another run.
  - For dinov2 (random mean 0.42) the range does act.
- **Consequence:** the parameter meant to stop chaining between unrelated images is effectively off in `final`.
  Any two mutual 20-nearest neighbours are linked, and only Leiden's resolution separates sets.
- **Fix:** sweep `min_similarity` on each model's own scale, for example from the random-pair p99 up to about the
  same-folder p25: roughly 0.85–0.95 for gemma (affinity calibration: same-folder p25 0.955). Alternatively, express
  it as a quantile of the random-pair distribution so one value works for every model. Record the effective edge
  share in the sweep table.

## Minors

- **`final` does not record its inputs.** `clusterings/final/clusters.json` meta has the algorithm and parameters,
  but no embedding-set name and no stamps for the catalog or `photos/groups.csv`. `groups.csv` was rewritten at
  09:51, after `final` (09:26): 2,323 → 2,322 groups. That is harmless now, since 0 current groups are split across
  `final` clusters (p96), but nothing would detect a stale clustering. Fix: write the embedding name and
  `groups.csv`/catalog mtimes or hashes into meta, and have `plan` and `affinity` warn on a mismatch.
- **Determinism across devices is unverified.** graph.py:9-10 claims a deterministic result, and `knn_edges`
  recomputes the cosines in fp32. However, the neighbour choice comes from an fp16 top-k on CUDA. A CPU rebuild at
  the final parameters reaches ARI 0.965 against the saved `final`, but the inputs also differ by 2 units because
  `groups.csv` changed, so the two causes are not separated.
- **`folder_prior` leaks the label a little.** At the final parameters, +0.05 versus 0 gives B³ F1 0.804 vs 0.801,
  but the folder-independent identity majority share is 0.946 vs **0.956** (p98). The prior helps the folder metric
  and hurts the independent check, so prefer the C1 must-link over a weight.
- **The truth meta's `multi_day_sets` (107) uses raw EXIF times**, while the clusterer uses fake-time-filtered
  times, which give 100 (truth.py:160-174 vs constraints.py:77). Report the number the gate actually sees.
- **The small-leaf threshold:** 51 owner leaves with 1–4 images are unlabelled (112 images). With `min_cluster` 3,
  sizes 1–2 can never be recovered, so this is a sensible choice, but the summary should name it as a deviation
  from the rule.
- **`include_parents` labels 9 non-leaf folders** (150 images) on the assumption that their D child is a download
  of the same set. In `final`, the child's images sit mostly in the parent's main cluster for only 3 of the 9
  folders. The children are unlabelled, so the metrics are unaffected, but the assumption is weak; the builder
  should not rely on it.
- **Inherited:** the 2 unreadable gemma rows (embed E3) are the 2 `skipped` images of `final`. The photos P1 chains
  (edit pairs merged) become single units through `load_photo_groups`.

## Checked and fine

- **Metrics:** B³ and pairwise (hand-checked by the tests), noise as singletons, ARI/NMI via sklearn. Labelled
  images outside the input are reported, not scored. Photograph groups count once, with the majority label.
- **The identity-link check** is independent of folder labels and is reported per tier.
- **Excluded folders** are never clustered (`build_units`) and never labelled.
- **`--split-days` is opt-in**, so the default truth is one folder = one set.
- **Sweeps** reuse the units and the kNN cache, and the swept keys are set on every combo, so values do not leak
  between combos.
- **Affinity calibration** uses only leaf truth folders and excludes copies of one photograph from the positives.
  τ = 0.961 (gemma) and 0.955 (siglip) at FPR 0.02, with positive recall 0.64 and 0.69.
- **Embed E4 looks fixed in the current working copy:** by grep, cluster, evaluate, fuse, photos and affinity now
  load through `load_complete` (09:57). I have not re-reviewed the new runner.
