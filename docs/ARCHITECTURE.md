# Architecture

shashin organises a large library of photo sets. A set is the photos of one costume and
one shoot. The library has the usual problems of a collection gathered from many
downloads:

- one set scattered over several folders
- the same photograph saved several times at different quality, crop or encoding
- download wrappers and multi-set dumps
- wrong order and broken numbering
- garbled (mojibake) names

The design splits the work into two kinds of judgement.

- **Semantic grouping, done with embeddings.** "These photos belong to the same set" is a
  question about content: costume, location, lighting, person. A general image
  embedding answers it far better than hand-written rules. The embedding backend is
  pluggable: DINOv2, SigLIP, EmbeddingGemma 2, and others.
- **Deterministic decisions, done with scripts.** "These two files are the same
  photograph", "this one is the better version", "this is the target folder", "these
  are the file names and their order", and "this plan cannot lose a file". All of these
  need exact, checkable rules.

Nothing touches the library until a plan has been simulated, reviewed and applied
explicitly, one kind of change at a time.

## Data flow

```
scan ─► Catalog ─┬─► embed (backend) ─► EmbeddingSet ─► cluster ─► Clustering (sets)
                 │                                         │            │
                 │                                         ▼            │
                 │                                   eval vs user folders│
                 ├─► photos.identity (SSCD + geometric) ─► PhotoGroups  │
                 ├─► photos.quality ─► keeper ranking                   │
                 ├─► video (meta, dedup)                                │
                 ├─► order (series-aware)                               │
                 └─► naming (labels, mojibake)                          │
                                                                        ▼
                         decide (targets by folder tier) ◄──────────────┘
                                   │
                                   ▼
                     plan.builder ─► Plan ─► plan.simulate / plan.review
                                                   │
                                                   ▼
                                  plan.apply (dry-run default) ─► log ─► plan.undo
```

## Packages

| package | responsibility | key types |
|---|---|---|
| `shashin.config` | defaults plus local TOML; compiled patterns; thresholds | `Config` |
| `shashin.paths` | library-relative paths, case-insensitive keys, Windows/WSL roots | `Root` |
| `shashin.catalog` | scan the library; legacy CSV import; per-file facts | `MediaFile`, `Catalog` |
| `shashin.tiers` | folder tier U (user) / D (download) / C (collection) / X (excluded) | `tier_of` |
| `shashin.embed` | embedding backends, batch runner, on-disk cache | `EmbeddingBackend`, `EmbeddingSet` |
| `shashin.index` | cosine kNN in blocks (GPU when available) | `knn` |
| `shashin.cluster` | set clustering from embeddings plus constraints; evaluation | `SetCluster`, `Clustering` |
| `shashin.photos` | same-photograph verification; quality; keeper ranking | `PhotoGroup` |
| `shashin.video` | MP4/MOV metadata, payload fingerprints, duplicate checks | |
| `shashin.order` | series-aware ordering, mechanical-error detection, order gate | `analyze` |
| `shashin.naming` | English set labels, mojibake decoding, safe names | |
| `shashin.decide` | units and target folders (user > download > new) | `Unit` |
| `shashin.plan` | plan model, builder, in-memory simulation, review, apply, undo | `Op`, `Action`, `Plan` |
| `shashin.cli` | `shashin <command>`; each package registers its subcommands | |

Dependencies point downwards in this order:

`config`/`paths` ← `catalog` ← `tiers` ← (`embed`, `index`, `photos`, `video`, `order`, `naming`) ← `cluster` ← `decide` ← `plan`.

- `plan` must not import `embed` or `cluster`. A plan depends only on decisions.
- Heavy libraries are imported lazily, inside the functions that need them. These are
  `torch`, `transformers`, `cv2` and `sklearn`, so `shashin --help` works with numpy and
  Pillow alone.

## Conventions

- **Paths.** Inside shashin, a library file is named by its path relative to the library
  root, with `/` separators and NFC normalisation (`paths.rel`). Native absolute paths
  appear only at the edges: scanning, embedding, applying. They are built through
  `paths.Root`.
- **Collision keys.** Two names collide on NTFS when their `paths.key()` is equal. The
  key uses NFC plus casefold.
- **Work directory.** Every derived artefact lives under `cfg.workdir`. This includes
  the catalog, embeddings, clusterings, plans and reports. The default is
  `~/shashin-work`, and it is never inside the repository.
- **Configuration.** Library-specific values never go into the repository. These are
  roots, excluded folders, and patterns that name real people, sets or sites. They live
  in a local `shashin.toml`, found through `$SHASHIN_CONFIG`, then `./shashin.toml`,
  then `~/.config/shashin/shashin.toml`.
- **Tests.** Tests use synthetic names and temporary directories only, and never touch
  a real library.
- **Read-only.** Every command except `shashin apply --apply` and `shashin undo --apply`
  only reads the library.

## Invariants of a plan

`plan.review` checks these on an in-memory simulation of the whole plan:

1. Every op is valid in order:
   - the source exists
   - the destination is free (no overwrite)
   - the destination area is `lib` or `quar`
   - a rename stays in one folder
2. Every original file ends in exactly one place, with its size unchanged.
3. Excluded folders are untouched.
4. Every sidecar (`X.xmp`) ends next to its media file, with the same stem.
5. Each photograph keeps its best version in the library, and no final folder holds
   two versions of one photograph.
6. A file is quarantined only for a recorded reason, and the keeper it points to stays
   in the library.
7. No image moves from a user folder into a download or collection folder.
8. A source unit that is absorbed leaves no media behind.
9. Renumbered folders run 1..n. Series stay contiguous. Order is kept where the order
   gate says to keep it.
10. No temporary names or collision suffixes remain. New folder names are ASCII. Paths
    stay under the length limit.
11. Summary numbers equal the numbers recomputed from the plan.
