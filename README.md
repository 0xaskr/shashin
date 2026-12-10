# shashin

Organise a large library of photo sets (cosplay / portrait shoots downloaded from many
sources): find the same set scattered over many folders, keep the best version of every
photograph, fix order and names, and move files only through a reviewed, reversible plan.

- **Embeddings group the sets.** A pluggable image-embedding backend (DINOv2, SigLIP,
  EmbeddingGemma 2, …) plus time and identity constraints clusters photos into sets,
  across folders. The owner's existing folders are the ground truth for evaluation.
- **Scripts make the exact decisions.** Same-photograph verification (SSCD + geometric
  check), best-version ranking, target folders, numbering, order, and a plan that is
  simulated in memory and checked against invariants before anything moves.
- **Nothing is deleted.** Redundant files go to a quarantine tree that mirrors the
  library. Every applied op is logged and can be undone. Dry-run is the default.

Status: under active development (0.1.0.dev0).

## Install (WSL / Linux, GPU optional)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[gpu,hf,cluster,video,dev]'
cp shashin.example.toml ~/.config/shashin/shashin.toml   # then edit library/quarantine
```

## Commands

| command | what | changes the library? |
|---|---|---|
| `shashin config` | show the merged configuration | no |
| `shashin scan` | walk the library, write the catalog | no |
| `shashin embed` | embed images with the configured backend (incremental) | no |
| `shashin cluster` | cluster images into sets | no |
| `shashin evaluate` | score a clustering against the owner's folders | no |
| `shashin plan` | build a plan from clusters + photo groups | no |
| `shashin review` | simulate the plan in memory and check every invariant | no |
| `shashin apply` | execute one kind of the plan; dry-run unless `--apply` | only with `--apply` |
| `shashin undo` | reverse an applied log; dry-run unless `--apply` | only with `--apply` |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design and
[docs/LEGACY.md](docs/LEGACY.md) for what the earlier scripts learned.

## Tests

```bash
python -m pytest            # synthetic data only, never touches a real library
```

## License

MIT
