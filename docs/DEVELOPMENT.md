# Development

## Layout and workflow

- Working copy (edit here): `C:\Users\mail\Documents\deepseek-harness\default-workspace\shashin-proj`
  (WSL: `/mnt/c/Users/mail/Documents/deepseek-harness/default-workspace/shashin-proj`).
- Git checkout (WSL): `~/projects/shashin`, remote `github.com/0xaskr/shashin` (public).
  `dev/sync.sh` mirrors the working copy into it; only the integrator commits and pushes.
- Python: the GPU venv `~/shashin-env/venv/bin/python` (Python 3.14, torch 2.15 + CUDA,
  transformers 5.27, scikit-learn 1.9, OpenCV 5.1, numpy 2.5, Pillow 13). One RTX 4070 (12 GB).
  `~/shashin-env/bin/` also has `uv`, `ffmpeg`, `ffprobe`, `7zz`. Install extra packages with
  `~/shashin-env/bin/uv pip install --python ~/shashin-env/venv/bin/python --index-url https://mirrors.aliyun.com/pypi/simple <pkg>`.
- Tests: `bash dev/check.sh [pytest args]` from WSL, e.g.
  `wsl -e bash -c 'cd /mnt/c/.../shashin-proj && bash dev/check.sh tests/test_plan.py'`.
  (`wsl` prints a localhost/NAT warning on stderr; ignore it.)
- Local config: `~/.config/shashin/shashin.toml` (WSL) names the real library. Work dir:
  `~/shashin-work` (catalog, embeddings, clusterings, plans).
- Legacy workspace (read-only reference): `.../default-workspace/shashin-scan` with
  `tools/*.py` (earlier scripts), `inventory.csv`, `out/` (scan outputs). See `docs/LEGACY.md`.

## Rules

1. **The library is read-only.** Never write, move or rename anything under the library or
   quarantine roots. Only `shashin apply --apply` / `undo --apply` may, and nobody runs those
   during development.
2. **Public repository.** No real names in code, tests, docs or fixtures: no coser, character,
   set, site or folder names of the real library, no absolute paths of this machine except in
   this file and `dev/`. Tests use synthetic names ("CoserA/Char_Work/Outfit") and temp dirs.
   Library-specific patterns go into the local config, with generic defaults in code.
3. **Interfaces.** Shared core files are owned by the integrator: `config.py`, `paths.py`,
   `catalog.py`, `tiers.py`, `cli.py`, `_plugins.py`, `plan/model.py`, `embed/base.py`,
   `cluster/base.py`, `photos/base.py`. Do not edit them; if you need a change or a new config
   key, read it with a module-level default (`getattr(cfg.<section>, "key", DEFAULT)`) and
   report the change you need.
4. **Lazy heavy imports.** torch, transformers, cv2, sklearn are imported inside functions, so
   `import shashin.<module>` and `shashin --help` work with numpy + Pillow only.
5. **Plugins by presence.** A new subcommand is `src/shashin/commands/<name>.py` with
   `add_parser(sub)`; a new embedding backend is a module in `embed/backends/` using
   `@register`; a new clusterer is a module in `cluster/algorithms/` using `@register`.
6. **Paths.** Library-relative, `/`-separated, NFC (`shashin.paths`). Absolute paths only at
   I/O edges, via `cfg.lib.abs(rel)` / `cfg.lib.to_rel(abs)`.
7. **Style.** Type hints, docstrings that state *why*, small pure functions, no prints in
   library code (return data; commands print). Every behaviour change comes with a test.
