# Team notes for shashin developers (read before your task file)

## Who is who
- `lead`: integrator. Owns the core files, commits and pushes, and answers core-change requests.
- `review`: reviewer (claude-opus-5.5). Reviews each module after it lands. Expect fix requests relayed by lead.
- You: one module developer. Your binding task specification is `scratch/team/task-<your name>.md`.
  It was written for an earlier developer on the same task, who was stopped at about 23:20 on
  2026-12-10 before finishing. Your prompt lists what they had already found. Reuse it, verify it,
  and do not redo finished probes.

## Hard rules (repeated from the spec because they matter most)
- The library `<win-path> (WSL `<win-path> and
  `<win-path> are strictly read-only. Never create, move, rename or
  delete anything there.
- Public repository: no real names (coser, character, set, site or folder names of the real library),
  no real paths, no passwords in anything under `shashin-proj`. Use synthetic names only. Run
  `bash dev/privacy_check.sh` in WSL before you finish, and fix every hit.
- Write only inside your write scope. Do not git commit or push.
- Core files are owned by lead: `config.py`, `paths.py`, `catalog.py`, `tiers.py`, `cli.py`,
  `_plugins.py`, `index.py`, `hashing.py`, `legacy.py`, `plan/model.py`, `embed/base.py`,
  `cluster/base.py`, `photos/base.py`, and every `__init__.py` that already exists.
  `decide.py` belongs to the `builder` developer. For a needed
  change, send a message to `lead` with the exact change, keep working with a `getattr(..., DEFAULT)`
  fallback, and list the change again in your final answer. Do not sit idle waiting for an answer.

## Shell on this machine
- The pwsh tool runs **Windows PowerShell 5.1**. It has no `ProcessStartInfo.ArgumentList`, no
  `Set-Content -Encoding utf8NoBOM`, and no `Join-String`.
- For anything multi-line, write a `.sh` or `.py` file with the write tool into your scratch folder
  `<win-path> name>\`, then run it:
  `wsl -e bash -c "sed -i 's/\r$//' /mnt/c/.../x.sh && bash /mnt/c/.../x.sh"`.
- `wsl` always prints a garbled localhost/NAT warning on stderr, and pwsh then reports `exit code: 1`.
  Judge success by your script's own output: print an explicit `OK` or `rc=N` line at the end.
- Python in WSL: `~/shashin-env/venv/bin/python`. Tests: `bash dev/check.sh tests/<your tests>.py`
  from the project folder in WSL.

## Current core facts (newer than your spec)
- `shashin.index.knn(vectors, k, ok=None, block=4096, device="auto", ...) -> (idx, sim)`. Padding and
  invalid rows come back as idx `-1` and sim `-inf`, so skip `j < 0`.
- `shashin.index.pairs_above(vectors, threshold, k=50, ok=None, **kw) -> [(i, j, cos)]`, sorted, `i < j`.
- The local config's `exclude` now names the AI folder at the library top level (1,302 catalog files).
  `Config.load()` and `Tiers` exclude it. Nothing under it may appear in results except as a count of
  excluded files.
- `shashin.decide` exists: target choice and per-photograph decisions. The `builder` developer
  extends it.
- `shashin.hashing` (new, 23:40): `blake(path)` (BLAKE2b-160, same as legacy),
  `candidates(cat)` (files sharing kind and size), `fill_hashes(cfg, cat, rels=None, workers=8)`,
  `identical_groups(cat) -> [[rel, ...]]`. `catalog.scan(cfg, with_hash=True)` now works.
- Test suite: 24 tests pass (`test_core_skeleton.py`, `test_index.py`, `test_decide.py`,
  `test_hashing.py`).
- GPU: one RTX 4070 with 12 GB, shared by everyone; about 3.9 GB is already used by the desktop.
  Free memory after each run (`del model; torch.cuda.empty_cache()`).

## Round 2 (2026-12-11 09:10): review fixes
- Reviews are in `scratch/team/reviews/{core,planner,audit,photos}.md`. Probe tests are in
  `scratch/review/test_review_*.py`. Each probe asserts the current bug, so a fix turns it red. Do not
  edit the probes; copy the scenario into your own tests with the assertion flipped.
- Last pushed commit: `296f34b`. Full suite: 325 passed. Keep it green.
- Core changes now in `plan/model.py`:
  - `Op.op` may be `rmdir` (src == dst, role "dir", kind `cleanup` only; see `RMDIR_KINDS`). The
    executor must use `os.rmdir`, which fails on a non-empty folder. Undo reverses it with mkdir.
  - `DIR_OP_KINDS = {relocate, name-fix, cleanup}`.
  - `Op.why` is checked against `WHY` when set. `REQUIRE_WHY = False` for now; lead turns it on once
    the builder and `ops.quarantine_op` set `why` everywhere.
  - `Op.validate_shape` calls `paths.check_rel` (strict for dst). Reasons read
    "bad source path: unsafe path: ..." / "bad destination path: unsafe path: ...".
- `tiers.require_excludes(cfg, cat)` raises when an `exclude` entry names no catalog folder.
- `shashin hash` fills full-content hashes in the catalog; the real catalog now has every candidate hashed
  (691 identical image groups / 727 extra copies, 38 video groups / 47 extra copies).
- Owner decisions from 2026-12-11:
  - Folders named `<coser> -NNN- <set>` inside a coser folder are user (U) folders. They were made by the owner.
  - For evaluating clusters, one user leaf folder is one set (no splitting by capture days).
  - Git history is not rewritten.
- Real full-library embedding sets exist: `dinov2`, `embeddinggemma2`, `siglip` (34,767 images each).

## Final answer
Use the format in your spec, and add:
- every file you created or changed;
- the exact test command and its result line;
- the privacy check result line.
