"""Configuration: built-in defaults merged with a local TOML file.

Library-specific values (roots, excluded folders, names of real people, sets or
sites) never live in the repository. They go into a local ``shashin.toml``,
found through, in order:

1. the ``path`` argument / ``--config`` option
2. ``$SHASHIN_CONFIG``
3. ``./shashin.toml``
4. ``~/.config/shashin/shashin.toml``

See ``shashin.example.toml`` for every key.
"""
from __future__ import annotations

import dataclasses
import os
import re
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]

from .paths import Root


@dataclass
class MediaCfg:
    image_exts: list[str] = field(default_factory=lambda: [
        ".jpg", ".jpeg", ".jfif", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff"])
    video_exts: list[str] = field(default_factory=lambda: [
        ".mp4", ".mov", ".m4v", ".mkv", ".avi", ".wmv", ".webm"])
    sidecar_exts: list[str] = field(default_factory=lambda: [".xmp"])
    archive_exts: list[str] = field(default_factory=lambda: [".zip", ".rar", ".7z"])


@dataclass
class TierCfg:
    """Regular expressions (case-insensitive) that classify folder names.

    U = user-made folder, D = download (publisher-named), C = collection (a dump of
    several sets), X = excluded. The defaults are generic; add publisher and coser
    specific markers in the local config.
    """
    # a leaf that names a dump of several sets
    collection_strong: str = (r"collection|compilation|合集|合輯|合辑|套图|套圖|杂图|雜圖|"
                              r"part\s*\d|\d+\s*套|screenshots|\bset$")
    # dump words that also appear in a single set's title: count only without a set tag
    collection_weak: str = r"订阅|訂閱|月费|月費|月訂|等级|等級|奖励|獎勵|计划|計劃"
    # a per-set count tag such as "[42P]" or "(30P-1V)"
    set_tag: str = r"\[\d+P|\d+P[\-+]\d|\d+P\]|\(\d+P"
    # titles that contain a dump word but name one set
    not_dump: str = r"(?!x)x"
    # strong download markers: size/count tags, numbering, site names
    download_strong: str = (r"\(cosplay\)|\[\d+p|\d+p[\s\-+_\]]|\d+v[\-\]]|mb\]|gb\]|mb\)|"
                            r"no\.\s?\d+|photobook|寫真書|写真书|写真本|fansly|patreon|onlyfans|"
                            r"\bvol\.?\s?\d")
    # weak markers: a leading set number etc. D at top level, U inside a user folder
    download_weak: str = r"写真集|^\d{3}[\s\-_]|^\["
    # extra markers for top-level folders only (e.g. 'coser - set' strays)
    download_top: str = r" - "
    # names the owner gives inside a user folder (e.g. a running set number). A folder
    # matching this under a user folder is a user folder, whatever else its title says.
    user_marker: str = r"(?!x)x"


@dataclass
class EmbedCfg:
    backend: str = "dinov2"
    model: str = ""            # backend default when empty
    device: str = "auto"       # auto | cuda | cpu
    dtype: str = "auto"        # auto | float32 | bfloat16 | float16 (backend may refuse)
    batch: int = 64
    workers: int = 8
    image_size: int = 0        # backend default when 0
    hf_endpoint: str = ""      # e.g. a mirror; empty = library default
    checkpoint: int = 2000     # save a partial set every N embedded images (0 = only at the end)


@dataclass
class ClusterCfg:
    knn: int = 30
    min_similarity: float = 0.60     # edges below this are never considered
    min_cluster: int = 3
    max_day_gap: int = 2             # a set is shot within a few days
    folder_prior: float = 0.05       # bonus for neighbours in the same folder
    device: str = "auto"             # kNN device: auto | cuda | cpu | numpy
    fake_time_span: float = 60.0     # a folder whose > fake_time_files capture times
    fake_time_files: int = 10        #   span less than this many seconds has no real times
    # Algorithm options. None = the algorithm's own default (`shashin cluster --list`);
    # the algorithms disagree on some of them (graph uses mutual kNN, agglo does not).
    mutual: bool | None = None
    resolution: float | None = None
    link_similarity: float | None = None
    community: str | None = None
    max_comm_size: int | None = None
    seed: int | None = None
    split_max_size: int | None = None
    min_samples: int | None = None
    pca: int | None = None
    cluster_selection_epsilon: float | None = None
    max_points: int | None = None
    max_cluster_size: int | None = None


@dataclass
class PhotoCfg:
    sscd_model: str = "~/shashin-env/models/sscd_disc_mixup.torchscript.pt"
    candidate_cosine: float = 0.82   # SSCD cosine for a same-photograph candidate
    detail_ratio: float = 0.80       # below this share of the group's best detail = degraded
    crop_scale_tol: float = 0.02


@dataclass
class VideoCfg:
    size_window: int = 64 * 1024     # candidate pairs: same container, sizes within this
    frame_points: list[float] = field(default_factory=lambda: [0.1, 0.5, 0.9])
    min_ssim: float = 0.85
    max_phash: int = 10
    duration_tol: float = 0.1        # seconds


@dataclass
class PlanCfg:
    prefix_digits: int = 3           # minimum digits of NNN_ prefixes
    tmp_marker: str = ".shashin-tmp"
    log_name: str = "apply_log.jsonl"


@dataclass
class OrderCfg:
    gate_tau: float = 0.90
    gate_margin: float = 0.05
    min_series: int = 3


@dataclass
class NamingCfg:
    max_path: int = 240              # Windows MAX_PATH minus headroom
    ascii_new_folders: bool = True
    illegal: str = r'[<>:"/\\|?*\x00-\x1f]'


@dataclass
class Config:
    library: str = ""
    quarantine: str = ""
    workdir: str = "~/shashin-work"
    legacy_dir: str = ""                                   # earlier scan workspace (inventory.csv, out/), optional
    exclude: list[str] = field(default_factory=list)       # relative folders never touched
    ad_patterns: list[str] = field(default_factory=list)   # file-name regexes of advert images
    media: MediaCfg = field(default_factory=MediaCfg)
    tiers: TierCfg = field(default_factory=TierCfg)
    embed: EmbedCfg = field(default_factory=EmbedCfg)
    cluster: ClusterCfg = field(default_factory=ClusterCfg)
    photos: PhotoCfg = field(default_factory=PhotoCfg)
    video: VideoCfg = field(default_factory=VideoCfg)
    plan: PlanCfg = field(default_factory=PlanCfg)
    order: OrderCfg = field(default_factory=OrderCfg)
    naming: NamingCfg = field(default_factory=NamingCfg)
    source: str = ""                 # file the config was read from

    # ---------------------------------------------------------------- loading
    @classmethod
    def load(cls, path: str | None = None, overrides: dict[str, Any] | None = None) -> "Config":
        cfg = cls()
        p = path or os.environ.get("SHASHIN_CONFIG") or _first_existing(
            "shashin.toml", os.path.expanduser("~/.config/shashin/shashin.toml"))
        if p:
            if tomllib is None:  # pragma: no cover
                raise RuntimeError("reading TOML needs Python 3.11+")
            with open(os.path.expanduser(p), "rb") as f:
                _merge(cfg, tomllib.load(f), "")
            cfg.source = os.path.abspath(os.path.expanduser(p))
        if overrides:
            _merge(cfg, overrides, "")
        return cfg

    # ---------------------------------------------------------------- derived
    @property
    def lib(self) -> Root:
        if not self.library:
            raise ValueError("config: 'library' is not set")
        return Root(self.library)

    @property
    def quar(self) -> Root:
        if not self.quarantine:
            raise ValueError("config: 'quarantine' is not set")
        return Root(self.quarantine)

    @property
    def work(self) -> str:
        return os.path.expanduser(self.workdir)

    def workpath(self, *parts: str) -> str:
        p = os.path.join(self.work, *parts)
        os.makedirs(os.path.dirname(p) if os.path.splitext(p)[1] else p, exist_ok=True)
        return p

    @cached_property
    def rx(self) -> dict[str, re.Pattern]:
        """Compiled tier patterns, keyed by TierCfg field name."""
        return {f.name: re.compile(getattr(self.tiers, f.name), re.I)
                for f in dataclasses.fields(self.tiers)}

    @cached_property
    def ad_rx(self) -> list[re.Pattern]:
        return [re.compile(p, re.I) for p in self.ad_patterns]

    def kind_of(self, relpath: str) -> str:
        """image | video | sidecar | archive | other, from the extension."""
        i = relpath.rfind(".")
        e = relpath[i:].lower() if i > relpath.rfind("/") else ""
        m = self.media
        if e in m.image_exts:
            return "image"
        if e in m.video_exts:
            return "video"
        if e in m.sidecar_exts:
            return "sidecar"
        if e in m.archive_exts:
            return "archive"
        return "other"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _first_existing(*paths: str) -> str | None:
    for p in paths:
        if os.path.isfile(p):
            return p
    return None


def _merge(obj: Any, data: dict[str, Any], where: str) -> None:
    """Merge a TOML table into a dataclass, rejecting unknown keys and wrong types.

    A wrong type is an error, not a coercion: ``exclude = "AI folder"`` (a string
    where a list is expected) would otherwise be iterated character by character
    and silently stop excluding the folder.
    """
    names = {f.name: f for f in dataclasses.fields(obj)}
    for k, v in data.items():
        if k not in names:
            raise KeyError(f"config: unknown key '{where}{k}'")
        cur = getattr(obj, k)
        if dataclasses.is_dataclass(cur):
            if not isinstance(v, dict):
                raise TypeError(f"config: '{where}{k}' must be a table")
            _merge(cur, v, f"{where}{k}.")
            continue
        _check_type(f"{where}{k}", cur, v)
        setattr(obj, k, v)


def _check_type(name: str, default: Any, value: Any) -> None:
    if default is None or value is None:
        return                                   # optional keys (None = algorithm default)
    if isinstance(default, bool) or isinstance(value, bool):
        ok = isinstance(default, bool) and isinstance(value, bool)
    elif isinstance(default, float):
        ok = isinstance(value, (int, float))
    elif isinstance(default, list):
        ok = isinstance(value, list) and all(isinstance(x, str) for x in value) \
            if all(isinstance(x, str) for x in default) else isinstance(value, list)
    else:
        ok = isinstance(value, type(default))
    if not ok:
        raise TypeError(f"config: '{name}' must be {type(default).__name__}, "
                        f"got {type(value).__name__}")
