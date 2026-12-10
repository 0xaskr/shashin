"""Tests for the image loader, the pixels backend, the incremental runner and CLI.

Everything here runs without a GPU and without model downloads. The torch
backends have one ``@pytest.mark.gpu`` smoke test each; it skips when CUDA or the
weights are unavailable, so a plain checkout still passes.
"""
import gc
import os
import time

import numpy as np
import pytest
from PIL import Image

from shashin.catalog import Catalog, scan
from shashin.config import Config
from shashin.embed import available, get_backend
from shashin.embed.base import EmbeddingSet
from shashin.embed.images import load_image
from shashin.embed.runner import default_name, embed_catalog

# --------------------------------------------------------------------------- helpers


def _pattern(size=(64, 48), c0=(240, 40, 40), c1=(20, 20, 220)) -> Image.Image:
    """A two-colour gradient: mean-centring keeps it non-zero, so pixels works."""
    w, h = size
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    mix = np.linspace(0.0, 1.0, w)[None, :, None]
    arr[:] = (np.asarray(c0, np.float32) * (1 - mix) + np.asarray(c1, np.float32) * mix).astype(np.uint8)
    return Image.fromarray(arr)


def _save_jpeg(path, img=None, size=(64, 48)) -> str:
    path = str(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    (img or _pattern(size)).save(path, "JPEG", quality=90)
    return path


def _save_png(path, img=None, size=(40, 30)) -> str:
    path = str(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    (img or _pattern(size, (10, 200, 10), (200, 200, 10))).convert("RGBA").save(path, "PNG")
    return path


def _make_library(root) -> str:
    """A tiny synthetic library: 3 good images, 1 broken, 1 excluded, 1 video."""
    lib = os.path.join(str(root), "lib")
    _save_jpeg(os.path.join(lib, "CoserA/Set One/001.jpg"))
    _save_jpeg(os.path.join(lib, "CoserA/Set One/002.jpg"), size=(50, 70))
    _save_png(os.path.join(lib, "CoserA/Set Two/001.png"))
    os.makedirs(os.path.join(lib, "CoserB/Broken"), exist_ok=True)
    with open(os.path.join(lib, "CoserB/Broken/001.jpg"), "wb") as f:
        f.write(b"\xff\xd8\xff\xe0broken jpeg")
    _save_jpeg(os.path.join(lib, "CoserA/AI stuff/001.jpg"))
    os.makedirs(os.path.join(lib, "CoserB/Clip"), exist_ok=True)
    with open(os.path.join(lib, "CoserB/Clip/001.mp4"), "wb") as f:
        f.write(b"not a real video")
    return lib


def _config(root) -> Config:
    cfg = Config(library=_make_library(root), workdir=os.path.join(str(root), "work"),
                 exclude=["CoserA/AI stuff"])
    cfg.embed.workers = 0
    return cfg


def _catalog(cfg: Config) -> Catalog:
    return scan(cfg)


# --------------------------------------------------------------------------- loader


def test_load_image_jpeg_png_and_no_draft(tmp_path):
    jpg = _save_jpeg(tmp_path / "a.jpg")
    got = load_image(jpg)
    assert got is not None and got.mode == "RGB" and got.size == (64, 48)

    png = _save_png(tmp_path / "b.png")
    got = load_image(png)  # RGBA -> RGB, alpha dropped
    assert got is not None and got.mode == "RGB" and got.size == (40, 30)

    big = _save_jpeg(tmp_path / "big.jpg", _pattern((1200, 800)))
    assert load_image(big, short_side=0).size == (1200, 800)


def test_load_image_drafts_large_jpeg(tmp_path):
    big = _save_jpeg(tmp_path / "big.jpg", _pattern((1200, 800)))
    got = load_image(big, short_side=200)
    assert got is not None
    # libjpeg decoded a reduced DCT scale: the image is much smaller than 1200 px
    assert max(got.size) <= 600
    assert got.mode == "RGB"


def test_load_image_shrinks_big_png(tmp_path):
    """PNG has no draft: a 3000x2000 original must still come back small (worker memory)."""
    path = str(tmp_path / "big.png")
    _pattern((3000, 2000)).save(path, "PNG")  # 18 MP decoded, 54 MB as RGB
    got = load_image(path, short_side=448)
    assert got is not None and got.mode == "RGB"
    assert min(got.size) <= 448  # capped even though the format ignores draft()
    assert max(got.size) <= 700
    assert got.size[0] * got.size[1] * 3 < 2 * 1024 * 1024  # worker holds ~MB, not 54 MB

    small = str(tmp_path / "small.png")
    _pattern((300, 200)).save(small, "PNG")
    assert load_image(small, short_side=448).size == (300, 200)  # never enlarged


def test_load_image_applies_exif_orientation(tmp_path):
    path = str(tmp_path / "rotated.jpg")
    im = Image.new("RGB", (60, 40), (10, 100, 200))
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90 degrees clockwise on display
    im.save(path, "JPEG", exif=exif)
    got = load_image(path)
    assert got is not None and got.size == (40, 60)


def test_load_image_first_frame_of_animation(tmp_path):
    path = str(tmp_path / "anim.gif")
    first = _pattern((30, 20))
    second = _pattern((30, 20), (0, 0, 0), (255, 255, 255))
    first.save(path, save_all=True, append_images=[second], duration=50, loop=0)
    got = load_image(path)
    assert got is not None and got.mode == "RGB" and got.size == (30, 20)


def test_load_image_never_raises(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"\xff\xd8\xff\xe0not a jpeg at all")
    assert load_image(str(bad)) is None

    # cut a valid JPEG in half: libjpeg may salvage a partial image, or not
    cut = _save_jpeg(tmp_path / "cut.jpg", _pattern((300, 200)))
    data = open(cut, "rb").read()
    with open(cut, "wb") as f:
        f.write(data[: len(data) // 2])
    got = load_image(cut)
    assert got is None or got.mode == "RGB"

    assert load_image(str(tmp_path / "missing.jpg")) is None
    assert load_image(str(tmp_path)) is None  # a directory, not an image
    assert load_image("") is None


# --------------------------------------------------------------------------- registry / pixels


def test_registry_and_backend_describe():
    names = set(available())
    assert {"pixels", "sscd", "dinov2", "siglip", "embeddinggemma2"} <= names
    cfg = Config()
    b = get_backend(cfg, "pixels")
    assert b.name == "pixels" and b.default_model == "grey-16" and b.modalities == ("image",)
    b.load()
    assert b.dim == 256
    d = b.describe()
    assert d["backend"] == "pixels" and d["dim"] == 256 and d["modalities"] == ["image"]
    with pytest.raises(KeyError):
        get_backend(cfg, "no-such-backend")


def test_pixels_deterministic_normalised_and_distinct():
    b = get_backend(Config(), "pixels")
    b.load()
    images = [_pattern((32, 24)), _pattern((24, 32), (10, 200, 10), (200, 10, 200))]
    vec = b.embed_images(images)
    again = b.embed_images(images)
    assert vec.shape == (2, 256) and vec.dtype == np.float32
    assert np.isfinite(vec).all()
    assert np.allclose(np.linalg.norm(vec, axis=1), 1.0, atol=1e-5)
    assert np.array_equal(vec, again)  # no randomness anywhere
    assert not np.allclose(vec[0], vec[1])


def test_default_name_model_slug(tmp_path):
    cfg = Config(library=str(tmp_path), workdir=str(tmp_path / "work"))
    cfg.embed.model = "facebook/dinov2-base"
    assert default_name(get_backend(cfg, "dinov2")) == "dinov2"
    cfg.embed.model = "my-org/dinov2-large"
    assert default_name(get_backend(cfg, "dinov2")) == "dinov2-dinov2-large"
    cfg.embed.model = "facebook/dinov2-base@mean"
    assert default_name(get_backend(cfg, "dinov2")) == "dinov2-mean"
    cfg.embed.model = ""
    assert default_name(get_backend(cfg, "sscd")) == "sscd"
    cfg.embed.model = "/models/custom-sscd.pt"
    assert default_name(get_backend(cfg, "sscd")) == "sscd-custom-sscd"


# --------------------------------------------------------------------------- runner


def test_runner_pixels_incremental(tmp_path):
    cfg = _config(tmp_path)
    cat = _catalog(cfg)
    assert len(cat.images("CoserA/AI stuff")) == 1  # catalog sees it, runner must not
    backend = get_backend(cfg, "pixels")
    backend.load()

    es = embed_catalog(cfg, cat, backend)
    assert es.meta["backend"] == "pixels" and es.meta["model"] == "grey-16"
    assert es.meta["count"] == 4 and es.meta["embedded"] == 4 and es.meta["failed"] == 1
    assert es.meta["reused"] == 0
    assert es.vectors.shape == (4, 256) and es.vectors.dtype == np.float16
    assert not any("AI stuff" in rel for rel in es.paths)
    assert not any(rel.endswith(".mp4") for rel in es.paths)
    assert es.ok.sum() == 3

    folder = EmbeddingSet.dir_for(cfg, "pixels")
    assert os.path.exists(os.path.join(folder, "stamps.npy"))
    assert np.load(os.path.join(folder, "stamps.npy")).shape == (4, 2)
    assert EmbeddingSet.load(folder).meta["count"] == 4

    # second run: every stamp is unchanged, nothing is decoded again
    es2 = embed_catalog(cfg, cat, backend)
    assert (es2.meta["embedded"], es2.meta["reused"]) == (0, 4)
    assert np.array_equal(es.vectors, es2.vectors)

    # replace one image (content and mtime change): exactly that row is re-embedded
    target = cfg.lib.abs("CoserA/Set One/001.jpg")
    Image.new("RGB", (64, 48), (30, 30, 30)).save(target, "JPEG")
    stamp = time.time() + 5
    os.utime(target, (stamp, stamp))
    es3 = embed_catalog(cfg, cat, backend)
    assert (es3.meta["embedded"], es3.meta["reused"]) == (1, 3)
    row = es3.row("CoserA/Set One/001.jpg")
    assert row is not None and not np.array_equal(es3.vectors[row], es.vectors[row])


def test_runner_limit_rels_and_empty(tmp_path):
    cfg = _config(tmp_path)
    cat = _catalog(cfg)
    backend = get_backend(cfg, "pixels")
    backend.load()

    es = embed_catalog(cfg, cat, backend, name="limit2", limit=2)
    assert es.meta["count"] == 2 and es.paths == sorted(es.paths)

    one = embed_catalog(cfg, cat, backend, name="one", rels=["CoserA/Set Two/001.png"])
    assert one.paths == ["CoserA/Set Two/001.png"] and one.ok.all()

    # videos and unknown paths are ignored, order of rels is not trusted
    mixed = embed_catalog(cfg, cat, backend, name="mixed",
                          rels=["CoserB/Clip/001.mp4", "no/such.jpg", "CoserA/Set One/002.jpg"])
    assert mixed.paths == ["CoserA/Set One/002.jpg"]

    empty = embed_catalog(cfg, cat, backend, name="empty", rels=["no/such.jpg"])
    assert empty.meta["count"] == 0 and len(empty) == 0


def test_runner_uses_name_for_model_variants(tmp_path):
    cfg = _config(tmp_path)
    cat = _catalog(cfg)
    cfg.embed.model = "custom-pixels"
    es = embed_catalog(cfg, cat, get_backend(cfg, "pixels"))
    assert es.meta["name"] == "pixels-custom-pixels"
    assert os.path.isdir(EmbeddingSet.dir_for(cfg, "pixels-custom-pixels"))


# --------------------------------------------------------------------------- checkpoints / crash


def test_runner_checkpoints_and_resumes_after_crash(tmp_path):
    """A crash mid-run keeps the finished rows; a rerun reuses them."""
    cfg = _config(tmp_path)
    cat = _catalog(cfg)
    cfg.embed.batch = 1
    cfg.embed.checkpoint = 2  # save every two new rows
    backend = get_backend(cfg, "pixels")
    backend.load()
    real = backend.embed_images
    calls = {"n": 0}

    def flaky(images):
        calls["n"] += 1
        if calls["n"] == 3:  # two rows done and checkpointed, then "die"
            raise RuntimeError("simulated dead DataLoader worker")
        return real(images)

    backend.embed_images = flaky
    with pytest.raises(RuntimeError, match="checkpointed"):
        embed_catalog(cfg, cat, backend)
    assert calls["n"] == 3

    folder = EmbeddingSet.dir_for(cfg, "pixels")
    partial = EmbeddingSet.load(folder)
    assert partial.meta["partial"] is True and partial.meta["count"] == 2
    assert len(partial.paths) == 2  # unfinished rows are absent, not marked done
    assert np.load(os.path.join(folder, "stamps.npy")).shape == (2, 2)

    fresh = get_backend(cfg, "pixels")
    fresh.load()
    es = embed_catalog(cfg, cat, fresh)
    assert es.meta["count"] == 4 and es.meta["reused"] == 2 and es.meta["embedded"] == 2
    assert es.meta["partial"] is False
    assert es.ok.sum() == 3  # the broken file is still a failed row


def test_runner_retries_in_process_after_worker_failure(tmp_path):
    """A failed batch is retried in-process instead of aborting the whole run."""
    cfg = _config(tmp_path)
    cat = _catalog(cfg)
    cfg.embed.batch = 2
    cfg.embed.workers = 2  # DataLoader path; the retry switches to workers=0
    backend = get_backend(cfg, "pixels")
    backend.load()
    real = backend.embed_images
    calls = {"n": 0}

    def flaky(images):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated dead DataLoader worker")
        return real(images)

    backend.embed_images = flaky
    es = embed_catalog(cfg, cat, backend)
    assert es.meta["count"] == 4 and es.meta["embedded"] == 4
    assert es.ok.sum() == 3


# --------------------------------------------------------------------------- CLI


def test_cli_embed_list(capsys):
    from shashin.cli import main
    assert main(["embed", "--list"]) == 0
    out = capsys.readouterr().out
    for name in ("pixels", "sscd", "dinov2", "siglip", "embeddinggemma2"):
        assert name in out
    assert "facebook/dinov2-base" in out and "google/embeddinggemma-2" in out


def test_cli_embed_run(tmp_path, capsys):
    from shashin.cli import main
    cfg = _config(tmp_path)
    cat = _catalog(cfg)
    cat.save(Catalog.default_path(cfg))
    toml = tmp_path / "shashin.toml"
    toml.write_text(
        f'library = "{cfg.library}"\nworkdir = "{cfg.work}"\n'
        'exclude = ["CoserA/AI stuff"]\n'
        '[embed]\nbackend = "pixels"\nworkers = 0\nbatch = 2\n',
        encoding="utf-8")
    assert main(["--config", str(toml), "embed", "--limit", "2"]) == 0
    out = capsys.readouterr().out
    assert "2 images ->" in out and "reused" in out
    assert os.path.isdir(EmbeddingSet.dir_for(cfg, "pixels"))


# --------------------------------------------------------------------------- GPU backends


def _weights_ready(model_id: str) -> bool:
    path = os.path.expanduser(str(model_id))
    if os.path.isfile(path):
        return True
    from shashin.embed.backends._common import model_ref
    ref = model_ref(model_id)
    if os.path.isdir(ref):
        return any(n.endswith(".safetensors") for n in os.listdir(ref))
    try:  # no network: only report a complete HF cache snapshot
        from huggingface_hub import try_to_load_from_cache
        cached = try_to_load_from_cache(model_id, "model.safetensors")
        return isinstance(cached, str) and os.path.exists(cached)
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["sscd", "dinov2", "siglip", "embeddinggemma2"])
def test_gpu_backend_smoke(name, tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    cfg = Config(library=str(tmp_path), workdir=str(tmp_path / "work"))
    cfg.embed.device = "cuda"
    cfg.embed.batch = 2
    backend = get_backend(cfg, name)
    if not _weights_ready(backend.model_id):
        pytest.skip(f"{name}: model weights not available locally")
    try:
        backend.load()
    except Exception as e:  # noqa: BLE001 - a missing model must skip, not fail
        pytest.skip(f"{name}: cannot load model: {type(e).__name__}: {e}")
    images = [_pattern((96, 64)), _pattern((64, 96), (10, 200, 10), (200, 10, 200))]
    vec = backend.embed_images(images)
    assert vec.shape == (2, backend.dim) and np.isfinite(vec).all()
    assert np.allclose(np.linalg.norm(vec, axis=1), 1.0, atol=1e-3)
    if "text" in backend.modalities:
        txt = backend.embed_texts(["a warm red pattern", "a cool blue pattern"])
        assert txt.shape == (2, backend.dim) and np.isfinite(txt).all()
        assert np.allclose(np.linalg.norm(txt, axis=1), 1.0, atol=1e-3)
    del backend
    gc.collect()
    torch.cuda.empty_cache()


def test_embeddinggemma2_refuses_float16(tmp_path):
    pytest.importorskip("torch")
    cfg = Config(library=str(tmp_path), workdir=str(tmp_path / "work"))
    cfg.embed.device = "cuda"
    cfg.embed.dtype = "float16"
    with pytest.raises(ValueError, match="float16"):
        get_backend(cfg, "embeddinggemma2").load()
