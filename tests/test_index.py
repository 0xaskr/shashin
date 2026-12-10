import numpy as np
import pytest

from shashin.index import knn, pairs_above


def _unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.mark.parametrize("device", ["numpy", "auto"])
def test_knn_matches_bruteforce(device):
    rng = np.random.default_rng(0)
    v = _unit(rng.normal(size=(257, 16)).astype(np.float32))
    idx, sim = knn(v, 5, block=64, device=device)
    full = v @ v.T
    np.fill_diagonal(full, -2)
    want = np.argsort(-full, axis=1)[:, :5]
    assert idx.shape == (257, 5)
    assert np.allclose(sim, np.take_along_axis(full, want, axis=1), atol=2e-3)
    assert not (idx == np.arange(257)[:, None]).any()


def test_knn_small_padding_and_queries():
    v = _unit(np.array([[1, 0], [0.9, 0.1], [0, 1]], dtype=np.float32))
    idx, sim = knn(v, 10, device="numpy")
    assert idx.shape == (3, 10) and idx[0, 0] == 1
    assert (idx[:, 2:] == -1).all() and np.isneginf(sim[:, 2:]).all()
    q = _unit(np.array([[0, 1]], dtype=np.float32))
    idx, sim = knn(v, 1, queries=q, device="numpy")
    assert idx[0, 0] == 2 and sim[0, 0] == pytest.approx(1.0)


def test_knn_invalid_rows():
    v = _unit(np.array([[1, 0], [0.99, 0.01], [0.98, 0.02]], dtype=np.float32))
    ok = np.array([True, False, True])
    idx, _ = knn(v, 2, ok=ok, device="numpy")
    assert idx[0, 0] == 2 and (idx[1] == -1).all() and 1 not in idx


def test_pairs_above():
    v = _unit(np.array([[1, 0], [0.99, 0.01], [0, 1], [0.01, 0.99]], dtype=np.float32))
    ps = pairs_above(v, 0.95, k=3, device="numpy")
    assert [(a, b) for a, b, _ in ps] == [(0, 1), (2, 3)]
