"""Compare selected-column execution with the full Lattice 1.1 recipe."""

import pickle

import numpy as np
import pandas as pd
import pytest
import torch

from lattice._v11.preprocessing import Ensemble


def mixed_table():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((143, 1103), dtype=np.float32)
    x[rng.random(x.shape) < 0.1] = np.nan
    x[:, 0] = 2
    x[:, 1] = np.nan
    x[:, 2] = np.where(np.arange(len(x)) % 2, 1, np.nan)
    frame = pd.DataFrame(x, columns=list(map(str, range(x.shape[1]))))
    frame["fixed"] = "fixed"
    frame["cat"] = pd.Categorical(rng.choice(["a", "b", None], len(x)))
    frame["id"] = [str(i % 61) for i in range(len(x))]
    frame.loc[128:, "id"] = "unseen"
    return frame


@pytest.mark.parametrize("members,seed", [(4, 42), (8, 0), (8, 42)])
@pytest.mark.parametrize("kind", ["mixed", "dense", "categorical"])
def test_wide_recipe(monkeypatch, members, seed, kind):
    rng = np.random.default_rng(3)
    if kind == "mixed":
        x = mixed_table()
        cats = list(range(1103, x.shape[1]))
    elif kind == "categorical":
        x = rng.integers(0, 4, (143, 523)).astype(float)
        x[::7, ::3] = np.nan
        x[128:] = 7
        cats = list(range(x.shape[1]))
    else:
        x = rng.standard_normal((143, 2301), dtype=np.float32)
        cats = []
    y = np.arange(128) % 5
    device = torch.device("cpu")
    ref = Ensemble(True, cats, seed, device, diversify=bool(seed))
    train, target = ref.fit_transform(x[:128], y, n_estimators=members)
    query = ref.transform(ref.encode(x[128:]))

    # Exercise the CUDA planning and gathering logic on CPU-only CI too.
    with monkeypatch.context() as patch:
        patch.setattr(Ensemble, "_use_wide", lambda self, rows, members: True)
        if members == 4:
            patch.setattr("lattice._v11.preprocessing._block_width", lambda rows, free: 125)
        plan = Ensemble(True, cats, seed, device, diversify=bool(seed))
        actual, labels = plan.fit_transform(x[:128], y, n_estimators=members)
    assert plan.wide_blocks is not None
    assert plan.positions == ref.positions
    assert len(plan.code_columns) == plan.indices[plan.mask].unique().numel()
    for attr in ("indices", "signs", "mask", "labels"):
        assert torch.equal(getattr(plan, attr), getattr(ref, attr))
    assert torch.equal(labels, target)
    for parity in (0, 1):
        used = plan.indices[parity::2][~plan.mask[parity::2]]
        widths = [len(cols) for view, cols, _ in plan.wide_blocks if view == parity]
        assert sum(widths) == len(used.unique())
        if members == 4 and widths:
            assert max(widths) <= 125
    restored = pickle.loads(pickle.dumps(plan))
    restored.to(device)
    predicted = restored.transform(restored.encode(x[128:]))
    # Reblocking can change the last float64 bits of near-zero imputation means.
    for result, expected in ((actual, train), (predicted, query)):
        torch.testing.assert_close(result, expected, rtol=0, atol=1e-14, equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA classification path")
@pytest.mark.parametrize("kv", [False, True])
def test_wide_probabilities(monkeypatch, tmp_path, kv):
    from lattice._v11.model import Network
    from lattice.v1_1 import LatticeClassifier

    path = tmp_path / "tiny.pt"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        network = Network(classification=True, size="tiny", device=torch.device("cpu"))
        torch.save(network.state_dict(), path)
    data = mixed_table()
    model = LatticeClassifier(
        model_size="tiny", model_path=path, device="cuda", random_state=42,
        n_estimators=8, kv_cache=kv,
    )
    y = np.arange(128) % 5
    with monkeypatch.context() as patch:
        patch.setattr(Ensemble, "_use_wide", lambda self, rows, members: False)
        expected = model.fit(data[:128], y).predict_proba(data[128:])
    monkeypatch.setattr(Ensemble, "_use_wide", lambda self, rows, members: True)
    actual = model.fit(data[:128], y).predict_proba(data[128:])
    assert model.ensemble_.wide_blocks is not None
    np.testing.assert_array_equal(actual, expected)


def test_adaptive_workspace():
    from lattice._v11.preprocessing import _block_width, _prefer_selected

    free = 32 << 30
    assert not _prefer_selected(2500, 1776, 8, free)
    assert _prefer_selected(2500, 1776, 4, free)
    assert _prefer_selected(2500, 1776, 8, 1 << 30)
    assert _prefer_selected(85000, 22000, 8, free)
    assert _block_width(2500, free) >= 2000
    assert _block_width(85000, 1 << 30) < _block_width(85000, free) < 500


@pytest.mark.parametrize("kept", [0, 1, 499, 500, 501])
def test_wide_retained_boundary(monkeypatch, kept):
    device = torch.device("cpu")
    x = np.random.default_rng(18).standard_normal((89, 1200), dtype=np.float32)
    x[:80, kept:] = 1
    x[:80, kept::2] = np.nan
    x[::7, :kept:3] = np.nan
    y = np.arange(80) % 3
    ref = Ensemble(True, [], 42, device, diversify=True)
    support, target = ref.fit_transform(x[:80], y)
    query = ref.transform(ref.encode(x[80:]))

    monkeypatch.setattr(Ensemble, "_use_wide", lambda self, rows, members: True)
    plan = Ensemble(True, [], 42, device, diversify=True)
    values, labels = plan.fit_transform(x[:80], y)
    assert plan.wide_blocks is not None
    assert len(plan.positions) == kept
    assert torch.equal(labels, target)
    restored = pickle.loads(pickle.dumps(plan))
    actual = restored.transform(restored.encode(x[80:]))
    torch.testing.assert_close(values, support, rtol=0, atol=1e-14, equal_nan=True)
    torch.testing.assert_close(actual, query, rtol=0, atol=1e-14, equal_nan=True)


def test_wide_workspace_respects_allocator_limit(monkeypatch):
    from types import SimpleNamespace

    from lattice._v11.preprocessing import MEM_LIMIT, _available_workspace

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    props = SimpleNamespace(total_memory=64 << 30)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (60 << 30, 64 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 2 << 30)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 1 << 30)
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda device: 1 / 32)
    assert _available_workspace(torch.device("cuda")) == 1 << 30
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda device: 1.0)
    assert _available_workspace(torch.device("cuda:0")) == MEM_LIMIT - (1 << 30)
