"""Exercise the offline API without downloading or bundling trained weights."""

import json
import pickle

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

import lattice
from lattice._v11 import batching
from lattice._v11.preprocessing import Ensemble
from lattice.v1_1 import LatticeClassifier, LatticeRegressor


def table():
    return pd.DataFrame(
        {
            "x": [-8.0, -1.0, 0.0, np.nan, 1.0, 2.0, 3.0, 64.0],
            "c": pd.Categorical(["a", "b", "c", "d", "d", None, "b", "a"]),
            "fixed": 2.0,
        }
    )


@pytest.mark.parametrize("classification", [False, True])
def test_recipe(classification):
    x = table()
    plan = Ensemble(classification, [1], 0, torch.device("cpu"))
    train, labels = plan.fit_transform(x, np.arange(len(x)) % 3)
    assert train.shape == (8, 8, 2)
    assert labels.shape == (8, 8)
    assert torch.isnan(train[:4]).any().item() == classification
    assert torch.isfinite(train[4:]).all()
    assert not torch.equal(plan.views[0].mean_, plan.views[1].mean_)
    query = pd.DataFrame({"x": [0.0, 8.0], "c": ["unseen", "b"], "fixed": 2.0})
    encoded = plan.encoder.transform(query)
    before = plan.transform(encoded)
    assert torch.isfinite(before).all()
    np.testing.assert_array_equal(before[:, 0], plan.transform(encoded[:1])[:, 0])
    if classification:
        np.testing.assert_array_equal(labels, plan.labels[:, np.arange(len(x)) % 3])
    else:
        np.testing.assert_array_equal(labels, plan.labels[:, None] * (torch.arange(len(x)) % 3))


@pytest.mark.parametrize("size, repo", [("default", "hachure-ai/Lattice"), ("tiny", "hachure-ai/Lattice-tiny")])
@pytest.mark.parametrize("task, filename", [("classification", "cls.ckpt"), ("regression", "reg.ckpt")])
def test_hub_releases(tmp_path, monkeypatch, size, repo, task, filename):
    from lattice._sklearn.base import _download_checkpoint

    calls = []

    def download(repo_id, filename, revision):
        calls.append((repo_id, filename, revision))
        return tmp_path / filename

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    index = tmp_path / "config.json"
    index.write_text(json.dumps({"versions": {"1.1": {task: f"v1.1/{filename}"}}}))
    assert _download_checkpoint(filename, size, "1.1") == tmp_path / "v1.1" / filename
    revision = calls[0][2]
    assert len(revision) == 40
    assert calls == [(repo, "config.json", revision), (repo, f"v1.1/{filename}", revision)]
    calls.clear()
    index.write_text("{}")
    with pytest.raises(ValueError, match="Lattice 1.1"):
        _download_checkpoint(filename, size, "1.1")
    assert calls == [(repo, "config.json", revision)]
    calls.clear()
    assert _download_checkpoint(filename, size) == tmp_path / filename
    assert calls == [(repo, "config.json", "main"), (repo, filename, "v1.0.1")]


@pytest.mark.parametrize("k", [0, 2, 5, 11])
@pytest.mark.parametrize("seed", [0, 7])
def test_tiny_four_member_prefix(monkeypatch, k, seed):
    cls = LatticeClassifier if k else LatticeRegressor
    monkeypatch.setattr(cls, "_load_model", lambda self: None)
    x = pd.concat([table()] * 3, ignore_index=True)
    y = np.arange(len(x)) % (k or len(x))
    full = cls(model_size="tiny", n_estimators=8, random_state=seed, device="cpu").fit(x, y)
    half = clone(full).set_params(n_estimators=None).fit(x, y)
    for a, b in zip(half.support_, full.support_, strict=True):
        torch.testing.assert_close(a, b[:4], rtol=0, atol=0, equal_nan=True)
    for name in ("indices", "signs", "mask", "labels"):
        assert torch.equal(getattr(half.ensemble_, name), getattr(full.ensemble_, name)[:4])
    query = full.ensemble_.encoder.transform(x.iloc[:5])
    torch.testing.assert_close(
        half.ensemble_.transform(query), full.ensemble_.transform(query)[:4], rtol=0, atol=0, equal_nan=True
    )


def test_explicit_version_validation(tmp_path):
    x = table()
    clf = LatticeClassifier(model_path=tmp_path / "missing.pt", device="cpu")
    assert clone(clf).get_params() == clf.get_params()
    with pytest.raises(NotFittedError):
        clf.predict(x)
    with pytest.raises(ValueError, match="at least 2"):
        clf.fit(x, np.ones(len(x)))
    with pytest.raises(ValueError, match="kv_cache=False"):
        clone(clf).set_params(kv_cache=True).fit(np.ones((11, 2)), np.arange(11))
    with pytest.raises(FileNotFoundError):
        clf.fit(x, np.arange(len(x)) % 2)
    with pytest.raises(ValueError, match="model_size"):
        clf.set_params(model_size="large").fit(x, np.arange(len(x)) % 2)


@pytest.mark.parametrize("k", [3, 5, 8, 10])
def test_paired_members(k):
    x = pd.concat([table(), table()], ignore_index=True)
    y = np.arange(len(x)) % k
    plan = Ensemble(True, [1], 7, torch.device("cpu"), diversify=True)
    train, targets = plan.fit_transform(x, y)
    for i in (0, 1, 4, 5):
        j = i + 2
        assert torch.equal(plan.indices[i], plan.indices[j].flip(0))
        numeric = ~plan.mask[i]
        assert torch.equal(plan.signs[i, numeric], -plan.signs[j].flip(0)[numeric])
    assert torch.equal(plan.labels.sort(1).values, torch.arange(k).expand(8, k))
    for col in plan.labels.T:
        counts = col.bincount(minlength=k)
        assert counts.max() - counts.min() <= 1
    assert torch.equal(targets, plan.labels[:, y])
    torch.testing.assert_close(train, plan.transform(plan.encoder.transform(x)), equal_nan=True)


@pytest.mark.parametrize("size", ["small", "tiny"])
@pytest.mark.parametrize("seed, k", [(0, 5), (0, 14), (7, 2), (7, 101)])
def test_original_recipe_is_preserved(monkeypatch, size, seed, k):
    monkeypatch.setattr(LatticeClassifier, "_load_model", lambda self: None)
    n = max(2 * k, 15)
    x = np.arange(n * 3).reshape(n, 3)
    y = np.arange(n) % k
    model = LatticeClassifier(model_size=size, n_estimators=8, random_state=seed, device="cpu").fit(x, y)
    original = Ensemble(True, [], seed, torch.device("cpu"))
    expected = original.fit_transform(x, y)
    assert len(model.support_) == 2
    assert all(torch.equal(a, b) for a, b in zip(model.support_, expected))
    assert torch.equal(model.ensemble_.labels, original.labels)


@pytest.mark.parametrize("k", [3, 10, 11, 100])
def test_multiclass_recipe_is_shared(monkeypatch, k):
    monkeypatch.setattr(LatticeClassifier, "_load_model", lambda self: None)
    x = np.random.default_rng(19).normal(size=(2 * k, 5))
    y = np.arange(len(x)) % k
    small, tiny = [
        LatticeClassifier(model_size=size, n_estimators=8, random_state=7, device="cpu").fit(x, y)
        for size in ("small", "tiny")
    ]
    assert small.ensemble_.diversify and tiny.ensemble_.diversify
    for name in ("indices", "signs", "mask", "labels"):
        assert torch.equal(getattr(small.ensemble_, name), getattr(tiny.ensemble_, name))
    torch.testing.assert_close(small.support_, tiny.support_, rtol=0, atol=0)


@pytest.mark.parametrize("k", [11, 14, 100])
def test_local_row_labels(monkeypatch, k):
    from lattice._model.class_partition import group_bounds

    monkeypatch.setattr(LatticeClassifier, "_load_model", lambda self: None)
    x = np.arange(k * 6).reshape(2 * k, 3)
    model = LatticeClassifier(random_state=7, device="cpu").fit(x, np.arange(2 * k) % k)
    _, labels, local = model.support_
    assert torch.equal(labels[:, :k].sort(1).values, torch.arange(k).expand(8, k))
    assert torch.unique(labels, dim=0).size(0) == 8
    bounds = group_bounds(k, 10)
    for lo, hi in zip(bounds, bounds[1:]):
        mask = (labels >= lo) & (labels < hi)
        assert torch.equal(local[mask], labels[mask] - lo)
    assert local.min() == 0 and local.max() < 10


@pytest.mark.parametrize("k", [11, 14, 25, 101])
def test_hierarchical_probabilities(k):
    from lattice._v11.many_class import digit_embedding, hierarchical_logits

    labels = torch.arange(k)[None].repeat(2, 1)
    labels[1] = labels[1].flip(0)
    embedding = torch.nn.Embedding(10, 4)
    out = digit_embedding(embedding, labels, k)
    if k == 14:
        torch.testing.assert_close(out, (embedding(labels // 4) + embedding(labels % 4)) / 2)
    assert out.shape == (2, k, 4)
    rows = torch.randn(2, k + 3, 5)
    original = rows.clone()

    def icl(*, x, y):
        assert y.min() == 0 and y.max() < 10
        x[:, : y.size(1)].zero_()
        return x.new_zeros(len(y), 3, 10)

    probs = hierarchical_logits(icl, rows, labels, k).exp() - 1e-6
    assert probs.shape == (2, 3, k)
    torch.testing.assert_close(probs.sum(-1), torch.ones(2, 3))
    torch.testing.assert_close(original, rows)
    if k == 11:
        torch.testing.assert_close(probs[..., :6], torch.full((2, 3, 6), 1 / 12))
        torch.testing.assert_close(probs[..., 6:], torch.full((2, 3, 5), 1 / 10))


@pytest.mark.parametrize("seed", [0, 7])
def test_many_class_roundtrip(tmp_path, seed):
    from lattice._v11.model import Network

    path = tmp_path / "tiny.pt"
    network = Network(classification=True, size="tiny", device=torch.device("cpu"))
    torch.save(network.state_dict(), path)
    clf = LatticeClassifier(model_path=path, model_size="tiny", device="cpu", random_state=seed)
    x = np.random.default_rng(57).normal(size=(36, 6))
    labels = np.array([f"class-{i % 14}" for i in range(33)])
    clf.fit(x[:33], labels)
    p = clf.predict_proba(x[33:])
    assert p.shape == (3, 14)
    assert np.isfinite(p).all() and (p >= 0).all()
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    np.testing.assert_array_equal(clf.predict(x[33:]), np.unique(labels)[p.argmax(1)])
    np.testing.assert_allclose(pickle.loads(pickle.dumps(clf)).predict_proba(x[33:]), p)
    clf.fit(x[:33], np.arange(33) % 10)
    assert clf.predict_proba(x[33:]).shape == (3, 10)


@pytest.mark.parametrize("classifier", [False, True])
@pytest.mark.parametrize("members", [4, 8])
def test_offline_roundtrip(classifier, members, tmp_path):
    # Exercise the actual architecture with a deterministic random state dict.
    from lattice._v11.model import Network

    checkpoint = tmp_path / "tiny.pt"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        network = Network(classification=classifier, size="tiny", device=torch.device("cpu"))
        torch.save(network.state_dict(), checkpoint)
        del network
    cls = LatticeClassifier if classifier else LatticeRegressor
    x = table()
    y = np.asarray(["a", "b"] * 4) if classifier else np.arange(len(x), dtype=float)
    query = x.iloc[:3]
    results = []
    for kv in (False, True):
        model = cls(model_path=checkpoint, model_size="tiny", device="cpu", kv_cache=kv, n_estimators=members)
        model.fit(x, y)

        def get(m):
            return m.predict_proba(query) if classifier else m.predict(query)

        result = get(model)
        assert result.shape == ((3, 2) if classifier else (3,))
        assert np.isfinite(result).all()
        if classifier:
            np.testing.assert_allclose(result.sum(axis=1), 1, atol=1e-6)
            np.testing.assert_array_equal(model.predict(query), model.classes_[result.argmax(1)])
        if kv:
            assert not hasattr(model, "support_")
            assert model.cache_.is_replaying
            restored = pickle.loads(pickle.dumps(model))
            np.testing.assert_allclose(get(restored), result, atol=1e-6)
        results.append(result)
    np.testing.assert_allclose(*results, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("classifier", [False, True])
def test_auto_checkpoint(classifier, tmp_path):
    from lattice._v11.model import Network
    from lattice.ensemble.ensemble_members import predict_ensemble_members

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(9)
        net = Network(classification=classifier, size="tiny", device=torch.device("cpu"))
    path = tmp_path / "arbitrary.ckpt"
    packed = tmp_path / ("cls.ckpt" if classifier else "reg.ckpt")
    config = dict(lattice_version="1.1", model_size="tiny",
                  max_classes=10 if classifier else 0, icl_dim=256, num_quantiles=999,
                  task="classification" if classifier else "regression")
    torch.save(net.state_dict(), path)
    torch.save(dict(model_impl="lattice_v1_1", task_mode="auto",
                    config=config, state_dict=net.state_dict()), packed)
    del net
    direct = LatticeClassifier if classifier else LatticeRegressor
    public = lattice.LatticeClassifier if classifier else lattice.LatticeRegressor
    x = table()
    y = np.asarray(["a", "b"] * 4) if classifier else np.linspace(-1, 1, len(x))

    def predict(estimator):
        return estimator.predict_proba(x) if classifier else estimator.predict(x)

    for version in ("1.0", "unknown"):
        with pytest.raises(ValueError, match="model_version"):
            public(model_path=path, model_version=version, device="cpu").fit(x, y)
    model = public(model_path=path, device="cpu")
    assert not hasattr(model, "n_estimators_")
    assert clone(model).get_params() == model.get_params()
    for kv, file in [(False, path), (True, packed)]:
        ref = direct(model_path=path, model_size="tiny", device="cpu", kv_cache=kv).fit(x, y)
        model.set_params(model_path=file, kv_cache=kv)
        assert model.fit(x, y) is model
        assert model.model_version_ == "1.1" and model.model_size_ == "tiny"
        assert model.n_estimators is None and model.n_estimators_ == ref.n_estimators_ == 4
        full = clone(model).set_params(n_estimators=8).fit(x, y)
        assert full.n_estimators_ == 8
        with pytest.raises(NotImplementedError, match="1.0"):
            predict_ensemble_members(model, x)
        expected = predict(clone(ref).set_params(n_estimators=8).fit(x, y))
        np.testing.assert_array_equal(predict(full), expected)
        # Previously both layers serialized an explicit count and no fitted count.
        full._v11.n_estimators = 8
        del full.n_estimators_, full._v11.n_estimators_
        restored = pickle.loads(pickle.dumps(full))
        assert restored.n_estimators_ == restored._v11.n_estimators_ == 8
        np.testing.assert_array_equal(predict(restored), expected)
        assert model.model_config_ == (config if file == packed else {})
        assert model.model_impl_ == "lattice_v1_1"
        assert model.random_state_ == 0
        assert model.model_size == "default"
        np.testing.assert_array_equal(predict(model), predict(ref))
        np.testing.assert_array_equal(model.predict(x), ref.predict(x))
        if classifier:
            logits = model.decision_function(x)
            np.testing.assert_allclose(1 / (1 + np.exp(-logits)), predict(model)[:, 1], atol=1e-6)
        else:
            assert model.predict(x, output_type="quantiles").shape == (len(x), 9)
            with pytest.raises(ValueError, match="mask_nan_features"):
                model.predict(x, mask_nan_features=True)
        np.testing.assert_array_equal(predict(pickle.loads(pickle.dumps(model))), predict(ref))

    custom = clone(model).set_params(random_state=17, batch_size="auto", use_amp=True, use_fa3=False)
    custom.fit(x, y)
    ref_custom = clone(ref).set_params(random_state=17).fit(x, y)
    np.testing.assert_array_equal(predict(custom), predict(ref_custom))
    with pytest.raises(ValueError, match="automatic"):
        clone(custom).set_params(use_fa3=True).fit(x, y)

    saved = tmp_path / "saved.pkl"
    model.save(saved, save_model_weights=True, save_training_data=False)
    packed.unlink()
    np.testing.assert_array_equal(predict(public.load(saved, device="cpu")), predict(ref))
    other = lattice.LatticeRegressor if classifier else lattice.LatticeClassifier
    with pytest.raises(ValueError, match="task"):
        other(model_path=path, device="cpu").fit(x, np.arange(len(x)) % 2)
    with pytest.raises(ValueError, match="n_estimators"):
        clone(model).set_params(model_path=path, n_estimators=1).fit(x, y)


def test_checkpoint_metadata():
    from lattice._sklearn.checkpoint import checkpoint_version, v11_size

    weights = {"row_embedding.readout_token": torch.empty(0),
               "icl_block.head.2.weight": torch.empty(10, 1024)}
    assert checkpoint_version({"config": {}, "state_dict": weights}) == "1.1"
    assert v11_size(weights, classification=True) == "small"
    legacy = {"config": {}, "state_dict": {"col_embedder.in_linear.frequencies": torch.empty(1)}}
    assert checkpoint_version(legacy) == "1.0"
    with pytest.raises(ValueError, match="lattice_version"):
        checkpoint_version(dict(legacy, lattice_version="1.1"))
    with pytest.raises(ValueError, match="lattice_version"):
        checkpoint_version(dict(legacy, lattice_version="2.0"))
    with pytest.raises(ValueError, match="model_size"):
        v11_size({"config": {"model_size": "tiny"}, "state_dict": weights}, classification=True)
    for key in ("max_classes", "icl_dim"):
        with pytest.raises(ValueError, match=key):
            v11_size({"config": {key: 0}, "state_dict": weights}, classification=True)
    reg = {"icl_block.head.2.weight": torch.empty(999, 512)}
    with pytest.raises(ValueError, match="num_quantiles"):
        v11_size({"config": {"num_quantiles": 10}, "state_dict": reg}, classification=False)
    with pytest.raises(ValueError, match="Unrecognized"):
        checkpoint_version({"other": torch.empty(1)})


@pytest.mark.parametrize("public", [lattice.LatticeClassifier, lattice.LatticeRegressor])
@pytest.mark.parametrize("seed", ["auto", 17])
def test_load_before_fit_resolves_seed_for_adaptation(tmp_path, monkeypatch, public, seed):
    path = tmp_path / "legacy.ckpt"
    torch.save({"config": {}, "state_dict": {}}, path)
    model = public(model_path=path, device="cpu", random_state=seed)
    monkeypatch.setattr(model, "_make_model", torch.nn.Identity)
    model._resolve_device()
    model._load_model()
    assert model.random_state_ == (42 if seed == "auto" else seed)
    assert model.random_state == seed


def test_unsupported_gradient_apis(tmp_path, monkeypatch):
    from lattice.adapt.finetuning import finetune_classifier
    from lattice.context.tabebm import TabEBM

    def load(model):
        model.model_version_ = "1.1"

    monkeypatch.setattr(lattice.LatticeClassifier, "_load_model", load)
    model = lattice.LatticeClassifier(device="cpu")
    x = np.arange(24).reshape(8, 3)
    y = np.arange(8) % 2
    with pytest.raises(NotImplementedError, match="1.0"):
        finetune_classifier(model, x, y, output_path=tmp_path / "new.ckpt")
    with pytest.raises(NotImplementedError, match="1.0"):
        TabEBM(model).generate(x, y, n_samples=1)


def test_uncached_prediction_preserves_query_shape(monkeypatch):
    class Probe:
        cache_ = None

        def _chunk(self, block, *, return_logits=False, cache=None):
            assert cache is None
            return torch.full((len(block),), len(block))

    monkeypatch.setattr(batching, "query_chunk", lambda *args: 2)
    result = batching.predict(Probe(), np.ones((7, 2)))
    np.testing.assert_array_equal(result, [7] * 7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA to test context placement")
@pytest.mark.parametrize("kv", [False, True])
def test_serve_after_cpu_offload(tmp_path, kv):
    from lattice._v11.model import Network

    path = tmp_path / "tiny.pt"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(37)
        weights = Network(classification=True, size="tiny", device=torch.device("cpu"))
        torch.save(weights.state_dict(), path)
    x = table()
    y = np.arange(len(x)) % 2
    clf = LatticeClassifier(model_path=path, model_size="tiny", device="cuda", kv_cache=kv)
    clf.fit(x, y)
    expected = clf.predict_proba(x)
    clf.set_inference_device("cpu")
    restored = pickle.loads(pickle.dumps(clf))
    restored.set_inference_device("cuda")

    def context():
        return restored.cache_ if kv else restored.support_[0]

    assert next(restored.model_.parameters()).is_cuda
    assert context().device.type == "cpu"
    np.testing.assert_array_equal(restored.predict_proba(x), expected)
    resident = context()
    assert resident.device.type == "cuda"
    np.testing.assert_array_equal(restored.predict_proba(x), expected)
    assert context() is resident
    assert np.isfinite(clf.predict_proba(x)).all()

    public = lattice.LatticeClassifier(model_path=path, device="cuda", kv_cache=kv).fit(x, y)
    saved = tmp_path / "gpu.pkl"
    public.save(saved, save_model_weights=kv)
    assert public._v11.ensemble_.device.type == "cuda"
    np.testing.assert_array_equal(public.predict_proba(x), expected)
    cpu = lattice.LatticeClassifier.load(saved, device="cpu")
    assert cpu._v11.ensemble_.device.type == "cpu"
    assert np.isfinite(cpu.predict_proba(x)).all()
    gpu = lattice.LatticeClassifier.load(saved)
    assert gpu.device_.type == "cuda"
    np.testing.assert_array_equal(gpu.predict_proba(x), expected)
    if kv:
        host = clone(public).set_params(kv_cache_device="cpu").fit(x, y)
        host.save(saved, save_model_weights=True)
        loaded = lattice.LatticeClassifier.load(saved, device="cuda")
        np.testing.assert_array_equal(loaded.predict_proba(x), expected)
        assert loaded._v11.cache_.device.type == "cpu"


def test_invalid_cache_placement():
    with pytest.raises(ValueError, match="kv_cache_device"):
        LatticeClassifier(kv_cache_device="unknown").fit(table(), np.arange(8) % 2)


def test_unavailable_pinned_memory(monkeypatch):
    from lattice._v11.cache import Cache

    source = Cache()
    source._record("test", torch.arange(8).reshape(2, 4))
    empty = torch.empty

    def no_pin(*args, **kwargs):
        if kwargs.get("pin_memory"):
            raise torch.OutOfMemoryError("Pinned allocation failed")
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", no_pin)
    cache = source.allocate_host(4)
    cache.copy_batch(0, source)
    cache.copy_batch(2, source)
    assert cache.device.type == "cpu"
    assert torch.equal(cache["test"], source["test"].repeat(2, 1))


def test_prefetch_retries_with_layer_buffers(monkeypatch):
    from types import SimpleNamespace

    attempts = []

    def prefetch(device, *, reuse):
        attempts.append(reuse)
        if reuse:
            raise torch.cuda.OutOfMemoryError("No room for a full device copy")
        return "streaming"

    owner = SimpleNamespace(
        cache_=SimpleNamespace(size=lambda: 1024, prefetch=prefetch),
        model_=torch.nn.Linear(1, 1),
        ensemble_=SimpleNamespace(indices=torch.empty(8, 1)),
    )
    monkeypatch.setattr(batching, "available_bytes", lambda *args, **kwargs: 4096)
    monkeypatch.setattr(batching, "query_chunk", lambda *args, **kwargs: 3)
    assert batching.stage_host_cache(owner, 8) == ("streaming", 3)
    assert attempts == [True, False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA transfers")
@pytest.mark.parametrize("classification,members", [(True, 4), (False, 8)])
def test_cpu_kv_matches_resident_cache(tmp_path, monkeypatch, classification, members):
    from lattice._v11.model import Network

    path = tmp_path / "tiny.pt"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(13)
        network = Network(classification=classification, size="tiny", device=torch.device("cpu"))
        torch.save(network.state_dict(), path)
    cls = LatticeClassifier if classification else LatticeRegressor
    x = table()
    y = np.arange(len(x)) % 3 if classification else np.arange(len(x), dtype=float)
    # Exercise multiple writes into one host cache and several reads in each request.
    monkeypatch.setattr(batching, "build_batch", lambda *args: 2)
    monkeypatch.setattr(batching, "query_chunk", lambda *args, **kwargs: 3)
    ref = cls(model_path=path, model_size="tiny", device="cuda", kv_cache=True, n_estimators=members)
    ref.fit(x, y)
    host = clone(ref).set_params(kv_cache_device="cpu").fit(x, y)
    assert host.cache_.is_pinned()
    for actual, expected in zip(host.cache_._tensors(), ref.cache_._tensors(), strict=True):
        assert actual.device.type == "cpu"
        assert torch.equal(actual, expected.cpu())

    def predict(est):
        return est.predict_proba(x) if classification else est.predict(x)

    expected = predict(ref)
    if not classification:
        levels = [0.05, 0.5, 0.95]
        bounds = ref.predict(x, "quantiles", levels)
        assert bounds.shape == (len(x), 3) and (np.diff(bounds, axis=1) >= 0).all()
        np.testing.assert_array_equal(host.predict(x, "quantiles", levels), bounds)
    # Force bounded replay, even when each request has multiple query chunks.
    monkeypatch.setattr(batching, "available_bytes", lambda *args, **kwargs: 0)
    np.testing.assert_array_equal(predict(host), expected)
    monkeypatch.setattr(batching, "available_bytes", lambda *args, **kwargs: 2**30)
    host.set_inference_device("cpu")
    restored = pickle.loads(pickle.dumps(host)).set_inference_device("cuda")
    cache = restored.cache_
    for _ in range(2):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            np.testing.assert_array_equal(predict(restored), expected)
        assert restored.cache_ is cache
        assert cache.device.type == "cpu"
    assert np.isfinite(predict(restored.set_inference_device("cpu"))).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA transfers")
def test_host_kv_reuses_two_slots_across_replays():
    from lattice._model.kv_cache import KVCacheEntry
    from lattice._v11.cache import Cache

    host = Cache()
    for i in range(12):
        t = torch.full((8, 128, 32), float(i), pin_memory=True)
        host._record(f"icl_block.layer{i}", KVCacheEntry(t, t))
    host.freeze()
    staged = host.prefetch(torch.device("cuda", 0), reuse=False)
    pointers, results = set(), []
    for _ in range(2):
        for key in host:
            entry = staged[key]
            pointers.add(entry.key.data_ptr())
            results.append((entry.key + entry.value).mean())
    assert len(pointers) == 2
    assert torch.stack(results).tolist() == [2 * i for i in range(12)] * 2


def test_shared_column_layout_and_ranks():
    from lattice._model.embedding import circular_groups
    from lattice._v11.cell_embedding import CellEmbedding

    x = torch.tensor([[[-3.0], [0.0], [0.0], [2.0], [9.0]]])
    rank = CellEmbedding._ecdf_rank(x, 4, None, None)
    torch.testing.assert_close(rank.flatten(), torch.tensor([0.125, 0.5, 0.5, 0.875, 0.875]))
    wide = x.expand(-1, -1, 5)
    # The checkpoint families anchor a group at different columns.
    assert circular_groups(wide, 3).view(5, 3)[0].tolist() == [1, 2, 4]
    assert circular_groups(wide, 3, offset=-1).view(5, 3)[0].tolist() == [0, 1, 3]


@torch.inference_mode()
def test_column_chunking_with_replayed_kv_and_strided_buffer():
    from lattice._model.kv_cache import KVCacheEntry
    from lattice._v11.model import Network

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        net = Network(classification=True, size="tiny", device=torch.device("cpu")).eval()
        block = net.row_embedding.col_blocks[0]
        context = torch.randn(2, 5, 7, 128)
        query = torch.randn(2, 5, 3, 128)
    expected = block(query, context)
    _, recorded = block(query, context, return_key_value=True)
    for tensor in (recorded.key, recorded.value):
        assert tensor.is_contiguous()
        assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()
    buf = torch.empty(2, 3, 6, 128).transpose(1, 2)[:, :5]
    actual, entry = block(query, context, return_key_value=True, batch_size_limit=3, out=buf)
    assert isinstance(entry, KVCacheEntry)
    assert actual.data_ptr() == buf.data_ptr()
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    replay = block(query, entry, batch_size_limit=3)
    torch.testing.assert_close(replay, expected, atol=2e-6, rtol=2e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("heads,width", [(4, 32), (8, 32), (8, 64)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_projected_heads_match_separate_operations(heads, width, dtype):
    pytest.importorskip("triton")
    from lattice._v11.block import _RoPERMSNorm
    from lattice._v11.nn import LogScale, RMSNorm, RotaryEmbedding
    from lattice._v11.nn.attention import _project_heads

    gen = torch.Generator(device="cuda").manual_seed(47)
    norm = RMSNorm(width, eps=1e-6, elementwise_affine=False)
    plain = torch.nn.Sequential(norm)
    scale = LogScale(heads, device="cuda")
    scale.head_scale.uniform_(-1, 1, generator=gen)
    shape = (3, 17, heads, width)
    x = torch.randn(shape, device="cuda", dtype=dtype, generator=gen)
    with torch.autocast("cuda", dtype=dtype):
        # The two large lengths exercise FP16 and BF16 log rounding boundaries.
        for length in (0, 1, 37, 65537, 385880, 1695943):
            actual = _project_heads(x, plain, scaling=scale, length=length)
            expected = scale(plain(x), key_len=length)
            assert torch.equal(actual, expected)
        assert _project_heads(x, plain, scaling=scale, length=torch.tensor(37)) is None
        assert _project_heads(x, plain, packed=True) is None
        with scale.register_forward_hook(lambda *args: None):
            assert _project_heads(x, plain, scaling=scale, length=37) is None
        rotary = _RoPERMSNorm(RotaryEmbedding(width, device="cuda"), norm)
        for transform in (plain, rotary):
            for record in (True, False):
                packed = torch.stack((x, -x), dim=-3)
                k, v = packed.unbind(-3)
                expected = transform(k)
                actual = _project_heads(k, transform, packed=True, record=record)
                assert torch.equal(actual, expected)
                assert torch.equal(v, -x)
                assert (actual.data_ptr() == k.data_ptr()) == (not record)
                if record:
                    assert actual.is_contiguous() and torch.equal(k, x)


@pytest.mark.parametrize("cls, version, expected", [
    (lattice.LatticeClassifier, "auto", "1.1"),
    (lattice.LatticeClassifier, "1.0", "1.0"),
    (lattice.LatticeRegressor, "auto", "1.1"),
    (lattice.LatticeRegressor, "1.0", "1.0"),
    (lattice.LatticeRegressor, "1.1", "1.1"),
])
def test_download_selection(monkeypatch, cls, version, expected):
    def capture(filename, size, release):
        assert size == "tiny" and release == expected
        raise FileNotFoundError("offline probe")

    monkeypatch.setattr("lattice._sklearn.base._download_checkpoint", capture)
    with pytest.raises(FileNotFoundError, match="offline probe"):
        cls(model_size="tiny", model_version=version)._load_model()


@pytest.mark.parametrize("cls", [LatticeClassifier, LatticeRegressor])
def test_small_requires_eight(cls, monkeypatch):
    monkeypatch.setattr(cls, "_load_model", lambda self: None)
    model = cls(device="cpu").fit(table(), np.arange(8) % 2)
    assert model.n_estimators_ == model.support_[0].shape[0] == 8
    with pytest.raises(ValueError, match="n_estimators"):
        clone(model).set_params(n_estimators=4).fit(table(), np.arange(8) % 2)


@pytest.mark.parametrize("members", [4, 8])
@pytest.mark.parametrize("kv", [False, True])
def test_regression_distribution(tmp_path, monkeypatch, members, kv):
    from lattice._v11.model import Network
    from lattice.prediction.conformal import ConformalRegressor
    from lattice.prediction.distributions import predict_distribution

    path = tmp_path / "reg.ckpt"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(11)
        net = Network(classification=False, size="tiny", device=torch.device("cpu"))
    torch.save(net.state_dict(), path)
    x = table()
    y = 100 + np.arange(len(x)) * 7
    reg = lattice.LatticeRegressor(
        model_version="1.1", model_path=path, n_estimators=members, device="cpu", kv_cache=kv
    ).fit(x, y)
    query = x.iloc[:5]
    levels = [0.95, 0.05, 0.5, 0.05]
    keys = ["mean", "variance", "median", "quantiles", "raw_quantiles"]
    if kv:
        monkeypatch.setattr(batching, "query_chunk", lambda *args, **kwargs: 2)
    # Independent reduction catches sign inversions, quantile crossing and incorrect trimming.
    chunks = []
    hook = reg.model_.register_forward_hook(lambda mod, args, out: chunks.append(out.numpy().copy()))
    outputs = reg.predict(query, keys, levels)
    hook.remove()
    raw = np.concatenate(chunks, axis=1 if kv else 0)
    signed = raw * reg._v11.ensemble_.labels.numpy()[:, None, None]
    expected = np.sort(signed * y.std() + y.mean(), axis=-1)
    if members == 8:
        expected = np.sort(expected, axis=0)[1:-1]
    np.testing.assert_allclose(outputs["raw_quantiles"], expected.mean(0), rtol=1e-6, atol=1e-5)
    assert list(outputs) == keys
    grid = outputs["raw_quantiles"]
    assert grid.shape == (5, 999) and np.isfinite(grid).all()
    assert (np.diff(grid, axis=1) >= 0).all()
    np.testing.assert_allclose(outputs["mean"], grid.mean(1), rtol=1e-6)
    np.testing.assert_allclose(outputs["variance"], grid.var(1, ddof=1), rtol=1e-5)
    np.testing.assert_allclose(outputs["median"], grid[:, 499], atol=1e-4)
    np.testing.assert_allclose(outputs["quantiles"], grid[:, [949, 49, 499, 49]], atol=1e-4)
    np.testing.assert_array_equal(reg.predict(query), outputs["mean"])
    np.testing.assert_array_equal(reg.predict(query, ["quantiles"], levels), outputs["quantiles"])
    np.testing.assert_allclose(predict_distribution(reg, query).quantile(levels), outputs["quantiles"])
    bounds = ConformalRegressor(reg, coverage=0.8).calibrate(x, y).predict_interval(query)
    assert bounds.shape == (5, 2) and (bounds[:, 0] <= bounds[:, 1]).all()
    with pytest.raises(ValueError, match="output_type"):
        reg.predict(query, "unknown")
