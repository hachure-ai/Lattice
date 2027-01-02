"""Tests for the TabBioMed regression path."""

import pytest
import torch

from lattice._v11 import row_embedding, staged
from lattice._v11.model import Network


def test_staging_threshold():
    assert staged.needs_staging(131970, 841, 4, 128)
    assert staged.needs_staging(112176, 841, 4, 128)
    assert not staged.needs_staging(51738, 1000, 4, 128)
    assert not staged.needs_staging(65536, 1020, 4, 128)
    assert staged.needs_staging(65537, 1020, 4, 128)


@pytest.mark.parametrize("size", ["small", "tiny"])
@torch.inference_mode()
def test_staged_rows_match_dense(monkeypatch, size):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires CUDA BF16")
    device = torch.device("cuda:0")
    torch.manual_seed(42)
    layer = Network(classification=False, size=size, device=device).eval().row_embedding
    x = torch.randn(1, 333, 61, device=device)
    x[:, ::13, ::3] = torch.nan
    y = torch.randn(1, 290, device=device)
    mask = torch.zeros(1, 61, dtype=torch.bool, device=device)
    # Exercise a boundary inside the training set and a partial final stripe.
    total = torch.cuda.get_device_properties(device).total_memory
    monkeypatch.setenv("SDM_CHUNK_MEMORY_FRACTION", str((2**20) / total))
    monkeypatch.setattr(staged, "_RESIDENT_BYTES", 2**21)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        expected = layer(x, y, mask)
        monkeypatch.setattr(row_embedding, "needs_staging", lambda *args: True)
        actual = layer(x, y, mask)
    assert torch.isfinite(actual).all()
    assert torch.equal(actual, expected)
