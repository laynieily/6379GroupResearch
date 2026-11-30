import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from softmax_temp.data.corruptions import (
    CORRUPTIONS,
    Cifar10CDataset,
    CorruptedDataset,
    apply_corruption,
)

X = torch.rand(3, 32, 32)


@pytest.mark.parametrize("name", list(CORRUPTIONS))
def test_corruption_shape_range_and_severity_ordering(name):
    gen = lambda: torch.Generator().manual_seed(0)
    diffs = []
    for sev in range(1, 6):
        out = apply_corruption(X, name, sev, gen())
        assert out.shape == X.shape
        assert out.min() >= 0.0 and out.max() <= 1.0
        diffs.append((out - X).abs().mean().item())
    assert diffs[-1] > diffs[0]  # severity 5 changes the image more than severity 1


def test_bad_arguments():
    with pytest.raises(ValueError):
        apply_corruption(X, "nope", 1)
    with pytest.raises(ValueError):
        apply_corruption(X, "contrast", 6)


def test_corrupted_dataset_is_deterministic_and_normalised():
    base = TensorDataset(torch.rand(4, 3, 32, 32), torch.arange(4))
    ds = CorruptedDataset(base, "gaussian_noise", 3, normalize=lambda x: x * 2)
    a, b = ds[2], ds[2]
    assert torch.equal(a[0], b[0]) and a[1] == 2  # same noise every access -> identical shifted set
    plain = CorruptedDataset(base, "gaussian_noise", 3)[2][0]
    assert torch.allclose(a[0], plain * 2)
    assert len(ds) == 4


def test_official_cifar10c_layout(tmp_path):
    imgs = np.random.randint(0, 255, (50000, 32, 32, 3), dtype=np.uint8)
    np.save(tmp_path / "contrast.npy", imgs)
    np.save(tmp_path / "labels.npy", np.arange(50000) % 10)
    ds = Cifar10CDataset(tmp_path, "contrast", 3)
    assert len(ds) == 10000
    x, y = ds[0]
    assert x.shape == (3, 32, 32) and 0 <= x.min() and x.max() <= 1
    assert y == int(np.arange(50000)[20000] % 10)  # severity 3 = rows 20000..29999
