"""Fused AdaIN + Snake vocoder blocks."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch
from kokoro.istftnet import AdaINResBlock1

from api.src.core.config import settings
from api.src.inference import fused_ops
from api.src.inference.kokoro_v1 import KokoroV1


def _block():
    torch.manual_seed(0)
    block = AdaINResBlock1(8, kernel_size=3, dilation=(1, 3, 5), style_dim=16).eval()
    with torch.no_grad():
        for alpha in [*block.alpha1, *block.alpha2]:
            alpha.uniform_(0.3, 2.0)
    return block


def test_fused_forward_matches_stock_block():
    """With the reference math in place of the kernel, the rewired block is unchanged."""
    block = _block()
    x, s = torch.randn(1, 8, 64), torch.randn(1, 16)
    with torch.no_grad():
        original = x.clone()
        stock = block(x, s)
        parent = torch.nn.Sequential(block)
        assert fused_ops.fuse_resblocks(parent, fused_ops.adain_snake_reference) == 1
        fused = block(x, s)
    torch.testing.assert_close(fused, stock)
    torch.testing.assert_close(x, original)


def test_no_kernel_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert fused_ops.cuda_adain_snake() is None


def test_no_kernel_on_rocm(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "6.2")
    assert fused_ops.cuda_adain_snake() is None


@pytest.mark.parametrize("enabled", [True, False])
async def test_load_model_fuses_on_cuda_when_enabled(monkeypatch, enabled):
    monkeypatch.setattr(settings, "device_type", "cuda")
    monkeypatch.setattr(settings, "fuse_vocoder_kernels", enabled)
    backend = KokoroV1()
    loaded = MagicMock()
    kernel = object()

    with (
        patch(
            "api.src.inference.kokoro_v1.paths.get_model_path",
            AsyncMock(return_value="/models/kokoro.pth"),
        ),
        patch(
            "api.src.inference.kokoro_v1.aiofiles.os.path.exists",
            AsyncMock(return_value=True),
        ),
        patch("api.src.inference.kokoro_v1.KModel") as kmodel,
        patch("api.src.inference.kokoro_v1._configure_rocm_backend"),
        patch(
            "api.src.inference.kokoro_v1.cuda_adain_snake", return_value=kernel
        ) as compile_kernel,
        patch("api.src.inference.kokoro_v1.fuse_resblocks", return_value=8) as fuse,
    ):
        kmodel.return_value.eval.return_value.cuda.return_value = loaded
        await backend.load_model("kokoro.pth")

    if enabled:
        fuse.assert_called_once_with(loaded, kernel)
    else:
        compile_kernel.assert_not_called()
        fuse.assert_not_called()
