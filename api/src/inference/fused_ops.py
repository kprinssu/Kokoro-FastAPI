"""Fused AdaIN + Snake for Kokoro's vocoder residual blocks.

The vocoder runs each AdaIN affine and Snake activation as five or so
elementwise kernels over activations up to 128 x ~90k samples, and autocast
promotes them to fp32 because the Snake alpha is an fp32 parameter. On a
CMP 90HX that is ~40% of a late residual block. One jiterator kernel reads
the normalized input once and writes the conv input once.
"""

import types
from typing import Callable, Optional

import torch
from kokoro.istftnet import AdaINResBlock1
from loguru import logger

_ADAIN_SNAKE = """
template <typename T> T adain_snake(T n, T gamma, T beta, T alpha) {
    float y = (1.0f + static_cast<float>(gamma)) * static_cast<float>(n)
        + static_cast<float>(beta);
    float a = static_cast<float>(alpha);
    float s = sinf(a * y);
    return static_cast<T>(y + s * s / a);
}
"""


def adain_snake_reference(n, gamma, beta, alpha):
    y = (1 + gamma) * n + beta
    return y + (1 / alpha) * (torch.sin(alpha * y) ** 2)


def _adain_snake(adain, x, s, alpha, kernel):
    h = adain.fc(s)
    gamma, beta = torch.chunk(h.view(h.size(0), h.size(1), 1), chunks=2, dim=1)
    n = adain.norm(x)
    # under autocast the next conv casts to the autocast dtype anyway
    dtype = (
        torch.get_autocast_dtype(n.device.type)
        if torch.is_autocast_enabled(n.device.type)
        else n.dtype
    )
    return kernel(n.to(dtype), gamma.to(dtype), beta.to(dtype), alpha.to(dtype))


def _fused_forward(self, x, s):
    for c1, c2, n1, n2, a1, a2 in zip(
        self.convs1, self.convs2, self.adain1, self.adain2, self.alpha1, self.alpha2
    ):
        xt = c1(_adain_snake(n1, x, s, a1, self._adain_snake_kernel))
        xt = c2(_adain_snake(n2, xt, s, a2, self._adain_snake_kernel))
        # The caller reuses x across parallel blocks. Only reuse the conv output.
        x = xt.add_(x) if xt.dtype == x.dtype else xt + x
    return x


def fuse_resblocks(model: torch.nn.Module, kernel: Callable) -> int:
    """Swap every AdaINResBlock1 forward for the fused one. Returns blocks patched."""
    blocks = [m for m in model.modules() if isinstance(m, AdaINResBlock1)]
    for block in blocks:
        block._adain_snake_kernel = kernel
        block.forward = types.MethodType(_fused_forward, block)
    return len(blocks)


def cuda_adain_snake() -> Optional[Callable]:
    """Compile the fused kernel, or None where jiterator can't run it."""
    if not torch.cuda.is_available() or torch.version.hip:
        return None
    try:
        kernel = torch.cuda.jiterator._create_jit_fn(_ADAIN_SNAKE)
        probe = [torch.full((1, 2, 4), 0.5, device="cuda") for _ in range(4)]
        expected = adain_snake_reference(*probe)
        if not torch.allclose(kernel(*probe), expected, atol=1e-5):
            raise RuntimeError("fused kernel disagrees with reference")
        return kernel
    except Exception as e:
        logger.warning(f"Fused vocoder kernel unavailable, using stock ops: {e}")
        return None
