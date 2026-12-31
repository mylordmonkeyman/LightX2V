"""Verify exact native Q/K normalization and Torch RoPE parity on SM70."""

from types import SimpleNamespace

import torch

from lightx2v.common.ops.norm.rms_norm_weight import RMSWeightFP32
from lightx2v.common.ops.rope.torch_rope import TorchComplexRope
from lightx2v.models.networks.lingbot_video.infer.v100_qk_norm import NativeQKNorm


def main():
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("Run on target SM70 GPU")
    torch.manual_seed(20261226)
    native = NativeQKNorm()
    rope = TorchComplexRope()
    for tokens in (1, 17, 20896):
        q = torch.randn((tokens, 16, 128), device="cuda", dtype=torch.float16)
        k = torch.randn_like(q) * 3
        q[0, 0, :] = 0
        k[0, 0, :] = torch.linspace(-1e-4, 1e-4, 128, device="cuda").half()
        weights = [torch.randn(128, device="cuda", dtype=torch.float32) for _ in range(2)]
        norms = [SimpleNamespace(_get_actual_weight=lambda w=w: w, eps=1e-6) for w in weights]
        attn = SimpleNamespace(norm_q=norms[0], norm_k=norms[1])
        angles = torch.randn((tokens, 64), device="cuda", dtype=torch.float32)
        freqs = torch.polar(torch.ones_like(angles), angles)
        normalized = [RMSWeightFP32.apply(norm, x) for norm, x in zip(norms, (q, k))]
        for norm, x, ref in zip(norms, (q, k), normalized):
            got = native.normalized_float(norm, x)
            if not torch.equal(got.view(torch.int32), ref.float().view(torch.int32)):
                raise RuntimeError(f"Q/K normalization float bit mismatch, tokens={tokens}")
        expected = rope.apply(*normalized, freqs)
        actual = native.apply(attn, q, k, freqs)
        for ref, got in zip(expected, actual):
            if not torch.equal(ref.view(torch.int16), got.view(torch.int16)):
                raise RuntimeError(f"Q/K RoPE half bit mismatch, tokens={tokens}")
        print(f"Exact Q/K norm and RoPE parity: tokens={tokens}", flush=True)
    if native.calls != 12:
        raise RuntimeError("Unexpected Q/K native call count")


if __name__ == "__main__":
    main()
