"""Verify single-launch Q/K against the accepted Phase 36 and Torch."""

from types import SimpleNamespace

import torch

from lightx2v.common.ops.norm.rms_norm_weight import RMSWeightFP32
from lightx2v.common.ops.rope.torch_rope import TorchComplexRope
from lightx2v.models.networks.lingbot_video.infer.v100_qk_norm import NativeQKNorm


def main():
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("Run on target SM70 GPU")
    torch.manual_seed(20261226)
    native = NativeQKNorm(rope_mode=4, fused_variance=True, full_rope=True)
    control = NativeQKNorm(rope_mode=4, fused_variance=True)
    rope = TorchComplexRope()
    for tokens in (1, 17, 20896):
        q = torch.randn((tokens, 16, 128), device="cuda", dtype=torch.float16)
        k = torch.randn_like(q) * 3
        q[0, 0].zero_()
        k[0, 0] = torch.linspace(-1e-4, 1e-4, 128, device="cuda").half()
        q[..., ::3] *= 0.003
        k[..., 1::7] *= 100
        weights = [torch.randn(128, device="cuda", dtype=torch.float32) for _ in range(2)]
        norms = [SimpleNamespace(_get_actual_weight=lambda w=w: w, eps=1e-6) for w in weights]
        attn = SimpleNamespace(norm_q=norms[0], norm_k=norms[1])
        angles = torch.randn((tokens, 64), device="cuda", dtype=torch.float32)
        angles[0, 0] = 0
        freqs = torch.polar(torch.ones_like(angles), angles)
        expected = rope.apply(RMSWeightFP32.apply(norms[0], q), RMSWeightFP32.apply(norms[1], k), freqs)
        baseline = control.apply(attn, q, k, freqs)
        actual = native.apply(attn, q, k, freqs)
        for candidate, reference, previous in zip(actual, expected, baseline):
            if not torch.equal(candidate.view(torch.int16), reference.view(torch.int16)) or not torch.equal(candidate.view(torch.int16), previous.view(torch.int16)):
                raise RuntimeError(f"Full Q/K RoPE bit mismatch: tokens={tokens}")
        print(f"Exact full Q/K RoPE parity: tokens={tokens}", flush=True)
    if native.calls != 6 or native.rope_calls != 6 or native.full_calls != 3 or native.variance.calls:
        raise RuntimeError("Unexpected full Q/K launch coverage")


if __name__ == "__main__":
    main()
