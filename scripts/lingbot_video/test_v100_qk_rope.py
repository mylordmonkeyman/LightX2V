"""Select a bit-exact complex arithmetic contraction mode on the target GPU.

Print only the selected integer to stdout for the benchmark CLI.
"""

import sys
from types import SimpleNamespace

import torch

from lightx2v.common.ops.norm.rms_norm_weight import RMSWeightFP32
from lightx2v.common.ops.rope.torch_rope import TorchComplexRope
from lightx2v.models.networks.lingbot_video.infer.v100_qk_norm import NativeQKNorm


def main():
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("Run on target SM70 GPU")
    torch.manual_seed(20261226)
    candidates = {mode: NativeQKNorm(rope_mode=mode) for mode in range(9)}
    rope = TorchComplexRope()
    for tokens in (1, 17, 20896):
        x = torch.randn((tokens, 16, 128), device="cuda", dtype=torch.float16)
        x[0, 0, :] = 0
        x[0, 1, :] = torch.linspace(-1e-4, 1e-4, 128, device="cuda").half()
        weights = torch.randn(128, device="cuda", dtype=torch.float32)
        norm = SimpleNamespace(_get_actual_weight=lambda: weights, eps=1e-6)
        angles = torch.randn((tokens, 64), device="cuda", dtype=torch.float32)
        angles[0, :4] = torch.tensor([0, 1.5707963, -1.5707963, 3.1415927], device="cuda")
        freqs = torch.polar(torch.ones_like(angles), angles)
        expected = rope.apply_single(RMSWeightFP32.apply(norm, x), freqs)
        for mode, candidate in list(candidates.items()):
            actual = candidate.apply_single(norm, x, freqs)
            # Signed zeros are immaterial to the video hash but this test
            # deliberately requires the exact reference half bit pattern.
            if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
                del candidates[mode]
        print(f"tokens={tokens}: exact modes={list(candidates)}", file=sys.stderr, flush=True)
        if not candidates:
            raise RuntimeError("No bit-exact RoPE contraction mode; do not benchmark")
    mode = min(candidates)
    if candidates[mode].rope_calls != 3:
        raise RuntimeError("Unexpected native RoPE test coverage")
    print(mode)


if __name__ == "__main__":
    main()
