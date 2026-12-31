"""SM70 smoke test for fused FP16-to-FP32 square."""

from types import SimpleNamespace

import torch

from lightx2v.models.networks.lingbot_video.infer.v100_rms_modulation import NativeRMSModulation


def main():
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("Run on target SM70 GPU")
    torch.manual_seed(20261226)
    native = NativeRMSModulation(fused_square=True)
    control = NativeRMSModulation()
    # Exhaust all finite half bit patterns, including signed zero and subnormals.
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16)
    all_half = bits.view(torch.float16)
    all_half = torch.where(torch.isfinite(all_half), all_half, torch.zeros_like(all_half)).reshape(32, 2048)
    for tokens in (1, 17, 20896, 32):
        x = all_half if tokens == 32 else torch.randn((tokens, 2048), device="cuda", dtype=torch.float16)
        ref = control.squared_fp32(x)
        got = native.squared_fp32(x)
        if not torch.equal(ref.view(torch.int32), got.view(torch.int32)):
            raise RuntimeError(f"Square bit mismatch, tokens={tokens}")
        if not torch.equal(ref.mean(-1).view(torch.int32), got.mean(-1).view(torch.int32)):
            raise RuntimeError(f"Variance bit mismatch, tokens={tokens}")
        # Full epilogues also retain Phase 31 arithmetic for representative data.
        if tokens != 32:
            weight = torch.randn(2048, device="cuda", dtype=torch.float32)
            norm = SimpleNamespace(_get_actual_weight=lambda: weight, eps=1e-6)
            scale = torch.randn((1, 2048), device="cuda", dtype=torch.float32) + 1
            shift = torch.randn_like(scale)
            gate = torch.randn_like(scale).tanh()
            hidden = torch.randn_like(x)
            for mode, args in ((native.affine, (norm, x, scale, shift)), (native.residual, (norm, x, gate, hidden))):
                reference = getattr(control, mode.__name__)(*args)
                result = mode(*args)
                if not torch.equal(reference.view(torch.int16), result.view(torch.int16)):
                    raise RuntimeError(f"RMS epilogue bit mismatch, tokens={tokens}")
        print(f"Exact FP32 square and variance parity: tokens={tokens}", flush=True)
    if native.square_calls != 10 or native.calls != 6:
        raise RuntimeError("Unexpected native call count")


if __name__ == "__main__":
    main()
