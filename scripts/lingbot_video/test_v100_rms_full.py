"""SM70 parity and isolated timing of the full RMS modulation epilogue."""

from types import SimpleNamespace

import torch

from lightx2v.models.networks.lingbot_video.infer.v100_rms_modulation import NativeRMSModulation


def elapsed_ms(fn, args):
    for _ in range(3):
        fn(*args)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(20):
        fn(*args)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 20


def main():
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("Run on target SM70 GPU")
    torch.manual_seed(20261226)
    control = NativeRMSModulation(fused_square=True, fused_variance=True)
    native = NativeRMSModulation(fused_square=True, fused_variance=True, full_modulation=True)
    for tokens in (16, 17, 20896):
        x = torch.randn((tokens, 2048), device="cuda", dtype=torch.float16)
        x[:, ::3] *= 0.003
        x[:, 1::7] *= 100
        x[0].zero_()
        x[1].fill_(2**-24)
        weight = torch.randn(2048, device="cuda", dtype=torch.float32)
        norm = SimpleNamespace(_get_actual_weight=lambda: weight, eps=1e-6)
        scale = torch.randn((1, 2048), device="cuda", dtype=torch.float32) + 1
        shift = torch.randn_like(scale)
        gate = torch.randn_like(scale).tanh()
        hidden = torch.randn_like(x)
        for name, args in (("affine", (norm, x, scale, shift)), ("residual", (norm, x, gate, hidden))):
            ref = getattr(control, name)(*args)
            got = getattr(native, name)(*args)
            if not torch.equal(ref.view(torch.int16), got.view(torch.int16)):
                raise RuntimeError(f"Full RMS {name} bit mismatch: tokens={tokens}")
            print(f"Exact full RMS {name}: tokens={tokens}", flush=True)
            if tokens == 20896:
                control_ms = elapsed_ms(getattr(control, name), args)
                native_ms = elapsed_ms(getattr(native, name), args)
                print(f"{name}: Phase 36={control_ms:.4f} ms; full={native_ms:.4f} ms", flush=True)
    if native.full_calls != 52 or native.variance.calls or native.square_calls:
        raise RuntimeError("Unexpected full RMS coverage")


if __name__ == "__main__":
    main()
