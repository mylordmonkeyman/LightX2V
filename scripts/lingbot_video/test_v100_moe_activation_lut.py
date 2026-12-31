"""Exhaustive finite-half LUT parity and matched isolated activation timings."""

import torch
import torch.nn.functional as F

from lightx2v.models.networks.lingbot_video.infer.v100_moe_activation import NativeMoEActivation
from lightx2v.models.networks.lingbot_video.infer.v100_moe_activation_lut import NativeMoELUTActivation


def reference(projected, gate):
    return projected * F.silu(gate)


def check(native, projected, gate):
    expected = reference(projected, gate)
    actual = projected.clone()
    assert native(actual, gate) is actual
    if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
        mismatch = (actual.view(torch.int16) != expected.view(torch.int16)).flatten().nonzero()[0].item()
        raise RuntimeError(
            f"LUT activation mismatch at {mismatch}: input={projected.flatten()[mismatch].item()}, gate={gate.flatten()[mismatch].item()}, "
            f"reference={expected.flatten()[mismatch].item()}, native={actual.flatten()[mismatch].item()}"
        )


def elapsed_ms(fn, original, gate, iterations=40):
    for _ in range(5):
        fn(original.clone(), gate)
    # Unique input for each in-place call; no clone or reset inside measurement.
    inputs = [original.clone() for _ in range(iterations)]
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for projected in inputs:
        fn(projected, gate)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def main():
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("Run on SM70 target")
    torch.manual_seed(20261231)
    native = NativeMoELUTActivation()
    scalar = NativeMoEActivation()
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.float16)
    finite = bits[torch.isfinite(bits)]
    for value in (0.0, -0.0, 2**-24, -(2**-24), 0.003, -0.003, 0.5, -1.0, 17.0, -64.0, 65504.0, -65504.0):
        check(native, torch.full_like(finite, value), finite)
    check(native, torch.randn_like(finite), finite)
    print(f"Exact LUT for all {finite.numel()} finite FP16 gates across 13 projected inputs", flush=True)
    for rows, width in ((1, 1), (1, 17), (17, 768), (512, 768), (1306, 768), (2600, 768), (4344, 768), (20896, 768)):
        projected = torch.randn((rows, width), device="cuda", dtype=torch.float16)
        gate = torch.randn_like(projected)
        check(native, projected, gate)
        iterations = 10 if rows == 20896 else 40
        print(
            f"Exact LUT {rows}x{width}: torch={elapsed_ms(reference, projected, gate, iterations):.4f} ms "
            f"scalar={elapsed_ms(scalar, projected, gate, iterations):.4f} ms LUT={elapsed_ms(native, projected, gate, iterations):.4f} ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
