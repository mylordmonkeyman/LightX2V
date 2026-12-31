"""Exhaustive finite-half gate parity and representative expert activation timings."""

import torch
import torch.nn.functional as F

from lightx2v.models.networks.lingbot_video.infer.v100_moe_activation import NativeMoEActivation


def reference(projected, gate):
    return projected * F.silu(gate)


def parity(native, projected, gate):
    expected = reference(projected, gate)
    actual = projected.clone()
    assert native(actual, gate) is actual
    mismatch = actual.view(torch.int16) != expected.view(torch.int16)
    if mismatch.any().item():
        index = mismatch.flatten().nonzero()[0].item()
        raise RuntimeError(
            f"SwiGLU bit mismatch at {index}: projected={projected.flatten()[index].item()}, gate={gate.flatten()[index].item()}, "
            f"expected={expected.flatten()[index].item()}, actual={actual.flatten()[index].item()}"
        )


def elapsed_ms(fn, original, gate):
    projected = original.clone()
    for _ in range(5):
        projected.copy_(original)
        fn(projected, gate)
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(40)]
    for start, end in events:
        projected.copy_(original)
        start.record()
        fn(projected, gate)
        end.record()
    events[-1][1].synchronize()
    return sum(start.elapsed_time(end) for start, end in events) / len(events)


def main():
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("Run on target SM70 GPU")
    torch.manual_seed(20261231)
    native = NativeMoEActivation()
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.float16)
    finite = bits[torch.isfinite(bits)]
    for value in (0.0, -0.0, 2**-24, -(2**-24), 0.003, -0.003, 0.5, -1.0, 17.0, -64.0, 65504.0, -65504.0):
        parity(native, torch.full_like(finite, value), finite)
    parity(native, torch.randn_like(finite), finite)
    print(f"Exact for all {finite.numel()} finite FP16 gate patterns across 13 projected inputs", flush=True)
    for rows, width in ((1, 768), (17, 768), (512, 768), (1306, 768), (2600, 768), (1306, 2048)):
        projected = torch.randn((rows, width), device="cuda", dtype=torch.float16)
        gate = torch.randn_like(projected)
        parity(native, projected, gate)
        # Refresh in-place input outside the timed region each time.
        ref_ms = elapsed_ms(reference, projected, gate)
        native_ms = elapsed_ms(native, projected, gate)
        print(f"Exact SwiGLU {rows}x{width}: torch={ref_ms:.4f} ms native={native_ms:.4f} ms", flush=True)


if __name__ == "__main__":
    main()
