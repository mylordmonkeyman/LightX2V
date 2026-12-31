"""Shared expert LUT parity with the real projection shapes."""

import torch
import torch.nn.functional as F

from lightx2v.models.networks.lingbot_video.infer.v100_moe_activation_lut import NativeMoELUTActivation


def elapsed_ms(fn, up, gate, down, iterations=20):
    for _ in range(3):
        fn(up.clone(), gate, down)
    inputs = [up.clone() for _ in range(iterations)]
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for value in inputs:
        fn(value, gate, down)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def main():
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("Run on target SM70 GPU")
    torch.manual_seed(20261231)
    native = NativeMoELUTActivation()
    up_weight = torch.randn((768, 2048), device="cuda", dtype=torch.float16) * 0.02
    gate_weight = torch.randn_like(up_weight) * 0.02
    down_weight = torch.randn((2048, 768), device="cuda", dtype=torch.float16) * 0.02
    for rows in (1, 17, 20896):
        hidden = torch.randn((rows, 2048), device="cuda", dtype=torch.float16)
        up = torch.mm(hidden, up_weight.t())
        gate = torch.mm(hidden, gate_weight.t())
        expected = F.silu(gate) * up
        actual = native(up.clone(), gate)
        if not torch.equal(expected.view(torch.int16), actual.view(torch.int16)):
            raise RuntimeError(f"Shared activation bit mismatch at {rows} tokens")
        ref_output = torch.mm(expected, down_weight.t())
        lut_output = torch.mm(actual, down_weight.t())
        if not torch.equal(ref_output.view(torch.int16), lut_output.view(torch.int16)):
            raise RuntimeError(f"Shared down projection bit mismatch at {rows} tokens")
        print(f"Exact shared activation and down projection: tokens={rows}", flush=True)
        if rows == 20896:
            # Timings include activation and unchanged downstream GEMM.
            ref_ms = elapsed_ms(lambda u, g, d: torch.mm(F.silu(g) * u, d.t()), up, gate, down_weight)
            lut_ms = elapsed_ms(lambda u, g, d: torch.mm(native(u, g), d.t()), up, gate, down_weight)
            print(f"Shared activation + down GEMM: torch={ref_ms:.4f} ms LUT={lut_ms:.4f} ms", flush=True)


if __name__ == "__main__":
    main()
