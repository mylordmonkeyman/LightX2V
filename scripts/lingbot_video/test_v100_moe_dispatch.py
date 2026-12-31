"""SM70 sorted-route dispatch: parity, including tied keys, and latency."""

import torch

from lightx2v.models.networks.lingbot_video.infer.v100_moe_dispatch import NativeMoEDispatch


def reference(tokens, ids):
    flat = ids.reshape(-1).to(torch.int64)
    counts = torch.zeros(128, dtype=torch.int64, device=tokens.device)
    counts.scatter_add_(0, flat, torch.ones_like(flat))
    order = torch.argsort(flat)
    token_indices = torch.div(order, 8, rounding_mode="floor")
    return tokens.index_select(0, token_indices), order, None, counts


def verify(native, tokens, ids):
    expected = reference(tokens, ids)
    actual = native(tokens, ids)
    for name, ref, got in zip(("gathered FP16 bits", "route order", "expert IDs", "counts"), expected, actual):
        if ref is None:
            assert got is None
        elif not torch.equal(ref.view(torch.int16) if ref.dtype == torch.float16 else ref, got.view(torch.int16) if got.dtype == torch.float16 else got):
            raise RuntimeError(f"Native dispatch mismatch: {name}")
    if actual[3].sum().item() != ids.numel():
        raise RuntimeError("Invalid route count")
    return int((actual[3] > 0).sum().item())


def elapsed_ms(fn, tokens, ids):
    for _ in range(3):
        fn(tokens, ids)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(20):
        fn(tokens, ids)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 20


def main():
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("Run on target SM70 GPU")
    torch.manual_seed(20261231)
    native = NativeMoEDispatch()
    for n in (1, 17, 257, 20896):
        # All possible FP16 storage bits, including nonfinite, are copied as bytes.
        tokens = torch.randint(-32768, 32768, (n, 2048), device="cuda", dtype=torch.int32).to(torch.int16).view(torch.float16)
        cases = {
            "uniform": torch.randint(0, 128, (n, 8), device="cuda", dtype=torch.int32),
            "skewed": torch.randint(64, 72, (n, 8), device="cuda", dtype=torch.int32),
            "single": torch.full((n, 8), 127, device="cuda", dtype=torch.int32),
        }
        if n == 20896:
            cases["distinct"] = torch.rand((n, 128), device="cuda").topk(8, sorted=False).indices.to(torch.int32)
        for name, ids in cases.items():
            active = verify(native, tokens, ids)
            print(f"Exact dispatch {n} tokens {name}: active experts={active}", flush=True)
            if n == 20896:
                ref_ms = elapsed_ms(reference, tokens, ids)
                native_ms = elapsed_ms(native, tokens, ids)
                print(f"Dispatch {name}: torch={ref_ms:.4f} ms native={native_ms:.4f} ms", flush=True)


if __name__ == "__main__":
    main()
