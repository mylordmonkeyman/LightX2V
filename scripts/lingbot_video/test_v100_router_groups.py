"""Test SM70 router group scores and exact unsorted top-k parity."""

import torch

from lightx2v.models.networks.lingbot_video.infer.v100_router_groups import NativeRouterGroups


def reference_scores(scores, bias):
    corrected = scores + bias.unsqueeze(0)
    groups = corrected.view(-1, 4, 32).topk(2, dim=-1)[0].sum(dim=-1)
    return corrected, groups


def reference(scores, bias):
    corrected, groups = reference_scores(scores, bias)
    selected = torch.topk(groups, k=2, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(groups)
    group_mask.scatter_(1, selected, 1)
    mask = group_mask.unsqueeze(-1).expand(-1, 4, 32).reshape(-1, 128)
    masked = corrected.masked_fill(~mask.bool(), float("-inf"))
    return torch.topk(masked, k=8, dim=-1, sorted=False)[1]


def check(native, scores, bias):
    ref = reference_scores(scores, bias)
    got = native.group_scores(scores, bias)
    for name, expected, actual in zip(("corrected", "group sums"), ref, got):
        if not torch.equal(expected.view(torch.int32), actual.view(torch.int32)):
            raise RuntimeError(f"Native router {name} bit mismatch")
    expected, actual = reference(scores, bias), native(scores, bias)
    if not torch.equal(expected, actual):
        raise RuntimeError("Native router unsorted top-k mismatch")


def elapsed_ms(fn, scores, bias):
    for _ in range(5):
        fn(scores, bias)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(30):
        fn(scores, bias)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 30


def main():
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("Run on SM70 target")
    torch.manual_seed(20261231)
    native = NativeRouterGroups()
    for tokens in (1, 17, 257, 20896):
        scores = torch.randn((tokens, 128), device="cuda").sigmoid()
        bias = torch.randn(128, device="cuda") * 0.2
        zero_bias = torch.zeros_like(bias)
        for name, x, b in (
            ("random-fp32", scores, bias),
            ("random-fp16-bias", scores, bias.half()),
            ("all-tied", torch.full_like(scores, 0.5), zero_bias),
            ("all-zero", torch.zeros_like(scores), zero_bias),
            ("ties-and-extremes", (scores * 4).round() / 4, (bias * 4).round() / 4),
            ("negative-corrections", scores, -torch.ones_like(bias) * 10),
        ):
            check(native, x, b)
            print(f"Exact router groups {tokens} tokens {name}", flush=True)
            if tokens == 20896 and name in ("random-fp32", "random-fp16-bias"):
                print(f"Router {name}: torch={elapsed_ms(reference, x, b):.4f} ms native={elapsed_ms(native, x, b):.4f} ms", flush=True)


if __name__ == "__main__":
    main()
