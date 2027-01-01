"""Causal mixed-precision decoder Conv3d padding/layout helpers."""


def causal_forward(conv, x, cache_x, implicit_spatial):
    """Keep the original causal history; test padding/layout at the Conv3d boundary."""
    import torch
    import torch.nn.functional as F

    padding = list(conv._padding)
    if cache_x is not None and padding[4] > 0:
        x = torch.cat([cache_x.to(x.device), x], dim=2)
        padding[4] -= cache_x.shape[2]
    spatial = (0, 0, 0)
    if implicit_spatial:
        if padding[0] != padding[1] or padding[2] != padding[3]:
            raise RuntimeError("Expected symmetric spatial padding")
        spatial = (0, padding[2], padding[0])
        padding[:4] = [0] * 4
    if any(padding):
        x = F.pad(x, padding)
    x = x.contiguous(memory_format=torch.channels_last_3d)
    return F.conv3d(x, conv.weight, conv.bias, conv.stride, spatial, conv.dilation, conv.groups)


def pack_history(x, cache_x, history):
    """Assemble the same FP16 causal input directly in the final NDHWC storage."""
    import torch

    if history == 0:
        return x.to(dtype=torch.float16, memory_format=torch.channels_last_3d)
    used = min(history, cache_x.shape[2]) if cache_x is not None else 0
    missing = history - used
    n, c, t, h, w = x.shape
    packed = torch.empty((n, c, history + t, h, w), device=x.device, dtype=torch.float16, memory_format=torch.channels_last_3d)
    if missing:
        packed[:, :, :missing].zero_()
    if used:
        packed[:, :, missing:history].copy_(cache_x[:, :, -used:])
    packed[:, :, history:].copy_(x)
    return packed


def packed_forward(conv, x, cache_x=None):
    import torch.nn.functional as F

    pw, pw_right, ph, ph_right, history, right = conv._padding
    if pw != pw_right or ph != ph_right or history < 0 or right != 0:
        raise RuntimeError("Unsupported causal padding geometry")
    packed = pack_history(x, cache_x, history)
    # Same precision, implicit spatial padding, weights and returned FP32 as
    # the accepted Phase 56 path; only operand preparation changes.
    return F.conv3d(packed, conv.weight, conv.bias, conv.stride, (0, ph, pw), conv.dilation, conv.groups).float()
