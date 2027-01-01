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
