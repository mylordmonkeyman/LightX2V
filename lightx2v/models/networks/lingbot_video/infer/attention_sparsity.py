"""Read-only sampled attention characterization. No production output is replaced."""

import json
import math
from pathlib import Path

BLOCKS = (0, 23, 47)
TILE = 128
ROWS = 16
TARGETS = (0.95, 0.99, 0.999, 0.9999)
FRACTIONS = (0.10, 0.25, 0.50)


def query_samples(n_video, tokens, tile=TILE, rows=ROWS):
    """Three separated video tiles and one text tile; sample within each."""
    if not 0 < n_video < tokens or tile <= 0 or rows <= 0:
        raise ValueError("Unexpected video/text geometry")
    result = []
    for region, lo, hi, index in [
        ("video", 0, n_video, n_video // 6),
        ("video", 0, n_video, n_video // 2),
        ("video", 0, n_video, 5 * n_video // 6),
        ("text", n_video, tokens, (n_video + tokens) // 2),
    ]:
        start = index // tile * tile
        a, b = max(start, lo), min(start + tile, hi)
        count = min(rows, b - a)
        indices = [a + (2 * i + 1) * (b - a) // (2 * count) for i in range(count)]
        result.append((region, start, indices))
    return result


def relative_l2(a, b):
    return ((a - b).square().sum() / b.square().sum().clamp_min(1e-20)).sqrt()


def summarize_selection(prob, values, dense, tile_mask, tile):
    """Renormalize exact sampled probabilities over selected whole key tiles."""
    key_mask = tile_mask.repeat_interleave(tile)[: prob.shape[1]]
    selected = prob * key_mask
    retained = selected.sum(dim=1)
    # If selected probability underflows FP32, the approximation cannot be
    # evaluated from the full softmax. Mark it explicitly instead of inventing
    # a numerical error or returning a deceptively zero output.
    if bool((retained <= 0).any()):
        error = None
    else:
        output = (selected / retained[:, None]) @ values
        error = float(relative_l2(output, dense))
    return {
        "tile_fraction": float(tile_mask.float().mean()),
        "key_fraction": float(key_mask.float().mean()),
        "mean_mass": float(retained.mean()),
        "min_mass": float(retained.min()),
        "relative_l2": error,
    }


def sample_head(q, k, v, reference, n_video, grid, samples, tile=TILE):
    """One head, FP32 math for sampled query rows; all real keys and values."""
    import torch
    import torch.nn.functional as F

    q, k, v = (x.float() for x in (q, k, v))
    tokens, dim = k.shape
    ntiles = math.ceil(tokens / tile)
    pad = ntiles * tile - tokens
    key_ids = torch.arange(tokens, device=k.device)
    key_tiles = torch.arange(ntiles, device=k.device)
    key_counts = (tokens - key_tiles * tile).clamp(max=tile)
    key_pool = F.pad(k, (0, 0, 0, pad)).reshape(ntiles, tile, dim).sum(dim=1) / key_counts[:, None]
    text_tiles = (key_tiles + 1) * tile > n_video
    plane = grid[1] * grid[2]
    kt, ky, kx = key_ids // plane, key_ids // grid[2] % grid[1], key_ids % grid[2]
    is_video = key_ids < n_video
    rows = []
    for region, start, indices in samples:
        ids = torch.tensor(indices, dtype=torch.long, device=k.device)
        prob = torch.softmax(q[ids] @ k.T / math.sqrt(dim), dim=-1)
        dense = prob @ v
        tile_mass = F.pad(prob, (0, pad)).reshape(len(indices), ntiles, tile).sum(dim=-1).mean(dim=0)
        mass, order = tile_mass.sort(descending=True)
        cumulative = mass.cumsum(0)
        selections = {}
        for target in TARGETS:
            count = min(ntiles, int(torch.searchsorted(cumulative, target).item()) + 1)
            mask = torch.zeros(ntiles, dtype=torch.bool, device=k.device)
            mask[order[:count]] = True
            selections[f"oracle-{target}"] = summarize_selection(prob, v, dense, mask, tile)
        # Cheap candidate selector: score tile-mean Q/K, then force all text
        # tiles and the query's own tile. Fractions are budgets before union.
        pooled_scores = key_pool @ q[start : start + tile].mean(dim=0)
        ranking = pooled_scores.argsort(descending=True)
        for fraction in FRACTIONS:
            mask = text_tiles.clone()
            mask[start // tile] = True
            mask[ranking[: math.ceil(fraction * ntiles)]] = True
            selections[f"pooled-{fraction}"] = summarize_selection(prob, v, dense, mask, tile)
        locality = {"text_mass": float(prob[:, n_video:].sum(dim=-1).mean())}
        if region == "video":
            dt = (ids[:, None] // plane - kt).abs()
            ds = torch.maximum((ids[:, None] // grid[2] % grid[1] - ky).abs(), (ids[:, None] % grid[2] - kx).abs())
            for radius in (1, 4, 8):
                locality[f"temporal_{radius}"] = float((prob * ((dt <= radius) & is_video)).sum(dim=-1).mean())
                locality[f"spatial_{radius}"] = float((prob * ((ds <= radius) & is_video)).sum(dim=-1).mean())
                locality[f"joint_{radius}"] = float((prob * ((dt <= radius) & (ds <= radius) & is_video)).sum(dim=-1).mean())
            # Static whole-tile temporal windows use true frame coordinates.
            # Include all text and any tile intersecting the temporal band
            # of the entire video portion of the query tile.
            first_t = start // plane
            last_t = (min(start + tile, n_video) - 1) // plane
            tile_first_t = key_tiles * tile // plane
            tile_last_t = ((key_tiles + 1) * tile - 1).clamp(max=n_video - 1) // plane
            for radius in (1, 4, 8):
                mask = text_tiles | ((tile_first_t <= last_t + radius) & (tile_last_t >= first_t - radius))
                selections[f"temporal-{radius}"] = summarize_selection(prob, v, dense, mask, tile)
        else:
            # Keep text-query tiles dense for this static video mask policy.
            mask = torch.ones(ntiles, dtype=torch.bool, device=k.device)
            for radius in (1, 4, 8):
                selections[f"temporal-{radius}"] = summarize_selection(prob, v, dense, mask, tile)
        rows.append(
            {
                "region": region,
                "query_tile_start": start,
                "query_indices": indices,
                "dense_reference_relative_l2": float(relative_l2(reference[ids].float(), dense)),
                "locality": locality,
                "selections": selections,
            }
        )
    return rows


class AttentionSparsityProbe:
    def __init__(self, path, variant=None):
        self.path = Path(path)
        if variant not in (None, "calibration", "validation"):
            raise ValueError("Unknown selective sparsity probe variant")
        self.variant = variant
        self.step = -1
        self.block = None

    def begin(self, pre):
        self.step += 1
        self.grid = (pre.grid_t, pre.grid_h, pre.grid_w)
        self.n_video = pre.n_video
        if math.prod(self.grid) != self.n_video:
            raise ValueError("Sparsity probe grid does not match video tokens")

    def observe(self, q, k, v, output):
        import torch

        if self.variant is None and self.block not in BLOCKS:
            return
        if self.step not in range(4) or q.ndim != 3 or q.shape[1:] != (16, 128) or any(x.shape != q.shape for x in (k, v)):
            raise ValueError("Expected four-step D128/16-head LingBot attention")
        if self.variant is not None:
            self.observe_selective(q, k, v, output)
            return
        samples = query_samples(self.n_video, q.shape[0])
        ref = output.reshape_as(q)
        # Operands remain on device, read-only. No full NxN score matrix or
        # capture file. One head and at most sixteen query rows at a time.
        with torch.inference_mode(), torch.autocast(device_type=q.device.type, enabled=False), self.path.open("a") as handle:
            for h in range(q.shape[1]):
                for row in sample_head(q[:, h], k[:, h], v[:, h], ref[:, h], self.n_video, self.grid, samples):
                    row.update(step=self.step, block=self.block, head=h, tokens=q.shape[0], grid=list(self.grid), n_video=self.n_video)
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
                handle.flush()

    def observe_selective(self, q, k, v, output):
        import torch

        from lightx2v.models.networks.lingbot_video.infer.attention_selective_probe import sample_selective_head, video_samples

        samples = video_samples(self.n_video, self.variant)
        ref = output.reshape_as(q)
        with torch.inference_mode(), torch.autocast(device_type=q.device.type, enabled=False), self.path.open("a") as handle:
            for h in range(q.shape[1]):
                for row in sample_selective_head(q[:, h], k[:, h], v[:, h], ref[:, h], self.n_video, samples):
                    row.update(step=self.step, block=self.block, head=h, tokens=q.shape[0], grid=list(self.grid), n_video=self.n_video, variant=self.variant)
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
                handle.flush()
