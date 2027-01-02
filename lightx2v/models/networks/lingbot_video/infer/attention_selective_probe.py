"""Phase 65: sample all layers for head/step-specific pooled attention masks."""

import math

TILE = 128
ROWS = 16
BLOCKS = tuple(range(48))
FRACTIONS = (0.1, 0.25, 0.5, 0.75)


def video_samples(n_video, variant, tile=TILE, rows=ROWS):
    """Only complete video query tiles; never sparsify a mixed text tile."""
    count = n_video // tile
    if count < 6 or variant not in ("calibration", "validation") or not 0 < rows <= tile:
        raise ValueError("Invalid selective probe sampling geometry")
    # Validation uses different locations as well as distinct requests.
    numerators = (1, 3, 5) if variant == "calibration" else (2, 4, 6)
    starts = [min(count - 1, count * position // 7) * tile for position in numerators]
    return [(start, [start + (2 * i + 1) * tile // (2 * rows) for i in range(rows)]) for start in starts]


def sample_selective_head(q, k, v, reference, n_video, samples, tile=TILE):
    """Exact FP32 sample reference, batched renormalized masks and row errors."""
    import torch
    import torch.nn.functional as F

    def relative_l2(a, b):
        return ((a - b).square().sum() / b.square().sum().clamp_min(1e-20)).sqrt()

    q, k, v = (x.float() for x in (q, k, v))
    tokens, dim = k.shape
    ntiles = math.ceil(tokens / tile)
    pad = ntiles * tile - tokens
    key_tiles = torch.arange(ntiles, device=k.device)
    key_counts = (tokens - key_tiles * tile).clamp(max=tile)
    key_pool = F.pad(k, (0, 0, 0, pad)).reshape(ntiles, tile, dim).sum(dim=1) / key_counts[:, None]
    text_tiles = (key_tiles + 1) * tile > n_video
    rows = []
    for start, indices in samples:
        ids = torch.tensor(indices, device=k.device)
        prob = torch.softmax(q[ids] @ k.T / math.sqrt(dim), dim=-1)
        dense = prob @ v
        ranking = (key_pool @ q[start : start + tile].mean(dim=0)).argsort(descending=True)
        masks = []
        for fraction in FRACTIONS:
            mask = text_tiles.clone()
            mask[start // tile] = True
            mask[ranking[: math.ceil(fraction * ntiles)]] = True
            masks.append(mask)
        tile_masks = torch.stack(masks)
        key_masks = tile_masks.repeat_interleave(tile, dim=1)[:, :tokens]
        selected = prob[None] * key_masks[:, None]
        retained = selected.sum(dim=-1)
        # Separate exact mass and validity. Avoid division by zero in diagnostic
        # output; invalid rows are recorded as undefined error and cannot qualify.
        valid = (retained > 0).all(dim=-1)
        output = (selected / retained.clamp_min(torch.finfo(retained.dtype).tiny)[:, :, None]) @ v
        error = (output - dense).square().sum(dim=-1)
        norms = dense.square().sum(dim=-1)
        rel = (error.sum(dim=-1) / norms.sum().clamp_min(1e-20)).sqrt()
        row_max = (error / norms.clamp_min(1e-20)).sqrt().amax(dim=-1)
        metrics = torch.stack((tile_masks.float().mean(dim=-1), key_masks.float().mean(dim=-1), retained.mean(dim=-1), retained.amin(dim=-1), rel, row_max, valid.float()), dim=-1).cpu().tolist()
        selections = {}
        for fraction, (tile_fraction, key_fraction, mass, min_mass, l2, worst, valid) in zip(FRACTIONS, metrics):
            selections[f"pooled-{fraction}"] = {
                "tile_fraction": tile_fraction,
                "key_fraction": key_fraction,
                "mean_mass": mass,
                "min_mass": min_mass,
                "relative_l2": l2 if valid else None,
                "worst_row_relative_l2": worst if valid else None,
            }
        rows.append(
            {
                "query_tile_start": start,
                "query_indices": indices,
                "dense_reference_relative_l2": float(relative_l2(reference[ids].float(), dense)),
                "selections": selections,
            }
        )
    return rows
