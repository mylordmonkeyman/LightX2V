"""Conservative, workload-aware memory budget for Phase 58 FP16 SM70 staging."""

GIB = 1 << 30
# Phase 61B FP16/97-frame: 39,615 tokens, R18, two packed slots.
# Driver peak less driver use at the preflight, resident and staging
# allocations was approximately 4 GiB. Budget that amount as scalable,
# retain the old 4 GiB floor, and add 1 GiB for allocator/model uncertainty.
REFERENCE_TOKENS = 39615


def workspace_budget(tokens):
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("Expected a positive integer token count")
    scaled = (4 * GIB * tokens + REFERENCE_TOKENS - 1) // REFERENCE_TOKENS
    return GIB + max(4 * GIB, scaled)


def estimate_residency(sizes, cap, free_bytes, tokens):
    """Use the largest actual packed block for a safe uniform-placement bound.

    The count is chosen once, before allocating residents or staging slots.
    This is a memory estimate, not an inference-time performance search.
    """
    if not sizes or any(type(size) is not int or size <= 0 for size in sizes):
        raise ValueError("Expected positive packed block byte sizes")
    if type(cap) is not int or not 0 <= cap <= min(18, len(sizes) - 1):
        raise ValueError("Automatic SM70 residency cap must be 0..18 with at least one streamed block")
    if type(free_bytes) is not int or free_bytes < 0:
        raise ValueError("Invalid available device memory")
    workspace = workspace_budget(tokens)
    max_block = max(sizes)
    staging = 2 * max_block
    remaining = free_bytes - workspace - staging
    if remaining < 0:
        raise RuntimeError("Automatic residency: estimated activations and two staging slots do not fit even at R0; lower resolution or video length")
    count = min(cap, remaining // max_block)
    return {
        "tokens": tokens,
        "cap": cap,
        "count": count,
        "free_bytes": free_bytes,
        "workspace_bytes": workspace,
        "staging_bound_bytes": staging,
        "max_block_bytes": max_block,
        "resident_bound_bytes": count * max_block,
        "required_bound_bytes": count * max_block + staging + workspace,
    }
