"""Small real-device staging test; run before a full Phase 14 video."""

import torch

from lightx2v.models.networks.lingbot_video.infer.reference_packed import PackedReferenceStorage, packed_layout
from lightx2v.models.networks.lingbot_video.infer.reference_prefetch import ReferenceBlockPrefetch


def run_test(host_slots, raw_copy=False):
    if torch.cuda.get_device_capability(0) != (7, 0):
        raise RuntimeError("Expected SM70 GPU")
    blocks = [
        {
            f"blocks.{i}.w": torch.arange(96, dtype=torch.float16).reshape(8, 12).t() + i,
            f"blocks.{i}.router": (torch.arange(34, dtype=torch.float32) + i * 100)[3:20],
        }
        for i in range(7)
    ]
    original = [{name: tensor.clone() for name, tensor in block.items()} for block in blocks]
    resident_indices = (0, 3, 6)
    try:
        packed_layout({"overlapping": torch.ones(1).expand(5)})
    except ValueError:
        pass
    else:
        raise AssertionError("Overlapping layout accepted")
    layouts = tuple(packed_layout(block) for block in blocks)
    device = torch.device("cuda:0")
    packed = PackedReferenceStorage(layouts, resident_indices, device, host_slots=host_slots, raw_copy=raw_copy)
    assert len(packed.hosts) == host_slots and all(host.is_pinned() for host in packed.hosts)
    assert len({host.data_ptr() for host in packed.hosts}) == host_slots
    residents = {}
    pointers = {slot.data_ptr() for slot in packed.slots}
    for _ in range(4):
        with ReferenceBlockPrefetch(blocks, residents, device, True, threaded=True, packed=packed) as prefetch:
            for i, block in enumerate(blocks):
                if i in residents:
                    weights = residents[i]
                else:
                    weights = prefetch.take(i)
                    if i in resident_indices:
                        assert all(t.untyped_storage().data_ptr() not in pointers for t in weights.values())
                        residents[i] = weights
                    else:
                        assert all(t.untyped_storage().data_ptr() in pointers for t in weights.values())
                prefetch.queue_next()
                for name, tensor in weights.items():
                    assert tensor.dtype == block[name].dtype
                    assert tensor.stride() == block[name].stride()
                    assert torch.equal(tensor.cpu(), block[name])
                prefetch.compute_stream.synchronize()
                prefetch.finish(i)
        for i, weights in residents.items():
            assert all(torch.equal(t.cpu(), blocks[i][name]) for name, t in weights.items())
    for original_block, current in zip(original, blocks):
        assert all(torch.equal(t, current[name]) for name, t in original_block.items())
    # An injected compute exception must join the worker and synchronize
    # queued H2D before storage can be dropped.
    try:
        with ReferenceBlockPrefetch(blocks, residents, device, False, threaded=True, packed=packed) as prefetch:
            prefetch.take(1)
            prefetch.queue_next()
            raise RuntimeError("injected failure")
    except RuntimeError as exc:
        assert str(exc) == "injected failure"
    # Reuse after cleanup to check that the failed pass left no stale data.
    with ReferenceBlockPrefetch(blocks, residents, device, False, threaded=True, packed=packed) as prefetch:
        for i, block in enumerate(blocks):
            if i in residents:
                continue
            weights = prefetch.take(i)
            assert all(torch.equal(t.cpu(), block[name]) for name, t in weights.items())
            prefetch.compute_stream.synchronize()
            prefetch.finish(i)
    print(f"Packed staging SM70 smoke test passed: host_slots={host_slots}, raw_copy={raw_copy}")


def main():
    for slots in (1, 2):
        run_test(slots)
    run_test(2, raw_copy=True)


if __name__ == "__main__":
    main()
