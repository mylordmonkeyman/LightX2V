"""Bounded packed staging for LingBot's immutable raw checkpoint dictionaries."""

import ctypes

import torch

from lightx2v.common.offload.block_layout import ALIGNMENT_BYTES, BlockBuffer, BlockLayout


def packed_layout(weights):
    # Flat loading views describe the byte span; restore the checkpoint's
    # original strides (including dense transposes) before binding.
    entries = []
    for name, tensor in weights.items():
        span = 1
        for stride, size in sorted(zip(tensor.stride(), tensor.shape)):
            if size > 1:
                if stride != span:
                    raise ValueError(f"Packed reference staging requires dense nonoverlapping weights: {name}")
                span *= size
        if tensor.device.type != "cpu" or tensor.numel() == 0 or span != tensor.numel():
            raise ValueError(f"Unsupported packed reference weight: {name}")
        entries.append(((name, "tensor"), name, (tensor.numel(),), tensor.dtype, False))
    return BlockLayout.build(entries)


def packed_views(layout, storage, weights):
    buffer = BlockBuffer(layout, storage)
    return {spec.name: buffer.view(spec).as_strided(weights[spec.name].shape, weights[spec.name].stride()) for spec in layout.tensors}


def allocate_bytes(size, device, pinned=False):
    storage = torch.empty(size, dtype=torch.uint8, device=device, pin_memory=pinned)
    if storage.data_ptr() % ALIGNMENT_BYTES:
        storage = torch.empty(size + ALIGNMENT_BYTES - 1, dtype=torch.uint8, device=device, pin_memory=pinned)
        storage = storage.narrow(0, (-storage.data_ptr()) % ALIGNMENT_BYTES, size)
    return storage


class PackedReferenceStorage:
    """One or two pinned host blocks and two GPU slots, retained across DiT passes.

    Resident blocks receive independent allocations and never alias a slot.
    A pass owns the stream/event metadata; exit synchronizes before reuse.
    """

    def __init__(self, layouts, resident_indices, device, host_slots=1, raw_copy=False):
        self.layouts = layouts
        self.resident_indices = frozenset(resident_indices)
        self.device = device
        self.raw_copy = raw_copy
        if host_slots not in (1, 2):
            raise ValueError("Packed staging supports one or two pinned host slots")
        self.hosts = [allocate_bytes(max(layout.nbytes for layout in self.layouts), "cpu", pinned=True) for _ in range(host_slots)]
        self.host = self.hosts[0]
        streamed = max((layout.nbytes for i, layout in enumerate(self.layouts) if i not in self.resident_indices), default=0)
        self.slots = [allocate_bytes(streamed, device) for _ in range(2)] if streamed else []
        # Initialize padding once. Individual views fill only tensor bytes.
        for host in self.hosts:
            host.zero_()

    def pack(self, index, weights, host_slot=0):
        layout = self.layouts[index]
        host = self.hosts[host_slot]
        if self.raw_copy:
            # packed_layout already verified dense, nonoverlapping physical
            # spans. Preserve their exact bytes (including dense transposes).
            # The prefetch owner waits for the prior slot DMA before packing.
            base = host.data_ptr()
            for spec in layout.tensors:
                source = weights[spec.name]
                if source.device.type != "cpu" or source.dtype != spec.dtype or source.numel() * source.element_size() != spec.nbytes or source.is_neg() or source.is_conj():
                    raise ValueError(f"Unsupported raw packed source: {spec.name}")
                ctypes.memmove(base + spec.offset, source.data_ptr(), spec.nbytes)
        else:
            for name, view in packed_views(layout, host, weights).items():
                view.copy_(weights[name])
        return host.narrow(0, 0, layout.nbytes)
