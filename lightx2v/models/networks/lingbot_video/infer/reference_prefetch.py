from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import torch
from loguru import logger

from lightx2v.models.networks.lingbot_video.infer.reference_packed import allocate_bytes, packed_views


class ReferenceBlockPrefetch:
    """Bounded one-block lookahead for the raw CPU reference weight maps."""

    def __init__(self, cpu_blocks, residents, device, profile, threaded=False, packed=None):
        self.cpu_blocks = cpu_blocks
        self.indices = iter(i for i in range(len(cpu_blocks)) if i not in residents)
        self.device = device
        self.profile = profile
        self.threaded = threaded
        self.inference_mode = torch.is_inference_mode_enabled()
        self.executor = None
        self.compute_stream = torch.cuda.current_stream(device)
        self.copy_stream = torch.cuda.Stream(device=device)
        self.host = {}
        self.packed = packed
        self.slot_cursor = 0
        self.slot_users = {}
        self.free_events = {}
        self.packed_bytes = 0
        self.double_host = packed is not None and len(packed.hosts) == 2
        if self.double_host and not threaded:
            raise ValueError("Double host staging requires threaded prefetch")
        self.prepared = None
        self.host_events = {}
        self.host_reuse_wait_seconds = 0.0
        self.speculative_packs = 0
        self.raw_pack_calls = self.raw_pack_minor_faults = self.raw_pack_major_faults = 0
        if packed is not None:
            self.copy_stream.wait_stream(self.compute_stream)
        self.pending = None
        self.last_ready = None
        self.timings = []
        self.host_seconds = self.wait_seconds = self.worker_wait_seconds = 0.0

    def __enter__(self):
        # Queueing happens inside the context so exceptions also synchronize.
        if self.threaded:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lingbot-prefetch")
        return self

    def queue_next(self):
        if self.pending is not None:
            return
        if self.double_host:
            self._queue_double_host()
            return
        index = next(self.indices, None)
        if index is None:
            return
        if self.executor is None:
            self.pending = self._pack_and_copy(index)
        else:
            self.pending = self.executor.submit(self._worker_copy, index)

    def _queue_double_host(self):
        # The single worker enqueues current DMA, then packs the next block
        # into the other host slot while DMA runs. Only queue its GPU copy
        # when the main loop asks for it, preserving the two-device-slot
        # ownership contract and one GPU lookahead.
        if self.prepared is None:
            index = next(self.indices, None)
            if index is None:
                return
            slot, prepared = 0, None
        else:
            index, slot, prepared = self.prepared
            self.prepared = None
        self.pending = self.executor.submit(self._worker_double_copy, index, slot, prepared)
        next_index = next(self.indices, None)
        if next_index is not None:
            next_slot = 1 - slot
            future = self.executor.submit(self._worker_prepack, next_index, next_slot)
            self.prepared = (next_index, next_slot, future)
            self.speculative_packs += 1

    def _worker_prepack(self, index, host_slot):
        with torch.cuda.device(self.device), torch.inference_mode(self.inference_mode), torch.no_grad():
            return self._pack_host(index, host_slot)

    def _worker_double_copy(self, index, host_slot, prepared):
        with torch.cuda.device(self.device), torch.inference_mode(self.inference_mode), torch.no_grad():
            host = self._pack_host(index, host_slot) if prepared is None else prepared.result()
            return self._packed_copy(index, host_slot, host)

    def _worker_copy(self, index):
        # Device selection and inference/grad modes are thread-local.
        with torch.cuda.device(self.device), torch.inference_mode(self.inference_mode), torch.no_grad():
            return self._pack_and_copy(index)

    def _pack_and_copy(self, index):
        # A single pinned host slot can be overwritten only after its DMA.
        if self.last_ready is not None:
            self.last_ready.synchronize()
        if self.packed is not None:
            return self._packed_copy(index)
        start = perf_counter()
        views = {}
        for name, source in self.cpu_blocks[index].items():
            suffix = name.split(".", 2)[2]
            host = self.host.get(suffix)
            if host is None or host.shape != source.shape or host.dtype != source.dtype or host.stride() != source.stride():
                host = torch.empty_strided(source.shape, source.stride(), dtype=source.dtype, device="cpu", pin_memory=True)
                self.host[suffix] = host
            host.copy_(source)
            views[name] = host
        self.host_seconds += perf_counter() - start

        ready = torch.cuda.Event(enable_timing=self.profile)
        with torch.cuda.stream(self.copy_stream):
            if self.profile:
                begin = torch.cuda.Event(enable_timing=True)
                begin.record(self.copy_stream)
            weights = {name: host.to(self.device, non_blocking=True) for name, host in views.items()}
            ready.record(self.copy_stream)
        if self.profile:
            self.timings.append((begin, ready))
        self.last_ready = ready
        return index, weights, ready

    def _pack_host(self, index, host_slot):
        if host_slot in self.host_events:
            start = perf_counter()
            self.host_events[host_slot].synchronize()
            self.host_reuse_wait_seconds += perf_counter() - start
        start = perf_counter()
        if self.packed.raw_copy and self.profile:
            import resource

            before = resource.getrusage(resource.RUSAGE_THREAD)
            host = self.packed.pack(index, self.cpu_blocks[index], host_slot)
            after = resource.getrusage(resource.RUSAGE_THREAD)
            self.raw_pack_calls += 1
            self.raw_pack_minor_faults += after.ru_minflt - before.ru_minflt
            self.raw_pack_major_faults += after.ru_majflt - before.ru_majflt
        else:
            host = self.packed.pack(index, self.cpu_blocks[index], host_slot)
        self.host_seconds += perf_counter() - start
        return host

    def _packed_copy(self, index, host_slot=0, host=None):
        source = self.cpu_blocks[index]
        if host is None:
            # Single-host path was already synchronized in _pack_and_copy.
            start = perf_counter()
            host = self.packed.pack(index, source)
            self.host_seconds += perf_counter() - start
        layout = self.packed.layouts[index]
        ready = torch.cuda.Event(enable_timing=self.profile)
        with torch.cuda.stream(self.copy_stream):
            if index in self.packed.resident_indices:
                target = allocate_bytes(layout.nbytes, self.device)
            else:
                slot = self.slot_cursor % 2
                self.slot_cursor += 1
                if slot in self.slot_users:
                    raise RuntimeError("Packed LingBot slot reused before compute finished")
                if slot in self.free_events:
                    self.copy_stream.wait_event(self.free_events[slot])
                self.slot_users[slot] = index
                target = self.packed.slots[slot]
            if self.profile:
                begin = torch.cuda.Event(enable_timing=True)
                begin.record(self.copy_stream)
            target.narrow(0, 0, layout.nbytes).copy_(host, non_blocking=True)
            ready.record(self.copy_stream)
        weights = packed_views(layout, target, source)
        self.packed_bytes += layout.nbytes
        if self.profile:
            self.timings.append((begin, ready))
        self.last_ready = ready
        if self.double_host:
            self.host_events[host_slot] = ready
        return index, weights, ready

    def finish(self, index):
        if self.packed is None or index in self.packed.resident_indices:
            return
        slot = next((slot for slot in range(2) if self.slot_users.get(slot) == index), None)
        if slot is None:
            raise RuntimeError(f"Packed LingBot block {index} has no active slot")
        event = torch.cuda.Event()
        event.record(self.compute_stream)
        self.free_events[slot] = event
        del self.slot_users[slot]

    def take(self, index):
        self.queue_next()
        if self.executor is None:
            queued_index, weights, ready = self.pending
        else:
            start = perf_counter()
            queued_index, weights, ready = self.pending.result()
            self.worker_wait_seconds += perf_counter() - start
        if queued_index != index:
            raise RuntimeError(f"LingBot prefetch order mismatch: expected {index}, queued {queued_index}")
        start = perf_counter()
        # Binding may inspect or transform weights. Complete DMA before binding,
        # while the previous block's compute has already overlapped this copy.
        ready.synchronize()
        self.wait_seconds += perf_counter() - start
        for tensor in weights.values():
            tensor.record_stream(self.compute_stream)
        self.pending = None
        return weights

    def __exit__(self, exc_type, exc, traceback):
        # Stop new CPU packs before synchronizing streams or releasing pinned
        # buffers, including if a worker or the compute path failed.
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
        # Also cover a partially enqueued copy or failed block evaluation.
        try:
            self.copy_stream.synchronize()
        finally:
            self.compute_stream.synchronize()
        if self.profile and exc_type is None:
            logger.info(
                "LingBot async profile: transfers={}, pinned_GiB={:.3f}, host_pack_s={:.3f}, DMA_s={:.3f}, ready_wait_s={:.3f}, threaded={}, worker_wait_s={:.3f}",
                len(self.timings),
                (sum(t.numel() for t in self.packed.hosts) if self.packed is not None else sum(t.numel() * t.element_size() for t in self.host.values())) / 2**30,
                self.host_seconds,
                sum(begin.elapsed_time(end) for begin, end in self.timings) / 1000,
                self.wait_seconds,
                self.threaded,
                self.worker_wait_seconds,
            )
        if self.packed is not None and self.profile and exc_type is None:
            logger.info("LingBot packed staging profile: copied_GiB={:.3f}, reusable_slots_GiB={:.3f}", self.packed_bytes / 2**30, sum(t.numel() for t in self.packed.slots) / 2**30)
        if self.double_host and self.profile and exc_type is None:
            logger.info("LingBot double host profile: speculative_packs={}, host_reuse_wait_s={:.3f}", self.speculative_packs, self.host_reuse_wait_seconds)
        if self.double_host and self.packed.raw_copy and self.profile and exc_type is None:
            logger.info("LingBot raw host pack profile: calls={}, minor_faults={}, major_faults={}", self.raw_pack_calls, self.raw_pack_minor_faults, self.raw_pack_major_faults)
        self.pending = None
        self.prepared = None
        self.host.clear()
