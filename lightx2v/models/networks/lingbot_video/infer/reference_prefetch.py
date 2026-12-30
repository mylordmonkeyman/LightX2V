from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import torch
from loguru import logger


class ReferenceBlockPrefetch:
    """Bounded one-block lookahead for the raw CPU reference weight maps."""

    def __init__(self, cpu_blocks, residents, device, profile, threaded=False):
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
        index = next(self.indices, None)
        if index is None:
            return
        if self.executor is None:
            self.pending = self._pack_and_copy(index)
        else:
            self.pending = self.executor.submit(self._worker_copy, index)

    def _worker_copy(self, index):
        # Device selection and inference/grad modes are thread-local.
        with torch.cuda.device(self.device), torch.inference_mode(self.inference_mode), torch.no_grad():
            return self._pack_and_copy(index)

    def _pack_and_copy(self, index):
        # A single pinned host slot can be overwritten only after its DMA.
        if self.last_ready is not None:
            self.last_ready.synchronize()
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
                sum(t.numel() * t.element_size() for t in self.host.values()) / 2**30,
                self.host_seconds,
                sum(begin.elapsed_time(end) for begin, end in self.timings) / 1000,
                self.wait_seconds,
                self.threaded,
                self.worker_wait_seconds,
            )
        self.pending = None
        self.host.clear()
