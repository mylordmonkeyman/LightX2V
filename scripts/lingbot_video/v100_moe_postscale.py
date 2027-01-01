"""Volta W8A16 projection replay with real FP32-output cuBLAS GEMM."""

import ctypes as ct


class PostScale:
    def __init__(self, library):
        self.lib = ct.CDLL(str(library))
        self.gemm_counts = {}
        self.expand_call = self.lib.lingbot_post_expand
        self.expand_call.argtypes = [ct.c_void_p] * 3 + [ct.c_int64, ct.c_int, ct.c_void_p]
        self.expand_call.restype = ct.c_int
        self.gemm_call = self.lib.lingbot_post_gemm
        self.gemm_call.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 3
        self.gemm_call.restype = ct.c_int
        self.epilogue_call = self.lib.lingbot_post_epilogue
        self.epilogue_call.argtypes = [ct.c_void_p] * 3 + [ct.c_int64, ct.c_int, ct.c_void_p]
        self.epilogue_call.restype = ct.c_int

    def expand(self, q, scale, dst, group):
        import torch

        if q.dtype != torch.int8 or dst.dtype != torch.float16 or q.numel() != dst.numel() or q.data_ptr() % 8 or dst.data_ptr() % 4:
            raise ValueError("Invalid aligned INT8 expansion buffers")
        if group and (scale.dtype != torch.float16 or scale.numel() * group != q.numel()):
            raise ValueError("Invalid group scales")
        status = self.expand_call(q.data_ptr(), scale.data_ptr() if group else None, dst.data_ptr(), q.numel(), group, torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"Native vector8 expand: {status}")

    def linear(self, x, w, scale, out=None):
        import torch

        m, k = x.shape
        n, wk = w.shape
        if k != wk or x.dtype != torch.float16 or w.dtype != torch.float16 or not x.is_contiguous() or not w.is_contiguous() or scale.dtype != torch.float32 or scale.numel() != n:
            raise ValueError("Invalid postscale projection geometry")
        acc = torch.empty((m, n), dtype=torch.float32, device=x.device)
        status = self.gemm_call(torch.cuda.current_blas_handle(), x.data_ptr(), w.data_ptr(), acc.data_ptr(), m, n, k)
        if status not in (0, -2):
            raise RuntimeError(f"FP32-output cuBLAS TensorOp gemm: {status}")
        label = "tensorop_requested" if status == 0 else "default_fallback"
        self.gemm_counts[label] = self.gemm_counts.get(label, 0) + 1
        if out is None:
            out = torch.empty((m, n), dtype=torch.float16, device=x.device)
        status = self.epilogue_call(acc.data_ptr(), scale.data_ptr(), out.data_ptr(), m * n, n, torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"FP32 postscale epilogue: {status}")
        return out

    def self_test(self):
        import torch

        # Raw dot exceeds FP16 max; FP32 output must be preserved until scale.
        # An odd token count additionally exercises non-multiple-of-eight M.
        x = torch.full((7, 256), 100, dtype=torch.float16, device="cuda")
        q = torch.arange(32 * 256, device="cuda").remainder(64).add(32).to(torch.int8).reshape(32, 256)
        scale = torch.arange(1, 33, device="cuda", dtype=torch.float32) * (1 / 65536)
        w = torch.empty_like(q, dtype=torch.float16)
        self.expand(q, None, w, 0)
        if not torch.equal(w, q.half()):
            raise RuntimeError("Unscaled vector8 expansion mismatch")
        expected = ((x.cpu().double() @ q.cpu().double().T) * scale.cpu().double()).half().cuda()
        if not torch.equal(self.linear(x, w, scale), expected):
            raise RuntimeError("FP32 postscale reference mismatch")
        for group in (32, 64):
            gs = torch.full((q.numel() // group,), 0.03125, dtype=torch.float16, device="cuda")
            self.expand(q, gs, w, group)
            if not torch.equal(w, (q.float() * 0.03125).half()):
                raise RuntimeError("Grouped vector8 expansion mismatch")


class ExpertRunner:
    """Same two-stream expert loop; optional per-worker reusable weight scratch."""

    def __init__(self, backend, workers, banks, rotation, postscale, bounded, group, fused=False):
        import torch

        self.backend, self.workers, self.banks = backend, workers, banks
        self.rotation, self.postscale, self.bounded, self.group = rotation, postscale, bounded, group
        self.fused = fused
        if fused and (group != 0 or not postscale or not bounded):
            raise ValueError("Fused runner requires channelwise bounded postscale")
        self.scratch = [torch.empty(768 * 2048, device="cuda", dtype=torch.float16) for _ in workers] if bounded and not fused else []

    def __call__(self, moe, permuted, unused, counts, expert_activation):
        import torch

        result = torch.empty((permuted.shape[0], moe.output_size), dtype=permuted.dtype, device=permuted.device)
        parent = torch.cuda.current_stream(permuted.device)
        sizes = counts.cpu().tolist()
        matrices = (moe.fc1_weights, moe.fc1_gate_weights, moe.fc2_weights)
        for worker in self.workers:
            worker.wait_stream(parent)

        def project(x, expert, which, worker, out=None):
            q, scale = self.banks[which]
            s = scale[expert]
            if self.fused:
                return self.backend.fused_linear(x, q[expert], s, out)
            if self.bounded:
                w = self.scratch[worker].view_as(q[expert])
                self.backend.expand(q[expert], s, w, self.group)
            else:
                w = matrices[which][expert]
            if self.postscale:
                return self.backend.linear(x, w, s, out)
            return torch.mm(x, w.t(), out=out) if out is not None else torch.mm(x, w.t())

        start = 0
        try:
            for i, count in enumerate(sizes):
                end = start + count
                if count:
                    j = i % len(self.workers)
                    with torch.cuda.stream(self.workers[j]):
                        x = permuted[start:end]
                        up = project(x, i, 0, j)
                        gate = project(x, i, 1, j)
                        act = expert_activation(up, gate)
                        if self.rotation:
                            act = self.rotation.rotate(act)
                        project(act, i, 2, j, out=result[start:end])
                        del up, gate, act
                start = end
        finally:
            for worker in self.workers:
                parent.wait_stream(worker)
        return result
