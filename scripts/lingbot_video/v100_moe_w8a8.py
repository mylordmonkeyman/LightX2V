"""Diagnostic signed INT8 x INT8 with INT32 accumulation on SM70."""

import ctypes as ct


class W8A8:
    def __init__(self, library):
        import torch

        self.lib = ct.CDLL(str(library))
        self.quant_call = self.lib.lingbot_w8a8_quant
        self.quant_call.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 2 + [ct.c_void_p]
        self.quant_call.restype = ct.c_int
        self.mm_call = self.lib.lingbot_w8a8_mm
        self.mm_call.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 4 + [ct.c_void_p]
        self.mm_call.restype = ct.c_int
        self.rescale_call = self.lib.lingbot_w8a8_rescale
        self.rescale_call.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 2 + [ct.c_void_p]
        self.rescale_call.restype = ct.c_int
        self.workers = [torch.cuda.Stream(), torch.cuda.Stream()]
        self.backends = {}
        self.fallback_shapes = set()

    def quant(self, x):
        import torch

        if x.dtype != torch.float16 or not x.is_contiguous():
            raise ValueError("W8A8 quant expects contiguous FP16")
        k = x.shape[-1]
        rows = x.numel() // k
        q = torch.empty_like(x, dtype=torch.int8)
        scale = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device)
        status = self.quant_call(x.data_ptr(), q.data_ptr(), scale.data_ptr(), rows, k, torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"W8A8 row quant failed: {status}")
        return q, scale

    def int_mm(self, a, w, force=False):
        import torch

        m, k = a.shape
        n, wk = w.shape
        if k != wk or k % 4 or a.dtype != torch.int8 or w.dtype != torch.int8 or not a.is_contiguous() or not w.is_contiguous():
            raise ValueError("W8A8 expects contiguous aligned INT8 inputs")
        accum = torch.empty((m, n), device=a.device, dtype=torch.int32)
        key = (m, n, k)
        status = self.mm_call(
            torch.cuda.current_blas_handle(), a.data_ptr(), w.data_ptr(), accum.data_ptr(), m, n, k, int(force or key in self.fallback_shapes), torch.cuda.current_stream().cuda_stream
        )
        if status not in (0, 1):
            raise RuntimeError(f"W8A8 integer GEMM failed: {status}")
        if not force:
            backend = "cublas-int8" if status == 0 else "native-dp4a"
            self.backends[backend] = self.backends.get(backend, 0) + 1
            if status == 1:
                self.fallback_shapes.add(key)
        return accum

    def linear(self, a, a_scale, w, w_scale, out=None):
        import torch

        accum = self.int_mm(a, w)
        m, n = accum.shape
        if out is None:
            out = torch.empty((m, n), device=a.device, dtype=torch.float16)
        status = self.rescale_call(accum.data_ptr(), a_scale.data_ptr(), w_scale.data_ptr(), out.data_ptr(), m, n, torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"W8A8 output rescale failed: {status}")
        return out

    def run(self, moe, permuted, unused, counts, expert_activation, banks, rotate=None):
        import torch

        # Same parent joins and two worker streams as the FP16 production replay.
        result = torch.empty((permuted.shape[0], moe.output_size), dtype=permuted.dtype, device=permuted.device)
        parent = torch.cuda.current_stream(permuted.device)
        sizes = counts.cpu().tolist()
        for worker in self.workers:
            worker.wait_stream(parent)
        (up, us), (gate, gs), (down, ds) = banks
        start = 0
        try:
            for i, count in enumerate(sizes):
                end = start + count
                if count:
                    with torch.cuda.stream(self.workers[i % len(self.workers)]):
                        a, a_scale = self.quant(permuted[start:end])
                        projected = self.linear(a, a_scale, up[i], us[i])
                        g = self.linear(a, a_scale, gate[i], gs[i])
                        activated = expert_activation(projected, g)
                        if rotate is not None:
                            activated = rotate(activated)
                        q, scale = self.quant(activated)
                        self.linear(q, scale, down[i], ds[i], out=result[start:end])
                        del a, a_scale, projected, g, activated, q, scale
                start = end
        finally:
            for worker in self.workers:
                parent.wait_stream(worker)
        return result

    def self_test(self):
        import torch

        # Exact integer reference, non-tile-multiple token dimension and signed
        # operands. Float64 CPU matmul here is exact for these small integers.
        a = ((torch.arange(7 * 64) % 255) - 127).to(torch.int8).reshape(7, 64)
        w = ((torch.arange(32 * 64) * 7 % 255) - 127).to(torch.int8).reshape(32, 64)
        expected = (a.double() @ w.double().T).to(torch.int32)
        a, w = a.cuda(), w.cuda()
        for force in (False, True):
            if not torch.equal(self.int_mm(a, w, force=force).cpu(), expected):
                raise RuntimeError("W8A8 integer GEMM self-test mismatch")
        rows = torch.zeros((2, 64), dtype=torch.float16, device="cuda")
        rows[1, :2] = torch.tensor([-127, 127], device="cuda", dtype=torch.float16)
        q, scale = self.quant(rows)
        if not torch.equal(q, rows.to(torch.int8)) or scale.tolist() != [0.0, 1.0]:
            raise RuntimeError("W8A8 quantization self-test mismatch")
        a_scale = torch.full((7,), 0.125, device="cuda")
        w_scale = torch.full((32,), 0.25, device="cuda")
        if not torch.equal(self.linear(a, a_scale, w, w_scale).cpu(), (expected.float() * 0.03125).half()):
            raise RuntimeError("W8A8 rescale self-test mismatch")
        self.backends.clear()
        self.fallback_shapes.clear()
