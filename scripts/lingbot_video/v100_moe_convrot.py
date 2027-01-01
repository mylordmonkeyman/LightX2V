"""Diagnostic regular Hadamard (ConvRot) for routed expert quantization."""

import ctypes as ct


def hadamard256(device="cpu"):
    import torch

    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32, device=device)
    h = h4
    for _ in range(3):
        h = torch.kron(h, h4)
    return h / 16


class ConvRot:
    def __init__(self, library):
        self.lib = ct.CDLL(str(library))
        self.call = self.lib.lingbot_convrot256
        self.call.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int64, ct.c_int, ct.c_void_p]
        self.call.restype = ct.c_int
        self.unpack_call = self.lib.lingbot_unpack_channel
        self.unpack_call.argtypes = [ct.c_void_p] * 3 + [ct.c_int64, ct.c_int, ct.c_void_p]
        self.unpack_call.restype = ct.c_int

    def rotate(self, x, fp32=False):
        import torch

        if x.dtype != torch.float16 or not x.is_contiguous() or x.shape[-1] % 256:
            raise ValueError("ConvRot requires contiguous FP16 input with 256-wide groups")
        out = torch.empty_like(x, dtype=torch.float32 if fp32 else torch.float16)
        status = self.call(x.data_ptr(), out.data_ptr(), x.numel(), int(fp32), torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"SM70 ConvRot launch failed: {status}")
        return out

    def unpack_channel(self, q, scale, out):
        import torch

        if scale.numel() != out.numel() // out.shape[-1] or q.numel() != out.numel():
            raise ValueError("Unexpected channel scale geometry")
        status = self.unpack_call(q.data_ptr(), scale.data_ptr(), out.data_ptr(), out.numel(), out.shape[-1], torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"SM70 channel unpack failed: {status}")

    def self_test(self):
        import torch

        h = hadamard256("cuda")
        # Basis covers every sign/orientation, plus an asymmetric multi-group
        # example tests independent groups and actual input activation casting.
        basis = torch.eye(256, dtype=torch.float16, device="cuda")
        if not torch.equal(self.rotate(basis, fp32=True), h):
            raise RuntimeError("ConvRot basis/orientation mismatch")
        x = ((torch.arange(768, device="cuda") % 31) - 15).half().reshape(1, 768)
        expected = (x.float().reshape(-1, 256) @ h).reshape_as(x)
        if not torch.equal(self.rotate(x, fp32=True), expected) or not torch.equal(self.rotate(x), expected.half()):
            raise RuntimeError("ConvRot group or scaling mismatch")

    def run_fp16(self, moe, permuted, unused, counts, expert_activation, workers):
        import torch

        # Input has already been rotated once per original token, before
        # dispatch. Routing indices and scales were taken from the capture.
        result = torch.empty((permuted.shape[0], moe.output_size), dtype=permuted.dtype, device=permuted.device)
        parent = torch.cuda.current_stream(permuted.device)
        sizes = counts.cpu().tolist()
        fc1, gate, fc2 = moe.fc1_weights, moe.fc1_gate_weights, moe.fc2_weights
        for worker in workers:
            worker.wait_stream(parent)
        start = 0
        try:
            for i, count in enumerate(sizes):
                end = start + count
                if count:
                    with torch.cuda.stream(workers[i % len(workers)]):
                        inp = permuted[start:end]
                        projected = torch.mm(inp, fc1[i].t())
                        g = torch.mm(inp, gate[i].t())
                        activated = expert_activation(projected, g)
                        rotated = self.rotate(activated)
                        torch.mm(rotated, fc2[i].t(), out=result[start:end])
                        del projected, g, activated, rotated
                start = end
        finally:
            for worker in workers:
                parent.wait_stream(worker)
        return result
