"""Benchmark-only native SM70 W8A16 GEMM with fused channel-scale epilogue."""

import ctypes as ct
import subprocess
from pathlib import Path


def build(library, cuda_home, log):
    source = Path(__file__).resolve().parent
    cmd = [
        str(Path(cuda_home) / "bin/nvcc"),
        "-O3",
        "-arch=sm_70",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        "-Xptxas=-v",
        *[str(source / name) for name in ("v100_moe_fused_w8a16.cu", "v100_moe_postscale.cu", "v100_moe_convrot.cu")],
        "-lcublas",
        "-o",
        str(library),
    ]
    with log.open("w") as fp:
        subprocess.run(cmd, stdout=fp, stderr=subprocess.STDOUT, check=True)
    # Authenticate actual Volta Tensor Core instructions in the binary.
    sass = subprocess.check_output([str(Path(cuda_home) / "bin/cuobjdump"), "--dump-sass", str(library)], text=True)
    fused = [part for part in sass.split("Function :") if part.splitlines() and "fused_w8a16" in part.splitlines()[0]]
    if len(fused) != 2 or not all("HMMA" in part for part in fused):
        raise RuntimeError("Both native fused SM70 specializations must contain HMMA instructions")
    log.with_name("fused-sass.txt").write_text("\nFunction :".join(fused))


class FusedW8A16:
    def __init__(self, library):
        self.lib = ct.CDLL(str(library))
        self.call = self.lib.lingbot_fused_w8a16
        self.call.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 3 + [ct.c_void_p]
        self.call.restype = ct.c_int
        self.gemm_counts = {}

    def fused_linear(self, x, q, scale, out=None):
        import torch

        m, k = x.shape
        n, qk = q.shape
        if k != qk or k % 32 or x.dtype != torch.float16 or q.dtype != torch.int8 or scale.dtype != torch.float32 or tuple(scale.shape) != (n,):
            raise ValueError("Invalid W8A16 projection geometry")
        if any(not t.is_contiguous() or t.device != x.device for t in (x, q, scale)) or not x.is_cuda:
            raise ValueError("Expected contiguous CUDA operands on one device")
        if out is None:
            out = torch.empty((m, n), dtype=torch.float16, device=x.device)
        if out.shape != (m, n) or out.device != x.device or out.dtype != torch.float16 or not out.is_contiguous():
            raise ValueError("Invalid W8A16 destination")
        status = self.call(x.data_ptr(), q.data_ptr(), scale.data_ptr(), out.data_ptr(), m, n, k, torch.cuda.current_stream(x.device).cuda_stream)
        if status:
            raise RuntimeError(f"Native fused SM70 W8A16 launch failed: {status}")
        self.gemm_counts["fused_wmma"] = self.gemm_counts.get("fused_wmma", 0) + 1
        return out

    def self_test(self):
        import torch

        if torch.cuda.get_device_capability() != (7, 0):
            raise RuntimeError("Expected SM70")
        # Integer-valued dot products are exactly representable in FP32;
        # irregular M/N exercise the tails and both CTA specializations.
        # High unscaled sums also exceed FP16 range before the scale.
        for m, n, k in ((7, 67, 256), (33, 768, 2048), (65, 2048, 768)):
            x = (torch.arange(m * k, dtype=torch.int32).reshape(m, k) % 13 - 6).half()
            q = (torch.arange(n * k, dtype=torch.int32).reshape(n, k) % 127 - 63).to(torch.int8)
            scale = torch.arange(1, n + 1, dtype=torch.float32) / 65536
            ref = ((x.double() @ q.double().T) * scale.double()).half()
            actual = self.fused_linear(x.cuda(), q.cuda(), scale.cuda()).cpu()
            if not torch.equal(actual, ref):
                raise RuntimeError(f"Fused W8A16 integer reference mismatch: {m, n, k}")
        x = torch.full((7, 256), 100, dtype=torch.float16, device="cuda")
        q = torch.full((65, 256), 127, dtype=torch.int8, device="cuda")
        scale = torch.full((65,), 1 / 65536, dtype=torch.float32, device="cuda")
        expected = torch.full((7, 65), 100 * 127 * 256 / 65536, dtype=torch.float16, device="cuda")
        if not torch.equal(self.fused_linear(x, q, scale), expected):
            raise RuntimeError("Fused W8A16 lost FP32 accumulator range")
        # Non-integer activation values may accumulate in a different
        # order from cuBLAS, so use a numeric comparison instead of an
        # unjustified bitwise gate.
        g = torch.Generator().manual_seed(61)
        x = torch.randn((37, 2048), generator=g).half()
        q = torch.randint(-127, 128, (768, 2048), generator=g, dtype=torch.int8)
        scale = torch.rand((768,), generator=g) / 64
        reference = ((x.double() @ q.double().T) * scale.double()).half()
        actual = self.fused_linear(x.cuda(), q.cuda(), scale.cuda()).cpu()
        relative_rmse = ((actual.float() - reference.float()).square().mean() / reference.float().square().mean()).sqrt().item()
        if not torch.isfinite(actual).all() or relative_rmse > 0.001:
            raise RuntimeError(f"Fused W8A16 real-valued reference mismatch: {relative_rmse}")
        self.gemm_counts.clear()
