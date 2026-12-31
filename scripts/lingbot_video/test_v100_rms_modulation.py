"""Target SM70 smoke test for the RMS normalization epilogue."""

from types import SimpleNamespace

import torch

from lightx2v.models.networks.lingbot_video.infer.v100_rms_modulation import NativeRMSModulation


def main():
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("Run on target SM70 GPU")
    torch.manual_seed(20261226)
    native = NativeRMSModulation()
    for tokens in (1, 17, 20896):
        x = torch.randn((tokens, 2048), device="cuda", dtype=torch.float16)
        x[0, :4] = torch.tensor([-0.0, 0.0, 2**-24, -(2**-24)], device="cuda", dtype=torch.float16)
        weight = torch.randn(2048, device="cuda", dtype=torch.float32)
        norm_weight = SimpleNamespace(_get_actual_weight=lambda: weight, eps=1e-6)
        scale = torch.randn((1, 2048), device="cuda", dtype=torch.float32) + 1
        shift = torch.randn_like(scale)
        gate = torch.randn_like(scale).tanh()
        hidden = torch.randn_like(x)
        variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        norm = ((x * torch.rsqrt(variance + norm_weight.eps)) * weight).to(x.dtype)
        reference = (norm * scale + shift).to(x.dtype)
        candidate = native.affine(norm_weight, x, scale, shift)
        if not torch.equal(reference.view(torch.int16), candidate.view(torch.int16)):
            raise RuntimeError(f"RMS affine bit mismatch, tokens={tokens}")
        reference = hidden + (gate * norm).to(hidden.dtype)
        candidate = native.residual(norm_weight, x, gate, hidden)
        if not torch.equal(reference.view(torch.int16), candidate.view(torch.int16)):
            raise RuntimeError(f"RMS residual bit mismatch, tokens={tokens}")
        print(f"Exact RMS affine/residual parity: tokens={tokens}", flush=True)
    if native.calls != 6:
        raise RuntimeError("Unexpected native call count")


if __name__ == "__main__":
    main()
