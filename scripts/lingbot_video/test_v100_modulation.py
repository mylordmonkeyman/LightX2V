"""SM70 device smoke test for the fused affine/residual epilogues."""

import torch

from lightx2v.models.networks.lingbot_video.infer.v100_modulation import NativeModulation


def main():
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("Run on the target SM70 GPU")
    torch.manual_seed(20261226)
    native = NativeModulation()
    for tokens in (1, 17, 20896):
        norm = torch.randn((tokens, 2048), device="cuda", dtype=torch.float16)
        hidden = torch.randn_like(norm)
        scale = torch.randn((1, 2048), device="cuda", dtype=torch.float32) + 1
        shift = torch.randn_like(scale)
        gate = torch.randn_like(scale).tanh()
        # Include signed zeros and small values in the finite operands.
        norm[0, :4] = torch.tensor([-0.0, 0.0, 2**-24, -(2**-24)], device="cuda", dtype=torch.float16)
        reference = (norm * scale + shift).to(torch.float16)
        candidate = native.affine(norm, scale, shift)
        if not torch.equal(reference.view(torch.int16), candidate.view(torch.int16)):
            raise RuntimeError(f"Affine bit mismatch, tokens={tokens}")
        reference = hidden + (gate * norm).to(hidden.dtype)
        candidate = native.residual(norm, gate, hidden)
        if not torch.equal(reference.view(torch.int16), candidate.view(torch.int16)):
            raise RuntimeError(f"Residual bit mismatch, tokens={tokens}")
        print(f"Exact affine and residual parity: tokens={tokens}", flush=True)
    if native.calls != 6:
        raise RuntimeError("Unexpected native call count")


if __name__ == "__main__":
    main()
