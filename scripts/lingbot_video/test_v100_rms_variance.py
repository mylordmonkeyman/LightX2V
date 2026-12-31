"""Check exact FP32 mean-square and inverse RMS before running Phase 36."""

import torch

from lightx2v.models.networks.lingbot_video.infer.v100_rms_variance import NativeRMSVariance


def main():
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("Run on target SM70 GPU")
    torch.manual_seed(20261226)
    native = NativeRMSVariance()
    for shape in ((16, 2048), (17, 2048), (20896, 2048), (1, 16, 128), (17, 16, 128), (20896, 16, 128)):
        x = torch.randn(shape, device="cuda", dtype=torch.float16)
        # Mix large/small magnitudes within rows to expose reduction-order differences.
        flat = x.reshape(-1, shape[-1])
        flat[:, ::3] *= 0.003
        flat[:, 1::7] *= 100
        flat[0].zero_()
        flat[1].fill_(2**-24)
        expected = x.float().pow(2).mean(-1, keepdim=True)
        actual = native.mean_square(x)
        if not torch.equal(actual.view(torch.int32), expected.view(torch.int32)):
            unequal = (actual.view(torch.int32) != expected.view(torch.int32)).sum().item()
            raise RuntimeError(f"Native variance mismatch: shape={shape}, rows={unequal}/{actual.numel()}")
        if not torch.equal(torch.rsqrt(actual + 1e-6).view(torch.int32), torch.rsqrt(expected + 1e-6).view(torch.int32)):
            raise RuntimeError(f"Native inverse RMS mismatch: shape={shape}")
        print(f"Exact FP32 variance and inverse RMS: shape={shape}", flush=True)
    if native.calls != 6:
        raise RuntimeError("Unexpected native variance coverage")


if __name__ == "__main__":
    main()
