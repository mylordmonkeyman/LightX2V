import torch

from lightx2v.models.networks.minimax_h3.infer.pre_infer import interpolate_adaln_curve


def test_interpolate_adaln_curve_clamps_and_interpolates():
    table = torch.tensor([[0.0, 10.0], [2.0, 12.0], [4.0, 14.0]], dtype=torch.float32)
    timesteps = torch.tensor([-1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 2.0], dtype=torch.float32)
    expected = torch.tensor(
        [
            [0.0, 10.0],
            [0.0, 10.0],
            [1.0, 11.0],
            [2.0, 12.0],
            [3.0, 13.0],
            [4.0, 14.0],
            [4.0, 14.0],
        ],
        dtype=torch.float32,
    )
    torch.testing.assert_close(interpolate_adaln_curve(table, timesteps), expected, rtol=0.0, atol=0.0)


def test_interpolate_adaln_curve_rejects_invalid_inputs():
    table = torch.zeros(1, 8)
    timesteps = torch.zeros(1)
    try:
        interpolate_adaln_curve(table, timesteps)
    except ValueError as error:
        assert "grid>=2" in str(error)
    else:
        raise AssertionError("invalid curve table was accepted")


def test_tensor_parallel_column_shard_owns_storage():
    from lightx2v.models.networks.minimax_h3.parallel import split_tensor_parallel_weight

    tensor = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    shard = split_tensor_parallel_weight("transformer_blocks.0.attn.to_q.weight", tensor, 4, 2)
    torch.testing.assert_close(shard, tensor[4:6])
    assert shard.untyped_storage().nbytes() == shard.numel() * shard.element_size()
    assert shard.untyped_storage().data_ptr() != tensor.untyped_storage().data_ptr()


def test_tensor_parallel_swiglu_preserves_value_gate_pairs():
    from lightx2v.models.networks.minimax_h3.parallel import split_tensor_parallel_weight

    tensor = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    shard = split_tensor_parallel_weight("transformer_blocks.0.ff.net.0.proj.weight", tensor, 2, 1)
    torch.testing.assert_close(shard, torch.cat((tensor[2:4], tensor[6:8])))


def test_v100_legacy_sigma_grid():
    from lightx2v.models.schedulers.minimax_h3.scheduler import _make_v100_schedule

    sigmas, timesteps = _make_v100_schedule(2, 3.0, "cpu", [1.0, 0.5, 0.1])
    expected = torch.tensor([1.0, 0.75, 0.25])
    torch.testing.assert_close(sigmas, expected)
    torch.testing.assert_close(timesteps, 1.0 - expected[:-1])
