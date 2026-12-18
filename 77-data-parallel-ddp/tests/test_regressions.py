"""Regression tests for unused parameters and configuration validation."""

from __future__ import annotations

import tempfile
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.multiprocessing import spawn

from data_parallel_ddp import main as ddp


def _mixed_unused_worker(
    rank: int, world_size: int, sync_mode: str, rendezvous: str
) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        model = ddp.make_model(ddp.DEFAULT_SEED)
        wrapped = ddp.DistributedDataParallel(
            model,
            world_size,
            bucket_cap_mb=0.004,
            sync_mode=sync_mode,
            find_unused_parameters=True,
        )
        x, y = ddp.make_dataset(ddp.DATA_SEED, size=16)
        wrapped.zero_grad(set_to_none=True)
        loss = F.mse_loss(
            wrapped(x, use_hidden=rank == 0),
            y,
        )
        loss.backward()
        wrapped.sync_grads()
        assert wrapped.module.fc2.weight.grad is not None
        assert wrapped.module.fc2.bias.grad is not None
        optimizer = torch.optim.SGD(wrapped.parameters(), lr=0.1)
        optimizer.step()
        flat = ddp.flatten_params(wrapped.module)
        gathered = [torch.empty_like(flat) for _ in range(world_size)]
        dist.all_gather(gathered, flat)
        assert all(torch.equal(gathered[0], item) for item in gathered)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("sync_mode", ["bucketed", "naive"])
def test_mixed_rank_unused_parameters_keep_replicas_equal(sync_mode: str) -> None:
    with tempfile.TemporaryDirectory(prefix="ddp-unused-") as temporary:
        rendezvous = str(Path(temporary) / "rendezvous")
        spawn(
            _mixed_unused_worker,
            args=(2, sync_mode, rendezvous),
            nprocs=2,
            join=True,
        )


def test_run_config_rejects_nonfinite_values_and_bad_backend() -> None:
    with pytest.raises(ValueError, match="lr"):
        ddp.RunConfig(lr=float("nan"))
    with pytest.raises(ValueError, match="bucket_cap_mb"):
        ddp.RunConfig(bucket_cap_mb=float("inf"))
    with pytest.raises(ValueError, match="backend"):
        ddp.RunConfig(backend="mpi")
    with pytest.raises(ValueError, match="lr"):
        ddp.RunConfig(lr=True)
