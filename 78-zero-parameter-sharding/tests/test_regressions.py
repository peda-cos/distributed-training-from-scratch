"""Regression tests for finite comparisons and model layout guards."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from zero_sharding import main as zero


def _synthetic_run(
    config: zero.RunConfig,
    records: list[dict[str, object]],
    history: torch.Tensor,
) -> tuple[zero.ZeroRun, zero.ReferenceRun]:
    payload = {"rank": 0, "records": records}
    run = zero.ZeroRun(
        config=config,
        rank_payloads=[payload],
        params_by_rank=[history.clone()],
        elapsed_s=0.0,
        train_seconds=0.0,
    )
    reference = zero.ReferenceRun(
        config=config,
        records=records,
        params=history.clone(),
        elapsed_s=0.0,
    )
    return run, reference


def test_nan_loss_cannot_pass_comparison() -> None:
    config = zero.RunConfig(
        world_size=1,
        steps=2,
        batch_size=8,
        hidden_dim=4,
        dtype="fp32",
    )
    records = [
        {"step": 0, "loss": 1.0, "param_sum": 0.0},
        {"step": 1, "loss": float("nan"), "param_sum": 0.0},
    ]
    history = torch.zeros(3, 10)
    run, reference = _synthetic_run(config, records, history)
    comparison = zero.compare_runs(run, reference)
    assert comparison.passed is False
    assert not math.isfinite(comparison.max_loss_delta)


def test_compare_rejects_mismatched_config() -> None:
    config = zero.RunConfig(world_size=1, steps=1, batch_size=8, hidden_dim=4)
    other = zero.RunConfig(
        world_size=1, steps=1, batch_size=8, hidden_dim=4, seed=99
    )
    records = [{"step": 0, "loss": 1.0}]
    run, reference = _synthetic_run(config, records, torch.zeros(2, 4))
    reference.config = other
    with pytest.raises(ValueError, match="configs differ"):
        zero.compare_runs(run, reference)


def test_config_rejects_oversized_batch_and_nonfinite_lr() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        zero.RunConfig(batch_size=zero.DATASET_SIZE + 1)
    with pytest.raises(ValueError, match="lr"):
        zero.RunConfig(lr=float("nan"))
    with pytest.raises(ValueError, match="lr"):
        zero.RunConfig(lr=True)


def test_optimizer_detects_parameter_replacement() -> None:
    model = zero.make_model(seed=7, hidden_dim=16, dtype=torch.float32)
    optimizer = zero.ZeroOptimizer(
        model, world_size=1, rank=0, lr=0.01
    )
    model.fc1 = nn.Linear(zero.INPUT_DIM, 16, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="changed"):
        optimizer.step()


def test_empty_zero_run_properties_fail_clearly() -> None:
    config = zero.RunConfig(world_size=1, steps=0)
    run = zero.ZeroRun(
        config=config,
        rank_payloads=[],
        params_by_rank=[],
        elapsed_s=0.0,
        train_seconds=0.0,
    )
    with pytest.raises(RuntimeError, match="no rank payloads"):
        _ = run.memory
    with pytest.raises(RuntimeError, match="no rank payloads"):
        zero.shard_ranges(run)
