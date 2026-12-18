"""Regression tests for finite training, checkpoint ordering, and schema."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from end_to_end_distributed import main as demo
from tests.support import make_rank_states, save_checkpoint


def test_run_config_rejects_nonfinite_lr_and_oversized_batch() -> None:
    with pytest.raises(ValueError, match="lr"):
        demo.RunConfig(lr=float("nan"))
    with pytest.raises(ValueError, match="batch_size"):
        demo.RunConfig(batch_size=512)


def test_shard_spec_rejects_empty_shard() -> None:
    with pytest.raises(ValueError, match="at least world_size"):
        demo.shard_spec(2, 4, 2)


def test_validate_run_rejects_nan_metrics(tmp_path: Path) -> None:
    config = demo.RunConfig(world_size=1, steps=1, checkpoint_step=1)
    states = make_rank_states(world_size=1, adam_step=1)
    root = tmp_path / "checkpoint"
    save_checkpoint(root, states, step=1)
    payload = {
        "rank": 0,
        "world_size": 1,
        "param_count": demo.PARAM_COUNT,
        "records": [
            {
                "step": 1,
                "loss": float("nan"),
                "param_norm": 0.0,
                "param_hash": "0" * 64,
                "replica_equal": True,
                "checkpoint": True,
            }
        ],
        "memory": {
            "optimizer_bytes": 12 * demo.PARAM_COUNT,
            "formula_ok": True,
        },
        "resume_verified": True,
    }
    failures = demo.validate_run(config, [payload], root)
    assert any("not finite" in failure for failure in failures)


def test_manifest_rejects_boolean_or_float_schema_version(tmp_path: Path) -> None:
    root = tmp_path / "checkpoint"
    step_dir = save_checkpoint(root, make_rank_states(), step=10)
    payload = json.loads((step_dir / "manifest.json").read_text())
    for bad in (True, 1.0):
        payload["schema_version"] = bad
        with pytest.raises(demo.ManifestError):
            demo.ShardManifest.from_json(
                json.dumps(payload).encode("utf-8")
            )


def test_resume_error_message_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = demo.RunConfig(world_size=1, steps=1, checkpoint_step=1)
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    def fail(*args: object, **kwargs: object) -> None:
        raise demo.ResumeMismatchError("boom")

    monkeypatch.setitem(demo._train_worker.__globals__, "verify_resume", fail)
    with pytest.raises(
        demo.CheckpointError,
        match=r"rank 0: ResumeMismatchError: boom",
    ):
        demo._train_worker(0, asdict(config), str(run_dir))


def test_directory_step_mismatch_symlink_and_ordering(tmp_path: Path) -> None:
    root = tmp_path / "checkpoint"
    step_dir = save_checkpoint(root, make_rank_states(), step=10)
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "rank0.bin"
    sentinel.write_bytes(b"keep")
    (root / "step-00000020").symlink_to(outside, target_is_directory=True)
    with pytest.raises(demo.CheckpointError, match="symlink"):
        save_checkpoint(root, make_rank_states(), step=20)
    assert sentinel.read_bytes() == b"keep"
    (root / "step-00000020").unlink()
    step_dir.rename(root / "step-00000020")
    with pytest.raises(demo.ManifestError, match="does not match"):
        demo.load_checkpoint(root, 4)
    step_dir = root / "step-00000020"
    step_dir.rename(root / "step-00000010")
    with pytest.raises(demo.CheckpointError, match="older"):
        save_checkpoint(root, make_rank_states(), step=5)
