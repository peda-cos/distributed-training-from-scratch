"""Regression tests for checkpoint ordering, symlinks, and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from sharded_checkpoint import main as ckpt
from tests.support import make_rank_states, save_checkpoint


def test_out_of_order_step_is_rejected_and_newer_preserved(tmp_path: Path) -> None:
    root = tmp_path / "checkpoint"
    save_checkpoint(root, make_rank_states(adam_step=5), step=5)
    with pytest.raises(ckpt.CheckpointError, match="older"):
        save_checkpoint(root, make_rank_states(adam_step=3), step=3)
    loaded = ckpt.load_sharded(root, 4)
    assert loaded.step == 5


def test_symlink_step_directory_is_rejected_without_touching_target(
    tmp_path: Path,
) -> None:
    root = tmp_path / "checkpoint"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "rank0.bin"
    sentinel.write_bytes(b"keep")
    (root / "step-00000003").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ckpt.CheckpointError, match="symlink"):
        save_checkpoint(root, make_rank_states(), step=3)
    assert sentinel.read_bytes() == b"keep"


def test_directory_step_must_match_manifest_step(tmp_path: Path) -> None:
    root = tmp_path / "checkpoint"
    step_dir = save_checkpoint(root, make_rank_states(), step=10)
    step_dir.rename(root / "step-00000020")
    with pytest.raises(ckpt.ManifestError, match="does not match"):
        ckpt.load_sharded(root, 4)


def test_manifest_json_errors_are_wrapped() -> None:
    huge_integer = "9" * 5000
    with pytest.raises(ckpt.ManifestError):
        ckpt.ShardManifest.from_json(
            '{"world_size":1,"step":' + huge_integer + "}"
        )


def test_train_steps_rejects_invalid_lr() -> None:
    state = ckpt.make_training_state(8)
    with pytest.raises(ValueError, match="lr"):
        ckpt.train_steps(state, 1, lr=True)
    with pytest.raises(ValueError, match="lr"):
        ckpt.train_steps(state, 1, lr=10**400)
