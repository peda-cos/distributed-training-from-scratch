"""Regression tests for timeouts, rank types, and process lifecycle."""

from __future__ import annotations

import multiprocessing as mp
import time

import pytest
import torch

from collective_ops import main as collective


def test_mesh_rejects_bool_and_float_ranks_and_nonfinite_timeout() -> None:
    ctx = mp.get_context("spawn")
    inbox = ctx.Queue()
    try:
        with pytest.raises(ValueError, match="recv_timeout_s"):
            collective.Mesh(
                0, 2, inbox, {1: inbox}, recv_timeout_s=float("nan")
            )
        mesh = collective.Mesh(0, 2, inbox, {1: inbox}, recv_timeout_s=1.0)
        with pytest.raises(TypeError):
            mesh.send(1.0, torch.ones(2))
        with pytest.raises(ValueError):
            mesh.recv(True)
    finally:
        inbox.cancel_join_thread()
        inbox.close()


def test_run_collective_validates_timeouts_before_spawn() -> None:
    tensor = torch.ones(4)
    with pytest.raises(ValueError, match="recv_timeout_s"):
        collective.run_collective(
            "allreduce", 1, [tensor], recv_timeout_s=float("nan")
        )
    with pytest.raises(ValueError, match="timeout_s"):
        collective.run_collective(
            "allreduce", 1, [tensor], timeout_s=float("inf")
        )


def test_terminate_processes_ignores_unstarted_process() -> None:
    ctx = mp.get_context("spawn")
    process = ctx.Process(target=time.sleep, args=(1.0,))
    collective._terminate_processes([process])


def test_wait_result_detects_dead_worker_without_waiting_for_deadline() -> None:
    ctx = mp.get_context("spawn")
    result_q = ctx.Queue()
    process = ctx.Process(target=time.sleep, args=(0.0,))
    process.start()
    process.join(timeout=5)
    try:
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="exited before reporting"):
            collective._wait_result(
                result_q, [process], time.monotonic() + 10.0, "test"
            )
        assert time.monotonic() - started < 2.0
    finally:
        result_q.cancel_join_thread()
        result_q.close()
