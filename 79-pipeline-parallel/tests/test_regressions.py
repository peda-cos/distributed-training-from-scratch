"""Regression tests for schedule accounting and gradient verification."""

from __future__ import annotations

import math

import torch

from pipeline_parallel import main as pipeline_mod


def test_zero_cycle_activation_watermarks_follow_program_order() -> None:
    trace = pipeline_mod.build_trace("1f1b", 4, 8, [0.0, 0.0, 0.0, 0.0])
    assert trace.activation_high_watermark == (4, 3, 2, 1)
    gpipe = pipeline_mod.build_trace("gpipe", 4, 8, [1.0, 1.0, 1.0, 0.0])
    assert gpipe.activation_high_watermark == (8, 8, 8, 8)


def test_nonfinite_gradient_delta_is_not_swallowed() -> None:
    config = pipeline_mod.RunConfig(
        batch_size=4,
        num_microbatches=1,
        num_stages=2,
        hidden_dim=8,
        seed=3,
    )
    pipeline = pipeline_mod.build_pipeline(config, "gpipe")
    references = [torch.zeros_like(parameter) for parameter in pipeline.parameters()]
    for parameter in pipeline.parameters():
        parameter.grad = torch.zeros_like(parameter)
    first = next(pipeline.parameters())
    first.grad.fill_(float("nan"))
    assert math.isinf(pipeline_mod.max_grad_delta(pipeline, references))


def test_tied_zero_cycle_trace_still_executes_in_causal_order() -> None:
    config = pipeline_mod.RunConfig(
        batch_size=2,
        num_microbatches=1,
        num_stages=4,
        hidden_dim=8,
        seed=4,
    )
    pipeline = pipeline_mod.build_pipeline(config, "gpipe")
    pipeline.stage_cycles = (1.0, 1e-20, 1.0, 1.0)
    inputs, targets = pipeline_mod.make_batch(config)
    result = pipeline.step(inputs, targets)
    assert len(result.losses) == 1
