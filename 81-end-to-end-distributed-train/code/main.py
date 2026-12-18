"""End-to-end distributed training: MiniGPT + DDP init + ZeRO-1 + checkpoints.

Four spawned CPU processes join a gloo process group through a local file
rendezvous.  Rank 0's initial parameters are broadcast; every step then
reduce-scatters the flat bf16 gradient, applies Adam to a rank-local fp32
optimizer shard, and all-gathers the updated bf16 parameter shard.  At step 10
each rank writes its own checkpoint shard and rank 0 commits the manifest; the
run reloads that checkpoint after step 20 and compares every byte.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
import argparse
import warnings
from array import array
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import timedelta
from itertools import batched
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

warnings.filterwarnings("ignore", message=r"Failed to initialize NumPy:.*")

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

Tensor = torch.Tensor

VOCAB_SIZE = 64
SEQ_LEN = 16
BATCH_SIZE = 4
D_MODEL = 32
N_HEADS = 4
N_LAYERS = 2
MLP_HIDDEN = 128
PARAM_COUNT = 30144
DEFAULT_WORLD_SIZE = 4
DEFAULT_STEPS = 20
DEFAULT_CHECKPOINT_STEP = 10
DEFAULT_LR = 0.01
DEFAULT_SEED = 7
DEFAULT_DATA_SEED = 11
CORPUS_TOKENS = 8192
BATCH_PHASE_STRIDE = 16
LOSS_NOISE_TOLERANCE = 1e-6
COLLECTIVE_TIMEOUT_S = 120
CHECKPOINT_ENTRY_BYTES = 1024

BackendName = Literal["gloo", "nccl"]
DeviceName = Literal["cpu", "cuda"]
BACKENDS: tuple[BackendName, BackendName] = ("gloo", "nccl")
DEVICES: tuple[DeviceName, DeviceName] = ("cpu", "cuda")


class StepRecordPayload(TypedDict):
    step: int
    loss: float
    param_norm: float
    param_hash: str
    replica_equal: bool
    checkpoint: bool


class MemoryProfileDict(TypedDict):
    params_bytes: int
    grads_bytes: int
    optimizer_bytes: int
    total_bytes: int
    formula_bytes: int
    formula_ok: bool


class CommStatsDict(TypedDict):
    reduce_scatter_calls: int
    allgather_calls: int
    reduce_scatter_bytes: int
    allgather_bytes: int
    calls: int
    payload_bytes: int


class RunConfigDict(TypedDict):
    world_size: int
    steps: int
    checkpoint_step: int
    batch_size: int
    lr: float
    seed: int
    data_seed: int
    backend: BackendName
    device: DeviceName


class RankPayload(TypedDict):
    rank: int
    world_size: int
    param_count: int
    pre_init_hash: str
    post_init_hash: str
    records: list[StepRecordPayload]
    memory: MemoryProfileDict
    comm: CommStatsDict
    resume_verified: bool
    checkpoint_step: int
    train_seconds: float
    device: str


class ShardEntryDict(TypedDict):
    rank: int
    path: str
    sha256: str
    param_shard_offset: int
    param_shard_numel: int


class ShardManifestDict(TypedDict):
    schema_version: int
    world_size: int
    step: int
    param_numel: int
    shard_numel: int
    optimizer_bytes_per_rank: int
    adam_step: int
    shards: list[ShardEntryDict]


class ShardHeaderDict(TypedDict):
    format_version: int
    rank: int
    step: int
    param_shard_offset: int
    param_shard_numel: int
    adam_step: int


# ---------------------------------------------------------------------------
# MiniGPT
# ---------------------------------------------------------------------------


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with an explicit causal mask."""

    def __init__(self, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.qkv = nn.Linear(D_MODEL, 3 * D_MODEL, dtype=dtype)
        self.proj = nn.Linear(D_MODEL, D_MODEL, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        batch, seq, _ = x.shape
        head_dim = D_MODEL // N_HEADS
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        shape = (batch, seq, N_HEADS, head_dim)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
        mask = torch.triu(
            torch.ones(seq, seq, dtype=torch.bool, device=x.device), diagonal=1
        )
        scores = scores.masked_fill(mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        attended = (weights @ v).transpose(1, 2).reshape(batch, seq, D_MODEL)
        return self.proj(attended)


class TransformerBlock(nn.Module):
    """Pre-LayerNorm transformer block with a GELU MLP."""

    def __init__(self, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(D_MODEL, dtype=dtype)
        self.attn = CausalSelfAttention(dtype=dtype)
        self.ln2 = nn.LayerNorm(D_MODEL, dtype=dtype)
        self.fc1 = nn.Linear(D_MODEL, MLP_HIDDEN, dtype=dtype)
        self.fc2 = nn.Linear(MLP_HIDDEN, D_MODEL, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class MiniGPT(nn.Module):
    """Two transformer blocks, four heads, and an untied LM head."""

    def __init__(self, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(VOCAB_SIZE, D_MODEL, dtype=dtype)
        self.pos_emb = nn.Embedding(SEQ_LEN, D_MODEL, dtype=dtype)
        self.blocks = nn.ModuleList(
            [TransformerBlock(dtype=dtype) for _ in range(N_LAYERS)]
        )
        self.ln_f = nn.LayerNorm(D_MODEL, dtype=dtype)
        self.head = nn.Linear(D_MODEL, VOCAB_SIZE, dtype=dtype)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, idx: Tensor) -> Tensor:
        positions = torch.arange(idx.shape[1], device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(positions)
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))


def make_model(
    seed: int, *, dtype: torch.dtype = torch.bfloat16
) -> MiniGPT:
    """Construct the model deterministically from one seed."""

    torch.manual_seed(seed)
    return MiniGPT(dtype=dtype)


def parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


# ---------------------------------------------------------------------------
# Deterministic next-token data
# ---------------------------------------------------------------------------


def make_corpus(seed: int, total_tokens: int) -> Tensor:
    """An arithmetic next-token stream: token i predicts token i+1."""

    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if type(total_tokens) is not int or total_tokens < SEQ_LEN + 1:
        raise ValueError(f"total_tokens must be at least {SEQ_LEN + 1}")
    positions = torch.arange(total_tokens, dtype=torch.long)
    return (positions + seed) % VOCAB_SIZE


def required_corpus_tokens(batch_size: int) -> int:
    return (batch_size - 1) * BATCH_PHASE_STRIDE + SEQ_LEN + 1


def make_batch(
    corpus: Tensor, batch_size: int = BATCH_SIZE
) -> tuple[Tensor, Tensor]:
    """Return fixed, phase-shifted next-token windows from the corpus."""

    if corpus.dim() != 1 or corpus.dtype != torch.long:
        raise ValueError("corpus must be a one-dimensional long tensor")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    starts = torch.arange(batch_size, dtype=torch.long) * BATCH_PHASE_STRIDE
    needed = required_corpus_tokens(batch_size)
    if needed > corpus.numel():
        raise ValueError(
            f"corpus has {corpus.numel()} tokens, need at least {needed}"
        )
    inputs = torch.stack([corpus[start : start + SEQ_LEN] for start in starts])
    targets = torch.stack(
        [corpus[start + 1 : start + SEQ_LEN + 1] for start in starts]
    )
    return inputs, targets


# ---------------------------------------------------------------------------
# Flat parameter helpers and byte encodings
# ---------------------------------------------------------------------------


def _parameter_list(module: nn.Module) -> list[nn.Parameter]:
    parameters = list(module.parameters())
    if not parameters:
        raise ValueError("model has no parameters")
    dtypes = {parameter.dtype for parameter in parameters}
    if len(dtypes) != 1:
        raise ValueError(f"parameters must share one dtype, got {sorted(map(str, dtypes))}")
    devices = {parameter.device for parameter in parameters}
    if len(devices) != 1:
        raise ValueError(f"parameters must share one device, got {sorted(map(str, devices))}")
    return parameters


def flatten_params(module: nn.Module) -> Tensor:
    parameters = _parameter_list(module)
    total = sum(parameter.numel() for parameter in parameters)
    flat = torch.empty(
        total, dtype=parameters[0].dtype, device=parameters[0].device
    )
    offset = 0
    with torch.no_grad():
        for parameter in parameters:
            end = offset + parameter.numel()
            flat[offset:end].copy_(parameter.detach().reshape(-1))
            offset = end
    return flat


def flatten_grads(module: nn.Module) -> Tensor:
    parameters = _parameter_list(module)
    total = sum(parameter.numel() for parameter in parameters)
    flat = torch.zeros(
        total, dtype=parameters[0].dtype, device=parameters[0].device
    )
    offset = 0
    with torch.no_grad():
        for parameter in parameters:
            grad = parameter.grad
            end = offset + parameter.numel()
            if grad is not None:
                if grad.dtype != parameter.dtype:
                    raise ValueError(
                        f"gradient dtype {grad.dtype} does not match {parameter.dtype}"
                    )
                if grad.device != parameter.device:
                    raise ValueError(
                        f"gradient device {grad.device} does not match {parameter.device}"
                    )
                flat[offset:end].copy_(grad.detach().reshape(-1))
            offset = end
    return flat


def unflatten_into(module: nn.Module, flat: Tensor) -> None:
    parameters = _parameter_list(module)
    if flat.dim() != 1:
        raise ValueError("flat must be one-dimensional")
    total = sum(parameter.numel() for parameter in parameters)
    if flat.numel() != total:
        raise ValueError(f"flat has {flat.numel()} elements, model needs {total}")
    for parameter in parameters:
        if parameter.dtype != flat.dtype:
            raise ValueError(
                f"flat dtype {flat.dtype} does not match {parameter.dtype}"
            )
        if parameter.device != flat.device:
            raise ValueError(
                f"flat device {flat.device} does not match {parameter.device}"
            )
    offset = 0
    with torch.no_grad():
        for parameter in parameters:
            count = parameter.numel()
            parameter.copy_(flat.narrow(0, offset, count).view_as(parameter))
            offset += count


def _tensor_bytes(tensor: Tensor) -> bytes:
    cpu = tensor.detach().to("cpu").contiguous().reshape(-1)
    if cpu.numel() == 0:
        return b""
    return ctypes.string_at(cpu.data_ptr(), cpu.numel() * cpu.element_size())


def _fp32_le_bytes(tensor: Tensor) -> bytes:
    cpu = tensor.detach().to(torch.float32).to("cpu").contiguous().reshape(-1)
    if cpu.numel() == 0:
        return b""
    raw = ctypes.string_at(cpu.data_ptr(), cpu.numel() * cpu.element_size())
    if sys.byteorder != "little":
        values = array("f")
        values.frombytes(raw)
        values.byteswap()
        raw = values.tobytes()
    return raw


def _state_digest_tensors(tensors: Iterable[Tensor]) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(_fp32_le_bytes(tensor))
    return digest.hexdigest()


def _parameter_norm(parameters: Iterable[Tensor]) -> float:
    return math.hypot(
        *(
            float(torch.linalg.vector_norm(parameter.detach().float()).item())
            for parameter in parameters
        )
    )


def _tensor_fp32_array(tensor: Tensor) -> array:
    raw = _tensor_bytes(tensor.detach().to(torch.float32))
    values = array("f")
    values.frombytes(raw)
    return values


def _fp32_le_view(values: array) -> memoryview | bytes:
    if sys.byteorder == "little":
        return memoryview(values).cast("B")
    copy = array("f", values)
    copy.byteswap()
    return copy.tobytes()


def encode_fp32_le(values: Iterable[float]) -> bytes:
    encoded = array("f", values)
    if sys.byteorder == "big":
        encoded.byteswap()
    return encoded.tobytes()


def state_digest(flat: Tensor) -> str:
    return _state_digest_tensors((flat,))


# ---------------------------------------------------------------------------
# Run configuration and flat-shard planning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunConfig:
    world_size: int = DEFAULT_WORLD_SIZE
    steps: int = DEFAULT_STEPS
    checkpoint_step: int = DEFAULT_CHECKPOINT_STEP
    batch_size: int = BATCH_SIZE
    lr: float = DEFAULT_LR
    seed: int = DEFAULT_SEED
    data_seed: int = DEFAULT_DATA_SEED
    backend: BackendName = "gloo"
    device: DeviceName = "cpu"

    def __post_init__(self) -> None:
        if type(self.world_size) is not int or self.world_size < 1:
            raise ValueError("world_size must be a positive integer")
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError("steps must be a positive integer")
        if (
            type(self.checkpoint_step) is not int
            or not 1 <= self.checkpoint_step <= self.steps
        ):
            raise ValueError("checkpoint_step must be in [1, steps]")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if self.batch_size % self.world_size:
            raise ValueError("batch_size must be divisible by world_size")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if type(self.data_seed) is not int or self.data_seed < 0:
            raise ValueError("data_seed must be a non-negative integer")
        if required_corpus_tokens(self.batch_size) > CORPUS_TOKENS:
            raise ValueError(
                f"batch_size {self.batch_size} does not fit in the corpus"
            )
        if isinstance(self.lr, bool) or not isinstance(self.lr, (int, float)):
            raise ValueError("lr must be a positive finite number")
        try:
            lr_value = float(self.lr)
        except OverflowError as exc:
            raise ValueError("lr must be a positive finite number") from exc
        if not math.isfinite(lr_value) or lr_value <= 0:
            raise ValueError("lr must be a positive finite number")
        if self.backend not in BACKENDS:
            raise ValueError(f"unsupported backend {self.backend!r}")
        if self.device not in DEVICES:
            raise ValueError(f"unsupported device {self.device!r}")
        if self.device == "cpu" and self.backend == "nccl":
            raise ValueError("the nccl backend requires a CUDA device")
        if self.device == "cuda" and self.backend != "nccl":
            raise ValueError("the cuda device requires the nccl backend")


def ceil_div(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    return -(-numerator // denominator)


def partition_lengths(total_numel: int, world_size: int) -> list[int]:
    if type(total_numel) is not int or total_numel < 1:
        raise ValueError("total_numel must be a positive integer")
    if type(world_size) is not int or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    if total_numel < world_size:
        raise ValueError("total_numel must be at least world_size")
    shard_numel = ceil_div(total_numel, world_size)
    return [shard_numel] * (world_size - 1) + [
        total_numel - shard_numel * (world_size - 1)
    ]


@dataclass(frozen=True)
class ShardSpec:
    total_numel: int
    world_size: int
    rank: int
    shard_numel: int
    padded_numel: int
    start: int
    end: int

    @property
    def local_numel(self) -> int:
        return self.end - self.start

    @property
    def owns_any(self) -> bool:
        return self.start < self.end


def shard_spec(total_numel: int, world_size: int, rank: int) -> ShardSpec:
    if type(total_numel) is not int or total_numel < 1:
        raise ValueError("total_numel must be a positive integer")
    if type(world_size) is not int or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    if total_numel < world_size:
        raise ValueError("total_numel must be at least world_size")
    if type(rank) is not int or not 0 <= rank < world_size:
        raise ValueError(f"rank must be in [0, {world_size}), got {rank}")
    shard_numel = ceil_div(total_numel, world_size)
    padded_numel = shard_numel * world_size
    start = min(rank * shard_numel, total_numel)
    end = min(start + shard_numel, total_numel)
    return ShardSpec(
        total_numel=total_numel,
        world_size=world_size,
        rank=rank,
        shard_numel=shard_numel,
        padded_numel=padded_numel,
        start=start,
        end=end,
    )


def pad_flat(flat: Tensor, spec: ShardSpec) -> Tensor:
    if flat.dim() != 1:
        raise ValueError("flat must be one-dimensional")
    if flat.numel() != spec.total_numel:
        raise ValueError(
            f"flat has {flat.numel()} elements, expected {spec.total_numel}"
        )
    if flat.numel() == spec.padded_numel:
        return flat.contiguous()
    padded = flat.new_zeros(spec.padded_numel)
    padded[: flat.numel()].copy_(flat)
    return padded


@dataclass
class CommStats:
    reduce_scatter_calls: int = 0
    allgather_calls: int = 0
    reduce_scatter_bytes: int = 0
    allgather_bytes: int = 0

    @property
    def calls(self) -> int:
        return self.reduce_scatter_calls + self.allgather_calls

    @property
    def payload_bytes(self) -> int:
        return self.reduce_scatter_bytes + self.allgather_bytes

    def as_dict(self) -> CommStatsDict:
        return {
            "reduce_scatter_calls": self.reduce_scatter_calls,
            "allgather_calls": self.allgather_calls,
            "reduce_scatter_bytes": self.reduce_scatter_bytes,
            "allgather_bytes": self.allgather_bytes,
            "calls": self.calls,
            "payload_bytes": self.payload_bytes,
        }


# ---------------------------------------------------------------------------
# DDP init broadcast and scalar reduction
# ---------------------------------------------------------------------------


class DDPBroadcast:
    """The DDP init-sync portion used by the ZeRO-1 composition."""

    def __init__(self, model: nn.Module, rank: int, world_size: int) -> None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("DDPBroadcast requires an initialized process group")
        if dist.get_rank() != rank or dist.get_world_size() != world_size:
            raise RuntimeError(
                f"process group rank/world ({dist.get_rank()}/{dist.get_world_size()}) "
                f"does not match ({rank}/{world_size})"
            )
        self.rank = rank
        self.world_size = world_size
        self.device = next(model.parameters()).device
        self._mean_tensor = torch.zeros(
            (), dtype=torch.float32, device=self.device
        )
        if world_size > 1:
            groups: dict[tuple[torch.dtype, torch.device], list[Tensor]] = {}
            for tensor in list(model.parameters()) + list(model.buffers()):
                groups.setdefault((tensor.dtype, tensor.device), []).append(tensor)
            with torch.no_grad():
                for tensors in groups.values():
                    if len(tensors) == 1:
                        dist.broadcast(tensors[0].data, src=0)
                        continue
                    flat = torch.empty(
                        sum(tensor.numel() for tensor in tensors),
                        dtype=tensors[0].dtype,
                        device=tensors[0].device,
                    )
                    offset = 0
                    for tensor in tensors:
                        end = offset + tensor.numel()
                        flat[offset:end].copy_(tensor.detach().reshape(-1))
                        offset = end
                    dist.broadcast(flat, src=0)
                    offset = 0
                    for tensor in tensors:
                        end = offset + tensor.numel()
                        tensor.copy_(flat[offset:end].view_as(tensor))
                        offset = end

    def mean(self, value: float) -> float:
        """Return the all-reduced scalar mean across ranks."""
        if self.world_size == 1:
            return float(value)
        self._mean_tensor.fill_(float(value))
        dist.all_reduce(self._mean_tensor, op=dist.ReduceOp.SUM)
        return float(self._mean_tensor.item()) / self.world_size


# ---------------------------------------------------------------------------
# ZeRO-1 optimizer: reduce-scatter grads, Adam on a local shard, all-gather
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MemoryProfile:
    params_bytes: int
    grads_bytes: int
    optimizer_bytes: int
    total_bytes: int
    formula_bytes: int
    formula_ok: bool

    def as_dict(self) -> MemoryProfileDict:
        return {
            "params_bytes": self.params_bytes,
            "grads_bytes": self.grads_bytes,
            "optimizer_bytes": self.optimizer_bytes,
            "total_bytes": self.total_bytes,
            "formula_bytes": self.formula_bytes,
            "formula_ok": self.formula_ok,
        }


class Zero1Optimizer:
    """Adam over a sharded fp32 master with real collectives."""

    def __init__(
        self,
        model: nn.Module,
        rank: int,
        world_size: int,
        lr: float = DEFAULT_LR,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        if isinstance(lr, bool) or not isinstance(lr, (int, float)):
            raise ValueError("lr must be a non-negative finite number")
        try:
            lr_value = float(lr)
            beta1, beta2 = (float(value) for value in betas)
            eps_value = float(eps)
            weight_decay_value = float(weight_decay)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "optimizer hyperparameters must be finite numbers"
            ) from exc
        if not math.isfinite(lr_value) or lr_value < 0:
            raise ValueError("lr must be a non-negative finite number")
        if not (math.isfinite(beta1) and 0 <= beta1 < 1):
            raise ValueError("beta1 must be in [0, 1)")
        if not (math.isfinite(beta2) and 0 <= beta2 < 1):
            raise ValueError("beta2 must be in [0, 1)")
        if not math.isfinite(eps_value) or eps_value <= 0:
            raise ValueError("eps must be a positive finite number")
        if not math.isfinite(weight_decay_value) or weight_decay_value < 0:
            raise ValueError("weight_decay must be a non-negative finite number")
        params = _parameter_list(model)
        frozen = [
            name
            for name, parameter in model.named_parameters()
            if not parameter.requires_grad
        ]
        if frozen:
            raise ValueError(
                f"Zero1Optimizer requires trainable parameters, frozen: {frozen}"
            )
        self.model = model
        self.rank = rank
        self.world_size = world_size
        self.lr = lr_value
        self.betas = (beta1, beta2)
        self.eps = eps_value
        self.weight_decay = weight_decay_value
        self._params = tuple(params)
        offsets = []
        offset = 0
        for parameter in self._params:
            end = offset + parameter.numel()
            offsets.append((offset, end))
            offset = end
        self._param_spans = tuple(offsets)
        self.compute_dtype = self._params[0].dtype
        self.device = self._params[0].device
        self.total_numel = sum(parameter.numel() for parameter in self._params)
        self.spec = shard_spec(self.total_numel, world_size, rank)
        self.master = torch.zeros(
            self.spec.shard_numel, dtype=torch.float32, device=self.device
        )
        self.exp_avg = torch.zeros_like(self.master)
        self.exp_avg_sq = torch.zeros_like(self.master)
        flat = flatten_params(model)
        self.master[: self.spec.local_numel].copy_(
            flat[self.spec.start : self.spec.end].float()
        )
        self.step_count = 0
        self.comm = CommStats()
        if world_size > 1 and dist.is_available() and dist.is_initialized():
            if dist.get_rank() != rank or dist.get_world_size() != world_size:
                raise RuntimeError(
                    "process group rank/world does not match the optimizer"
                )

    def zero_grad(self) -> None:
        self.model.zero_grad(set_to_none=True)

    def _require_group(self) -> None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError(
                "Zero1Optimizer with world_size > 1 requires torch.distributed"
            )
        if dist.get_rank() != self.rank or dist.get_world_size() != self.world_size:
            raise RuntimeError(
                "process group rank/world does not match the optimizer"
            )

    def _validate_model(self) -> None:
        params = list(self.model.parameters())
        if len(params) != len(self._params):
            raise RuntimeError("model parameter count changed after optimizer construction")
        total = sum(parameter.numel() for parameter in params)
        if total != self.total_numel:
            raise RuntimeError("model parameter size changed after optimizer construction")
        for parameter, expected in zip(params, self._params):
            if parameter is not expected:
                raise RuntimeError("model parameter identity or order changed")
            if parameter.shape != expected.shape:
                raise RuntimeError("model parameter shapes changed after optimizer construction")
            if parameter.dtype != self.compute_dtype:
                raise RuntimeError("model parameter dtype changed after optimizer construction")
            if parameter.device != self.device:
                raise RuntimeError("model parameter device changed after optimizer construction")
            if not parameter.requires_grad:
                raise RuntimeError("model parameter became frozen after optimizer construction")

    def assert_state_finite(self, rank: int, step: int) -> None:
        names = ("master", "exp_avg", "exp_avg_sq")
        checks = [
            torch.isfinite(getattr(self, name)).all() for name in names
        ]
        if not bool(torch.stack(checks).all().item()):
            for name, check in zip(names, checks):
                if not bool(check.item()):
                    raise FloatingPointError(
                        f"non-finite optimizer state {name} at rank={rank} step={step}"
                    )

    def _copy_flat_to_params(self, flat: Tensor) -> None:
        with torch.no_grad():
            for parameter, (start, end) in zip(
                self._params, self._param_spans
            ):
                parameter.copy_(flat.narrow(0, start, end - start).view_as(parameter))

    def _reduce_scatter_gradients(self) -> Tensor:
        grad_padded = torch.empty(
            self.spec.padded_numel,
            dtype=self.compute_dtype,
            device=self.device,
        )
        if self.total_numel < self.spec.padded_numel:
            grad_padded[self.total_numel :].zero_()
        for parameter, (start, end) in zip(
            self._params, self._param_spans
        ):
            grad = parameter.grad
            if grad is None:
                grad_padded[start:end].zero_()
                continue
            if grad.dtype != parameter.dtype:
                raise ValueError(
                    f"gradient dtype {grad.dtype} does not match {parameter.dtype}"
                )
            if grad.device != parameter.device:
                raise ValueError(
                    f"gradient device {grad.device} does not match {parameter.device}"
                )
            grad_padded[start:end].copy_(grad.detach().reshape(-1))
        if self.world_size > 1:
            grad_shard = torch.empty(
                self.spec.shard_numel,
                dtype=self.compute_dtype,
                device=self.device,
            )
            dist.reduce_scatter_tensor(
                grad_shard, grad_padded, op=dist.ReduceOp.SUM
            )
            self.comm.reduce_scatter_calls += 1
            self.comm.reduce_scatter_bytes += (
                grad_padded.numel() * grad_padded.element_size()
            )
            return grad_shard
        return grad_padded.narrow(0, 0, self.spec.shard_numel)

    def _apply_adam_update(self, grad_shard: Tensor) -> None:
        grad_fp32 = grad_shard.to(torch.float32)
        if self.world_size > 1:
            grad_fp32.div_(self.world_size)

        self.step_count += 1
        beta1, beta2 = self.betas
        bias_correction1 = 1.0 - beta1**self.step_count
        bias_correction2 = 1.0 - beta2**self.step_count
        if self.weight_decay:
            grad_fp32.add_(self.master, alpha=self.weight_decay)
        self.exp_avg.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
        self.exp_avg_sq.mul_(beta2).addcmul_(
            grad_fp32, grad_fp32, value=1.0 - beta2
        )
        denominator = (
            self.exp_avg_sq.sqrt()
            .div_(math.sqrt(bias_correction2))
            .add_(self.eps)
        )
        self.master.addcdiv_(
            self.exp_avg,
            denominator,
            value=-self.lr / bias_correction1,
        )

    def _all_gather_parameters(self) -> None:
        if self.compute_dtype == torch.float32:
            param_shard = self.master
        else:
            param_shard = self.master.to(self.compute_dtype)
        if self.world_size > 1:
            full = torch.empty(
                self.spec.padded_numel,
                dtype=self.compute_dtype,
                device=self.device,
            )
            dist.all_gather_into_tensor(full, param_shard)
            self.comm.allgather_calls += 1
            self.comm.allgather_bytes += full.numel() * full.element_size()
        else:
            full = param_shard
        self._copy_flat_to_params(full[: self.total_numel])

    def step(self) -> None:
        self._validate_model()
        if self.world_size > 1 or (
            dist.is_available() and dist.is_initialized()
        ):
            self._require_group()
        grad_shard = self._reduce_scatter_gradients()
        self._apply_adam_update(grad_shard)
        self._all_gather_parameters()

    def state_nbytes(self) -> int:
        return (
            self.master.nbytes
            + self.exp_avg.nbytes
            + self.exp_avg_sq.nbytes
        )

    def local_state(self, flat_params: Tensor) -> RankState:
        """Snapshot this rank's checkpoint payload after an update."""
        if flat_params.numel() != self.total_numel:
            raise ValueError(
                f"flat params have {flat_params.numel()} elements, "
                f"expected {self.total_numel}"
            )
        param_fp16 = _tensor_bytes(
            flat_params.detach()[self.spec.start : self.spec.end]
            .cpu()
            .to(torch.float16)
            .contiguous()
        )
        if sys.byteorder != "little":
            halves = array("H")
            halves.frombytes(param_fp16)
            halves.byteswap()
            param_fp16 = halves.tobytes()
        offset = self.spec.local_numel
        return RankState(
            rank=self.rank,
            param_fp16=param_fp16,
            master_fp32=_tensor_fp32_array(self.master[:offset]),
            exp_avg_fp32=_tensor_fp32_array(self.exp_avg[:offset]),
            exp_avg_sq_fp32=_tensor_fp32_array(self.exp_avg_sq[:offset]),
            adam_step=self.step_count,
        )


def measure_memory(
    model: nn.Module, optimizer: Zero1Optimizer
) -> MemoryProfile:
    params_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
    )
    grads_bytes = sum(
        parameter.grad.numel() * parameter.grad.element_size()
        for parameter in model.parameters()
        if parameter.grad is not None
    )
    optimizer_bytes = optimizer.state_nbytes()
    formula_bytes = memory_formula_bytes(
        optimizer.total_numel, optimizer.world_size
    )
    return MemoryProfile(
        params_bytes=params_bytes,
        grads_bytes=grads_bytes,
        optimizer_bytes=optimizer_bytes,
        total_bytes=params_bytes + grads_bytes + optimizer_bytes,
        formula_bytes=formula_bytes,
        formula_ok=optimizer_bytes == formula_bytes,
    )


# ---------------------------------------------------------------------------
# Sharded checkpoint: wire format, atomic commit, load, and resume verify
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 1
SHARD_FORMAT_VERSION = 1
MAGIC = b"SHARD001"
MANIFEST_NAME = "manifest.json"
STEP_DIR_RE = re.compile(r"^step-(\d+)$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
MAX_MANIFEST_BYTES = 1 << 20
MAX_SHARD_HEADER_BYTES = 4096
PAYLOAD_BYTES_PER_ELEMENT = 14


def memory_formula_bytes(total_numel: int, world_size: int) -> int:
    return 12 * total_numel // world_size


def optimizer_shard_bytes(shard_numel: int) -> int:
    return 12 * shard_numel


class CheckpointError(Exception):
    """Base class for checkpoint failures."""


class ManifestError(CheckpointError, ValueError):
    """The manifest or a shard header violates the schema."""


class WorldSizeMismatchError(CheckpointError):
    """The checkpoint's world size differs from the resume request."""


class ShardIntegrityError(CheckpointError):
    """A shard is missing, corrupted, truncated, or mislabeled."""


class ResumeMismatchError(CheckpointError):
    """A loaded shard does not equal the in-memory snapshot."""


class CheckpointExistsError(CheckpointError):
    """A committed checkpoint already exists for the requested step."""


def _json_int(value: object, field: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ManifestError(f"{field} must be an integer >= {minimum}")
    return value


def _fsync_dir(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def encode_fp16(values: Iterable[float]) -> bytes:
    encoded = bytearray()
    for chunk in batched(values, 1024):
        try:
            encoded.extend(struct.pack(f"<{len(chunk)}e", *chunk))
        except (OverflowError, struct.error, TypeError) as exc:
            raise ValueError(
                "value cannot be encoded as IEEE-754 binary16"
            ) from exc
    return bytes(encoded)


@dataclass(frozen=True)
class RankState:
    rank: int
    param_fp16: bytes
    master_fp32: array
    exp_avg_fp32: array
    exp_avg_sq_fp32: array
    adam_step: int

    def __post_init__(self) -> None:
        if type(self.rank) is not int or self.rank < 0:
            raise ValueError("rank must be a non-negative integer")
        if not isinstance(self.param_fp16, bytes):
            raise ValueError("param_fp16 must be bytes")
        if self.param_fp16 and len(self.param_fp16) % 2:
            raise ValueError("param_fp16 length must be a multiple of 2")
        for name in ("master_fp32", "exp_avg_fp32", "exp_avg_sq_fp32"):
            values = getattr(self, name)
            if not isinstance(values, array) or values.typecode != "f":
                raise ValueError(f"{name} must be an array('f')")
        numel = len(self.master_fp32)
        if numel < 1:
            raise ValueError("rank state must not be empty")
        if len(self.param_fp16) != 2 * numel:
            raise ValueError("param_fp16 length does not match numel")
        if len(self.exp_avg_fp32) != numel or len(self.exp_avg_sq_fp32) != numel:
            raise ValueError("optimizer moment lengths do not match numel")
        if type(self.adam_step) is not int or self.adam_step < 1:
            raise ValueError("adam_step must be a positive integer")

    @property
    def numel(self) -> int:
        return len(self.master_fp32)

    def payload_bytes(self) -> bytes:
        return b"".join(
            (
                self.param_fp16,
                encode_fp32_le(self.master_fp32),
                encode_fp32_le(self.exp_avg_fp32),
                encode_fp32_le(self.exp_avg_sq_fp32),
            )
        )


def _first_nonfinite_rank_field(state: RankState) -> str | None:
    for name in ("master_fp32", "exp_avg_fp32", "exp_avg_sq_fp32"):
        values = getattr(state, name)
        if not all(math.isfinite(float(value)) for value in values):
            return f"{name} contains a non-finite value"
    if not all(
        math.isfinite(float(value[0]))
        for value in struct.iter_unpack("<e", state.param_fp16)
    ):
        return "param_fp16 contains a non-finite value"
    return None


@dataclass(frozen=True)
class ShardEntry:
    rank: int
    path: str
    sha256: str
    param_shard_offset: int
    param_shard_numel: int

    def __post_init__(self) -> None:
        if type(self.rank) is not int or self.rank < 0:
            raise ManifestError("shard rank must be a non-negative integer")
        if self.path != f"rank{self.rank}.bin":
            raise ManifestError(
                f"shard path {self.path!r} must be rank{self.rank}.bin"
            )
        if not isinstance(self.sha256, str) or not SHA256_RE.fullmatch(
            self.sha256
        ):
            raise ManifestError(
                "sha256 must be 64 lowercase hexadecimal characters"
            )
        if type(self.param_shard_offset) is not int or self.param_shard_offset < 0:
            raise ManifestError("param_shard_offset must be a non-negative integer")
        if type(self.param_shard_numel) is not int or self.param_shard_numel < 1:
            raise ManifestError("param_shard_numel must be a positive integer")

    def as_dict(self) -> ShardEntryDict:
        return {
            "rank": self.rank,
            "path": self.path,
            "sha256": self.sha256,
            "param_shard_offset": self.param_shard_offset,
            "param_shard_numel": self.param_shard_numel,
        }

    @classmethod
    def from_dict(cls, payload: object) -> ShardEntry:
        if not isinstance(payload, dict):
            raise ManifestError("manifest shard entry must be an object")
        required = {
            "rank",
            "path",
            "sha256",
            "param_shard_offset",
            "param_shard_numel",
        }
        if set(payload) != required:
            raise ManifestError(
                f"shard entry fields must be {sorted(required)}"
            )
        return cls(
            rank=_json_int(payload["rank"], "rank", 0),
            path=payload["path"] if isinstance(payload["path"], str) else "",
            sha256=payload["sha256"] if isinstance(payload["sha256"], str) else "",
            param_shard_offset=_json_int(
                payload["param_shard_offset"], "param_shard_offset", 0
            ),
            param_shard_numel=_json_int(
                payload["param_shard_numel"], "param_shard_numel", 1
            ),
        )


@dataclass(frozen=True)
class ShardManifest:
    world_size: int
    step: int
    param_numel: int
    shard_numel: int
    optimizer_bytes_per_rank: int
    adam_step: int
    shards: tuple[ShardEntry, ...]

    def __post_init__(self) -> None:
        if type(self.world_size) is not int or self.world_size < 1:
            raise ManifestError("world_size must be a positive integer")
        if type(self.step) is not int or self.step < 0:
            raise ManifestError("step must be a non-negative integer")
        if type(self.param_numel) is not int or self.param_numel < 1:
            raise ManifestError("param_numel must be a positive integer")
        if type(self.shard_numel) is not int or self.shard_numel < 1:
            raise ManifestError("shard_numel must be a positive integer")
        if (
            type(self.optimizer_bytes_per_rank) is not int
            or self.optimizer_bytes_per_rank < 1
        ):
            raise ManifestError(
                "optimizer_bytes_per_rank must be a positive integer"
            )
        if type(self.adam_step) is not int or self.adam_step < 1:
            raise ManifestError("adam_step must be a positive integer")
        if self.param_numel < self.world_size:
            raise ManifestError("param_numel must be at least world_size")
        expected_shard = ceil_div(self.param_numel, self.world_size)
        if self.shard_numel != expected_shard:
            raise ManifestError(
                f"shard_numel must be {expected_shard}, got {self.shard_numel}"
            )
        if self.optimizer_bytes_per_rank != optimizer_shard_bytes(
            self.shard_numel
        ):
            raise ManifestError(
                "optimizer_bytes_per_rank must be 12 * shard_numel"
            )
        try:
            entries = tuple(self.shards)
        except TypeError as exc:
            raise ManifestError("shards must be an iterable of ShardEntry") from exc
        if any(not isinstance(entry, ShardEntry) for entry in entries):
            raise ManifestError("shards must contain ShardEntry objects")
        if len(entries) != self.world_size:
            raise ManifestError(
                f"manifest needs {self.world_size} shards, got {len(entries)}"
            )
        if [entry.rank for entry in entries] != list(range(self.world_size)):
            raise ManifestError("manifest ranks must be contiguous from 0")
        lengths = partition_lengths(self.param_numel, self.world_size)
        offset = 0
        for entry, expected_length in zip(entries, lengths):
            if entry.param_shard_offset != offset:
                raise ManifestError(
                    f"rank {entry.rank} offset {entry.param_shard_offset} "
                    f"does not match contiguous offset {offset}"
                )
            if entry.param_shard_numel != expected_length:
                raise ManifestError(
                    f"rank {entry.rank} numel {entry.param_shard_numel} "
                    f"does not match canonical split {expected_length}"
                )
            offset += expected_length
        if offset != self.param_numel:
            raise ManifestError("shard lengths do not cover param_numel")

    def as_dict(self) -> ShardManifestDict:
        return {
            "schema_version": SCHEMA_VERSION,
            "world_size": self.world_size,
            "step": self.step,
            "param_numel": self.param_numel,
            "shard_numel": self.shard_numel,
            "optimizer_bytes_per_rank": self.optimizer_bytes_per_rank,
            "adam_step": self.adam_step,
            "shards": [entry.as_dict() for entry in self.shards],
        }

    def to_json(self) -> str:
        return json.dumps(self.as_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, raw: bytes) -> ShardManifest:
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError) as exc:
            raise ManifestError(f"invalid manifest JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ManifestError("manifest must be a JSON object")
        required = {
            "schema_version",
            "world_size",
            "step",
            "param_numel",
            "shard_numel",
            "optimizer_bytes_per_rank",
            "adam_step",
            "shards",
        }
        if set(payload) != required:
            raise ManifestError(
                f"manifest fields must be {sorted(required)}"
            )
        schema_version = _json_int(
            payload["schema_version"], "schema_version", 0
        )
        if schema_version != SCHEMA_VERSION:
            raise ManifestError("unsupported manifest schema_version")
        shards_payload = payload["shards"]
        if not isinstance(shards_payload, list):
            raise ManifestError("manifest shards must be a JSON array")
        return cls(
            world_size=_json_int(payload["world_size"], "world_size", 1),
            step=_json_int(payload["step"], "step", 0),
            param_numel=_json_int(payload["param_numel"], "param_numel", 1),
            shard_numel=_json_int(payload["shard_numel"], "shard_numel", 1),
            optimizer_bytes_per_rank=_json_int(
                payload["optimizer_bytes_per_rank"],
                "optimizer_bytes_per_rank",
                1,
            ),
            adam_step=_json_int(payload["adam_step"], "adam_step", 1),
            shards=tuple(ShardEntry.from_dict(item) for item in shards_payload),
        )


@dataclass(frozen=True)
class LoadedCheckpoint:
    manifest: ShardManifest
    ranks: tuple[RankState, ...]
    step_dir: Path

    def __post_init__(self) -> None:
        if len(self.ranks) != self.manifest.world_size:
            raise ValueError("loaded ranks do not match manifest world_size")

    @property
    def step(self) -> int:
        return self.manifest.step

    def flat_master_fp32(self) -> array:
        values = array("f")
        for rank in self.ranks:
            values.extend(rank.master_fp32)
        return values


def _step_dir_name(step: int) -> str:
    if type(step) is not int or step < 0:
        raise ValueError("step must be a non-negative integer")
    return f"step-{step:08d}"


def _step_dir(root: Path, step: int) -> Path:
    return root / _step_dir_name(step)


def _canonical_step(path: Path) -> int | None:
    match = STEP_DIR_RE.fullmatch(path.name)
    if match is None:
        return None
    step = int(match.group(1))
    if path.name != _step_dir_name(step):
        return None
    return step


def _committed_step_dirs(root: Path) -> list[tuple[int, Path]]:
    if not root.is_dir():
        return []
    committed: list[tuple[int, Path]] = []
    for child in root.iterdir():
        step = _canonical_step(child)
        if (
            step is None
            or child.is_symlink()
            or not child.is_dir()
            or not (child / MANIFEST_NAME).is_file()
        ):
            continue
        committed.append((step, child))
    committed.sort(key=lambda item: item[0])
    return committed


def _mkdir_durable(path: Path, *, reject_symlink_leaf: bool = False) -> None:
    if reject_symlink_leaf and path.is_symlink():
        raise CheckpointError(f"checkpoint path must not be a symlink: {path}")
    missing: list[Path] = []
    current = path
    while not current.exists():
        if current.is_symlink():
            raise CheckpointError(
                f"checkpoint path component must not be a symlink: {current}"
            )
        missing.append(current)
        if current.parent == current:
            break
        current = current.parent
    if not current.is_dir():
        raise CheckpointError(f"checkpoint path is not a directory: {current}")
    for directory in reversed(missing):
        try:
            directory.mkdir()
        except FileExistsError:
            if directory.is_symlink() or not directory.is_dir():
                raise CheckpointError(
                    f"checkpoint path is not a directory: {directory}"
                ) from None
        _fsync_dir(directory.parent)
    if reject_symlink_leaf and path.is_symlink():
        raise CheckpointError(f"checkpoint path must not be a symlink: {path}")


def _assert_step_not_older_than_committed(root: Path, step: int) -> None:
    committed = _committed_step_dirs(root)
    newer = [saved for saved, _ in committed if saved > step]
    if newer:
        raise CheckpointError(
            f"step {step} is older than committed step {max(newer)}"
        )


def _shard_header(
    state: RankState, step: int, offset: int
) -> ShardHeaderDict:
    return {
        "format_version": SHARD_FORMAT_VERSION,
        "rank": state.rank,
        "step": step,
        "param_shard_offset": offset,
        "param_shard_numel": state.numel,
        "adam_step": state.adam_step,
    }


def _shard_header_bytes(state: RankState, step: int, offset: int) -> bytes:
    header = json.dumps(
        _shard_header(state, step, offset), sort_keys=True
    ).encode("utf-8")
    if len(header) > MAX_SHARD_HEADER_BYTES:
        raise CheckpointError("shard header is too large")
    return MAGIC + struct.pack("<I", len(header)) + header


def _clear_shard_files(directory: Path) -> None:
    for path in directory.glob("rank*.bin*"):
        if path.is_file() or path.is_symlink():
            path.unlink()


def _write_temp_and_replace(
    temporary: Path, final: Path, data: bytes
) -> None:
    with open(temporary, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, final)


def write_rank_shard(
    directory: str | Path,
    step: int,
    state: RankState,
    total_numel: int,
    world_size: int,
) -> ShardEntry:
    """Write one rank-owned shard and fsync it; the manifest is not yet live."""

    if not isinstance(state, RankState):
        raise TypeError("state must be a RankState")
    if type(total_numel) is not int or total_numel < 1:
        raise ValueError("total_numel must be a positive integer")
    if type(world_size) is not int or world_size < 1:
        raise ValueError("world_size must be a positive integer")
    lengths = partition_lengths(total_numel, world_size)
    if state.rank >= world_size:
        raise ValueError("state rank is outside the world")
    if state.numel != lengths[state.rank]:
        raise ValueError(
            f"rank {state.rank} has {state.numel} elements, "
            f"expected {lengths[state.rank]}"
        )
    root = Path(directory)
    step_dir = _step_dir(root, step)
    if step_dir.is_symlink():
        raise CheckpointError(f"step path must not be a symlink: {step_dir}")
    if (step_dir / MANIFEST_NAME).exists():
        raise CheckpointExistsError(
            f"checkpoint already committed for step {step} at {step_dir}"
        )
    if step_dir.exists() and not step_dir.is_dir():
        raise CheckpointError(f"step path is not a directory: {step_dir}")
    _assert_step_not_older_than_committed(root, step)
    _mkdir_durable(step_dir, reject_symlink_leaf=True)
    offset = sum(lengths[: state.rank])
    final_path = step_dir / f"rank{state.rank}.bin"
    temporary = step_dir / f"rank{state.rank}.bin.tmp"
    # Only this rank's own leftovers are cleaned; another worker may own the
    # other files in the same step directory.
    if final_path.exists():
        final_path.unlink()
    if temporary.exists():
        temporary.unlink()
    prefix = _shard_header_bytes(state, step, offset)
    chunks: tuple[bytes | memoryview, ...] = (
        prefix,
        state.param_fp16,
        _fp32_le_view(state.master_fp32),
        _fp32_le_view(state.exp_avg_fp32),
        _fp32_le_view(state.exp_avg_sq_fp32),
    )
    expected_total = len(prefix) + PAYLOAD_BYTES_PER_ELEMENT * state.numel
    if sum(len(chunk) for chunk in chunks) != expected_total:
        raise CheckpointError("shard payload size does not match header")
    digest = hashlib.sha256()
    with open(temporary, "wb") as handle:
        for chunk in chunks:
            handle.write(chunk)
            digest.update(chunk)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, final_path)
    _fsync_dir(step_dir)
    return ShardEntry(
        rank=state.rank,
        path=final_path.name,
        sha256=digest.hexdigest(),
        param_shard_offset=offset,
        param_shard_numel=state.numel,
    )


def commit_manifest(
    directory: str | Path,
    step: int,
    entries: Sequence[ShardEntry],
    total_numel: int,
    world_size: int,
    adam_step: int,
) -> Path:
    """Atomically publish the manifest; this is the checkpoint commit point."""

    root = Path(directory)
    step_dir = _step_dir(root, step)
    if step_dir.is_symlink():
        raise CheckpointError(f"step path must not be a symlink: {step_dir}")
    if (step_dir / MANIFEST_NAME).exists():
        raise CheckpointExistsError(
            f"checkpoint already committed for step {step} at {step_dir}"
        )
    if not step_dir.is_dir():
        raise CheckpointError(f"step directory does not exist: {step_dir}")
    _assert_step_not_older_than_committed(root, step)
    if type(adam_step) is not int or adam_step < 1:
        raise ValueError("adam_step must be a positive integer")
    ordered = tuple(sorted(entries, key=lambda entry: entry.rank))
    if len(ordered) != world_size:
        raise ManifestError(
            f"manifest needs {world_size} entries, got {len(ordered)}"
        )
    lengths = partition_lengths(total_numel, world_size)
    offset = 0
    for entry, expected_length in zip(ordered, lengths):
        if entry.rank >= world_size:
            raise ManifestError("entry rank is outside the world")
        if entry.param_shard_offset != offset:
            raise ManifestError("entry offsets are not contiguous")
        if entry.param_shard_numel != expected_length:
            raise ManifestError("entry lengths do not match the canonical split")
        offset += expected_length
    manifest = ShardManifest(
        world_size=world_size,
        step=step,
        param_numel=total_numel,
        shard_numel=ceil_div(total_numel, world_size),
        optimizer_bytes_per_rank=optimizer_shard_bytes(
            ceil_div(total_numel, world_size)
        ),
        adam_step=adam_step,
        shards=ordered,
    )
    manifest_bytes = manifest.to_json().encode("utf-8")
    temporary = step_dir / (MANIFEST_NAME + ".tmp")
    _write_temp_and_replace(temporary, step_dir / MANIFEST_NAME, manifest_bytes)
    _fsync_dir(step_dir)
    return step_dir


def save_sharded(
    states: Sequence[RankState],
    directory: str | Path,
    step: int,
) -> Path:
    """Single-process convenience used by tests; rank 0 commits the manifest."""

    try:
        ordered = tuple(sorted(states, key=lambda state: state.rank))
    except (TypeError, AttributeError) as exc:
        raise ValueError("states must be a sequence of RankState") from exc
    if not ordered:
        raise ValueError("states must not be empty")
    if any(not isinstance(state, RankState) for state in ordered):
        raise ValueError("every state must be a RankState")
    world_size = len(ordered)
    if [state.rank for state in ordered] != list(range(world_size)):
        raise ValueError("state ranks must be contiguous from 0")
    total_numel = sum(state.numel for state in ordered)
    lengths = partition_lengths(total_numel, world_size)
    for state, expected in zip(ordered, lengths):
        if state.numel != expected:
            raise ValueError(
                f"rank {state.rank} has {state.numel} elements, "
                f"expected {expected}"
            )
    adam_steps = {state.adam_step for state in ordered}
    if len(adam_steps) != 1:
        raise ValueError("all ranks must have the same Adam step")

    root = Path(directory)
    step_dir = _step_dir(root, step)
    if step_dir.is_symlink():
        raise CheckpointError(f"step path must not be a symlink: {step_dir}")
    if (step_dir / MANIFEST_NAME).exists():
        raise CheckpointExistsError(
            f"checkpoint already committed for step {step} at {step_dir}"
        )
    _mkdir_durable(root)
    if step_dir.exists() and not step_dir.is_dir():
        raise CheckpointError(f"step path is not a directory: {step_dir}")
    _assert_step_not_older_than_committed(root, step)
    _mkdir_durable(step_dir, reject_symlink_leaf=True)
    _clear_shard_files(step_dir)

    entries = [
        write_rank_shard(root, step, state, total_numel, world_size)
        for state in ordered
    ]
    return commit_manifest(
        root,
        step,
        entries,
        total_numel,
        world_size,
        next(iter(adam_steps)),
    )


def _read_manifest(step_dir: Path) -> ShardManifest:
    path = step_dir / MANIFEST_NAME
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise CheckpointError(f"cannot stat manifest {path}: {exc}") from exc
    if size > MAX_MANIFEST_BYTES:
        raise ManifestError(f"manifest is larger than {MAX_MANIFEST_BYTES} bytes")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise CheckpointError(f"cannot read manifest {path}: {exc}") from exc
    return ShardManifest.from_json(raw)


def _resolve_checkpoint_dir(directory: str | Path) -> Path:
    root = Path(directory)
    if not root.exists():
        raise CheckpointError(f"checkpoint path does not exist: {root}")
    if not root.is_dir():
        raise CheckpointError(f"checkpoint path is not a directory: {root}")
    if (root / MANIFEST_NAME).is_file():
        return root
    committed = _committed_step_dirs(root)
    if not committed:
        raise CheckpointError(f"no committed checkpoint under {root}")
    return committed[-1][1]


def _header_int(header: dict[str, object], key: str, path: Path) -> int:
    value = header.get(key)
    if type(value) is not int:
        raise ShardIntegrityError(f"{path.name}: header {key} must be an integer")
    return value


def _read_exact(
    handle: Any, count: int, digest: Any, path: Path
) -> bytes:
    chunks: list[bytes] = []
    remaining = count
    while remaining:
        chunk = handle.read(remaining)
        if not chunk:
            raise ShardIntegrityError(f"{path.name}: shard is truncated")
        digest.update(chunk)
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_fp32_le(
    handle: Any, count: int, digest: Any, path: Path
) -> array:
    values = array("f")
    remaining = count * 4
    block = 1 << 20
    while remaining:
        chunk_size = min(remaining, block)
        chunk = _read_exact(handle, chunk_size, digest, path)
        values.frombytes(chunk)
        remaining -= chunk_size
    if sys.byteorder == "big":
        values.byteswap()
    return values


def _read_shard(
    path: Path, entry: ShardEntry, manifest: ShardManifest
) -> RankState:
    try:
        with open(path, "rb") as handle:
            digest = hashlib.sha256()
            prefix = _read_exact(handle, 12, digest, path)
            if prefix[:8] != MAGIC:
                raise ShardIntegrityError(f"{path.name}: bad shard magic")
            header_length = struct.unpack_from("<I", prefix, 8)[0]
            if not 0 < header_length <= MAX_SHARD_HEADER_BYTES:
                raise ShardIntegrityError(
                    f"{path.name}: invalid header length"
                )
            raw_header = _read_exact(handle, header_length, digest, path)
            try:
                header = json.loads(raw_header.decode("utf-8"))
            except (ValueError, RecursionError) as exc:
                raise ShardIntegrityError(
                    f"{path.name}: invalid shard header"
                ) from exc
            if not isinstance(header, dict):
                raise ShardIntegrityError(
                    f"{path.name}: shard header is not an object"
                )
            if _header_int(header, "format_version", path) != SHARD_FORMAT_VERSION:
                raise ShardIntegrityError(
                    f"{path.name}: unsupported shard format"
                )
            if _header_int(header, "rank", path) != entry.rank:
                raise ShardIntegrityError(
                    f"{path.name}: header rank does not match manifest rank {entry.rank}"
                )
            if _header_int(header, "step", path) != manifest.step:
                raise ShardIntegrityError(
                    f"{path.name}: header step does not match"
                )
            if (
                _header_int(header, "param_shard_offset", path)
                != entry.param_shard_offset
            ):
                raise ShardIntegrityError(
                    f"{path.name}: header offset does not match"
                )
            if (
                _header_int(header, "param_shard_numel", path)
                != entry.param_shard_numel
            ):
                raise ShardIntegrityError(
                    f"{path.name}: header numel does not match"
                )
            if _header_int(header, "adam_step", path) != manifest.adam_step:
                raise ShardIntegrityError(
                    f"{path.name}: header Adam step does not match"
                )

            numel = entry.param_shard_numel
            expected_size = 12 + header_length + PAYLOAD_BYTES_PER_ELEMENT * numel
            actual_size = os.fstat(handle.fileno()).st_size
            if actual_size != expected_size:
                raise ShardIntegrityError(
                    f"{path.name}: shard size {actual_size} != expected "
                    f"{expected_size} (truncated or trailing bytes)"
                )
            param = _read_exact(handle, 2 * numel, digest, path)
            master = _read_fp32_le(handle, numel, digest, path)
            exp_avg = _read_fp32_le(handle, numel, digest, path)
            exp_avg_sq = _read_fp32_le(handle, numel, digest, path)
            extra = handle.read(1)
            if extra:
                digest.update(extra)
                raise ShardIntegrityError(
                    f"{path.name}: trailing bytes in shard"
                )
            actual_digest = digest.hexdigest()
            if actual_digest != entry.sha256:
                raise ShardIntegrityError(
                    f"{path.name}: sha256 mismatch "
                    f"(expected {entry.sha256}, got {actual_digest})"
                )
            return RankState(
                rank=entry.rank,
                param_fp16=param,
                master_fp32=master,
                exp_avg_fp32=exp_avg,
                exp_avg_sq_fp32=exp_avg_sq,
                adam_step=manifest.adam_step,
            )
    except ShardIntegrityError:
        raise
    except OSError as exc:
        raise ShardIntegrityError(f"cannot read {path.name}: {exc}") from exc


def load_checkpoint(
    directory: str | Path, expected_world_size: int
) -> LoadedCheckpoint:
    """Load the newest committed checkpoint and verify every shard."""

    if type(expected_world_size) is not int or expected_world_size < 1:
        raise ValueError("expected_world_size must be a positive integer")
    step_dir = _resolve_checkpoint_dir(directory)
    manifest = _read_manifest(step_dir)
    match = STEP_DIR_RE.fullmatch(step_dir.name)
    if match is not None:
        dir_step = int(match.group(1))
        if step_dir.name != _step_dir_name(dir_step) or dir_step != manifest.step:
            raise ManifestError(
                f"checkpoint directory {step_dir.name} does not match "
                f"manifest step {manifest.step}"
            )
    if manifest.world_size != expected_world_size:
        raise WorldSizeMismatchError(
            f"checkpoint world_size={manifest.world_size} does not match "
            f"expected_world_size={expected_world_size}"
        )
    expected_paths = {entry.path for entry in manifest.shards}
    on_disk = {
        path.name
        for path in step_dir.iterdir()
        if path.is_file()
        and path.name.startswith("rank")
        and path.name.endswith(".bin")
    }
    if on_disk != expected_paths:
        missing = sorted(expected_paths - on_disk)
        unexpected = sorted(on_disk - expected_paths)
        raise ShardIntegrityError(
            f"shard set mismatch in {step_dir}: "
            f"missing={missing}, unexpected={unexpected}"
        )
    ranks = tuple(
        _read_shard(step_dir / entry.path, entry, manifest)
        for entry in manifest.shards
    )
    if len({state.adam_step for state in ranks}) != 1:
        raise ShardIntegrityError("shards disagree on the Adam step")
    return LoadedCheckpoint(manifest=manifest, ranks=ranks, step_dir=step_dir)


def verify_resume(
    directory: str | Path,
    expected: RankState,
    expected_world_size: int,
) -> LoadedCheckpoint:
    """Reload a checkpoint and compare one rank's payload byte-for-byte."""

    if not isinstance(expected, RankState):
        raise TypeError("expected must be a RankState")
    loaded = load_checkpoint(directory, expected_world_size)
    if expected.rank >= len(loaded.ranks):
        raise ResumeMismatchError(f"rank {expected.rank} is not in the checkpoint")
    actual = loaded.ranks[expected.rank]
    if actual.adam_step != expected.adam_step:
        raise ResumeMismatchError(
            f"rank {expected.rank}: Adam step {actual.adam_step} != {expected.adam_step}"
        )
    if (
        actual.param_fp16 != expected.param_fp16
        or actual.master_fp32 != expected.master_fp32
        or actual.exp_avg_fp32 != expected.exp_avg_fp32
        or actual.exp_avg_sq_fp32 != expected.exp_avg_sq_fp32
    ):
        raise ResumeMismatchError(
            f"rank {expected.rank}: checkpoint payload differs from snapshot"
        )
    return loaded


# ---------------------------------------------------------------------------
# Training worker, demo validation, and CLI
# ---------------------------------------------------------------------------


class ReplicaDivergenceError(RuntimeError):
    """Ranks no longer hold identical parameters."""


def assert_finite(
    loss: Tensor,
    model: nn.Module,
    rank: int,
    step: int,
    optimizer: Zero1Optimizer | None = None,
) -> None:
    if not bool(torch.isfinite(loss.detach()).all().item()):
        raise FloatingPointError(
            f"non-finite loss at rank={rank} step={step}"
        )
    checks: list[tuple[str, Tensor]] = []
    for name, parameter in model.named_parameters():
        checks.append(
            (f"parameter {name}", torch.isfinite(parameter).all())
        )
        if parameter.grad is not None:
            checks.append(
                (
                    f"gradient for {name}",
                    torch.isfinite(parameter.grad).all(),
                )
            )
    if checks and not bool(
        torch.stack([check for _, check in checks]).all().item()
    ):
        for label, check in checks:
            if not bool(check.item()):
                raise FloatingPointError(
                    f"non-finite {label} at rank={rank} step={step}"
                )
    if optimizer is not None:
        optimizer.assert_state_finite(rank, step)


def _batch_loss(model: nn.Module, inputs: Tensor, targets: Tensor) -> Tensor:
    logits = model(inputs)
    return F.cross_entropy(
        logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1)
    )


def _write_json(path: Path, payload: RankPayload) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


def _resolve_worker_device(config: RunConfig, rank: int) -> torch.device:
    if config.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but CUDA is unavailable")
        torch.cuda.set_device(rank)
        return torch.device(f"cuda:{rank}")
    return torch.device("cpu")


def _replicas_equal(
    param_norm: float,
    param_hash: str,
    device: torch.device,
    world_size: int,
) -> bool:
    if world_size == 1:
        return True
    packed = struct.pack("<d", param_norm) + bytes.fromhex(param_hash)
    local = torch.frombuffer(bytearray(packed), dtype=torch.uint8)
    if device.type != "cpu":
        local = local.to(device)
    gathered = torch.empty(
        world_size * len(packed), dtype=torch.uint8, device=device
    )
    dist.all_gather_into_tensor(gathered, local)
    raw = _tensor_bytes(gathered)
    width = len(packed)
    expected_digest = packed[8:]
    for index in range(world_size):
        row = raw[index * width : (index + 1) * width]
        if row[8:] != expected_digest:
            return False
        if abs(struct.unpack("<d", row[:8])[0] - param_norm) > 1e-12:
            return False
    return True


def _gather_fixed_bytes(
    payload: bytes, width: int, world_size: int, device: torch.device
) -> list[bytes]:
    buffer = torch.zeros(width, dtype=torch.uint8, device=device)
    if payload:
        local = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
        buffer[: len(payload)].copy_(local.to(device))
    gathered = torch.empty(
        world_size * width, dtype=torch.uint8, device=device
    )
    dist.all_gather_into_tensor(gathered, buffer)
    raw = _tensor_bytes(gathered)
    return [
        raw[index * width : (index + 1) * width].rstrip(b"\x00")
        for index in range(world_size)
    ]


def _snapshot_and_commit_checkpoint(
    rank: int,
    config: RunConfig,
    optimizer: Zero1Optimizer,
    flat: Tensor,
    checkpoint_dir: Path,
    device: torch.device,
) -> RankState:
    snapshot = optimizer.local_state(flat)
    step = config.checkpoint_step
    entry = write_rank_shard(
        checkpoint_dir,
        step,
        snapshot,
        PARAM_COUNT,
        config.world_size,
    )
    dist.barrier()
    entry_payload = json.dumps(entry.as_dict(), sort_keys=True).encode("utf-8")
    if len(entry_payload) > CHECKPOINT_ENTRY_BYTES:
        raise CheckpointError("checkpoint entry metadata is too large")
    gathered_entries = _gather_fixed_bytes(
        entry_payload, CHECKPOINT_ENTRY_BYTES, config.world_size, device
    )
    if rank == 0:
        entries: list[ShardEntry] = []
        for raw in gathered_entries:
            entries.append(ShardEntry.from_dict(json.loads(raw)))
        commit_manifest(
            checkpoint_dir,
            step,
            entries,
            PARAM_COUNT,
            config.world_size,
            snapshot.adam_step,
        )
    dist.barrier()
    return snapshot


def _collect_resume_failures(
    rank: int,
    world_size: int,
    device: torch.device,
    resume_error: Exception | None,
) -> list[tuple[int, str]]:
    error_text = (
        ""
        if resume_error is None
        else f"{type(resume_error).__name__}: {resume_error}"
    )
    if world_size == 1:
        return [(0, error_text)] if error_text else []
    error_bytes = error_text.encode("utf-8")[:4096]
    messages = _gather_fixed_bytes(error_bytes, 4096, world_size, device)
    failures = [
        (rank_index, message.decode("utf-8", errors="replace"))
        for rank_index, message in enumerate(messages)
    ]
    return [(index, message) for index, message in failures if message]


def _build_rank_payload(
    rank: int,
    config: RunConfig,
    count: int,
    pre_init_hash: str,
    post_init_hash: str,
    records: Sequence[StepRecordPayload],
    memory: MemoryProfile,
    comm: CommStats,
    resume_verified: bool,
    checkpoint_step: int,
    train_seconds: float,
    device: torch.device,
) -> RankPayload:
    return {
        "rank": rank,
        "world_size": config.world_size,
        "param_count": count,
        "pre_init_hash": pre_init_hash,
        "post_init_hash": post_init_hash,
        "records": list(records),
        "memory": memory.as_dict(),
        "comm": comm.as_dict(),
        "resume_verified": resume_verified,
        "checkpoint_step": checkpoint_step,
        "train_seconds": train_seconds,
        "device": str(device),
    }


def _train_worker(
    rank: int, config_dict: RunConfigDict, run_dir: str
) -> None:
    config = RunConfig(**config_dict)
    run_path = Path(run_dir)
    torch.set_num_threads(1)
    device = _resolve_worker_device(config, rank)

    dist.init_process_group(
        backend=config.backend,
        init_method=f"file://{run_path / 'rendezvous'}",
        rank=rank,
        world_size=config.world_size,
        timeout=timedelta(seconds=COLLECTIVE_TIMEOUT_S),
    )
    try:
        model = make_model(config.seed + rank).to(device)
        pre_init_hash = _state_digest_tensors(model.parameters())
        ddp = DDPBroadcast(model, rank, config.world_size)
        post_init_hash = _state_digest_tensors(model.parameters())

        count = parameter_count(model)
        if count != PARAM_COUNT:
            raise RuntimeError(
                f"model has {count} parameters, expected {PARAM_COUNT}"
            )
        if count % config.world_size:
            raise ValueError(
                f"parameter count {count} is not divisible by world_size "
                f"{config.world_size}; the 12P/N invariant requires exact shards"
            )
        optimizer = Zero1Optimizer(
            model, rank, config.world_size, lr=config.lr
        )

        corpus = make_corpus(config.data_seed, CORPUS_TOKENS)
        all_inputs, all_targets = make_batch(corpus, config.batch_size)
        local_batch = config.batch_size // config.world_size
        start = rank * local_batch
        stop = start + local_batch
        inputs = all_inputs[start:stop].to(device)
        targets = all_targets[start:stop].to(device)

        checkpoint_dir = run_path / "checkpoint"
        records: list[StepRecordPayload] = []
        memory: MemoryProfile | None = None
        snapshot: RankState | None = None
        train_started = time.perf_counter()
        loss = _batch_loss(model, inputs, targets)

        for step in range(1, config.steps + 1):
            optimizer.zero_grad()
            loss.backward()
            assert_finite(loss, model, rank, step, optimizer)
            if step == 1:
                memory = measure_memory(model, optimizer)
            optimizer.step()

            loss = _batch_loss(model, inputs, targets)
            assert_finite(loss, model, rank, step, optimizer)
            global_loss = ddp.mean(float(loss.detach()))

            param_norm = _parameter_norm(model.parameters())
            param_hash = _state_digest_tensors(model.parameters())
            replica_equal = _replicas_equal(
                param_norm, param_hash, device, config.world_size
            )
            if not replica_equal:
                raise ReplicaDivergenceError(
                    f"rank {rank} diverged at step {step}"
                )

            if step == config.checkpoint_step:
                snapshot = _snapshot_and_commit_checkpoint(
                    rank,
                    config,
                    optimizer,
                    flatten_params(model),
                    checkpoint_dir,
                    device,
                )

            record: StepRecordPayload = {
                "step": step,
                "loss": global_loss,
                "param_norm": param_norm,
                "param_hash": param_hash,
                "replica_equal": replica_equal,
                "checkpoint": step == config.checkpoint_step,
            }
            records.append(record)

        train_seconds = time.perf_counter() - train_started
        if snapshot is None or memory is None:
            raise RuntimeError("training completed without a checkpoint snapshot")

        resume_error: Exception | None = None
        try:
            verify_resume(checkpoint_dir, snapshot, config.world_size)
        except Exception as exc:  # noqa: BLE001 - report and fail through the group
            resume_error = exc
        failures = _collect_resume_failures(
            rank, config.world_size, device, resume_error
        )
        if failures:
            failing_rank, message = failures[0]
            raise CheckpointError(
                f"resume verification failed on rank {failing_rank}: {message}"
            ) from (resume_error if failing_rank == rank else None)

        payload = _build_rank_payload(
            rank,
            config,
            count,
            pre_init_hash,
            post_init_hash,
            records,
            memory,
            optimizer.comm,
            True,
            config.checkpoint_step,
            train_seconds,
            device,
        )
        _write_json(run_path / f"rank-{rank}.json", payload)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run_distributed(
    config: RunConfig, run_dir: str | Path
) -> list[RankPayload]:
    run_path = Path(run_dir).resolve()
    run_path.mkdir(parents=True, exist_ok=True)
    try:
        mp.spawn(
            _train_worker,
            args=(cast(RunConfigDict, asdict(config)), str(run_path)),
            nprocs=config.world_size,
            join=True,
        )
    except Exception as exc:  # noqa: BLE001 - preserve the child failure message
        raise RuntimeError(f"distributed training failed: {exc}") from exc
    payloads: list[RankPayload] = []
    for rank in range(config.world_size):
        path = run_path / f"rank-{rank}.json"
        if not path.is_file():
            raise RuntimeError(f"rank {rank} did not write {path.name}")
        payloads.append(cast(RankPayload, json.loads(path.read_text())))
    return payloads


def _finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        numeric = float(value)
    except OverflowError:
        return False
    return math.isfinite(numeric)


def _validate_payload_envelope(
    config: RunConfig, payloads: Sequence[RankPayload]
) -> tuple[list[RankPayload], list[str], bool]:
    failures: list[str] = []
    if len(payloads) != config.world_size:
        failures.append(
            f"expected {config.world_size} rank payloads, got {len(payloads)}"
        )
        return [], failures, False
    ordered = sorted(payloads, key=lambda payload: payload.get("rank", -1))
    if [payload.get("rank") for payload in ordered] != list(
        range(config.world_size)
    ):
        failures.append("rank payloads are not contiguous from 0")
        return [], failures, False
    for payload in ordered:
        if payload.get("world_size") != config.world_size:
            failures.append(f"rank {payload.get('rank')} world_size mismatch")
        if payload.get("param_count") != PARAM_COUNT:
            failures.append(f"rank {payload.get('rank')} parameter count mismatch")
        if len(payload.get("records", [])) != config.steps:
            failures.append(f"rank {payload.get('rank')} record count mismatch")
        if not payload.get("resume_verified"):
            failures.append(f"rank {payload.get('rank')} did not verify resume")
    if any(len(payload.get("records", [])) != config.steps for payload in ordered):
        return ordered, failures, False
    return ordered, failures, True


def _validate_step_records(
    ordered: Sequence[RankPayload],
) -> tuple[list[str], set[int]]:
    failures: list[str] = []
    invalid_steps: set[int] = set()
    records_by_rank = [payload.get("records", []) for payload in ordered]
    for rank, records in enumerate(records_by_rank):
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                failures.append(f"rank {rank} record {index + 1} is not an object")
                invalid_steps.add(index)
                continue
            if record.get("step") != index + 1:
                failures.append(
                    f"rank {rank} step field {record.get('step')!r} "
                    f"!= {index + 1}"
                )
                invalid_steps.add(index)
            for field in ("loss", "param_norm"):
                value = record.get(field)
                if not _finite_number(value):
                    failures.append(
                        f"rank {rank} {field} is not finite at step {index + 1}"
                    )
                    invalid_steps.add(index)
            param_hash = record.get("param_hash")
            if not isinstance(param_hash, str) or not SHA256_RE.fullmatch(
                param_hash
            ):
                failures.append(
                    f"rank {rank} invalid param_hash at step {index + 1}"
                )
                invalid_steps.add(index)
            if not isinstance(record.get("replica_equal"), bool):
                failures.append(
                    f"rank {rank} invalid replica_equal at step {index + 1}"
                )
                invalid_steps.add(index)
    return failures, invalid_steps


def _validate_loss_monotonicity(
    records_by_rank: Sequence[Sequence[dict[str, Any]]],
    invalid_steps: set[int],
) -> list[str]:
    failures: list[str] = []
    reference = records_by_rank[0] if records_by_rank else []
    losses = [
        float(record["loss"])
        if isinstance(record, dict) and _finite_number(record.get("loss"))
        else None
        for record in reference
    ]
    for step in range(1, len(losses)):
        previous = losses[step - 1]
        current = losses[step]
        if (
            previous is not None
            and current is not None
            and step not in invalid_steps
            and step - 1 not in invalid_steps
            and current > previous + LOSS_NOISE_TOLERANCE
        ):
            failures.append(
                f"loss not monotonic at step {step + 1}: "
                f"{current:.8f} > {previous:.8f}"
            )
    return failures


def _validate_cross_rank(
    ordered: Sequence[RankPayload],
    records_by_rank: Sequence[Sequence[dict[str, Any]]],
    invalid_steps: set[int],
    steps: int,
) -> list[str]:
    failures: list[str] = []
    for index in range(steps):
        if index in invalid_steps:
            continue
        ranks = [records[index] for records in records_by_rank]
        hashes = {record["param_hash"] for record in ranks}
        norms = [float(record["param_norm"]) for record in ranks]
        step_losses = [float(record["loss"]) for record in ranks]
        if len(hashes) != 1:
            failures.append(f"parameter hashes differ at step {index + 1}")
        if max(norms) - min(norms) > 1e-12:
            failures.append(f"parameter norms differ at step {index + 1}")
        if max(step_losses) - min(step_losses) > 1e-6:
            failures.append(f"losses differ across ranks at step {index + 1}")
        if not all(record["replica_equal"] is True for record in ranks):
            failures.append(f"replica flag false at step {index + 1}")
    return failures


def _validate_memory_profiles(
    config: RunConfig, ordered: Sequence[RankPayload]
) -> list[str]:
    failures: list[str] = []
    expected_optimizer = memory_formula_bytes(PARAM_COUNT, config.world_size)
    for payload in ordered:
        memory = payload.get("memory") or {}
        if memory.get("optimizer_bytes") != expected_optimizer:
            failures.append(
                f"rank {payload.get('rank')} optimizer bytes "
                f"{memory.get('optimizer_bytes')} != {expected_optimizer}"
            )
        if not memory.get("formula_ok"):
            failures.append(f"rank {payload.get('rank')} formula flag false")
    return failures


def _validate_loaded_checkpoint(
    config: RunConfig, loaded: LoadedCheckpoint
) -> list[str]:
    failures: list[str] = []
    if loaded.step != config.checkpoint_step:
        failures.append(
            f"checkpoint step {loaded.step} != {config.checkpoint_step}"
        )
    if loaded.manifest.param_numel != PARAM_COUNT:
        failures.append("checkpoint parameter count mismatch")
    if loaded.manifest.adam_step != config.checkpoint_step:
        failures.append("checkpoint Adam step mismatch")
    if len(loaded.manifest.shards) != config.world_size:
        failures.append("checkpoint shard count mismatch")
    if not (loaded.step_dir / MANIFEST_NAME).is_file():
        failures.append("checkpoint manifest is missing")
    for state in loaded.ranks:
        error = _first_nonfinite_rank_field(state)
        if error is not None:
            failures.append(f"rank {state.rank} checkpoint {error}")
    return failures


def validate_run(
    config: RunConfig,
    payloads: Sequence[RankPayload],
    checkpoint_dir: str | Path,
) -> list[str]:
    ordered, failures, can_continue = _validate_payload_envelope(
        config, payloads
    )
    if not can_continue:
        return failures
    record_failures, invalid_steps = _validate_step_records(ordered)
    failures.extend(record_failures)
    records_by_rank = [payload.get("records", []) for payload in ordered]
    failures.extend(
        _validate_loss_monotonicity(records_by_rank, invalid_steps)
    )
    failures.extend(
        _validate_cross_rank(
            ordered, records_by_rank, invalid_steps, config.steps
        )
    )
    failures.extend(_validate_memory_profiles(config, ordered))
    try:
        loaded = load_checkpoint(checkpoint_dir, config.world_size)
    except Exception as exc:  # noqa: BLE001 - surface the validation failure
        failures.append(f"checkpoint load failed: {exc}")
        return failures
    failures.extend(_validate_loaded_checkpoint(config, loaded))
    return failures


def _print_loss_curve(
    reference: Sequence[StepRecordPayload], config: RunConfig
) -> None:
    print(f"LOSS CURVE (global mean, {config.steps} steps)")
    print(
        f"{'step':>4} {'loss':>12} {'delta':>12} {'param_norm':>14} "
        f"{'replicas':>9} ckpt"
    )
    print("-" * 68)
    previous: float | None = None
    for record in reference:
        loss = float(record["loss"])
        delta = "     -" if previous is None else f"{loss - previous: .6e}"
        print(
            f"{int(record['step']):>4} {loss:>12.6f} {delta:>12} "
            f"{float(record['param_norm']):>14.8f} "
            f"{'same' if record['replica_equal'] else 'DIFF':>9} "
            f"{'CP' if record['checkpoint'] else ''}"
        )
        previous = loss
    print()


def _print_memory_profile(ordered: Sequence[RankPayload]) -> None:
    print("MEMORY PROFILE (persistent tensors after step 1 backward)")
    print(
        f"{'rank':>4} {'params_B':>9} {'grads_B':>9} {'optimizer_B':>11} "
        f"{'total_B':>9} {'formula_12P/N':>13} result"
    )
    print("-" * 76)
    for payload in ordered:
        memory = payload["memory"]
        print(
            f"{int(payload['rank']):>4} {int(memory['params_bytes']):>9} "
            f"{int(memory['grads_bytes']):>9} "
            f"{int(memory['optimizer_bytes']):>11} "
            f"{int(memory['total_bytes']):>9} "
            f"{int(memory['formula_bytes']):>13} "
            f"{'PASS' if memory['formula_ok'] else 'FAIL'}"
        )
    print()


def _print_manifest_summary(loaded: LoadedCheckpoint | None) -> None:
    print("CHECKPOINT MANIFEST")
    if loaded is None:
        print("unavailable")
    else:
        manifest = loaded.manifest
        print(
            f"world_size={manifest.world_size} step={manifest.step} "
            f"param_numel={manifest.param_numel} "
            f"shard_numel={manifest.shard_numel} adam_step={manifest.adam_step} "
            f"optimizer_bytes_per_rank={manifest.optimizer_bytes_per_rank}"
        )
        for entry in manifest.shards:
            print(
                f"rank{entry.rank} {entry.path} "
                f"numel={entry.param_shard_numel} "
                f"sha256={entry.sha256[:16]}..."
            )
        print(f"path={loaded.step_dir}")
    print()


def _print_resume_check(
    ordered: Sequence[RankPayload],
    loaded: LoadedCheckpoint | None,
    config: RunConfig,
) -> None:
    print("RESUME CHECK")
    for payload in ordered:
        print(
            f"rank{payload['rank']} "
            f"{'byte-equal' if payload['resume_verified'] else 'MISMATCH'}"
        )
    verified = loaded is not None and all(
        bool(payload.get("resume_verified")) for payload in ordered
    )
    print(
        f"RESUME VERIFIED ({len(ordered)}/{config.world_size} rank shards byte-equal)"
        if verified
        else f"RESUME NOT VERIFIED ({sum(bool(payload.get('resume_verified')) for payload in ordered)}/{config.world_size})"
    )
    print()


def _print_failures(failures: Sequence[str]) -> None:
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        print("CHECKS FAILED")
    else:
        print("ALL CHECKS PASSED")


def print_report(
    config: RunConfig,
    payloads: Sequence[RankPayload],
    loaded: LoadedCheckpoint | None,
    failures: Sequence[str],
) -> None:
    ordered = sorted(payloads, key=lambda payload: payload["rank"])
    reference = ordered[0]["records"] if ordered else []
    _print_loss_curve(reference, config)
    _print_memory_profile(ordered)
    _print_manifest_summary(loaded)
    _print_resume_check(ordered, loaded, config)
    _print_failures(failures)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train a 2-layer MiniGPT for 20 steps across simulated ranks with "
            "DDP init sync, ZeRO-1 optimizer sharding, and a byte-verified "
            "sharded checkpoint."
        )
    )
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--world-size", type=int, default=DEFAULT_WORLD_SIZE)
    parser.add_argument(
        "--checkpoint-step", type=int, default=DEFAULT_CHECKPOINT_STEP
    )
    parser.add_argument(
        "--checkpoint-root", type=Path, default=Path("checkpoints")
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--data-seed", type=int, default=DEFAULT_DATA_SEED)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--backend", choices=BACKENDS, default="gloo"
    )
    parser.add_argument("--device", choices=DEVICES, default="cpu")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = RunConfig(
            world_size=args.world_size,
            steps=args.steps,
            checkpoint_step=args.checkpoint_step,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            data_seed=args.data_seed,
            backend=args.backend,
            device=args.device,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if PARAM_COUNT % config.world_size:
        parser.error(
            "world_size must divide the 30144 model parameters so the "
            "12P/N memory formula is exact"
        )
    if config.device == "cuda":
        if not torch.cuda.is_available():
            parser.error("--device cuda requested but CUDA is not available")
        if torch.cuda.device_count() < config.world_size:
            parser.error(
                f"--world-size {config.world_size} requires at least "
                f"{config.world_size} CUDA devices"
            )

    root = args.checkpoint_root
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        parser.error(f"--checkpoint-root cannot be created: {exc}")
    if not root.is_dir():
        parser.error(f"--checkpoint-root is not a directory: {root}")
    run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=root)).resolve()
    checkpoint_dir = run_dir / "checkpoint"
    print(
        f"config world_size={config.world_size} steps={config.steps} "
        f"batch_size={config.batch_size} seq_len={SEQ_LEN} "
        f"d_model={D_MODEL} heads={N_HEADS} layers={N_LAYERS} "
        f"lr={config.lr} dtype=bf16 backend={config.backend} "
        f"device={config.device}"
    )
    print(f"run_dir={run_dir}")
    print(f"checkpoint={checkpoint_dir}")
    print()

    try:
        payloads = run_distributed(config, run_dir)
        failures = validate_run(config, payloads, checkpoint_dir)
        try:
            loaded = load_checkpoint(checkpoint_dir, config.world_size)
        except Exception as exc:  # noqa: BLE001 - report malformed checkpoint
            loaded = None
            failures.append(f"checkpoint load failed: {exc}")
    except Exception as exc:  # noqa: BLE001 - keep the demo self-terminating
        print(f"DEMO FAILED: {exc}", file=sys.stderr)
        return 1

    print_report(config, payloads, loaded, failures)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
