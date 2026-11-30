# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""JAX trainer: one ahead-of-time update over the hybrid mesh with no per-update host sync.

Every update runs two pinned executables. ``propose`` gathers the parameters once inside the
node (HSDP), runs the user's ``loss_sum`` over each accumulation microbatch on every device,
reduce-scatters the summed gradients inside the node and all-reduces them across nodes, divides
by ``max(global_valid_targets, 1)`` and applies the optimizer. ``select`` keeps the proposal when
the global count is positive and the old state otherwise (no whole-step ``lax.cond``, whose
predicate would reach the host), donating the old state. Selection is a separate executable so
the proposal's fp32 arithmetic is the same whichever state is kept.
"""

from __future__ import annotations

import gc
import itertools
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import NamedSharding, PartitionSpec

from .. import generator_tag
from .checkpoint import AsyncCheckpointer, restore_replica_zero, slot_directories, state_fingerprint
from .compile import CompiledProgram, aot_compile, program_identity, verify_agreement
from .dist import AXES, BATCH_SPEC, COUNT_SPEC, batch_sharding, count_sharding, replicated
from .feed import JaxDeviceFeed

if TYPE_CHECKING:
    from typing_extensions import Self

__all__ = ["AdamW", "JaxContext", "JaxTrainer", "JaxTraining", "Optimizer", "adamw"]

_RESERVED_METRICS = frozenset({"update", "loss", "valid_targets", "committed", "optimizer_step", "input_wait_s"})
_NAMESPACES = itertools.count()


class Optimizer(Protocol):
    """Optax-style gradient transformation: ``params + updates`` is the next parameter value."""

    def init(self, params: Any) -> Any: ...

    def update(self, grads: Any, state: Any, params: Any) -> tuple[Any, Any]: ...


class JaxContext(Protocol):
    """Attributes of the library's ``TrainContext`` that the JAX trainer reads."""

    parallel: str
    schema: Any           # SampleSchema: .fields with .name, .shape, .dtype
    microbatch: int
    accumulation: int
    seed: int
    node_rank: int
    mesh: Any             # jax.sharding.Mesh with axes ("replica", "fsdp")
    local_devices: Sequence[Any]


@dataclass
class JaxTraining:
    """What the user's ``build_training(ctx)`` returns for the JAX backend."""

    init_params: Callable[[jax.Array], Any]
    """PRNG key -> fp32 parameter pytree (traced under jit, so it may not read host state)."""
    loss_sum: Callable[[Any, dict[str, jax.Array], jax.Array], tuple[jax.Array, dict]]
    """(full params, one device's microbatch, key) -> (masked loss SUM, aux scalar sums)."""
    optimizer: Any
    """Optax-style object with ``init(params)`` and ``update(grads, state, params)``."""
    param_spec: Callable[[tuple, Any], PartitionSpec] | None = None
    """(key path, abstract leaf) -> spec using only ``None``/``"fsdp"``; None: replicate (ddp)
    or shard dim 0 over ``"fsdp"`` where divisible (hsdp)."""
    fields: tuple[str, ...] | None = None
    """Schema fields copied to the device; None copies every field."""


@dataclass(frozen=True)
class AdamW:
    """Decoupled-weight-decay Adam with fp32 moments (optax ``adamw`` semantics)."""

    learning_rate: float | Callable[[jax.Array], jax.Array] = 1e-4
    b1: float = 0.9
    b2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.01
    decay_mask: Callable[[Any], Any] | None = None
    """params -> pytree of Python bools; None decays every parameter."""

    def init(self, params: Any) -> dict[str, Any]:
        """Zero moments shaped like ``params`` and a zero step count."""
        return {"count": jnp.zeros((), jnp.int32), "mu": jax.tree.map(jnp.zeros_like, params),
                "nu": jax.tree.map(jnp.zeros_like, params)}

    def update(self, grads: Any, state: dict[str, Any], params: Any) -> tuple[Any, dict[str, Any]]:
        """Return ``(updates, next_state)``; a schedule sees the step count before this update."""
        count = state["count"] + 1
        mu = jax.tree.map(lambda m, g: self.b1 * m + (1 - self.b1) * g, state["mu"], grads)
        nu = jax.tree.map(lambda v, g: self.b2 * v + (1 - self.b2) * jnp.square(g), state["nu"], grads)
        steps = count.astype(jnp.float32)
        first, second = 1 - self.b1 ** steps, 1 - self.b2 ** steps
        rate = self.learning_rate(state["count"]) if callable(self.learning_rate) else self.learning_rate
        mask = jax.tree.map(lambda _: True, params) if self.decay_mask is None else self.decay_mask(params)

        def direction(m: jax.Array, v: jax.Array, p: jax.Array, decay: bool) -> jax.Array:
            value = (m / first) / (jnp.sqrt(v / second) + self.eps)
            if decay and self.weight_decay:
                value = value + self.weight_decay * p
            return (-rate * value).astype(p.dtype)

        updates = jax.tree.map(direction, mu, nu, params, mask)
        return updates, {"count": count, "mu": mu, "nu": nu}


def adamw(learning_rate: float | Callable[[jax.Array], jax.Array] = 1e-4, *, b1: float = 0.9, b2: float = 0.95,
          eps: float = 1e-8, weight_decay: float = 0.01, decay_mask: Callable[[Any], Any] | None = None) -> AdamW:
    """Built-in AdamW; the defaults are the frozen production reference settings."""
    return AdamW(learning_rate, b1, b2, eps, weight_decay, decay_mask)


class JaxTrainer:
    """Consume one ring per local device and train with no host-device sync inside ``step``.

    ``consumers[i]`` feeds ``ctx.local_devices[i]``. ``domains`` groups local lanes into NUMA
    domains with one transfer thread each (default: consecutive pairs) and ``domain_cpus`` pins
    those threads. Metrics are read on a background thread one ``metrics_interval`` late.
    ``mirror_cache`` (multi-node) copies host 0's compilation cache entries to every node.
    """

    def __init__(self, ctx: JaxContext, training: JaxTraining, consumers: Sequence[Any], *,
                 domains: Sequence[Sequence[int]] | None = None,
                 domain_cpus: Sequence[Sequence[int] | None] | None = None,
                 metrics_interval: int = 10, input_timeout_s: float | None = None,
                 mirror_cache: str | os.PathLike | None = None) -> None:
        if ctx.parallel not in ("ddp", "hsdp"):
            raise ValueError(f"parallel must be 'ddp' or 'hsdp', not {ctx.parallel!r}")
        if metrics_interval < 1 or min(ctx.microbatch, ctx.accumulation) < 1:
            raise ValueError("metrics interval and batch geometry must be positive")
        self.ctx = ctx
        self.training = training
        self.mesh = ctx.mesh
        self.devices = tuple(ctx.local_devices)
        self._consumers = tuple(consumers)
        if len(self._consumers) != len(self.devices):
            raise ValueError(f"need one consumer per local device ({len(self.devices)}), got {len(self._consumers)}")
        if tuple(self.mesh.axis_names) != AXES:
            raise ValueError(f"the mesh axes must be {AXES}")
        self._width = self.mesh.devices.size
        self._fsdp = self.mesh.shape["fsdp"]
        self._accumulation = ctx.accumulation
        self._input_timeout = input_timeout_s
        self.layout = _layout(ctx, training.fields)

        abstract = jax.eval_shape(self._init_state)
        for path, leaf in jax.tree_util.tree_leaves_with_path(abstract["params"]):
            if jnp.issubdtype(leaf.dtype, jnp.floating) and leaf.dtype != jnp.float32:
                raise ValueError(f"init_params must return fp32 parameters; {jax.tree_util.keystr(path)} is {leaf.dtype}")
        self.param_specs = _param_specs(abstract["params"], training.param_spec, ctx.parallel, self._fsdp)
        self.state_specs = {
            "params": self.param_specs,
            "opt": _optimizer_specs(abstract["opt"], abstract["params"], self.param_specs),
            "step": PartitionSpec(), "prng": PartitionSpec(),
        }
        self.state_shardings = jax.tree.map(lambda spec: NamedSharding(self.mesh, spec), self.state_specs,
                                            is_leaf=_is_spec)
        self._template = jax.tree.map(lambda leaf, sharding: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype,
                                                                                  sharding=sharding),
                                      abstract, self.state_shardings)
        self.programs = self._compile()
        self.identity = program_identity(self.programs, extra={
            "parallel": ctx.parallel, "mesh_shape": list(self.mesh.devices.shape),
            "microbatch": ctx.microbatch, "accumulation": ctx.accumulation,
            "fields": {name: [list(shape), np.dtype(dtype).name] for name, (shape, dtype) in self.layout.items()},
        })
        # Fail on any host whose executables differ before the first update collective.
        self.agreement = verify_agreement(self.identity, namespace=f"trainer-{next(_NAMESPACES)}",
                                          mirror_cache=mirror_cache)
        self.state = self.programs["init"]()
        self._feed = JaxDeviceFeed(batch_sharding(self.mesh), self.devices, layout=self.layout,
                                   domains=domains, domain_cpus=domain_cpus)
        self._late = _LateMetrics(metrics_interval)
        self._checkpointer = AsyncCheckpointer(slot=jax.process_index())
        self._last_update: int | None = None
        self._closed = False
        gc.collect()
        gc.freeze()

    # ----------------------------------------------------------------------------- surface

    def step(self, update: int) -> None:
        """Acquire every lane's loan for ``update``, start its copies and enqueue the update.

        Returns as soon as the update is enqueued, so the next update's transfers run while the
        device still computes this one.
        """
        loans: list[Any] = []
        try:
            for consumer in self._consumers:
                loans.append(consumer.acquire(timeout=self._input_timeout))
            for loan in loans:
                if loan.update != update or len(loan.anchor_counts) != self._accumulation:
                    raise ValueError(f"ring delivered update {loan.update} with {len(loan.anchor_counts)} "
                                     f"microbatches, expected update {update} with {self._accumulation}")
        except BaseException:
            for loan in loans:
                loan.release()
            raise
        transfer = self._feed.submit(loans)
        batch, counts = transfer.arrays()
        proposed, count, metrics = self.programs["propose"](self.state, batch, counts)
        self.state, metrics = self.programs["select"](self.state, proposed, count, metrics)
        self._late.submit(update, metrics, {"input_wait_s": transfer.input_wait_s})
        self._last_update = update

    def save(self, directory: str | os.PathLike, update: int) -> Future:
        """Snapshot the state on the device and write ``<directory>/slot-<node>/`` in the background.

        The snapshot is enqueued before this returns, so later updates may donate the state. The
        future resolves to this node's index document. A previous save is waited for first.
        """
        if self._last_update is not None and update != self._last_update:
            raise ValueError(f"save(update={update}) after step({self._last_update})")
        snapshot = self.programs["snapshot"](self.state)
        static = {
            "update": int(update), "generator": generator_tag(), "parallel": self.ctx.parallel,
            "mesh_shape": list(self.mesh.devices.shape), "jax": jax.__version__,
            "program_sha256": self.identity["sha256"],
        }

        def metadata(ready: Any) -> dict[str, Any]:
            return {**static, "optimizer_step": _host_scalar(ready["step"])}

        return self._checkpointer.submit(snapshot, Path(directory) / f"slot-{jax.process_index()}",
                                         metadata=metadata)

    def restore(self, directory: str | os.PathLike) -> dict[str, Any]:
        """Load a generation (every node's ``slot-*`` directory) onto this trainer's shardings.

        The current state is freed first to bound device memory; returns the saved metadata.
        The parallel mode and mesh may differ from the saving run.
        """
        self.boundary()
        self._checkpointer.wait()
        old, self.state = self.state, None
        for leaf in jax.tree.leaves(old):
            leaf.delete()
        state, indexes = restore_replica_zero(self._template, slot_directories(directory))
        metadata = indexes[0]["metadata"]
        if any(index["metadata"] != metadata for index in indexes):
            raise ValueError("checkpoint node indexes disagree on their metadata")
        if "optimizer_step" in metadata and _host_scalar(state["step"]) != metadata["optimizer_step"]:
            raise ValueError("restored optimizer step differs from the saved index")
        self.state = state
        self._last_update = metadata.get("update")
        self._late.reset()
        return metadata

    def boundary(self) -> None:
        """Wait for the device and the transfers, then read the latest interval's metrics."""
        jax.block_until_ready(self.state)
        self._feed.drain()
        self._late.flush()

    def metrics(self) -> dict[str, Any]:
        """Host values of the latest metrics read, one ``metrics_interval`` behind ``step``."""
        return self._late.latest()

    def fingerprint(self) -> str:
        """SHA-256 of parameters, optimizer state, step and PRNG key (synchronizes; for tests)."""
        return state_fingerprint(self.state)

    def close(self) -> None:
        """Finish pending writes and transfers and stop the helper threads."""
        if self._closed:
            return
        self._closed = True
        try:
            self._checkpointer.close()
        finally:
            try:
                self._feed.close()
            finally:
                self._late.close()
                gc.unfreeze()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------------- programs

    def _init_state(self) -> dict[str, Any]:
        root = jax.random.PRNGKey(self.ctx.seed)
        init_key, train_key = jax.random.split(root)
        params = self.training.init_params(init_key)
        return {"params": params, "opt": self.training.optimizer.init(params),
                "step": jnp.zeros((), jnp.int32), "prng": train_key}

    def _propose(self, state: dict[str, Any], batch: dict[str, jax.Array], counts: jax.Array,
                 *, guard: bool = True) -> tuple[dict[str, Any], jax.Array, dict[str, jax.Array]]:
        """Next state, global valid-target count and metrics; ``guard`` divides by ``max(count, 1)``."""
        step_key, next_key = jax.random.split(state["prng"])
        gradients = jax.shard_map(
            lambda params, key, local, valid: self._gradients(params, key, local, valid, guard),
            mesh=self.mesh, check_vma=False,
            in_specs=(self.param_specs, PartitionSpec(), {name: BATCH_SPEC for name in batch}, COUNT_SPEC),
            out_specs=(self.param_specs, PartitionSpec(), PartitionSpec(), PartitionSpec()),
        )
        grads, loss, aux, count = gradients(state["params"], step_key, batch, counts)
        updates, opt = self.training.optimizer.update(grads, state["opt"], state["params"])
        params = jax.tree.map(lambda p, u: (p + u).astype(p.dtype), state["params"], updates)
        return ({"params": params, "opt": opt, "step": state["step"] + 1, "prng": next_key},
                count, {"loss": loss, **aux})

    def _gradients(self, params: Any, key: jax.Array, batch: dict[str, jax.Array], counts: jax.Array,
                   guard: bool) -> tuple[Any, jax.Array, dict[str, jax.Array], jax.Array]:
        """Per-device body: one gather, local accumulation, one reduction, global normalization."""
        full = jax.tree.map(_gather, params, self.param_specs)
        device_key = jax.random.fold_in(key, lax.axis_index(AXES))

        def loss(p: Any, microbatch: dict[str, jax.Array], k: jax.Array) -> tuple[jax.Array, dict]:
            value, aux = self.training.loss_sum(p, microbatch, k)
            return jnp.asarray(value).astype(jnp.float32), dict(aux)

        first = jax.tree.map(lambda value: value[0], batch)
        _, aux_shape = jax.eval_shape(loss, full, first, device_key)
        for name, value in aux_shape.items():
            if name in _RESERVED_METRICS or jnp.ndim(value):
                raise ValueError(f"aux metric {name!r} must be a scalar with a name other than {sorted(_RESERVED_METRICS)}")

        def accumulate(carry: tuple, inputs: tuple) -> tuple[tuple, None]:
            loss_sum, grad_sum, aux_sum = carry
            index, microbatch = inputs
            (value, aux), grad = jax.value_and_grad(loss, has_aux=True)(
                full, microbatch, jax.random.fold_in(device_key, index))
            return (loss_sum + value, jax.tree.map(jnp.add, grad_sum, grad),
                    jax.tree.map(jnp.add, aux_sum, aux)), None

        initial = (jnp.zeros((), jnp.float32), jax.tree.map(jnp.zeros_like, full),
                   {name: jnp.zeros(value.shape, value.dtype) for name, value in aux_shape.items()})
        (loss_sum, grads, aux), _ = lax.scan(accumulate, initial, (jnp.arange(self._accumulation), batch))
        grads = jax.tree.map(_reduce, grads, self.param_specs)
        count = lax.psum(jnp.sum(counts, dtype=jnp.int32), AXES)
        scale = (jnp.maximum(count, 1) if guard else count).astype(jnp.float32)
        grads = jax.tree.map(lambda g: (g / scale).astype(g.dtype), grads)
        return grads, lax.psum(loss_sum, AXES) / scale, {name: lax.psum(v, AXES) for name, v in aux.items()}, count

    @staticmethod
    def _select(state: dict[str, Any], proposed: dict[str, Any], count: jax.Array,
                metrics: dict[str, jax.Array]) -> tuple[dict[str, Any], dict[str, jax.Array]]:
        keep = count > 0
        chosen = jax.tree.map(lambda new, old: jnp.where(keep, new, old), proposed, state)
        out = dict(metrics)
        out.update(loss=jnp.where(keep, metrics["loss"], jnp.zeros_like(metrics["loss"])), valid_targets=count,
                   committed=keep, optimizer_step=chosen["step"])
        return chosen, out

    @staticmethod
    def _snapshot(state: dict[str, Any]) -> dict[str, Any]:
        return jax.tree.map(jnp.copy, state)  # copy_p is never forwarded, so the buffers are new

    def _compile(self) -> dict[str, CompiledProgram]:
        rep = replicated(self.mesh)
        batch = {name: jax.ShapeDtypeStruct((shape[0], shape[1] * self._width, *shape[2:]), dtype,
                                            sharding=batch_sharding(self.mesh))
                 for name, (shape, dtype) in self.layout.items()}
        counts = jax.ShapeDtypeStruct((self._width,), jnp.int32, sharding=count_sharding(self.mesh))
        batch_in = {name: batch_sharding(self.mesh) for name in batch}
        programs = {
            "init": aot_compile("init", self._init_state, (), in_shardings=(), out_shardings=self.state_shardings),
            "propose": aot_compile("propose", self._propose, (self._template, batch, counts),
                                   in_shardings=(self.state_shardings, batch_in, count_sharding(self.mesh)),
                                   out_shardings=(self.state_shardings, rep, rep)),
        }
        _, count_shape, metric_shapes = jax.eval_shape(self._propose, self._template, batch, counts)
        count_in = jax.ShapeDtypeStruct(count_shape.shape, count_shape.dtype, sharding=rep)
        metrics_in = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=rep),
                                  metric_shapes)
        programs["select"] = aot_compile(
            "select", self._select, (self._template, self._template, count_in, metrics_in),
            in_shardings=(self.state_shardings, self.state_shardings, rep, rep),
            out_shardings=(self.state_shardings, rep), donate_argnums=(0,))
        programs["snapshot"] = aot_compile("snapshot", self._snapshot, (self._template,),
                                           in_shardings=(self.state_shardings,), out_shardings=self.state_shardings)
        return programs


class _LateMetrics:
    """Keep each interval's device metrics and read the previous interval's on a worker thread."""

    def __init__(self, interval: int) -> None:
        self.interval = interval
        self.skipped = 0
        self._saved: tuple | None = None
        self._tail: tuple | None = None  # the newest update, so a short run still reports at flush
        self._inflight: Future | None = None
        self._latest: dict[str, Any] = {}
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jax-metrics")

    def submit(self, update: int, device: Mapping[str, jax.Array], host: Mapping[str, Any]) -> None:
        self._tail = (update, device, dict(host))
        if (update + 1) % self.interval:
            return
        self._tail = None
        saved, self._saved = self._saved, (update, device, dict(host))
        if saved is None:
            return
        if self._inflight is not None:
            if not self._inflight.done():
                self.skipped += 1  # never wait on the trainer thread
                return
            self._inflight.result()
        self._inflight = self._worker.submit(self._read, saved)

    def flush(self) -> None:
        if self._inflight is not None:
            self._inflight.result()
            self._inflight = None
        saved, self._saved = self._saved, None
        if saved is not None:
            self._read(saved)
        tail, self._tail = self._tail, None
        if tail is not None:
            self._read(tail)

    def reset(self) -> None:
        self.flush()
        self._latest = {}

    def latest(self) -> dict[str, Any]:
        return dict(self._latest)

    def close(self) -> None:
        self._worker.shutdown(wait=True)

    def _read(self, saved: tuple) -> None:
        update, device, host = saved
        values = {name: _host_scalar(value) for name, value in device.items()}
        self._latest = {"update": update, **values, **host}


def _layout(ctx: JaxContext, names: Sequence[str] | None) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
    fields = {field.name: field for field in ctx.schema.fields}
    selected = tuple(fields) if names is None else tuple(names)
    missing = [name for name in selected if name not in fields]
    if missing or not selected:
        raise ValueError(f"JaxTraining.fields names unknown schema fields {missing}")
    layout = {}
    for name in selected:
        dtype = np.dtype(fields[name].dtype)
        if np.dtype(jax.dtypes.canonicalize_dtype(dtype)) != dtype:
            raise ValueError(f"field {name!r} is {dtype}, which JAX would narrow without jax_enable_x64; "
                             "leave it out of JaxTraining.fields or enable x64")
        layout[name] = ((ctx.accumulation, ctx.microbatch, *tuple(fields[name].shape)), dtype)
    return layout


def _param_specs(params: Any, choose: Callable[[tuple, Any], PartitionSpec] | None, parallel: str,
                 fsdp: int) -> Any:
    def spec(path: tuple, leaf: Any) -> PartitionSpec:
        if choose is not None:
            value = choose(path, leaf)
        elif parallel == "hsdp" and fsdp > 1 and leaf.ndim and leaf.shape[0] % fsdp == 0:
            value = PartitionSpec("fsdp")
        else:
            value = PartitionSpec()
        name = jax.tree_util.keystr(path)
        if not isinstance(value, PartitionSpec) or len(value) > leaf.ndim:
            raise ValueError(f"param_spec for {name} must be a PartitionSpec of at most {leaf.ndim} entries")
        axes = [axis for axis in value if axis is not None]
        if axes not in ([], ["fsdp"]):
            raise ValueError(f"param_spec for {name} may shard one dimension over 'fsdp' only, got {value}")
        if axes and leaf.shape[tuple(value).index("fsdp")] % fsdp:
            raise ValueError(f"{name} dimension {tuple(value).index('fsdp')} is not divisible by fsdp={fsdp}")
        return value

    return jax.tree_util.tree_map_with_path(spec, params)


def _optimizer_specs(opt: Any, params: Any, param_specs: Any) -> Any:
    """Give every optimizer subtree shaped like the parameters the parameter specs."""
    structure = jax.tree.structure(params)
    param_leaves = jax.tree.leaves(params)
    spec_leaves = jax.tree.leaves(param_specs, is_leaf=_is_spec)

    def mirrors(node: Any) -> bool:
        return jax.tree.structure(node) == structure

    nodes, tree = jax.tree_util.tree_flatten(opt, is_leaf=mirrors)
    specs = []
    for node in nodes:
        if mirrors(node):
            leaves = jax.tree.leaves(node)
            specs.append(jax.tree.unflatten(structure, [
                spec if leaf.shape == param.shape else PartitionSpec()
                for leaf, param, spec in zip(leaves, param_leaves, spec_leaves, strict=True)]))
        else:
            specs.append(PartitionSpec())
    return jax.tree.unflatten(tree, specs)


def _gather(value: jax.Array, spec: PartitionSpec) -> jax.Array:
    if "fsdp" in tuple(spec):
        return lax.all_gather(value, "fsdp", axis=tuple(spec).index("fsdp"), tiled=True)
    return value


def _reduce(grad: jax.Array, spec: PartitionSpec) -> jax.Array:
    """Sum one device's full gradient into its shard: inside the node first, then across nodes."""
    if "fsdp" in tuple(spec):
        shard = lax.psum_scatter(grad, "fsdp", scatter_dimension=tuple(spec).index("fsdp"), tiled=True)
        return lax.psum(shard, "replica")
    return lax.psum(grad, AXES)


def _is_spec(value: Any) -> bool:
    return isinstance(value, PartitionSpec)


def _host_scalar(value: jax.Array) -> Any:
    return np.asarray(value.addressable_data(0)).item()
