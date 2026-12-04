# Examples by level

Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.

Complete runnable versions live in the package's `examples/` directory. `airdream-train init <dir> --preset ...` copies them.

## Level 1: AirDream data, PyTorch (`examples/airdream_torch/`)

`train.py` (shortened):

```python
from airdream_train.torch import TorchTraining, TrainContext

def masked_squared_error(model, batch):
    """Masked SUM of squared errors. The library divides by the global valid-target count."""
    error = torch.where(batch["action_mask"], model(batch).float() - batch["actions"], 0.0)
    return error.square().sum()

def build_training(ctx: TrainContext) -> TorchTraining:
    # batch fields (per sample): frames uint8 (cameras, history, 224, 224, 3), observation_mask,
    # state float32 (34,), state_mask, actions float32 (16, 34), action_mask
    model = MyPolicy(**ctx.options).to(ctx.device)          # [model] table of run.toml
    return TorchTraining(
        model=model,
        optimizer=lambda params: torch.optim.AdamW(params, lr=ctx.options.get("lr", 1e-4)),
        loss_sum=masked_squared_error,
        shard_modules=lambda root: tuple(root.blocks),       # HSDP units; ignored for DDP
    )
```

Rules for the model code:
- Convert frames to float on the GPU: `batch["frames"].float() / 255`.
- Never call `.item()` or `.cpu()` inside `forward` or `loss_sum`.

The JAX version (`examples/airdream_jax/train.py`):

```python
from airdream_train.jax import JaxTraining, adamw

def build_training(ctx) -> JaxTraining:
    def init_params(key):                 # PRNG key -> fp32 parameter pytree
        ...
    def loss_sum(params, batch, key):     # -> (masked sum, {"name": scalar, ...})
        ...
    return JaxTraining(init_params, loss_sum, adamw(lr=1e-4),
                       fields=("frames", "observation_mask", "state", "state_mask",
                               "actions", "action_mask"))   # int64 observation_ns is not sent
```

## Level 2a: your own arrays as TAR shards (`examples/tarsamples_torch/`)

Convert the data once on gpu01:

```python
from airdream_train.datasets.tarsamples import write_shards
from airdream_train.pipeline.schema import Field, SampleSchema

schema = SampleSchema((Field("x", (16,), "float32"), Field("y", (4,), "float32"),
                       Field("mask", (4,), "bool")))
def samples():                       # replace with a loop over your data
    for x, y, mask in my_source():
        yield {"x": x, "y": y, "mask": mask}
write_shards(samples(), "shards", schema, target_bytes=3_000_000_000)   # about 3 GB TARs
```

`run.toml`:

```toml
[data]
format = "tarsamples"
archive_root = "/data/$USER/my-dataset/shards"   # copy shards/ here unchanged
chunk = 1
units = 32                                       # units x chunk = microbatch

[data.options]
schema = [{ name = "x", shape = [16], dtype = "float32" },
          { name = "y", shape = [4], dtype = "float32" },
          { name = "mask", shape = [4], dtype = "bool" }]

[data.index]
path = "run-index.rpi"
local_root = "shards"                            # local mirror used by `index` and `local`
```

Then run `airdream-train index`, `local`, `plan`, `package` and `submit` as in Level 1.

Shard guidelines:
- Make shards 1–6 GB.
- Keep images `uint8`.
- Store already-compressed media as-is, without another compression layer.
- Mix sources across shards, or give each source its own top directory and set `source = "{dir}"`.

## Level 2b: a custom decoder (`examples/custom_format/my_format.py`)

```python
class MyReader:
    def valid_targets(self, unit) -> int:            # host-known count, before decoding
        return unit.count
    def decode(self, unit, out) -> None:             # out[name].shape == (unit.count, *field.shape)
        rows = unit.samples()                        # sample numbers inside the segment
        out["x"][:] = self._rows[rows.start:rows[-1] + 1:rows.step]
    def close(self) -> None: ...

class MyFormat:                                      # run.toml: format = "my_format:MyFormat"
    name = "my-format"
    def __init__(self, width=16): self.width = width # [data.options] become keyword arguments
    def schema(self):
        return SampleSchema((Field("x", (self.width,), "float32"),))
    def prepare(self, pack, tar_path, out_dir, reserve):   # once per staged pack
        reserve(nbytes); write_mmap_arrays(out_dir)          # charge the scratch ledger first
    def open(self, pack, tar_path, prepared_dir):            # inside decode workers
        return MyReader(...)
```

Contract:
- Picklable.
- No torch or JAX imports.
- Writes only below `out_dir`.
- Never touches Ceph.
- Fills every row it is given.

Supply a run-index builder in `[data.index] builder` that describes the packs, segments and samples. `airdream_train.datasets.tarsamples.build_tar_index` is the reference builder.

Make decode fast:
- Do the expensive per-pack work once in `prepare`.
- Seek directly with `MemberView`.
- Write straight into `out`.
- Use C > 1 to share decoded work between neighbouring samples.

## Level 3: primitives in your own loop

Stage packs at the shared Ceph cap, verified and leased:

```python
from airdream_train.core.rates import RateController
from airdream_train.core.staging import PackInput, PackStager

rate = RateController(node_count=N, ceph_capacity_bytes_per_s=None, job_cap_override_bps=500_000_000)
stager = PackStager("/data/AirDream-Dataset", os.environ["LOCAL_SCRATCH"] + "/packs",
                    data_budget_bytes=300 * 10**9, rate=rate, streams=2, node_rank=node_rank)
future = stager.submit(PackInput(pack_id, relative_path, size, sha256))   # starts the copy in the background
with stager.lease(pack_id) as local_tar:          # waits until verified; protected from eviction
    train_on(local_tar)
stager.mark_exhausted(pack_id)                    # becomes cache, evicted LRU when space is needed
```

Publish a checkpoint (every node uploads its slot, then the coordinator commits):

```python
from airdream_train.core.checkpoint import CheckpointPublisher
from airdream_train.core.quota import ceph_upload_reservation

publisher = CheckpointPublisher(scratch + "/publish", "/data/$USER/myrun", rate,
                                reserve_upload=ceph_upload_reservation("/data/$USER/myrun", attempt_id, slot))
obj = publisher.upload(run_id, attempt_id, generation, slot, scratch + f"/ckpt/{generation}",
                       verify_on_commit=True)
# coordinator, after collecting every node's obj and cursor:
publisher.commit(run_id, attempt_id, generation, expected_slots=range(N), objects=objs,
                 cursors=cursors, config=config)
latest = publisher.latest_manifest(run_id)        # resume from committed generations only
```

With `verify_on_commit=True`, the coordinator reads back and checks each archive
once before committing the manifest. Publish periodic checkpoints in the background
while training continues. During a planned stop, wait for the final manifest before
exiting. Slurm utilization cancellation sends `SIGTERM` and can interrupt publication,
so resume from the latest committed generation after a cancellation.

Other primitives:
- `core.supervisor.supervise`: a per-node process tree that owns signals and fails fast.
- `core.stop.StopServer` and `agree_stop`: the stop update is agreed over TCP and read from shared memory.
- `core.nccl.parse_node_logs` and `verify_reports`: reject `NET/Socket` and missing GDR.
- `core.topology.compute_layout`: the CPU and NUMA layout.
