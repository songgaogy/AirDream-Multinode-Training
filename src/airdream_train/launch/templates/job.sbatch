#!/bin/bash
# Multi-node training batch script of airdream-train (@GENERATOR@), rendered by `airdream-train submit`.
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
#
# Submit through lab-submit on gpu01 (the CLI prints the exact command):
#   lab-submit --kind gpu -- --parsable job.sbatch PROJECT VERSION RUN_SPEC_SHA256 \
#       [--environment ARCHIVE] [--resume MANIFEST SHA256] [--updates N]
# PROJECT is the owned Ceph project (the run's [checkpoint] destination). One bootstrap step
# stages and verifies the pinned archives into each node's empty $LOCAL_SCRATCH; one training
# step runs one node supervisor per node. The supervisors handle SIGUSR1 (sent to the step
# tasks, without B:), agree the stop update, publish the final generation and their output
# archives; this script then writes SUCCESS and job-status.txt into the attempt directory.
@SBATCH_DIRECTIVES@
set -euo pipefail
umask 077

usage() {
    printf 'Usage: %s PROJECT VERSION RUN_SPEC_SHA256 [--environment ARCHIVE] [--resume MANIFEST SHA256] [--updates N]\n' "$0" >&2
}
if (( $# < 3 )); then usage; exit 2; fi
project=$1 version=$2 spec_sha=$3
shift 3
resume= resume_sha= environment_archive= updates= attempt=
while (( $# )); do
    case "$1" in
        --resume)
            (( $# >= 3 )) || { usage; exit 2; }
            resume=$2 resume_sha=$3
            shift 3 ;;
        --environment)
            (( $# >= 2 )) || { usage; exit 2; }
            environment_archive=$2
            shift 2 ;;
        --updates)
            (( $# >= 2 )) || { usage; exit 2; }
            [[ $2 =~ ^[1-9][0-9]*$ ]] || { usage; exit 2; }
            updates=$2
            shift 2 ;;
        *) printf 'Unknown argument %s\n' "$1" >&2; exit 2 ;;
    esac
done

finish() {
    local rc=$?
    trap - EXIT
    if [[ -n $attempt && -d $attempt ]]; then
        printf 'job_id=%s\nexit_code=%s\nnodes=%s\n' "$SLURM_JOB_ID" "$rc" "${SLURM_JOB_NUM_NODES:-}" \
            > "$attempt/.job-status.txt.partial" && mv -T -- "$attempt/.job-status.txt.partial" "$attempt/job-status.txt"
    fi
    exit "$rc"
}
trap finish EXIT

account=$(id -un)
[[ $project == "/data/$account/"* && $(realpath -e -- "$project") == "$project" && -O $project ]]
[[ $version =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && $spec_sha =~ ^[0-9a-f]{64}$ ]]
[[ $SLURM_JOB_ID =~ ^[0-9]+$ && $SLURM_JOB_NUM_NODES =~ ^[1-6]$ && $SLURM_NTASKS == "$SLURM_JOB_NUM_NODES" ]]
if [[ -n $resume || -n $resume_sha ]]; then
    [[ $resume == "$project/runs/"* && $(realpath -e -- "$resume") == "$resume" && $resume_sha =~ ^[0-9a-f]{64}$ ]]
fi
package="$project/packages/$version"
[[ $(realpath -e -- "$package") == "$package" && -f $package/run-spec.json && -f $package/code.tar.zst ]]
environment_archive=${environment_archive:-$package/environment.tar.zst}
[[ $environment_archive == "/data/$account/"* && $(realpath -e -- "$environment_archive") == "$environment_archive" && -f $environment_archive ]]
mkdir -p -- "$project/attempts"
mkdir -- "$project/attempts/$SLURM_JOB_ID"
attempt="$project/attempts/$SLURM_JOB_ID"
printf 'Attempt directory %s\n' "$attempt"

export PATH=/usr/sbin:/usr/bin:/sbin:/bin
if [[ -x /opt/slurm-21.08.5/bin/srun ]]; then export PATH=/opt/slurm-21.08.5/bin:$PATH; fi  # compute nodes
unset BASH_ENV ENV PYTHONPATH PYTHONHOME PYTHONUSERBASE PYTHONSTARTUP LD_PRELOAD LD_LIBRARY_PATH VIRTUAL_ENV
unset HTTPS_PROXY HTTP_PROXY ALL_PROXY https_proxy http_proxy all_proxy
export SLURM_EXPORT_ENV=ALL PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
allocation=$(timeout 10s scontrol show job -o "$SLURM_JOB_ID")
[[ $allocation =~ MinTmpDiskNode=([0-9]+)([KMGTP]?) ]]
requested_tmp=${BASH_REMATCH[1]}
case "${BASH_REMATCH[2]}" in
    K) requested_tmp_bytes=$((requested_tmp * 1024));;
    ''|M) requested_tmp_bytes=$((requested_tmp * 1024**2));;
    G) requested_tmp_bytes=$((requested_tmp * 1024**3));;
    T) requested_tmp_bytes=$((requested_tmp * 1024**4));;
    *) exit 2;;
esac
requested=0
trap 'requested=1; touch -- "$attempt/STOP_REQUESTED"' USR1
trap 'touch -- "$attempt/STOP_REQUESTED"' TERM

read -r -d '' stage <<'STAGE' || true
set -euo pipefail
umask 077
package=$1 spec_sha=$2 resume=$3 resume_sha=$4 requested_tmp_bytes=$5 environment_archive=$6
[[ $LOCAL_SCRATCH == "/scratch/jobs/$SLURM_JOB_ID" && -d $LOCAL_SCRATCH && ! -L $LOCAL_SCRATCH ]]
work="$LOCAL_SCRATCH/airdream"
mkdir -- "$work" "$work/env" "$work/code" "$work/tmp" "$work/cache" "$work/output"
cd -- "$work"
export TMPDIR="$work/tmp"

/usr/bin/python3 -I - "$package" "$spec_sha" "$resume" "$resume_sha" "$requested_tmp_bytes" "$environment_archive" <<'PY'
import hashlib
import json
import os
import sys
import time
from pathlib import Path

package, spec_sha, resume, resume_sha, requested_tmp_bytes, environment_archive = sys.argv[1:]
package = Path(package)

def control(source, expected, local, limit):
    with source.open("rb") as incoming:
        data = incoming.read(limit + 1)
    if len(data) > limit or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Control file size or digest mismatch: {source.name}")
    Path(local).write_bytes(data)
    return data

spec = json.loads(control(package / "run-spec.json", spec_sha, "run-spec.json", 65_536))
nodes = int(os.environ["SLURM_JOB_NUM_NODES"])
if spec["placement"]["nodes"] != nodes:
    raise ValueError("The run specification's node count differs from Slurm")
config = spec["ceph"]
if not isinstance(config["capacity_source"], str) or not config["capacity_source"].strip():
    raise ValueError("A Ceph cap requires its administrator provenance")
ceiling = nodes * 500_000_000
capacity = config["designed_read_capacity_bps"]
override = config.get("job_cap_override_bps")
if capacity is None and override is None:
    raise ValueError("A designed capacity or explicit administrator aggregate cap is required")
if capacity is not None:
    if type(capacity) is not int or capacity < 1:
        raise ValueError("The Ceph designed capacity must be a positive integer")
    ceiling = min(ceiling, capacity * 33 // 100)
if override is not None:
    if type(override) is not int or override < nodes:
        raise ValueError("Invalid explicit aggregate job cap")
    ceiling = min(ceiling, override)
rate = ceiling // nodes
if rate < 1:
    raise ValueError("The run specification allows no archive staging")
if resume:
    control(Path(resume), resume_sha, "resume-manifest.json", 1 << 20)

archives = spec["archives"]
names = ["environment.tar.zst", "code.tar.zst"]
if set(archives) != set(names):
    raise ValueError("The run specification must pin exactly the environment and code archives")
available = os.statvfs(".")
scratch_available = available.f_frsize * available.f_bavail
scratch_total = available.f_frsize * available.f_blocks
scratch_budget = spec["budgets"]["scratch_bytes"]
controller_scratch = int(requested_tmp_bytes)
print(f"Scratch grant on {os.environ['SLURMD_NODENAME']}: controller={controller_scratch} "
      f"filesystem={scratch_total} available={scratch_available} pinned={scratch_budget}", flush=True)
if scratch_budget > min(controller_scratch, scratch_available):
    raise ValueError("Slurm scratch grant after bootstrap metadata is smaller than the pinned budget")
sources = {"environment.tar.zst": Path(environment_archive), "code.tar.zst": package / "code.tar.zst"}
if sum(source.stat().st_size for source in sources.values()) >= scratch_budget:
    raise ValueError("The compressed package lacks scratch headroom")

next_read = time.monotonic()
for name, source in sources.items():
    if source.resolve() != source:
        raise ValueError(f"Archive is not a direct path: {name}")
    digest = hashlib.sha256()
    with source.open("rb", buffering=0) as incoming, Path(name).open("xb") as outgoing:
        remaining = os.fstat(incoming.fileno()).st_size
        while remaining:
            size = min(4 << 20, remaining)
            now = time.monotonic()
            next_read = max(next_read, now) + size / rate
            time.sleep(max(0, next_read - now))
            data = incoming.read(size)
            if len(data) != size:
                raise IOError(f"Short archive read: {name}")
            digest.update(data)
            outgoing.write(data)
            remaining -= len(data)
    if digest.hexdigest() != archives[name]:
        raise ValueError(f"Archive digest mismatch: {name}")
Path("bootstrap-rate.txt").write_text(f"{rate}\n")
PY
tar --use-compress-program=zstd -xf environment.tar.zst -C env
tar --use-compress-program=zstd -xf code.tar.zst -C code
unlink environment.tar.zst
unlink code.tar.zst
[[ -f code/run.toml && ! -L code/run.toml && -d code/lib/airdream_train && -f code/.airdream/run-index.rpi ]]
[[ $(realpath -e -- code/lib/airdream_train) == "$work/code/lib/airdream_train" ]]
STAGE

nodes=$SLURM_JOB_NUM_NODES
srun --nodes="$nodes" --ntasks="$nodes" --ntasks-per-node=1 --cpus-per-task=2 --mem=4G --gres=none \
    --cpu-bind=cores --exact --kill-on-bad-exit=1 --chdir=/ \
    /bin/bash --noprofile --norc -c "$stage" bash "$package" "$spec_sha" "$resume" "$resume_sha" \
    "$requested_tmp_bytes" "$environment_archive"
(( requested == 0 )) || exit 124

first_host=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n '1p')
[[ $SLURMD_NODENAME == "$first_host" ]]
coordinator=$(ip -o -4 addr show dev bond1 scope global | awk '{sub(/\/.*/, "", $4); print $4}')
[[ $coordinator =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]
node_port=$((32768 + SLURM_JOB_ID % 28224))
read -r gpus training_memory_mib < <(/usr/bin/python3 -I -c '
import json
import sys

spec = json.load(open(sys.argv[1]))
megabyte = 1 << 20
print(spec["placement"]["gpus_per_node"], (spec["budgets"]["memory_bytes"] + megabyte - 1) // megabyte)
' "$LOCAL_SCRATCH/airdream/run-spec.json")
[[ $gpus =~ ^[1-8]$ && $training_memory_mib =~ ^[1-9][0-9]*$ ]]
printf 'Training step memory on each node: %s MiB; rendezvous %s:%s\n' "$training_memory_mib" "$coordinator" "$node_port"
[[ $SLURM_MEM_PER_NODE =~ ^[1-9][0-9]*$ ]] && (( training_memory_mib <= SLURM_MEM_PER_NODE ))
read -r AIRDREAM_STOP_TOKEN _ < <(head -c 32 /dev/urandom | sha256sum)
export AIRDREAM_STOP_TOKEN

srun --nodes="$nodes" --ntasks="$nodes" --ntasks-per-node=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --mem="${training_memory_mib}M" --gpus-per-task="$gpus" --cpu-bind=cores --exact --overlap --kill-on-bad-exit=1 --chdir=/ \
    /bin/bash --noprofile --norc -c '
set -euo pipefail
umask 077
attempt=$1 spec_sha=$2 coordinator=$3 port=$4 resume=$5 resume_sha=$6 updates=$7
[[ $LOCAL_SCRATCH == "/scratch/jobs/$SLURM_JOB_ID" && -d $LOCAL_SCRATCH && ! -L $LOCAL_SCRATCH ]]
work="$LOCAL_SCRATCH/airdream"
cd -- "$work/code"
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export JAX_COMPILATION_CACHE_DIR="$work/cache/jax" TORCH_HOME="$work/cache/torch"
export CUDA_CACHE_PATH="$work/cache/cuda" HF_HOME="$work/cache/huggingface"
export TORCHINDUCTOR_CACHE_DIR="$work/cache/torchinductor" TRITON_CACHE_DIR="$work/cache/triton"
export PYTHONPYCACHEPREFIX="$work/cache/pycache" MPLCONFIGDIR="$work/cache/matplotlib"
if [[ -x $work/env/bin/python ]]; then
    runtime="$work/env/bin/python"
else
    runtime="$work/env/python/bin/python3.12"
fi
[[ -x $runtime && $(realpath -e -- "$runtime") == "$work/env/"* ]]
export PATH="${runtime%/*}:$PATH" PYTHONPATH="$work/code/lib:$work/code"
if [[ -x ${runtime%/*}/conda-unpack ]]; then
    "${runtime%/*}/conda-unpack"
fi
source /etc/profile.d/nccl-cluster.sh
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
arguments=(--work "$work" --attempt "$attempt" --spec-sha256 "$spec_sha" --coordinator "$coordinator" --port "$port")
if [[ -n $resume ]]; then arguments+=(--resume "$resume" --resume-sha256 "$resume_sha"); fi
if [[ -n $updates ]]; then arguments+=(--updates "$updates"); fi
exec "$runtime" -su -m airdream_train.launch.node "${arguments[@]}"
' bash "$attempt" "$spec_sha" "$coordinator" "$node_port" "$resume" "$resume_sha" "$updates" &
training=$!
while :; do
    status=0
    wait "$training" || status=$?
    if ! kill -0 "$training" 2>/dev/null; then break; fi
done
if (( status != 0 )); then exit "$status"; fi

for ((rank=0; rank<nodes; rank++)); do
    read -r job found_rank bytes digest < "$attempt/node-$rank.ready"
    [[ $job == "$SLURM_JOB_ID" && $found_rank == "$rank" && $bytes =~ ^[0-9]+$ && $digest =~ ^[0-9a-f]{64}$ ]]
    [[ $(stat -c %s "$attempt/node-$rank.tar.zst") == "$bytes" ]]
done
printf 'job_id=%s\nexit_code=0\n' "$SLURM_JOB_ID" > "$attempt/SUCCESS.partial"
sync -d "$attempt/SUCCESS.partial"
mv -T -- "$attempt/SUCCESS.partial" "$attempt/SUCCESS"
