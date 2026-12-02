#!/bin/bash
# Single-node training batch script of airdream-train (@GENERATOR@).
@SBATCH_DIRECTIVES@
set -euo pipefail
umask 077
export PATH=/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
if [[ -x /opt/slurm-21.08.5/bin/srun ]]; then export PATH=/opt/slurm-21.08.5/bin:$PATH; fi
unset BASH_ENV ENV PYTHONPATH PYTHONHOME PYTHONUSERBASE PYTHONSTARTUP LD_PRELOAD LD_LIBRARY_PATH VIRTUAL_ENV
unset HTTPS_PROXY HTTP_PROXY ALL_PROXY https_proxy http_proxy all_proxy
export SLURM_EXPORT_ENV=ALL PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1

(( $# >= 3 )) || exit 2
project=$1 version=$2 spec_sha=$3
shift 3
[[ $project == /data/* && $version =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && $spec_sha =~ ^[0-9a-f]{64}$ ]]
[[ $SLURM_JOB_ID =~ ^[0-9]+$ && $SLURM_JOB_NUM_NODES == 1 && $SLURM_NTASKS == 1 ]]
[[ $LOCAL_SCRATCH == "/scratch/jobs/$SLURM_JOB_ID" ||
   $LOCAL_SCRATCH == "/pilot/local/scratch/jobs/$SLURM_JOB_ID" ]]
[[ -d $LOCAL_SCRATCH && ! -L $LOCAL_SCRATCH ]]
work="$LOCAL_SCRATCH/airdream"
attempt="$work/attempt"
resume= resume_sha= updates=
while (( $# )); do
    case "$1" in
        --resume)
            (( $# >= 3 )) || exit 2
            [[ $2 == "$project"/runs/* && $3 =~ ^[0-9a-f]{64}$ ]]
            resume="$work/published/${2#"$project"/}"
            resume_sha=$3
            shift 3 ;;
        --updates)
            (( $# >= 2 )) || exit 2
            [[ $2 =~ ^[1-9][0-9]*$ ]]
            updates=$2
            shift 2 ;;
        *) printf 'Unknown argument %s\n' "$1" >&2; exit 2 ;;
    esac
done

mkdir -- "$attempt" "$work/env" "$work/code" "$work/tmp" "$work/cache" "$work/output"
cd -- "$work"
finish() {
    local rc=$?
    trap - EXIT
    if ! printf 'job_id=%s\nexit_code=%s\nnodes=1\n' "$SLURM_JOB_ID" "$rc" > "$attempt/job-status.txt" ||
       ! lab-stage publish attempt "$attempt/job-status.txt" job-status.txt --kind control --timeout 20; then
        (( rc != 0 )) || rc=1
    fi
    if (( rc == 0 )); then
        if ! printf 'job_id=%s\nexit_code=0\n' "$SLURM_JOB_ID" > "$attempt/SUCCESS" ||
           ! lab-stage publish attempt "$attempt/SUCCESS" SUCCESS --kind control --timeout 20; then
            rc=1
        fi
    fi
    if (( rc != 0 )) && [[ -r $LOCAL_SCRATCH/slurm.err ]]; then
        tail -c 65536 -- "$LOCAL_SCRATCH/slurm.err" > "$attempt/slurm-error.txt" &&
            lab-stage publish attempt "$attempt/slurm-error.txt" slurm-error.txt --kind control --timeout 20 || true
    fi
    exit "$rc"
}
trap finish EXIT
trap 'touch -- "$attempt/STOP_REQUESTED"' USR1 TERM

for tool in zstd nvidia-smi; do
    if ! command -v "$tool" >/dev/null; then
        printf 'The managed job image is missing %s. Contact the cluster administrator.\n' "$tool" >&2
        exit 1
    fi
done
if [[ ! -r /etc/profile.d/nccl-cluster.sh ]]; then
    printf 'The managed job image is missing /etc/profile.d/nccl-cluster.sh. Contact the cluster administrator.\n' >&2
    exit 1
fi

printf '%s  run-spec.json\n' "$spec_sha" | sha256sum --check --status
/usr/bin/python3 -I - "$work/run-spec.json" > "$work/archive.sha256" <<'PY'
import json
import re
import sys

with open(sys.argv[1], "rb") as stream:
    spec = json.load(stream)
for name in ("environment.tar.zst", "code.tar.zst"):
    digest = spec["archives"][name]
    assert isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
    print(f"{digest}  {name}")
PY
sha256sum --check --status "$work/archive.sha256"
rm -- "$work/archive.sha256"
tar --use-compress-program=zstd -xf environment.tar.zst -C env
tar --use-compress-program=zstd -xf code.tar.zst -C code
rm -- environment.tar.zst code.tar.zst
[[ -f code/run.toml && ! -L code/run.toml && -d code/lib/airdream_train && -f code/.airdream/run-index.rpi ]]
[[ $(realpath -e -- code/lib/airdream_train) == "$work/code/lib/airdream_train" ]]
[[ ! -e "$attempt/STOP_REQUESTED" ]] || exit 124

resources=$(/usr/bin/python3 -I -c '
import json
import sys

with open(sys.argv[1], "rb") as stream:
    spec = json.load(stream)
assert spec["placement"]["nodes"] == 1
mb = 1 << 20
print(spec["placement"]["gpus_per_node"], (spec["budgets"]["memory_bytes"] + mb - 1) // mb)
' "$work/run-spec.json")
read -r gpus memory <<< "$resources"
[[ $gpus =~ ^[1-8]$ && $memory =~ ^[1-9][0-9]*$ ]]
[[ $SLURM_MEM_PER_NODE =~ ^[1-9][0-9]*$ ]] && (( memory <= SLURM_MEM_PER_NODE ))
token_digest=$(head -c 32 /dev/urandom | sha256sum)
export AIRDREAM_STOP_TOKEN="${token_digest%% *}"
port=$((32768 + SLURM_JOB_ID % 28224))
srun --nodes=1 --ntasks=1 --ntasks-per-node=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --mem="${memory}M" --gpus-per-task="$gpus" --cpu-bind=cores --exact --overlap --kill-on-bad-exit=1 --chdir=/ \
    /bin/bash --noprofile --norc -c '
set -euo pipefail
work=$1 attempt=$2 spec_sha=$3 port=$4 resume=$5 resume_sha=$6 updates=$7
cd -- "$work/code"
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
export JAX_COMPILATION_CACHE_DIR="$work/cache/jax" TORCH_HOME="$work/cache/torch"
export CUDA_CACHE_PATH="$work/cache/cuda" HF_HOME="$work/cache/huggingface"
export TORCHINDUCTOR_CACHE_DIR="$work/cache/torchinductor" TRITON_CACHE_DIR="$work/cache/triton"
export PYTHONPYCACHEPREFIX="$work/cache/pycache" MPLCONFIGDIR="$work/cache/matplotlib"
export OUTPUT_DIR="$work/output" WANDB_DIR="$work/output/wandb" WANDB_CACHE_DIR="$work/cache/wandb"
export WANDB_MODE="${WANDB_MODE:-offline}"
mkdir -p -- "$WANDB_DIR"
if [[ -x $work/env/bin/python ]]; then
    runtime="$work/env/bin/python"
else
    runtime="$work/env/python/bin/python3.12"
fi
[[ -x $runtime && $(realpath -e -- "$runtime") == "$work/env/"* ]]
export PATH="${runtime%/*}:$PATH" PYTHONPATH="$work/code/lib:$work/code"
if [[ -x ${runtime%/*}/conda-unpack ]]; then "${runtime%/*}/conda-unpack"; fi
source /etc/profile.d/nccl-cluster.sh
# Single-node workers rendezvous inside the allocation network namespace.
export NCCL_SOCKET_IFNAME="=lo" NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
arguments=(--work "$work" --attempt "$attempt" --spec-sha256 "$spec_sha" --coordinator 127.0.0.1 --port "$port")
if [[ -n $resume ]]; then arguments+=(--resume "$resume" --resume-sha256 "$resume_sha"); fi
if [[ -n $updates ]]; then arguments+=(--updates "$updates"); fi
exec "$runtime" -su -m airdream_train.launch.node "${arguments[@]}"
' bash "$work" "$attempt" "$spec_sha" "$port" "$resume" "$resume_sha" "$updates" &
training=$!
while :; do
    status=0
    wait "$training" || status=$?
    if ! kill -0 "$training" 2>/dev/null; then break; fi
done
if (( status != 0 )); then exit "$status"; fi
read -r job rank bytes digest < "$attempt/node-0.ready"
[[ $job == "$SLURM_JOB_ID" && $rank == 0 && $bytes =~ ^[1-9][0-9]*$ && $digest =~ ^[0-9a-f]{64}$ ]]
