#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"

usage() {
    printf 'Usage: %s {--dry-run-train|--submit-train}[-p10|-p10-spot-4x1] {A|B|C|D} [training options]\n' "$0"
}

if [[ "${1:-}" == --worker* ]]; then
    worker_mode="$1"
    shift
    case "$worker_mode" in
        --worker-train|--worker-train-multi) ;;
        *) printf 'Unknown worker mode: %s\n' "$worker_mode" >&2; exit 2 ;;
    esac
    project_root="${1:?Missing project directory}"
    shift
    output="${1:?Missing run directory}"
    shift
    node_output="$output"
    if [[ "$worker_mode" == --worker-train-multi ]]; then
        worker_nodes="${1:?Missing worker node count}"
        worker_gpus="${2:?Missing per-node GPU count}"
        shift 2
        node_output="$output/nodes/$(hostname)"
        mkdir -p "$node_output"
    fi
    exec > >(tee -a "$node_output/run.log") 2>&1
    trap 'code=$?; printf "%s\n" "$code" > "$node_output/exit-code.tmp"; mv "$node_output/exit-code.tmp" "$node_output/exit-code"' EXIT
    cd "$project_root"
    printf 'Started %s on %s\n' "$(date -u --iso-8601=seconds)" "$(hostname)"
    findmnt -T "$output" -o TARGET,FSTYPE
    findmnt --mountpoint /data -o TARGET,SOURCE,FSTYPE
    export MINIO3_RAY_RUN_DIR="$node_output/ray"
    source scripts/activate_env.sh
    export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 RAY_USAGE_STATS_ENABLED=0
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
    free -h
    nvidia-smi -L
    python scripts/check_env.py --output "$node_output/environment-check.json" > "$node_output/environment.log" 2>&1
    cd "$output/source"
    export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
    if [[ "$worker_mode" == --worker-train-multi ]]; then
        MINIO3_TRAIN_PROJECT_ROOT="$project_root" python scripts/run_acp_ray_training.py \
            "$output" "$worker_nodes" "$worker_gpus" "$@"
    else
        MINIO3_TRAIN_PROJECT_ROOT="$project_root" \
            bash scripts/run_crop_credit_training.sh "$@" --output "$output"
    fi
    printf 'Completed %s\n' "$(date -u --iso-8601=seconds)"
    exit 0
fi

cd "$project_root"
mode="${1:---help}"
case "$mode" in
    --help|-h) usage; exit 0 ;;
    --dry-run-train|--submit-train) ;;
    --dry-run-train-p10|--submit-train-p10|--dry-run-train-p10-spot-4x1|--submit-train-p10-spot-4x1)
        MINIO3_SCO_WORKSPACE=p10-intelligent-adaptation-and-optimization-for-domestic-ai
        MINIO3_SCO_CLUSTER=share-cluster
        MINIO3_SCO_WORKER_SPEC=n6ls.iu.i40.1.8c128g
        MINIO3_ACP_TRAIN_GPUS=1
        if [[ "$mode" == *-p10-spot-4x1 ]]; then
            MINIO3_ACP_TRAIN_NODES=4
            MINIO3_ACP_QUOTA=spot
        else
            MINIO3_ACP_TRAIN_NODES=8
        fi
        mode="${mode%%-p10*}"
        ;;
    *) usage >&2; exit 2 ;;
esac
shift
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
sco_bin="${MINIO3_SCO_BIN:-$(command -v sco || true)}"
sco_bin="${sco_bin:-$HOME/.sco/bin/sco}"
gpus="${MINIO3_ACP_TRAIN_GPUS:-8}"
worker_nodes="${MINIO3_ACP_TRAIN_NODES:-1}"
if [[ ! "$gpus" =~ ^[1-9][0-9]*$ || ! "$worker_nodes" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Training nodes and GPUs per node must be positive integers.\n' >&2
    exit 2
fi
if (( worker_nodes > 1 )); then
    worker_mode=--worker-train-multi
    set -- "$worker_nodes" "$gpus" "$@"
else
    worker_mode=--worker-train
    set -- "$@" --gpus "$gpus"
fi
minimum_vcpus=$((8 * gpus))
minimum_memory=$((128 * gpus))
job_name="${MINIO3_ACP_JOB_NAME:-minio3-crop-training-$(date -u +%m%d-%H%M%S)}"
output="$project_root/logs/crop-credit/acp/$job_name"
mkdir -p "$(dirname -- "$output")"
mkdir "$output"
workspace="${MINIO3_SCO_WORKSPACE:-p10-intelligent-adaptation-and-optimization-for-domestic-ai}"
quota="${MINIO3_ACP_QUOTA:-reserved}"
selection_args=(--sco "$sco_bin" --workspace "$workspace" --gpus "$gpus" --min-vcpus "$minimum_vcpus"
                --min-memory-gib "$minimum_memory" --quota "$quota" --jobs "$worker_nodes" --output "$output/capacity")
if [[ -n "${MINIO3_SCO_CLUSTER:-}" ]]; then
    selection_args+=(--cluster "$MINIO3_SCO_CLUSTER")
fi
if [[ -n "${MINIO3_SCO_WORKER_SPEC:-}" ]]; then
    selection_args+=(--spec "$MINIO3_SCO_WORKER_SPEC")
fi
selection="$(python3 scripts/select_acp_cluster.py "${selection_args[@]}")"
IFS=$'\t' read -r selected_cluster selected_spec wait_for_quota <<< "$selection"
mkdir "$output/source"

git -c safe.directory="$project_root" rev-parse HEAD > "$output/source-commit.txt"
git -c safe.directory="$project_root" diff --binary HEAD > "$output/source.patch"
{
    git -c safe.directory="$project_root" ls-files -z --cached --deduplicate |
        while IFS= read -r -d '' path; do
            if [[ -e "$path" || -L "$path" ]]; then
                printf '%s\0' "$path"
            fi
        done
    printf '%s\0' scripts/{run_acp_crop_credit.sh,run_crop_credit_training.sh} verl/utils/checkpoint/rotation.py
    if [[ "$worker_mode" == --worker-train-multi ]]; then
        printf '%s\0' scripts/run_acp_ray_training.py
    fi
} | tar --null -T - -cf - | tar --no-same-owner -xf - -C "$output/source"
ln -s "$project_root/.cache" "$output/source/.cache"

image="${MINIO3_SCO_IMAGE:-registry.cn-sh-01.sensecore.cn/ccr-zhicheng-07/visaul-search:vllm-20261201145652}"
storage_mount="${MINIO3_SCO_STORAGE_MOUNT:-01995892-d478-76d8-aec7-13fd8284477e:/mnt/afs}"
remote_command="$(python3 - "$project_root" "$output" "${MINIO3_ACP_WALLTIME:-48h}" "$worker_mode" "$@" <<'PY'
import shlex
import sys

project, output, walltime, worker_mode, *params = sys.argv[1:]
print(shlex.join(['timeout', '--signal=TERM', '--kill-after=60s', walltime, 'bash',
                  f'{output}/source/scripts/run_acp_crop_credit.sh', worker_mode, project, output, *params]))
PY
)"
args=(acp jobs create --workspace-name "$workspace"
    --aec2-name "$selected_cluster" --job-name "$job_name"
    --container-image-url "$image" --training-framework pytorch
    --worker-spec "$selected_spec" --worker-nodes "$worker_nodes"
    --quota-type "$quota" --priority NORMAL
    --storage-mount "$storage_mount" --az "${MINIO3_SCO_ZONE:-cn-sh-01g}"
    --vpc-id "${MINIO3_SCO_VPC_ID:-0198a254-1d71-7211-9a41-d5783abfe9aa}" --command "$remote_command")
if [[ "$wait_for_quota" == true || "${MINIO3_ACP_WAIT_FOR_QUOTA:-0}" == 1 ]]; then
    args+=(--wait)
fi

prepare=(python3 scripts/submit_acp_job.py --output "$output" --sco "$sco_bin" --storage-volume-name afs-share-01g)
printf '%s\n' "$output"
if [[ "$mode" == --dry-run* ]]; then
    exec "${prepare[@]}" -- "${args[@]}"
fi
"${prepare[@]}" --submit -- "${args[@]}" 2>&1 | tee "$output/submission.log"
job_id="$(sed -n 's/^job \([^ ]*\) submitted successfully.*/\1/p' "$output/submission.log")"
[[ -n "$job_id" ]] || { printf 'Check %s/submission.log for the job ID\n' "$output" >&2; exit 1; }
printf '%s\n' "$job_id" > "$output/job-id.txt"
printf '%s\n' "$output" > "$project_root/logs/crop-credit/latest-acp-training.txt"
