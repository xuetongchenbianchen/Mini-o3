#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$project_root"
mode="${1:---dry-run}"
case "$mode" in
    --check|--dry-run|--submit) ;;
    *) printf 'Usage: %s [--check|--dry-run|--submit]\n' "$0" >&2; exit 2 ;;
esac

job_name="${MINIO3_ACP_JOB_NAME:-minio3-env-$(date -u +%m%d-%H%M%S)}"
output="${MINIO3_ACP_LOG_DIR:-$project_root/logs/crop-credit/environment/$job_name}"
mkdir -p "$output"
output="$(realpath "$output")"

if [[ "$mode" == --check ]]; then
    exec > >(tee -a "$output/environment.log") 2>&1
    trap 'code=$?; printf "%s\n" "$code" > "$output/environment.exit-code"' EXIT
    date -u --iso-8601=seconds
    findmnt -T "$project_root" -o TARGET,FSTYPE
    findmnt --mountpoint /data -o TARGET,SOURCE,FSTYPE
    source scripts/activate_env.sh
    export PYTHONUNBUFFERED=1
    python scripts/check_env.py --output "$output/environment-check.json"
    exit 0
fi

sco_bin="${MINIO3_SCO_BIN:-$(command -v sco || true)}"
sco_bin="${sco_bin:-$HOME/.sco/bin/sco}"
image="${MINIO3_SCO_IMAGE:-registry.cn-sh-01.sensecore.cn/ccr-zhicheng-07/visaul-search:vllm-20261201145652}"
volume_name="${MINIO3_SCO_VOLUME_NAME:-afs-share-01g}"
storage_mount="${MINIO3_SCO_STORAGE_MOUNT:-01995892-d478-76d8-aec7-13fd8284477e:/mnt/afs}"
workspace="${MINIO3_SCO_WORKSPACE:-p10-intelligent-adaptation-and-optimization-for-domestic-ai}"
remote_command="$(python3 - "$project_root" "$output" <<'PY'
import shlex
import sys

project, output = sys.argv[1:]
print(shlex.join(['env', f'MINIO3_ACP_LOG_DIR={output}', 'timeout', '20m', 'bash',
                  f'{project}/scripts/run_acp_environment.sh', '--check']))
PY
)"
args=(acp jobs create --workspace-name "$workspace"
    --aec2-name "${MINIO3_SCO_CLUSTER:-share-cluster}" --job-name "$job_name"
    --container-image-url "$image" --training-framework pytorch
    --worker-spec "${MINIO3_SCO_WORKER_SPEC:-n6ls.iu.i40.2c8g}" --worker-nodes 1
    --quota-type "${MINIO3_SCO_QUOTA_TYPE:-spot}" --priority NORMAL
    --storage-mount "$storage_mount" --az "${MINIO3_SCO_ZONE:-cn-sh-01g}"
    --vpc-id "${MINIO3_SCO_VPC_ID:-0198a254-1d71-7211-9a41-d5783abfe9aa}" --command "$remote_command")

prepare=(python3 scripts/submit_acp_job.py --output "$output" --sco "$sco_bin" --storage-volume-name "$volume_name")
if [[ "$mode" == --dry-run ]]; then
    "${prepare[@]}" -- "${args[@]}"
    printf 'ACP configuration saved to %s/submission.json\n' "$output"
    exit 0
fi

if [[ -s "$output/job-id.txt" ]]; then
    printf 'ACP job already recorded in %s/job-id.txt\n' "$output" >&2
    exit 1
fi
"${prepare[@]}" --submit -- "${args[@]}" 2>&1 | tee "$output/submission.log"
job_id="$(sed -n 's/^job \([^ ]*\) submitted successfully.*/\1/p' "$output/submission.log")"
[[ -n "$job_id" ]] || { printf 'Check %s/submission.log for the job ID\n' "$output" >&2; exit 1; }
printf '%s\n' "$job_id" > "$output/job-id.txt"
