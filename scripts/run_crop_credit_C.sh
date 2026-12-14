#!/usr/bin/env bash
set -euo pipefail

script_dir="$(dirname -- "${BASH_SOURCE[0]}")"
case "${1:-}" in
    --submit-acp|--dry-run-acp)
        acp_mode="${1%-acp}-train"
        shift
        MINIO3_SCO_WORKSPACE=p10-intelligent-adaptation-and-optimization-for-domestic-ai \
        MINIO3_SCO_CLUSTER=share-cluster \
        MINIO3_SCO_WORKER_SPEC=n6ls.iu.i40.4.32c512g \
        MINIO3_ACP_TRAIN_NODES=1 MINIO3_ACP_TRAIN_GPUS=4 \
        exec bash "$script_dir/run_acp_crop_credit.sh" "$acp_mode" C "$@"
        ;;
esac
exec bash "$script_dir/run_crop_credit_training.sh" C "$@"
