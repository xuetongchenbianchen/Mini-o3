#!/usr/bin/env bash
set -euo pipefail

script_dir="$(dirname -- "${BASH_SOURCE[0]}")"
case "${1:-}" in
    --submit-acp|--dry-run-acp)
        acp_mode="${1%-acp}-train-p10"
        shift
        exec bash "$script_dir/run_acp_crop_credit.sh" "$acp_mode" B "$@"
        ;;
esac
exec bash "$script_dir/run_crop_credit_training.sh" B "$@"
