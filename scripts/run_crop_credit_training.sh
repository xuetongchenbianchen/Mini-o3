#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: run_crop_credit_training.sh {A|B|C|D} [options]
Keep the latest complete checkpoint in experiment/<assignment>/seed<seed>-<nodes>x<gpus>/checkpoints.
  --steps N          Training updates (default 60)
  --seed N           Data, rollout, probe and permutation seed (default 42)
  --gpus N           GPUs per node (default 8)
  --nodes N          Ray node count (default 1)
  --batch-size N     Questions per training update (default 64)
  --save-freq N      Save every N updates and at the final update (default 10)
  --resume-latest    Resume from the selected experiment's latest complete checkpoint
  --checkpoint-root PATH  Directory containing assignment folders (default experiment)
                          With --resume-latest, require an existing checkpoint at this root
  --train-file PATH  Training JSON (default dataset/train/train.json)
  --val-file PATH    Validation JSON (default dataset/dev/dev.json)
  --image-root PATH  Base directory for relative image paths
  --model-path PATH  Local copy of the official Mini-o3/Mini-o3-7B-SFT checkpoint
  --epsilon N        Crop-credit reward threshold (default 0.06)
  --calibration PATH Read the threshold from an existing calibration JSON
  --round-reward-means PATH  Frozen training means JSON (required for D)
  --output PATH      Log directory (default a fresh directory in logs/crop-credit/training)
  --dry-run          Print the training command without starting Ray
EOF
}

fail() {
    printf '%s\n' "$*" >&2
    exit 2
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
assignment="${1:-}"
case "$assignment" in
    A) beta=0 ;;
    B|C|D) beta=1 ;;
    *) usage >&2; fail 'Choose assignment A, B, C, or D.' ;;
esac
shift

source_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
# The ACP worker runs a source snapshot but reads data and weights from the project.
project_root="${MINIO3_TRAIN_PROJECT_ROOT:-$source_root}"
train_file="$project_root/dataset/train/train.json"
val_file="$project_root/dataset/dev/dev.json"
image_root="$project_root"
model_path="$project_root/.cache/minio3/repro/models/Mini-o3-7B-SFT"
epsilon=""
calibration=""
round_reward_means=""
checkpoint_root=""
run_dir=""
steps=60
seed=42
gpus="${MINIO3_ACP_TRAIN_GPUS:-8}"
nodes=1
batch_size=64
save_freq=10
dry_run=false
resume_latest=false

while (( $# )); do
    option="$1"
    case "$option" in
        --help|-h) usage; exit 0 ;;
        --dry-run) dry_run=true; shift; continue ;;
        --resume-latest) resume_latest=true; shift; continue ;;
    esac
    [[ $# -ge 2 ]] || fail "Missing value for $option"
    case "$option" in
        --steps) steps="$2" ;;
        --seed) seed="$2" ;;
        --gpus) gpus="$2" ;;
        --nodes) nodes="$2" ;;
        --batch-size) batch_size="$2" ;;
        --save-freq) save_freq="$2" ;;
        --train-file) train_file="$2" ;;
        --val-file) val_file="$2" ;;
        --image-root) image_root="$2" ;;
        --model-path) model_path="$2" ;;
        --epsilon)
            [[ "$2" =~ ^(0([.][0-9]+)?|[.][0-9]+|1([.]0+)?)$ ]] ||
                fail 'Epsilon must be a decimal number between 0 and 1.'
            epsilon="$2"
            ;;
        --calibration)
            [[ -n "$2" ]] || fail 'Calibration requires a file path.'
            calibration="$2"
            ;;
        --round-reward-means) round_reward_means="$2" ;;
        --checkpoint-root)
            [[ -n "$2" ]] || fail 'Checkpoint root requires a directory path.'
            checkpoint_root="$(realpath -m -- "$2")"
            ;;
        --output) run_dir="$2" ;;
        *) fail "Unknown option: $option" ;;
    esac
    shift 2
done

for value in "$steps" "$gpus" "$nodes" "$batch_size" "$save_freq"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || fail 'Steps, GPUs, nodes, batch size and save frequency must be positive integers.'
done
[[ "$seed" =~ ^(0|[1-9][0-9]*)$ ]] || fail 'The seed must be a nonnegative integer.'
(( batch_size % (nodes * gpus) == 0 )) || fail 'The number of questions per update must be divisible by the total GPU count.'
if [[ -n "$calibration" ]]; then
    [[ -z "$epsilon" ]] || fail 'Choose either --epsilon or --calibration.'
    [[ -r "$calibration" ]] || fail "Required input is unreadable: $calibration"
    calibration="$(realpath -- "$calibration")"
fi
[[ "$assignment" != D || -n "$round_reward_means" ]] || fail 'Assignment D requires --round-reward-means.'
if [[ -n "$round_reward_means" ]]; then
    [[ -r "$round_reward_means" ]] || fail "Required input is unreadable: $round_reward_means"
    round_reward_means="$(realpath -- "$round_reward_means")"
fi

for path in "$train_file" "$val_file" "$model_path/config.json"; do
    [[ -r "$path" ]] || fail "Required input is unreadable: $path"
done
train_file="$(realpath -- "$train_file")"
val_file="$(realpath -- "$val_file")"
model_path="$(realpath -- "$model_path")"
image_root="$(realpath -- "$image_root")"

experiment="crop-credit-${assignment}-seed${seed}"
runs_dir="$project_root/logs/crop-credit/training"
if [[ -n "$run_dir" ]]; then
    run_dir="$(realpath -m -- "$run_dir")"
elif [[ "$dry_run" == true ]]; then
    run_dir="$runs_dir/$experiment-dry-run"
else
    mkdir -p -- "$runs_dir"
    run_dir="$(mktemp -d "$runs_dir/$experiment-XXXXXX")"
fi

checkpoint_dir="${checkpoint_root:-$project_root/experiment}/$assignment/seed${seed}-${nodes}x${gpus}/checkpoints"
resume_mode=disable
if [[ "$resume_latest" == true ]]; then
    resume_mode=auto
fi

hydra_string() {
    local value="${1//\\/\\\\}"
    printf '"%s"' "${value//\"/\\\"}"
}

# The trainer checks the stopping condition after incrementing global_steps.
# One full-batch PPO minibatch and one epoch give one optimizer update per rollout batch.
command=(
    python -m verl.trainer.main_ppo
    algorithm.adv_estimator=countercredit
    "algorithm.crop_credit.assignment=$assignment" "algorithm.crop_credit.local_loss_weight=$beta"
    "algorithm.crop_credit.permutation_seed=$seed"
    "data.train_files=[$(hydra_string "$train_file")]" "data.val_files=[$(hydra_string "$val_file")]"
    "data.train_batch_size=$batch_size" data.val_batch_size=64 "+data.seed=$seed" data.shuffle=True
    data.system_prompt=tool_crop data.image_key=images data.answer_key=solution data.tool_call=crop
    data.return_raw_chat=True data.max_prompt_length=4096 data.max_response_length=2048
    data.max_pixels=2000000 data.min_pixels=40000
    data.general_qa_reward_fn=general_qa_tool_mc data.extract_answer_tags=strict
    data.gpt_general_qa_reward_fn=general_qa_tool
    data.gpt_extract_answer=True data.gpt_multiple_choice=True data.gpt_threads=4
    data.acc_reward_weight=1.0 data.format_reward_weight=0 data.tool_call_penalty=0
    reward_model.enable=False reward_model.reward_manager=naive_multithreads_tool
    reward_model.use_hybrid_reward_manager=True
    "actor_rollout_ref.model.path=$(hydra_string "$model_path")"
    actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.foreach=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    "actor_rollout_ref.actor.ppo_mini_batch_size=$batch_size"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.ppo_epochs=1
    actor_rollout_ref.actor.clip_ratio=0.2 actor_rollout_ref.actor.policy_loss.loss_mode=normal
    actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.use_multi_turn_response_mask=True
    actor_rollout_ref.actor.ignore_exceed=False actor_rollout_ref.actor.ignore_void=False
    actor_rollout_ref.rollout.name=vllm_multi_turn_tool_call actor_rollout_ref.rollout.mode=sync
    actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.val_n=1 actor_rollout_ref.rollout.val_do_sample=False
    "+actor_rollout_ref.rollout.seed=$seed" "actor_rollout_ref.rollout.crop_credit_probe_seed=$seed"
    actor_rollout_ref.rollout.crop_credit_probes=3
    actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_k=-1 actor_rollout_ref.rollout.top_p=1.0
    actor_rollout_ref.rollout.use_raw_image=True actor_rollout_ref.rollout.use_relative_coordinates=True
    actor_rollout_ref.rollout.multi_turn_prompt_type=v2
    actor_rollout_ref.rollout.max_pixels=2000000 actor_rollout_ref.rollout.min_pixels=40000
    actor_rollout_ref.rollout.max_generation_round=7 actor_rollout_ref.rollout.val_max_generation_round=7
    'actor_rollout_ref.rollout.limit_mm_per_prompt={image:7}' 'actor_rollout_ref.rollout.val_limit_mm_per_prompt={image:7}'
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.max_total_response_length=32768 actor_rollout_ref.rollout.max_num_batched_tokens=32768
    actor_rollout_ref.rollout.vllm_infer_batch_size=8 actor_rollout_ref.rollout.max_num_seqs=12
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5
    actor_rollout_ref.rollout.enable_chunked_prefill=False actor_rollout_ref.rollout.enforce_eager=True
    actor_rollout_ref.rollout.free_cache_engine=False
    "trainer.nnodes=$nodes" "trainer.n_gpus_per_node=$gpus" trainer.num_workers=2
    trainer.use_3drope=True trainer.rejection_sample=False "trainer.resume_mode=$resume_mode"
    trainer.project_name=Mini-o3-CounterCredit "trainer.experiment_name=$experiment" 'trainer.logger=[console]'
    trainer.val_before_train=False trainer.test_freq=-1
    "trainer.total_training_steps=$((steps + 1))" "trainer.total_epochs=$steps" "trainer.save_freq=$save_freq"
    "trainer.default_local_dir=$(hydra_string "$checkpoint_dir")"
    +trainer.checkpoint_keep_last=1
    "hydra.run.dir=$(hydra_string "$run_dir/hydra")"
)
if [[ -n "$calibration" ]]; then
    command+=("algorithm.crop_credit.calibration_file=$(hydra_string "$calibration")")
else
    command+=("algorithm.crop_credit.epsilon=${epsilon:-0.06}")
    if [[ "$resume_latest" == true ]]; then
        legacy_calibration="$(realpath -m -- "$project_root/logs/crop-credit/dev-20261207-041708/epsilon.json")"
        command+=("+trainer.legacy_crop_credit_calibration_file=$(hydra_string "$legacy_calibration")")
    fi
fi
if [[ -n "$round_reward_means" ]]; then
    command+=("algorithm.crop_credit.round_reward_means_file=$(hydra_string "$round_reward_means")")
fi
if [[ "$resume_latest" == true && -n "$checkpoint_root" ]]; then
    command+=(+trainer.require_resume_checkpoint=True)
fi

if [[ "$dry_run" == true ]]; then
    printf 'cd %q\n' "$source_root"
    printf 'export MINIO3_RAY_RUN_DIR=%q\n' "$run_dir/ray"
    printf 'source scripts/activate_env.sh\n'
    printf 'export BASE_IMAGE_DIR=%q VLLM_USE_V1=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1\n' "$image_root"
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi

if [[ "$resume_latest" == true && -n "$checkpoint_root" ]]; then
    [[ -s "$checkpoint_dir/latest_checkpointed_iteration.txt" ]] ||
        fail "No checkpoint tracker found at $checkpoint_dir"
fi

if (( nodes > 1 )); then
    [[ -n "${RAY_ADDRESS:-}" ]] || fail 'Multi-node training must connect to a running Ray cluster via RAY_ADDRESS.'
fi
cd -- "$source_root"
export MINIO3_RAY_RUN_DIR="${MINIO3_RAY_RUN_DIR:-$run_dir/ray}"
source scripts/activate_env.sh
export BASE_IMAGE_DIR="$image_root"
export VLLM_USE_V1=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 RAY_USAGE_STATS_ENABLED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
visible_gpus="$(python -c 'import torch; print(torch.cuda.device_count())')"
(( visible_gpus >= gpus )) || fail "Requested $gpus GPUs, found $visible_gpus visible CUDA GPUs."

mkdir -p -- "$run_dir"
(set -o noclobber; : > "$run_dir/train.log") || fail "Choose a fresh run directory: $run_dir"
printf 'Run directory: %s\nCheckpoint directory: %s\nAssignment: %s\nSeed: %s\nTraining updates: %s\n' \
    "$run_dir" "$checkpoint_dir" "$assignment" "$seed" "$steps"
"${command[@]}" 2>&1 | tee -a "$run_dir/train.log"
[[ -d "$checkpoint_dir/global_step_$steps/actor" ]] ||
    fail "Training ended without the expected checkpoint at update $steps."
