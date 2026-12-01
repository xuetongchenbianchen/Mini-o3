#!/usr/bin/env bash
# Local 2-H100 GRPO reproduction using the official SFT checkpoint.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
source scripts/activate_env.sh
repro="$MINIO3_CACHE_ROOT/repro"
export BASE_IMAGE_DIR="$repro/datasets"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export VLLM_USE_V1=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
python scripts/prepare_repro.py --train-count 64 --val-count 16
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 RAY_USAGE_STATS_ENABLED=0
updates="${MINIO3_UPDATES:-10}"
[[ "$updates" =~ ^[1-9][0-9]*$ ]] || { echo 'MINIO3_UPDATES must be a positive integer' >&2; exit 1; }
mkdir -p "$repro/runs"
run_dir="${MINIO3_RUN_DIR:-$(mktemp -d "$repro/runs/grpo-$(date -u +%Y%m%dT%H%M%SZ)-XXXX")}"
mkdir -p "$run_dir"
mkdir -p "$run_dir/scripts"
cp "$repro/prepared-resources.json" "$run_dir/resources.json"
cp "$MINIO3_CACHE_ROOT/requirements.lock.txt" "$run_dir/requirements.lock.txt"
cp requirements-repro.txt "$run_dir/requirements-repro.txt"
cp scripts/{setup_env.sh,activate_env.sh,check_env.py,prepare_repro.py,run_repro.sh,model_merger.py,summarize_repro.py} "$run_dir/scripts/"
git -c safe.directory="$project_root" rev-parse HEAD > "$run_dir/source-commit.txt"
git -c safe.directory="$project_root" diff --binary HEAD > "$run_dir/source.patch"
printf '%s\n' "$run_dir" > "$repro/latest-run.txt"
printf 'Run directory: %s\nRequested optimizer updates: %s\n' "$run_dir" "$updates"
# The repository increments global_steps before testing its stopping condition.
# Request N+1 so that the current upstream loop performs exactly N updates.
python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  "data.train_files=[$BASE_IMAGE_DIR/VisualProbe_train/train_repro64.json]" \
  "data.val_files=[$BASE_IMAGE_DIR/VisualProbe_Easy/val_repro16.json]" \
  data.train_batch_size=4 data.val_batch_size=4 \
  data.system_prompt=tool_crop data.image_key=images data.answer_key=solution \
  data.return_raw_chat=True data.max_prompt_length=4096 data.max_response_length=2048 \
  data.max_pixels=1000000 data.min_pixels=40000 data.tool_call=crop \
  data.general_qa_reward_fn=general_qa_tool_mc data.extract_answer_tags=strict \
  data.gpt_extract_answer=False data.gpt_threads=4 \
  data.acc_reward_weight=1.0 data.format_reward_weight=0 data.tool_call_penalty=0 \
  reward_model.reward_manager=naive_multithreads_tool \
  reward_model.use_hybrid_reward_manager=False \
  "actor_rollout_ref.model.path=$repro/models/Mini-o3-7B-SFT" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.optim.foreach=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.actor.ppo_mini_batch_size=2 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.clip_ratio_low=0.2 actor_rollout_ref.actor.clip_ratio_high=0.3 \
  actor_rollout_ref.actor.use_multi_turn_response_mask=True \
  actor_rollout_ref.actor.ignore_exceed=True \
  actor_rollout_ref.rollout.name=vllm_multi_turn_tool_call \
  actor_rollout_ref.rollout.mode=async actor_rollout_ref.rollout.n=4 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.rollout.max_generation_round=3 \
  actor_rollout_ref.rollout.val_max_generation_round=3 \
  'actor_rollout_ref.rollout.limit_mm_per_prompt={image:4}' \
  'actor_rollout_ref.rollout.val_limit_mm_per_prompt={image:4}' \
  actor_rollout_ref.rollout.use_raw_image=True \
  actor_rollout_ref.rollout.use_relative_coordinates=True \
  actor_rollout_ref.rollout.multi_turn_prompt_type=v2 \
  actor_rollout_ref.rollout.max_total_response_length=8192 \
  actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
  actor_rollout_ref.rollout.vllm_infer_batch_size=4 \
  actor_rollout_ref.rollout.max_num_seqs=16 \
  actor_rollout_ref.rollout.enable_chunked_prefill=False \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.free_cache_engine=False \
  actor_rollout_ref.rollout.save_traj=True \
  "actor_rollout_ref.rollout.save_traj_dir=$run_dir/trajectories" \
  trainer.nnodes=1 trainer.n_gpus_per_node=2 trainer.num_workers=2 \
  trainer.project_name=Mini-o3 trainer.experiment_name=Mini-o3-local-reproduction \
  trainer.use_3drope=True trainer.rejection_sample=True \
  trainer.val_before_train=False trainer.val_only=False \
  "trainer.total_training_steps=$((updates + 1))" "trainer.save_freq=$updates" \
  trainer.test_freq=-1 trainer.resume_mode=disable 'trainer.logger=[console]' \
  "trainer.default_local_dir=$run_dir/checkpoints" "hydra.run.dir=$run_dir/hydra" \
  "$@" 2>&1 | tee "$run_dir/train.log"
python scripts/model_merger.py --local_dir "$run_dir/checkpoints/global_step_$updates/actor" \
    2>&1 | tee "$run_dir/merge.log"
python scripts/summarize_repro.py "$run_dir" --updates "$updates" | tee "$run_dir/summary.log"
