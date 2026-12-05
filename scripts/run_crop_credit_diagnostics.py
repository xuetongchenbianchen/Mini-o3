"""Run frozen Mini-o3 rollouts and save replayable CounterCredit probe results."""

import argparse
import json
from pathlib import Path
import random
import time

import ray
import torch
from omegaconf import OmegaConf
from transformers import AutoConfig

from verl import DataProto
from verl.trainer.constants import SYSTEM_PROMPT_MAP
from verl.trainer.ppo.ray_trainer import compute_countercredit_advantage
from verl.utils import hf_processor, hf_tokenizer
from verl.utils.dataset.multimodal_dataset import MultiModalDataset, collate_fn
from verl.workers.reward_manager.naive_multithreads_tool import NaiveMultiThreadsToolRewardManager
from verl.workers.rollout.vllm_rollout.crop_credit import correct_option
from verl.workers.rollout.vllm_rollout.vllm_rollout_spmd import vLLMRollout_MultiTurn_ToolCall


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / '.cache/minio3'


def defer_benchmark_grading(**_):
    """Leave final answers for the selected benchmark's grading protocol."""
    return 0.0, 0.0, 0.0


def input_rows(args):
    if args.input:
        return json.loads(args.input.read_text())
    datasets = CACHE / 'paper/datasets'
    rng = random.Random(args.seed)
    rows = []
    for path in (datasets / 'DeepEyes_train_4K/train.json', datasets / 'Vstar_Bench/val.json'):
        pool = [row for row in json.loads(path.read_text())
                if correct_option(row['problem'], row['solution']) is not None
                and Path(row['images'][0]).is_file()]
        rows.extend(rng.sample(pool, args.questions // 2))
    rng.shuffle(rows)
    return rows


def record_rows(output, spec, config, tokenizer, stream):
    response_length = output.batch['responses'].shape[-1]
    attention = output.batch['attention_mask'][:, -response_length:].bool()
    generated = output.batch['multi_turn_response_mask'][:, -response_length:].bool()
    assignments = {}
    for assignment in ('A', 'B', 'C'):
        config.assignment = assignment
        batch = DataProto.from_dict(tensors={k: output.batch[k] for k in (
            'attention_mask', 'multi_turn_response_mask', 'responses')}, non_tensors={
            k: output.non_tensor_batch[k] for k in ('crop_calls', 'acc_scores', 'uid')})
        assignments[assignment] = compute_countercredit_advantage(batch, config, spec.trajectories, 1, 1.0)
    reference = assignments['B']
    for arm in ('A', 'C'):
        for field in ('crop_call_feedback', 'advantages'):
            torch.testing.assert_close(assignments[arm].batch[field], reference.batch[field])

    for index, uid in enumerate(output.non_tensor_batch['uid']):
        ids = output.batch['responses'][index]
        mask = attention[index] & generated[index]
        calls = reference.non_tensor_batch['crop_calls'][index]
        shuffled_calls = assignments['C'].non_tensor_batch['crop_calls'][index]
        assert sorted(call['action_advantage'] for call in shuffled_calls if call['action_advantage'] is not None) == sorted(
            call['action_advantage'] for call in calls if call['action_advantage'] is not None)
        for call, shuffled_call in zip(calls, shuffled_calls):
            call['shuffled_action_advantage'] = shuffled_call['action_advantage']
            positions = call['parameter_token_positions']
            assert not positions or mask[positions].all(), (uid, positions)
            call['parameter_tokens'] = tokenizer.convert_ids_to_tokens(ids[positions].tolist())

        advantage = reference.batch['advantages'][index, mask]
        record = {
            'doc_id': str(uid), 'sample': index % spec.trajectories,
            'correct': bool(output.non_tensor_batch['acc_scores'][index]),
            'exceeded': bool(output.batch['exceed_mask'][index]),
            'call_feedback': float(reference.batch['crop_call_feedback'][index]),
            'trajectory_advantage': float(advantage[0]) if advantage.numel() else None,
            'response_token_ids': ids[:int(attention[index].sum())].tolist(),
            'generated_token_positions': mask.nonzero().flatten().tolist(), 'calls': calls,
        }
        if spec.save_replay:
            record['replay'] = output.non_tensor_batch['replay'][index]
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
    stream.flush()


def record_benchmark_rows(output, rollout, stream):
    for index, uid in enumerate(output.non_tensor_batch['uid']):
        calls = output.non_tensor_batch['crop_calls'][index]
        observations = output.non_tensor_batch['multi_modal_data'][index]['image']
        history = Path(rollout.config.save_traj_dir, uid, 'traj.jsonl')
        with history.open() as source:
            turns = [row['text_output'] for line in source if 'text_output' in (row := json.loads(line))]
        stream.write(json.dumps({
            'doc_id': str(uid), 'final_response': turns[-1] if turns else '',
            'ground_truth': output.non_tensor_batch['ground_truth'][index],
            'cropping_calls': sum(call['status'] != 'budget_exceeded' for call in calls),
            'image_returns': sum(call['status'] == 'success' for call in calls),
            'visual_tokens': sum(int(rollout.calculate_image_token_num(view)) for view in observations),
            'calls': calls,
        }, ensure_ascii=False, allow_nan=False) + '\n')
    stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--input', type=Path, help='Mini-o3 four-choice JSON manifest')
    parser.add_argument('--questions', type=int, default=32, choices=(2, 32, 64))
    parser.add_argument('--trajectories', type=int, default=8)
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--probes', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save-replay', action='store_true')
    parser.add_argument('--autonomous-benchmark', action='store_true', help='Run one greedy rollout per input question')
    parser.add_argument('--model', type=Path, default=CACHE / 'repro/models/Mini-o3-7B-SFT')
    args = parser.parse_args()
    if args.autonomous_benchmark:
        if not args.input:
            parser.error('Benchmark evaluation requires a prepared input manifest')
        args.trajectories = 1
        args.probes = 0
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output.resolve()
    rows = input_rows(args)
    manifest = output / 'questions.json'
    with manifest.open('x') as stream:
        json.dump(rows, stream, ensure_ascii=False, indent=2)
    config = OmegaConf.load(ROOT / 'verl/trainer/config/ppo_trainer.yaml')
    config.data.max_prompt_length = 4096
    config.data.max_response_length = 2048
    rollout_config = config.actor_rollout_ref.rollout
    rollout_config.merge_with(OmegaConf.create({
        'n': args.trajectories, 'seed': args.seed, 'crop_credit_probe_seed': args.seed,
        'temperature': 0.0 if args.autonomous_benchmark else 1.0,
        'crop_credit_probes': args.probes, 'tensor_model_parallel_size': 1,
        'gpu_memory_utilization': 0.82, 'enforce_eager': True, 'free_cache_engine': False,
        'max_total_response_length': 16384, 'max_num_batched_tokens': 16384,
        'max_num_seqs': 12, 'vllm_infer_batch_size': 8, 'enable_chunked_prefill': False,
        'max_generation_round': 7, 'limit_mm_per_prompt': {'image': 7}, 'max_pixels': 2_000_000,
        'min_pixels': 40_000, 'use_raw_image': True, 'use_relative_coordinates': True,
        'multi_turn_prompt_type': 'v2', 'save_traj': True, 'save_traj_dir': str(output / 'trajectories'),
    }))
    OmegaConf.save(config, output / 'configuration.yaml', resolve=True)

    ray.init(include_dashboard=False, num_cpus=2, log_to_driver=True)
    torch.cuda.set_device(0)
    torch.distributed.init_process_group('nccl')
    model = str(args.model.resolve())
    tokenizer = hf_tokenizer(model)
    processor = hf_processor(model)
    dataset = MultiModalDataset(str(manifest), tokenizer, processor, image_key='images',
                                return_raw_chat=True, system_prompt=SYSTEM_PROMPT_MAP['tool_crop'],
                                max_prompt_length=config.data.max_prompt_length,
                                max_pixels=rollout_config.max_pixels, min_pixels=rollout_config.min_pixels,
                                use_raw_image=True, general_qa_reward_fn='general_qa_tool_mc')
    assert len(dataset) == len(rows), 'A diagnostic input was filtered'
    reward = NaiveMultiThreadsToolRewardManager(tokenizer, num_examine=0, gpt_threads=2,
                                               compute_score=defer_benchmark_grading if args.autonomous_benchmark else None,
                                               extra_info={
        'acc_reward_weight': 1.0, 'format_reward_weight': 0.0, 'tool_call_penalty': 0.0,
        'max_total_response_length': rollout_config.max_total_response_length,
        'extract_answer_tags': 'strict', 'general_qa_reward_fn': 'general_qa_tool_mc',
    })
    rollout = vLLMRollout_MultiTurn_ToolCall(model, rollout_config, tokenizer, processor,
                                            AutoConfig.from_pretrained(model), reward_fn=reward,
                                            use_vllm_sleep=False)
    result_path = 'predictions.jsonl' if args.autonomous_benchmark else 'rollouts.jsonl'
    with (output / result_path).open('x') as stream:
        for start in range(0, len(dataset), args.batch):
            began = time.monotonic()
            items = [dataset[index] for index in range(start, min(start + args.batch, len(dataset)))]
            for item in items:
                item['uid'] = item['doc_id']
            batch = DataProto.from_single_dict(collate_fn(items)).select(
                batch_keys=['input_ids', 'attention_mask', 'position_ids'],
                non_tensor_batch_keys=['raw_prompt_ids', 'multi_modal_data', 'image_size_used', 'raw_prompt',
                                       'index', 'data_source', 'ground_truth', 'uid'],
            )
            batch.meta_info.update(eos_token_id=tokenizer.eos_token_id, tool_call='crop', do_sample=not args.autonomous_benchmark,
                                   rejection_sample=False, countercredit=True, acc_reward_weight=1.0,
                                   format_reward_weight=0.0, use_tool_reward_weight=0.0,
                                   record_replay=args.save_replay or args.autonomous_benchmark)
            result = rollout.generate_sequences(batch)
            if args.autonomous_benchmark:
                record_benchmark_rows(result, rollout, stream)
            else:
                record_rows(result, args, config.algorithm.crop_credit, tokenizer, stream)
            print(f'Persisted {start + len(items)}/{len(dataset)} questions in {time.monotonic() - began:.1f}s', flush=True)
    torch.distributed.destroy_process_group()
    ray.shutdown()


if __name__ == '__main__':
    main()
