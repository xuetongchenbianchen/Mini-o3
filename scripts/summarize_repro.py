"""Validate and summarize a completed local GRPO run."""
import argparse
import ast
import json
import math
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--updates", type=int, required=True)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    log = re.sub(r"\x1b\[[0-9;]*m", "", (root / "train.log").read_text(errors="replace"))
    steps = []
    final_metrics = None
    for line in log.splitlines():
        match = re.search(r"\bstep:(\d+) - (.*)", line)
        if match and "actor/grad_norm:" in match[2]:
            metrics = {}
            for item in match[2].split(" - "):
                key, value = item.rsplit(":", 1)
                metrics[key] = float(value)
            steps.append({"step": int(match[1]), **metrics})
        match = re.search(r"Final validation metrics: (\{.*\})", line)
        if match:
            final_metrics = ast.literal_eval(match[1])
    assert [step["step"] for step in steps] == list(range(1, args.updates + 1)), "Missing optimizer updates"
    assert all(math.isfinite(step["actor/grad_norm"]) for step in steps), "Non-finite gradient"
    assert any(step["actor/grad_norm"] > 0 for step in steps), "No nonzero gradient observed"
    assert final_metrics, "Final validation is missing"
    actor = root / "checkpoints" / f"global_step_{args.updates}" / "actor"
    for rank in range(2):
        path = actor / f"model_world_size_2_rank_{rank}.pt"
        assert path.is_file() and path.stat().st_size > 0, path
    model = actor / "huggingface"
    index = json.loads((model / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    assert all((model / shard).is_file() for shard in shards), "Model export is incomplete"
    # Compare the exported output head with the official starting checkpoint.
    # This verifies that the saved model contains the training updates.
    from safetensors import safe_open
    import torch
    base = Path(__file__).resolve().parents[1] / ".cache/minio3/repro/models/Mini-o3-7B-SFT"
    base_index = json.loads((base / "model.safetensors.index.json").read_text())
    key = "lm_head.weight"
    changed = 0
    max_delta = 0.0
    with safe_open(base / base_index["weight_map"][key], framework="pt", device="cpu") as old_file, \
            safe_open(model / index["weight_map"][key], framework="pt", device="cpu") as new_file:
        old, new = old_file.get_tensor(key), new_file.get_tensor(key)
        assert old.shape == new.shape
        for start in range(0, new.shape[0], 4096):
            left, right = old[start:start + 4096], new[start:start + 4096]
            assert bool(torch.isfinite(right).all()), "Non-finite exported weights"
            changed += int(torch.count_nonzero(left != right))
            max_delta = max(max_delta, float((left.float() - right.float()).abs().max()))
        compared = new.numel()
    assert changed > 0, "Exported output head did not change from the starting checkpoint"
    report = {
        "status": "COMPLETED", "run_dir": str(root), "algorithm": "GRPO",
        "base_model": "Mini-o3/Mini-o3-7B-SFT", "gpus": 2,
        "training_samples": 64, "validation_samples": 16,
        "validation_rollouts_per_prompt": 1, "validation_do_sample": False,
        "optimizer_updates": len(steps), "rollouts_per_prompt": 4,
        "max_generation_rounds": 3, "reward": "general_qa_tool_mc (rule-based)",
        "validation": final_metrics, "training_metrics": steps,
        "checkpoint": str(actor), "huggingface_model": str(model),
        "export_verification": {"tensor": key, "compared_elements": compared,
                                "changed_elements": changed, "max_abs_delta": max_delta},
        "scope": "Reduced-scale pipeline reproduction; not a reproduction of the paper's full training or benchmark scores.",
    }
    (root / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "training_metrics"}, indent=2))


if __name__ == "__main__":
    main()
