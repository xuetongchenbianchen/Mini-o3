"""Check Mini-o3 imports and CUDA extensions without downloading any model."""
import argparse
import importlib
import json
import os
import socket
import sys
import tempfile
from pathlib import Path

import torch


def main():
    root = Path(__file__).resolve().parents[1]
    cache = root / ".cache" / "minio3"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=cache / "environment-check.json")
    args = parser.parse_args()
    assert Path(sys.prefix).resolve().is_relative_to(cache), sys.prefix
    assert sys.version_info[:2] == (3, 11), sys.version
    versions = {}
    for name in (
        "torch", "torchvision", "torchaudio", "torchdata", "transformers",
        "vllm", "flash_attn", "xformers", "ray", "tensordict", "datasets",
        "hydra", "peft", "qwen_vl_utils", "openai", "httpx", "verl",
    ):
        print(f"Checking import: {name}", flush=True)
        module = importlib.import_module(name)
        versions[name] = getattr(module, "__version__", "import OK")
    for name in (
        "vllm._C", "vllm.v1.engine.async_llm", "verl.trainer.main_ppo",
        "verl.workers.fsdp_workers", "verl.workers.rollout.vllm_rollout.vllm_async_engine",
    ):
        print(f"Checking import: {name}", flush=True)
        importlib.import_module(name)

    assert torch.cuda.is_available(), "CUDA is unavailable"
    devices = []
    from flash_attn import flash_attn_func
    from torchvision.ops import nms
    from xformers.ops import memory_efficient_attention

    for index in range(torch.cuda.device_count()):
        print(f"Checking CUDA kernels on GPU {index}", flush=True)
        device = torch.device("cuda", index)
        torch.cuda.set_device(device)
        q = torch.randn(1, 64, 4, 64, device=device, dtype=torch.float16)
        k, v = torch.randn_like(q), torch.randn_like(q)
        reference = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2)
        torch.testing.assert_close(flash_attn_func(q, k, v), reference, atol=0.003, rtol=0.003)
        torch.testing.assert_close(memory_efficient_attention(q, k, v), reference, atol=0.003, rtol=0.003)
        boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 9, 9]], device=device, dtype=torch.float32)
        scores = torch.tensor([0.9, 0.8], device=device)
        assert nms(boxes, scores, 0.5).tolist() == [0]
        torch.cuda.synchronize()
        devices.append({"index": index, "name": torch.cuda.get_device_name(index), "kernels": "PASS"})

    report = {
        "python": sys.version.split()[0], "executable": sys.executable,
        "cuda_runtime": torch.version.cuda, "versions": versions, "gpus": devices,
        "cache": str(cache), "ray_tmpdir": os.environ.get("RAY_TMPDIR"), "hostname": socket.gethostname(),
        "status": "PASS",
    }
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    Path(stream.name).replace(args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
