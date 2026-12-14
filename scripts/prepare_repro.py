"""Prepare the official SFT checkpoint and small VisualProbe splits in .cache."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
from pathlib import Path

MODEL_ID = "Mini-o3/Mini-o3-7B-SFT"
MODEL_REVISION = "cb052f4d6571d2edd2252f19191bcd33e7022512"
DEFAULT_MIRROR = "https://hf-mirror.com"
ROOT = Path(__file__).resolve().parents[1] / ".cache/minio3/repro"


def fetch(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    command = ["curl", "-4", "-fsSL", "--noproxy", "*", "--retry", "3",
               "--connect-timeout", "10", "--max-time", "300"]
    subprocess.run(command + [url, "-o", str(partial)], check=True)
    partial.replace(destination)


def matches(path, metadata):
    if not path.is_file() or path.stat().st_size != metadata["size"]:
        return False
    data = path.read_bytes()
    if "lfs" in metadata:
        return hashlib.sha256(data).hexdigest() == metadata["lfs"]["sha256"]
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == metadata["blobId"]


def fetch_verified(url, destination, metadata):
    if matches(destination, metadata):
        return
    fetch(url, destination)
    assert matches(destination, metadata), destination


def dataset(name, split, count, endpoint):
    local = ROOT / "datasets" / name
    metadata_path = local / "revision.json"
    if not metadata_path.is_file():
        fetch(f"{endpoint}/api/datasets/Mini-o3/{name}/revision/main?blobs=true", metadata_path)
    metadata = json.loads(metadata_path.read_text())
    files = {entry["rfilename"]: entry for entry in metadata["siblings"]}
    revision = metadata["sha"]
    download_url = f"{endpoint}/datasets/Mini-o3/{name}/resolve/{revision}"
    source = local / f"{split}.json"
    fetch_verified(f"{download_url}/{source.name}?download=true", source, files[source.name])
    rows = json.loads(source.read_text())[:count]
    assert len(rows) == count, (source, len(rows), count)
    images = sorted({image for row in rows for image in row["images"]})

    def image(relative):
        path = Path(relative)
        assert not path.is_absolute() and ".." not in path.parts and path.parts[0] == name, relative
        remote = path.relative_to(name).as_posix()
        fetch_verified(f"{download_url}/{remote}?download=true", local / remote, files[remote])

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(image, images))
    output = local / f"{split}_repro{count}.json"
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    print(f"Prepared {name}: {len(rows)} samples, {len(images)} verified images", flush=True)
    return {"dataset": f"Mini-o3/{name}", "revision": revision, "samples": len(rows),
            "file": str(output), "mirror": endpoint}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-count", type=int, default=64)
    parser.add_argument("--val-count", type=int, default=16)
    parser.add_argument("--endpoint", help="Hugging Face-compatible mirror for the checkpoint and datasets")
    parser.add_argument("--dataset-endpoint", help="Override the mirror for dataset downloads")
    args = parser.parse_args()
    assert args.train_count > 0 and args.val_count > 0
    model_endpoint = (args.endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_MIRROR).rstrip("/")
    dataset_endpoint = (
        args.dataset_endpoint or os.environ.get("MINIO3_DATASET_ENDPOINT") or args.endpoint or DEFAULT_MIRROR
    ).rstrip("/")
    model = ROOT / "models/Mini-o3-7B-SFT"
    index = model / "model.safetensors.index.json"
    ready = index.is_file() and all(
        (model / shard).is_file()
        for shard in set(json.loads(index.read_text())["weight_map"].values())
    )
    if not ready:
        if os.environ.get("MINIO3_DIRECT_NETWORK", "1") == "1":
            for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
                os.environ.pop(name, None)
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        from huggingface_hub import snapshot_download
        snapshot_download(MODEL_ID, revision=MODEL_REVISION, endpoint=model_endpoint, local_dir=model, max_workers=4)
    report = {
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION, "path": str(model)},
        "train": dataset("VisualProbe_train", "train", args.train_count, dataset_endpoint),
        "validation": dataset("VisualProbe_Easy", "val", args.val_count, dataset_endpoint),
    }
    (ROOT / "prepared-resources.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
