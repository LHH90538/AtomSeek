"""Portable, explicit launch of the shared AtomSeek training engine."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from importlib.resources import files

from swin_mol_json.data import Vocabulary, atomic_json, read_jsonl, sha256
from swin_mol_json.model import ModelConfig, repeat_vocabulary
from swin_mol_json.engine import source_weights, validate_launch


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    for key in ("dataset", "run", "initial_weights"):
        if config.get(key):
            value = Path(config[key]).expanduser()
            config[key] = str(
                value.resolve() if value.is_absolute() else (path.parent / value).resolve()
            )
    model = config.get("model", "release")
    if model == "release":
        model = json.loads(
            files("atomseek").joinpath("resources/model.json").read_text(encoding="utf-8")
        )
    elif isinstance(model, str):
        model = json.loads((path.parent / model).read_text(encoding="utf-8"))
    config["model"] = ModelConfig.load(model).dump()
    if config.get("device", "cuda") not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    devices = config.pop("devices", ["0"])
    if not devices or any(not isinstance(d, str) or not d.strip() or "," in d for d in devices):
        raise ValueError("devices must be a nonempty list of device identifiers")
    config.update(gpu_uuids=devices, world_size=len(devices))
    if config["device"] == "cpu" and len(devices) != 1:
        raise ValueError("CPU training supports one process")
    validate_launch(config)
    if config["global_microbatch"] % len(devices):
        raise ValueError("global_microbatch must be divisible by the device count")
    if config["budget_seconds"] <= config.get("checkpoint_reserve_seconds", 30):
        raise ValueError("Time budget must exceed the checkpoint reserve")
    return json.loads(json.dumps(config))


def validate_dataset(config):
    dataset = Path(config["dataset"])
    ready = json.loads((dataset / "READY.json").read_text(encoding="utf-8"))
    for name, expected in ready["files"].items():
        if sha256(dataset / name) != expected:
            raise ValueError(f"Dataset checksum mismatch: {name}")
    if sha256(dataset / "audit.json") != ready["audit_sha256"]:
        raise ValueError("Dataset audit checksum mismatch")
    source_weights(config, json.loads((dataset / "audit.json").read_text(encoding="utf-8")))
    vocabulary = Vocabulary.load(dataset / "characters.json")
    model = ModelConfig.load(config["model"])
    model.character_classes = len(vocabulary.tokens)
    config["model"] = json.loads(json.dumps(model.dump()))
    repeats = repeat_vocabulary(model)
    for row in read_jsonl(dataset / "train.jsonl"):
        graph = row["graph"]
        if len(graph["symbols"]) > model.max_nodes:
            raise ValueError(f"{row['id']}: max_nodes exceeded")
        if any(len(text.strip("[]")) > model.max_text_length for text in graph["symbols"]):
            raise ValueError(f"{row['id']}: max_text_length exceeded")
        if any(t not in model.active_bonds for _, _, t in graph["bonds"]):
            raise ValueError(f"{row['id']}: bond type is not active in the model")
        brackets = graph.get("brackets", [])
        if len(brackets) > model.repeat_queries or any(
            b["repeat"] not in repeats for b in brackets
        ):
            raise ValueError(f"{row['id']}: repeat label or count exceeds model configuration")
    return vocabulary


def launch(config_path, resume=None, dry_run=False):
    config = load_config(config_path)
    vocabulary = validate_dataset(config)
    if config.get("initial_weights") and not Path(config["initial_weights"]).is_file():
        raise FileNotFoundError(config["initial_weights"])
    if dry_run:
        return config
    run = Path(config["run"])
    run.mkdir(parents=True, exist_ok=True)
    resolved = run / "resolved_config.json"
    # A single launcher owns the run for its entire lifetime.
    lock = run / ".launch.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.write(descriptor, str(os.getpid()).encode())
        if (run / "latest.json").exists() and not resume:
            raise FileExistsError("Run already has checkpoints; supply --resume")
        if resume:
            checkpoint = Path(resume).resolve()
            metadata = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
            if metadata["config"] != config:
                raise ValueError("Resume configuration differs from checkpoint")
        atomic_json(resolved, config)
        atomic_json(run / "model.json", config["model"])
        atomic_json(run / "characters.json", vocabulary.dump())
        atomic_json(
            run / "inference.json",
            dict(
                model_config="model.json",
                vocabulary="characters.json",
                image_size=config["image_size"],
                node_threshold=0.5,
                node_condition_scale=1.0,
                extra_padding_fraction=0.0,
            ),
        )
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": ",".join(config["gpu_uuids"]),
            "OMP_NUM_THREADS": str(config["cpu_threads_per_rank"]),
        }
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={config['world_size']}",
            "--module",
            "swin_mol_json.engine",
            "--config",
            str(resolved),
        ]
        if resume:
            command += ["--resume", str(Path(resume).resolve())]
        subprocess.run(command, env=env, check=True)
    finally:
        os.close(descriptor)
        lock.unlink()
    return config
