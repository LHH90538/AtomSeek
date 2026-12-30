"""Exercise public commands and installed-style paths without private assets or GPUs."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image
from atomseek.datasets import prepare_dataset
from atomseek.training import launch
from swin_mol_json.data import sha256

ROOT = Path(__file__).resolve().parents[1]


def manifests(path):
    for split in ["train", "valid"]:
        Image.new("RGB", (64, 64), "white").save(path / f"{split}.png")
        row = dict(
            id=split,
            image=f"{split}.png",
            graph=dict(symbols=["C", "O"], coords=[[200, 500], [800, 500]], bonds=[[0, 1, 1]]),
        )
        (path / f"{split}.jsonl").write_text(json.dumps(row) + "\n")


class DatasetTests(unittest.TestCase):
    def test_relative_paths_checksums_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            manifests(path)
            prepare_dataset(path / "train.jsonl", path / "prepared", path / "valid.jsonl")
            ready = json.loads((path / "prepared/READY.json").read_text())
            for name, digest in ready["files"].items():
                self.assertEqual(sha256(path / "prepared" / name), digest)
            row = json.loads((path / "prepared/train.jsonl").read_text())
            self.assertEqual(row["image"], str(path / "train.png"))
            with self.assertRaises(FileExistsError):
                prepare_dataset(path / "train.jsonl", path / "prepared")

    def test_split_leakage_is_rejected_without_partial_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            manifests(path)
            row = json.loads((path / "valid.jsonl").read_text())
            row["image"] = "train.png"
            (path / "valid.jsonl").write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "multiple splits"):
                prepare_dataset(path / "train.jsonl", path / "prepared", path / "valid.jsonl")
            self.assertFalse((path / "prepared").exists())

    def test_unknown_checkpoint_vocabulary_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            manifests(path)
            (path / "vocabulary.json").write_text(json.dumps(dict(characters=["C"])))
            with self.assertRaisesRegex(ValueError, "missing from vocabulary"):
                prepare_dataset(
                    path / "train.jsonl", path / "prepared", vocabulary=path / "vocabulary.json"
                )


class CommandTests(unittest.TestCase):
    def test_help_needs_no_model_weights(self):
        result = subprocess.run(
            [sys.executable, "-m", "atomseek", "--help"], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("prepare", result.stdout)
        self.assertIn("evaluate", result.stdout)

    def test_cpu_training_checkpoint_resume_and_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            manifests(path)
            prepare_dataset(path / "train.jsonl", path / "prepared", path / "valid.jsonl")
            config = json.loads((ROOT / "configs/train.json").read_text())
            config.update(
                device="cpu",
                dataset="prepared",
                run="run",
                global_microbatch=1,
                accumulation=1,
                effective_batch=1,
                workers_per_rank=0,
                cpu_threads_per_rank=1,
                max_steps=1,
                budget_seconds=3600,
            )
            config["model"] = dict(
                backbone="test",
                hidden_dim=32,
                queries=8,
                max_nodes=4,
                decoder_layers=1,
                heads=4,
                feedforward=64,
                relation_layers=1,
                text_decoder_layers=1,
                text_memory_grid=[2, 3],
                text_global_grid=2,
                max_text_length=8,
                dropout=0,
                gradient_checkpointing=False,
                active_bonds=list(range(1, 15)),
            )
            (path / "train.json").write_text(json.dumps(config))
            checked = launch(path / "train.json", dry_run=True)
            self.assertEqual(checked["world_size"], 1)
            self.assertFalse((path / "run").exists())
            environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
            command = [
                sys.executable,
                "-m",
                "atomseek",
                "train",
                "--config",
                str(path / "train.json"),
            ]
            trained = subprocess.run(
                command, env=environment, capture_output=True, text=True, timeout=120
            )
            self.assertEqual(trained.returncode, 0, trained.stdout + trained.stderr)
            latest = json.loads((path / "run/latest.json").read_text())
            self.assertEqual(latest["step"], 1)
            checkpoint = Path(latest["checkpoint"])
            self.assertTrue((checkpoint / "training_state.pt").is_file())
            original = sha256(checkpoint / "ema.safetensors")
            resumed = subprocess.run(
                command + ["--resume", str(checkpoint)],
                env=environment,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(resumed.returncode, 0, resumed.stdout + resumed.stderr)
            restored = Path(json.loads((path / "run/latest.json").read_text())["checkpoint"])
            self.assertEqual(sha256(restored / "ema.safetensors"), original)
            inference = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "atomseek",
                    "predict",
                    str(path / "valid.png"),
                    "--weights",
                    str(restored / "ema.safetensors"),
                    "--config",
                    str(path / "run/inference.json"),
                    "--device",
                    "cpu",
                ],
                env=environment,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(inference.returncode, 0, inference.stdout + inference.stderr)
            result = json.loads(inference.stdout)
            self.assertIn("mol_json", result)
            self.assertIn("raw_mol_json", result)
            self.assertEqual(result["checkpoint_step"], 1)
            self.assertEqual(result["image_size"], [64, 64])
            evaluation = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "atomseek",
                    "evaluate",
                    "--data",
                    str(path / "prepared"),
                    "--weights",
                    str(restored / "ema.safetensors"),
                    "--config",
                    str(path / "run/inference.json"),
                    "--device",
                    "cpu",
                ],
                env=environment,
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(evaluation.returncode, 0, evaluation.stdout + evaluation.stderr)
            report = json.loads(evaluation.stdout)
            self.assertEqual(report["samples"], 1)
            self.assertIn(report["invalid"], [0, 1])
            self.assertFalse((path / "run/.launch.lock").exists())
