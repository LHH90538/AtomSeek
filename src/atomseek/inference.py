"""Persistent, batched recognition with explicit model and vocabulary configuration."""

from __future__ import annotations
import json
import os
from pathlib import Path
import time


class Predictor:
    def __init__(self, config_path=None, *, weights=None, device=None, batch_size=8):
        started = time.perf_counter()
        from importlib.resources import files

        resources = files("atomseek").joinpath("resources")
        base = Path(config_path).resolve().parent if config_path else Path.cwd()

        def resource_path(name):
            return Path(str(resources.joinpath(name)))

        import numpy as np
        import torch
        from safetensors.torch import load_file
        from swin_mol_json.model import AtomSeekModel, ModelConfig
        from swin_mol_json.data import Vocabulary, letterbox_image
        from swin_mol_json.inference import decode_batch
        from .postprocess import final_display_graph
        from .mol_json_smiles import from_mol_json, safe, VERSION

        self.np, self.torch = np, torch
        self.letterbox, self.decode = letterbox_image, decode_batch
        self.cleanup, self.convert, self.safe = final_display_graph, from_mol_json, safe
        self.converter_version = VERSION
        torch.set_num_threads(4)
        # Thread pools may already be initialized by a host application.
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        torch.backends.mha.set_fastpath_enabled(False)
        self.config = config = dict(
            image_size=384, node_threshold=0.5, node_condition_scale=1.0, extra_padding_fraction=0.0
        )
        if config_path:
            config.update(json.loads(Path(config_path).read_text(encoding="utf-8")))

        def resolve(value):
            path = Path(value).expanduser()
            return path if path.is_absolute() else base / path

        self.vocabulary = Vocabulary.load(
            resolve(config["vocabulary"])
            if config.get("vocabulary")
            else resource_path("characters.json")
        )
        model_path = (
            resolve(config["model_config"])
            if config.get("model_config")
            else resource_path("model.json")
        )
        weight_path = (
            Path(weights).expanduser().resolve()
            if weights
            else resolve(config.get("weights", "weights/atomseek.safetensors"))
        )
        if not weight_path.is_file():
            raise FileNotFoundError(
                f"Model weights not found: {weight_path}. Pass --weights or set weights in the inference config."
            )
        metadata = weight_path.parent / "metadata.json"
        snapshot = json.loads(metadata.read_text(encoding="utf-8")) if metadata.is_file() else {}
        if "step" in snapshot:
            config["checkpoint_step"] = snapshot["step"]
        # Older and newer query splits have identical tensor shapes.
        saved_model = snapshot.get("model_config")
        if not config.get("model_config") and saved_model:
            model_config = ModelConfig.load(saved_model)
        else:
            model_config = ModelConfig.load(json.loads(model_path.read_text(encoding="utf-8")))
        if model_config.character_classes != len(self.vocabulary.tokens):
            raise ValueError("Model character classes do not match the vocabulary")
        model_config.pretrained_path = None
        self.model = AtomSeekModel(model_config)
        self.model.load_state_dict(load_file(str(weight_path)), strict=True)
        self.device = torch.device(
            device
            or os.getenv("ATOMSEEK_DEVICE")
            or ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self.batch_size = max(1, int(batch_size))
        self.model.to(self.device).eval()
        # Complete a forward pass before reporting hot-loaded.
        from PIL import Image

        self.predict(Image.new("RGB", (64, 64), "white"))
        self.details = {
            "checkpoint_step": config.get("checkpoint_step"),
            "device": str(self.device),
            "precision": "fp32",
            "batch_size": self.batch_size,
            "torch_version": torch.__version__,
            "converter_version": VERSION,
            "warmup_seconds": round(time.perf_counter() - started, 3),
        }

    def predict(self, image):
        return self.predict_many([image])[0]

    def predict_many(self, images):
        results = []
        for offset in range(0, len(images), self.batch_size):
            group = images[offset : offset + self.batch_size]
            results.extend(self._predict_group(group))
        return results

    def _predict_group(self, images):
        canvases, geometries = zip(
            *(self.letterbox(image, self.config["image_size"]) for image in images)
        )
        tensor = self.torch.stack(
            [
                self.torch.from_numpy(
                    self.np.asarray(canvas, dtype=self.np.float32).copy() / 255
                ).permute(2, 0, 1)
                for canvas in canvases
            ]
        ).to(self.device)
        try:
            with self.torch.inference_mode():
                predictions = self.decode(
                    self.model,
                    tensor,
                    self.vocabulary,
                    list(geometries),
                    node_threshold=self.config["node_threshold"],
                    node_condition_scale=self.config["node_condition_scale"],
                )
        except self.torch.cuda.OutOfMemoryError:
            del tensor
            self.torch.cuda.empty_cache()
            if len(images) == 1:
                raise
            middle = len(images) // 2
            return self._predict_group(images[:middle]) + self._predict_group(images[middle:])
        results = []
        for prediction, geometry in zip(predictions, geometries):
            try:
                results.append(self._result(prediction, geometry))
            except Exception as exc:
                results.append(error_result(exc))
        return results

    def _result(self, prediction, geometry):
        raw = prediction.get("graph")
        size = geometry["original_size"]
        cleaned, cleanup = self.cleanup(raw, size, molecular=False)
        molecular_raw = (
            self.safe(self.convert, raw, size)
            if raw is not None
            else {"ok": False, "reason": prediction["status"]}
        )
        molecular = (
            self.safe(self.convert, cleaned, size)
            if cleaned is not None
            else {"ok": False, "reason": "no_graph_after_postprocessing"}
        )
        return {
            "engine": "atomseek",
            "status": prediction["status"],
            "checkpoint_step": self.config.get("checkpoint_step"),
            "image_size": size,
            "geometry": geometry,
            "prediction": prediction,
            "raw_mol_json": raw,
            "mol_json": cleaned,
            "postprocessing": cleanup,
            "molecular_raw": molecular_raw,
            "molecular": molecular,
            "smiles": molecular.get("canonical_smiles") if molecular.get("ok") else None,
            "smiles_status": "ok"
            if molecular.get("ok") and molecular.get("canonical_smiles")
            else "non_smiles",
            "smiles_has_query_labels": bool(molecular.get("has_query_labels")),
            "conversion_reason": molecular.get("reason"),
            "converter_version": self.converter_version,
        }


def error_result(exc):
    return {
        "engine": "atomseek",
        "status": "error",
        "error": str(exc),
        "raw_mol_json": None,
        "mol_json": None,
        "smiles": None,
        "smiles_status": "non_smiles",
    }
