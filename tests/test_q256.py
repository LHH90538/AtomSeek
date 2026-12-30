import unittest
from pathlib import Path

import torch

from atomseek.training import load_config
from swin_mol_json.engine import source_weights
from swin_mol_json.inference import decode_batch
from swin_mol_json.model import ModelConfig
from swin_mol_json.schema import BACKGROUND_CLASS, ELEMENTS, NODE_CLASSES, validate

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class Candidates(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = ModelConfig()

    def forward(self, images):
        count = images[0]
        logits = torch.zeros(1, 256, NODE_CLASSES)
        logits[0, :count, ELEMENTS.index("C")] = 20
        logits[0, count:, BACKGROUND_CLASS] = 20
        a = torch.arange(256)
        coords = torch.stack((a % 16, a // 16), 1) / 16 + 0.02
        return dict(logits=logits, coords=coords[None], states=torch.zeros(1, 256, 1), features=[])

    def bonds(self, *args):
        return dict(
            pairs=torch.empty(0, 2, dtype=torch.long),
            types=torch.empty(0, 15),
            direction=torch.empty(0, 2),
        )


class QueryTests(unittest.TestCase):
    def test_capacity(self):
        model = Candidates()
        for n in (128, 129, 256):
            result = decode_batch(model, [n], None)[0]
            self.assertEqual(result["status"], "ok")
            self.assertEqual(len(result["graph"]["symbols"]), n)
        graph = result["graph"]
        graph["symbols"].append("C")
        graph["coords"].append([999, 999])
        with self.assertRaisesRegex(ValueError, "node count"):
            validate(graph)
        model.config.max_nodes = 128
        self.assertEqual(decode_batch(model, [129], None)[0]["status"], "node_capacity_exceeded")

    def test_recipe(self):
        recipe = load_config(CONFIGS / "train-drug5.json")
        for model in (
            recipe["model"],
            load_config(CONFIGS / "train.json")["model"],
            ModelConfig().dump(),
        ):
            self.assertTrue(model["heatmap_guidance"])
            for key in ("queries", "heatmap_queries", "max_nodes"):
                self.assertEqual(model[key], 256)
        weights = source_weights(recipe, recipe)
        self.assertEqual(weights["chemdraw"], 0.2)
        self.assertEqual(weights["drug5"], 0.05)

    def test_sources(self):
        audit = {"source_sampling": {"b": 0.8, "a": 0.2}}
        self.assertEqual(source_weights({}, audit), audit["source_sampling"])
        self.assertEqual(
            list(source_weights({"source_sampling": {"a": 0.7, "b": 0.3}}, audit).items()),
            [("b", 0.3), ("a", 0.7)],
        )
        for weights in ({"a": 1}, {"a": 1, "b": 0.3}, {"a": -1, "b": 2}):
            with self.assertRaises(ValueError):
                source_weights({"source_sampling": weights}, audit)
