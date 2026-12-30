import os

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import copy
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swin_mol_json.soft import scores, deduplicate
from swin_mol_json.mixture import BatchSampler


class SoftPolicyTests(unittest.TestCase):
    def test_equivalence_is_only_one_and_eight(self):
        g = dict(symbols=["C", "O"], coords=[[100, 100], [700, 100]], bonds=[[0, 1, 1]])
        p = copy.deepcopy(g)
        p["bonds"][0][2] = 8
        r = scores(g, p, [768, 768])
        self.assertFalse(r["strict"]["full_graph_correct"])
        self.assertTrue(r["soft15"]["full_graph_correct"])
        p["bonds"][0][2] = 13
        self.assertFalse(scores(g, p, [768, 768])["soft15"]["full_graph_correct"])

    def test_duplicate_remap_preserves_edges_and_repeat_members(self):
        g = dict(
            symbols=["[R1]", "C", "[R1]"],
            coords=[[100, 100], [600, 100], [110, 100]],
            bonds=[[2, 1, 9]],
            brackets=[dict(repeat="n", atoms=[1, 2])],
        )
        p, info = deduplicate(g, [768, 768])
        self.assertEqual(info["removed_nodes"], 1)
        self.assertEqual(p["bonds"], [[0, 1, 9]])
        self.assertEqual(p["brackets"], [dict(repeat="n", atoms=[0, 1])])
        self.assertEqual(len(g["symbols"]), 3)

    def test_input_pixel_threshold_and_symbol_constraint(self):
        g = dict(symbols=["C", "C", "N"], coords=[[100, 100], [120, 100], [100, 100]], bonds=[])
        # 20 normalized units are 15.36 input pixels, outside radius.
        p, _ = deduplicate(g, [1536, 768])
        self.assertEqual(len(p["symbols"]), 3)
        g["coords"][1][0] = 119
        p, _ = deduplicate(g, [1536, 768])
        self.assertEqual(p["symbols"], ["C", "N"])

    def test_direction_and_repeat_text_remain_exact(self):
        g = dict(
            symbols=["C", "N"],
            coords=[[100, 100], [700, 100]],
            bonds=[[0, 1, 5]],
            brackets=[dict(repeat="n", atoms=[0])],
        )
        p = copy.deepcopy(g)
        p["bonds"] = [[1, 0, 5]]
        self.assertFalse(scores(g, p, [768, 768])["soft15"]["full_graph_correct"])
        p = copy.deepcopy(g)
        p["brackets"][0]["repeat"] = "m"
        self.assertFalse(scores(g, p, [768, 768])["soft15"]["full_graph_correct"])


class SamplerTests(unittest.TestCase):
    def test_resume_reproduces_prefetched_batch_and_shards(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            np.save(p / "train_a.npy", np.arange(100))
            np.save(p / "train_b.npy", np.arange(100, 200))
            weights = dict(a=0.4, b=0.6)
            it = iter(BatchSampler(p, weights, 12, 111))
            first = next(it)
            expected = next(it)
            resumed = next(iter(BatchSampler(p, weights, 12, 111, first[0][1])))
            self.assertEqual(expected, resumed)
            left = next(iter(BatchSampler(p, weights, 12, 111, first[0][1], 0, 2)))
            right = next(iter(BatchSampler(p, weights, 12, 111, first[0][1], 1, 2)))
            self.assertEqual(left + right, expected)


class DirectTextTests(unittest.TestCase):
    def test_teacher_causality_and_repeated_characters(self):
        import torch
        from swin_mol_json.data import Vocabulary
        from swin_mol_json.model import ModelConfig
        from swin_mol_json.text import NodeTextDecoder

        torch.set_num_threads(1)
        torch.manual_seed(1)
        v = Vocabulary("Me112")
        c = ModelConfig(
            hidden_dim=32,
            heads=4,
            feedforward=64,
            character_classes=len(v.tokens),
            text_decoder_layers=1,
            text_memory_grid=(2, 3),
            text_memory_radii=(0.1, 0.2, 0.4, 0.8),
            text_global_grid=2,
            max_text_length=8,
            dropout=0,
        )
        head = NodeTextDecoder(c).eval()
        features = [
            torch.randn(1, 32, 8 // (2 ** min(i, 2)), 8 // (2 ** min(i, 2))) for i in range(4)
        ]
        states = torch.randn(1, 32)
        coords = torch.tensor([[0.5, 0.5]])
        ids = torch.tensor([0])
        inputs, gold = head.tokens.teacher_batch(["Me11"], v, 8, "cpu")
        changed = inputs.clone()
        changed[0, -1] = v.index["2"]
        a = head.teacher_logits(features, states, coords, ids, inputs)
        b = head.teacher_logits(features, states, coords, ids, changed)
        self.assertTrue(torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6))
        self.assertEqual(v.decode(v.encode("Me11")), "Me11")

    def test_box_free_graph_character_backward_without_optimizer(self):
        import torch
        from swin_mol_json.data import Vocabulary
        from swin_mol_json.model import ModelConfig, AtomSeekModel
        from swin_mol_json.losses import Criterion
        from swin_mol_json.schema import node_class

        torch.set_num_threads(1)
        torch.manual_seed(2)
        v = Vocabulary("Me")
        c = ModelConfig(
            backbone="test",
            hidden_dim=32,
            queries=8,
            max_nodes=4,
            decoder_layers=1,
            heads=4,
            feedforward=64,
            relation_layers=1,
            character_classes=len(v.tokens),
            text_decoder_layers=1,
            text_memory_grid=(2, 3),
            text_global_grid=2,
            max_text_length=8,
            dropout=0,
            gradient_checkpointing=False,
        )
        model = AtomSeekModel(c)
        images = torch.rand(1, 3, 64, 64)
        target = dict(
            classes=torch.tensor([node_class("C"), node_class("[Me]")]),
            coords=torch.tensor([[0.3, 0.5], [0.7, 0.5]]),
            symbols=["C", "[Me]"],
            bonds=torch.tensor([[0, 1, 13]]),
            brackets=[],
        )
        output = model(images, [target], denoising=True)
        self.assertNotIn("boxes", output)
        self.assertFalse(hasattr(model, "boxes"))
        self.assertFalse(hasattr(model, "reader"))
        loss = Criterion(model, v)(output, [target], images, 2)
        self.assertNotIn("text_box", loss)
        self.assertTrue(torch.isfinite(loss["total"]))
        loss["total"].backward()
        self.assertTrue(
            any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in model.direct_text.parameters()
            )
        )


if __name__ == "__main__":
    unittest.main()
