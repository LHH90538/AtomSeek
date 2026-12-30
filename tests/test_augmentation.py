import copy
import json
import os

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
from pathlib import Path
import random
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swin_mol_json.augmentation import (
    DEFAULT_POLICY,
    BALL_MARKERS,
    plan,
    rotate,
    gaussian_blur,
    validate_policy,
)
from swin_mol_json.mixture import Dataset


class AugmentationTests(unittest.TestCase):
    def test_marker_protection_and_determinism_without_global_rng(self):
        random.seed(47)
        np.random.seed(31)
        a = random.getstate()
        b = np.random.get_state()
        for symbol in BALL_MARKERS:
            p = plan(DEFAULT_POLICY, 1, 0, 0, ["C", symbol])
            self.assertTrue(p["skipped_ball"])
            self.assertEqual((p["angle"], p["sigma"], p["threshold"]), (0.0, 0.0, None))
        x = [plan(DEFAULT_POLICY, 1, i, 9, ["C"]) for i in range(1000)]
        self.assertEqual(x, [plan(DEFAULT_POLICY, 1, i, 9, ["C"]) for i in range(1000)])
        self.assertTrue(any(p["angle"] for p in x))
        self.assertTrue(any(p["threshold"] for p in x))
        self.assertTrue(all(0.3 <= p["sigma"] <= 0.8 for p in x if p["sigma"]))
        self.assertEqual(random.getstate(), a)
        np.testing.assert_array_equal(np.random.get_state()[1], b[1])

    def test_rotation_pixel_centers_and_canvas_boundaries(self):
        image = Image.new("RGB", (101, 71), "white")
        image.putpixel((24, 18), (0, 0, 0))
        pts = np.array([[24.5, 18.5], [0, 0], [101, 0], [0, 71], [101, 71]], dtype=float)
        for angle in [-5.0, -2.3, 2.3, 5.0]:
            out, xy, geo = rotate(image, pts, angle)
            self.assertTrue(np.all(xy >= -1e-10))
            self.assertTrue(np.all(xy <= np.array(out.size) + 1e-10))
            weight = 255 - np.array(out)[:, :, 0].astype(float)
            yy, xx = np.indices(weight.shape)
            center = [
                ((xx + 0.5) * weight).sum() / weight.sum(),
                ((yy + 0.5) * weight).sum() / weight.sum(),
            ]
            np.testing.assert_allclose(center, xy[0], atol=0.18)
            inv = (xy - np.array(geo["offset"])) @ np.array(geo["matrix"])
            np.testing.assert_allclose(inv, pts, atol=1e-12)

    def test_gaussian_kernel_impulse_and_constant(self):
        for sigma in [0.3, 0.8]:
            image = Image.new("RGB", (31, 31), (42, 107, 223))
            np.testing.assert_array_equal(np.array(gaussian_blur(image, sigma)), np.array(image))
        a = np.full((31, 31, 3), 255, dtype=np.uint8)
        a[:, 15] = 0
        out = np.array(gaussian_blur(Image.fromarray(a), 0.8))
        self.assertGreater(out[15, 15, 0], 0)
        self.assertLess(out[15, 14, 0], 255)
        np.testing.assert_array_equal(out[:, 14], out[:, 16])
        np.testing.assert_array_equal(out[:, :, 0], out[:, :, 2])

    def test_dataset_disabled_eval_markers_and_binary(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            image = Image.new("RGB", (101, 71), "white")
            image.putpixel((24, 18), (12, 54, 100))
            image.save(p / "image.png")
            graph = dict(
                symbols=["C", "[Me]"],
                coords=[[242.6, 260.6], [700.0, 500.0]],
                bonds=[[0, 1, 1]],
                brackets=[dict(atoms=[0, 1], repeat="n")],
            )
            row = dict(id="sample", image=str(p / "image.png"), dataset_source="a", graph=graph)
            for split in ["train", "valid"]:
                (p / f"{split}.jsonl").write_text(json.dumps(row) + "\n")
                np.save(p / f"{split}_offsets.npy", np.array([0], dtype=np.int64))
            off = Dataset(p, image_size=384)
            old, t = off[0]
            policy = copy.deepcopy(DEFAULT_POLICY)
            policy["enabled"] = False
            actual, u = Dataset(p, image_size=384, augmentation_policy=policy)[0]
            np.testing.assert_array_equal(actual.numpy(), old.numpy())
            np.testing.assert_array_equal(t["coords"], u["coords"])
            actual, u = Dataset(
                p, split="valid", image_size=384, augmentation_policy=DEFAULT_POLICY
            )[0]
            np.testing.assert_array_equal(actual.numpy(), old.numpy())
            policy = copy.deepcopy(DEFAULT_POLICY)
            for name in ["blur", "rotate"]:
                policy[name]["probability"] = 0
            policy["binarize"]["probability"] = 1
            actual, u = Dataset(p, image_size=384, augmentation_policy=policy)[0]
            self.assertEqual(set(actual.unique().tolist()), {0.0, 1.0})
            self.assertEqual(u["graph"], graph)
            self.assertEqual(u["brackets"], graph["brackets"])
            graph["symbols"][1] = "[Blue]"
            row["graph"] = graph
            (p / "train.jsonl").write_text(json.dumps(row) + "\n")
            for name in ["blur", "rotate"]:
                policy[name]["probability"] = 1
            actual, u = Dataset(p, image_size=384, augmentation_policy=policy)[0]
            np.testing.assert_array_equal(actual.numpy(), old.numpy())
            self.assertTrue(u["augmentation"]["skipped_ball"])

    def test_invalid_policy(self):
        for key, value in [
            ("enabled", "yes"),
            ("skip_ball_markers", False),
            ("version", "unknown"),
        ]:
            p = copy.deepcopy(DEFAULT_POLICY)
            p[key] = value
            with self.assertRaises(ValueError):
                validate_policy(p)
        p = copy.deepcopy(DEFAULT_POLICY)
        p["blur"]["sigma"] = [-0.3, 0.8]
        with self.assertRaises(ValueError):
            validate_policy(p)


if __name__ == "__main__":
    unittest.main()
