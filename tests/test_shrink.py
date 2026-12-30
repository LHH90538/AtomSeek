import os

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import copy, json, sys, tempfile, unittest
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swin_mol_json.augmentation import (
    DEFAULT_POLICY,
    BALL_MARKERS,
    plan,
    shrink_canvas,
    validate_policy,
)
from swin_mol_json.mixture import Dataset


class ShrinkTests(unittest.TestCase):
    def test_probability_mutual_exclusion_and_ball_guard(self):
        p = copy.deepcopy(DEFAULT_POLICY)
        for name in ["blur", "binarize"]:
            p[name]["probability"] = 1
        plans = [plan(p, 71, i, 98, ["C"]) for i in range(10000)]
        selected = [x for x in plans if x["shrink_scale"] < 1]
        self.assertTrue(800 < len(selected) < 1200)
        for x in selected:
            self.assertTrue(0.7 <= x["shrink_scale"] <= 0.95)
            self.assertEqual(x["sigma"], 0)
            self.assertIsNone(x["threshold"])
        for marker in BALL_MARKERS:
            x = plan(p, 71, 0, 98, ["C", marker])
            self.assertEqual(x["shrink_scale"], 1)
            self.assertTrue(x["skipped_ball"])

    def test_missing_or_disabled_shrink_preserves_previous_decisions(self):
        old = copy.deepcopy(DEFAULT_POLICY)
        old.pop("shrink")
        off = copy.deepcopy(DEFAULT_POLICY)
        off["shrink"]["enabled"] = False
        for i in range(1000):
            self.assertEqual(plan(old, 2, i, 5, ["C"]), plan(off, 2, i, 5, ["C"]))
        self.assertEqual(
            plan(dict(DEFAULT_POLICY, enabled=False), 2, 0, 5, ["C"])["shrink_scale"], 1
        )

    def test_rounding_geometry_content_and_no_cropping(self):
        for size in [(384, 384), (301, 113)]:
            w, h = size
            image = Image.new("RGB", size, (23, 109, 201))
            points = np.array([[0, 0], [w, h], [w / 2, h / 2]], dtype=float)
            for scale in [0.7, 0.8137, 0.95]:
                out, xy, geo = shrink_canvas(image, points, scale)
                nw, nh = geo["resized_size"]
                ox, oy = geo["offset"]
                self.assertEqual(out.size, size)
                np.testing.assert_array_equal(
                    np.array(out)[oy : oy + nh, ox : ox + nw],
                    np.array(out.crop((ox, oy, ox + nw, oy + nh))),
                )
                np.testing.assert_array_equal(
                    np.array(out)[oy : oy + nh, ox : ox + nw],
                    np.broadcast_to([23, 109, 201], (nh, nw, 3)),
                )
                mask = np.ones((h, w), bool)
                mask[oy : oy + nh, ox : ox + nw] = False
                self.assertTrue((np.array(out)[mask] == 255).all())
                np.testing.assert_allclose(xy, points * [nw / w, nh / h] + [ox, oy])
                np.testing.assert_allclose((xy - [ox, oy]) / [nw / w, nh / h], points)
                self.assertTrue((xy >= 0).all())
                self.assertTrue((xy <= [w, h]).all())

    def test_pixel_centers_match_coordinate_mapping(self):
        im = Image.new("RGB", (384, 384), "white")
        for y in range(90, 95):
            for x in range(120, 125):
                im.putpixel((x, y), (0, 0, 0))
        out, xy, _ = shrink_canvas(im, np.array([[122.5, 92.5]]), 0.8137)
        weight = 255 - np.array(out)[:, :, 0].astype(float)
        yy, xx = np.indices(weight.shape)
        actual = [
            ((xx + 0.5) * weight).sum() / weight.sum(),
            ((yy + 0.5) * weight).sum() / weight.sum(),
        ]
        np.testing.assert_allclose(actual, xy[0], atol=0.15)

    def test_dataset_final_canvas_coordinates_and_eval_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            im = Image.new("RGB", (301, 113), "white")
            im.putpixel((90, 50), (0, 0, 0))
            im.save(p / "im.png")
            g = dict(
                symbols=["C", "[Me]"],
                coords=[[300.0, 500.0], [900.0, 700.0]],
                bonds=[[0, 1, 1]],
                brackets=[dict(atoms=[0, 1], repeat="n")],
            )
            row = dict(id="s", image=str(p / "im.png"), dataset_source="a", graph=g)
            for split in ["train", "valid"]:
                (p / f"{split}.jsonl").write_text(json.dumps(row) + "\n")
                np.save(p / f"{split}_offsets.npy", np.array([0], dtype=np.int64))
            policy = copy.deepcopy(DEFAULT_POLICY)
            for name in ["blur", "binarize", "rotate"]:
                policy[name]["probability"] = 0
            policy["shrink"].update(probability=1, scales=[0.7, 0.7])
            old, t = Dataset(p, image_size=384)[0]
            actual, u = Dataset(p, image_size=384, augmentation_policy=policy)[0]
            self.assertEqual(tuple(actual.shape), (3, 384, 384))
            geo = u["augmentation"]["shrink_geometry"]
            expected = (t["coords"].numpy() * 384 * np.array(geo["scale"]) + geo["offset"]) / 384
            np.testing.assert_allclose(u["coords"].numpy(), expected, atol=1e-7)
            self.assertEqual(u["graph"], g)
            self.assertEqual(u["brackets"], g["brackets"])
            self.assertTrue((actual[:, :57, :] == 1).all())
            val, v = Dataset(p, split="valid", image_size=384, augmentation_policy=policy)[0]
            np.testing.assert_array_equal(val, old)
            self.assertEqual(v["augmentation"]["shrink_scale"], 1)

    def test_reject_invalid_ranges(self):
        for scales in [[0, 0.95], [1, 0.7], [0.7, 1.01], [0.7, float("nan")]]:
            p = copy.deepcopy(DEFAULT_POLICY)
            p["shrink"]["scales"] = scales
            with self.assertRaises(ValueError):
                validate_policy(p)


if __name__ == "__main__":
    unittest.main()
