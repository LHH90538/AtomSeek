import os

os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import json, sys, tempfile, unittest
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swin_mol_json.mixture import BatchSampler, Dataset, MultiScaleSchedule, collate

POLICY = dict(sizes=[384, 512, 768], probabilities=[1 / 3] * 3, selection="per_global_microbatch")


class MultiScaleTests(unittest.TestCase):
    def test_resume_prefetch_ddp_and_original_source_sequence(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            np.save(p / "train_a.npy", np.arange(101))
            np.save(p / "train_b.npy", np.arange(101, 202))
            kw = dict(path=p, weights=dict(a=0.4, b=0.6), batch_size=12, seed=739)
            old = iter(BatchSampler(**kw))
            new = iter(BatchSampler(**kw, multi_scale=POLICY))
            sizes = set()
            for _ in range(50):
                a, b = next(old), next(new)
                self.assertEqual(a, [(i, s) for i, s, z in b])
                self.assertEqual(len({z for i, s, z in b}), 1)
                sizes.add(b[0][2])
            self.assertEqual(sizes, {384, 512, 768})
            committed = b[0][1]
            expected = next(new)
            for _ in range(8):
                next(new)  # Worker prefetch must not affect replay.
            resumed = next(iter(BatchSampler(**kw, state=committed, multi_scale=POLICY)))
            left = next(
                iter(BatchSampler(**kw, state=committed, rank=0, world=2, multi_scale=POLICY))
            )
            right = next(
                iter(BatchSampler(**kw, state=committed, rank=1, world=2, multi_scale=POLICY))
            )
            self.assertEqual(expected, resumed)
            self.assertEqual(left + right, resumed)

    def test_exact_pixel_letterbox_and_target_coordinate_transform(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            im = Image.new("RGB", (301, 113), "white")
            im.putpixel((150, 56), (0, 0, 0))
            im.save(p / "image.png")
            g = dict(
                symbols=["C", "[Me]"],
                coords=[[500, 500], [250, 250]],
                bonds=[[0, 1, 1]],
                brackets=[],
            )
            row = dict(id="geometry", image=str(p / "image.png"), dataset_source="a", graph=g)
            (p / "train.jsonl").write_text(json.dumps(row) + "\n")
            np.save(p / "train_offsets.npy", np.array([0], dtype=np.int64))
            d = Dataset(p, image_size=384)
            for size in POLICY["sizes"]:
                x, t = d[(0, dict(next_microbatch=1), size)]
                self.assertEqual(tuple(x.shape), (3, size, size))
                self.assertEqual(t["input_size"], size)
                nw, nh = size, round(113 * size / 301)
                ox, oy = 0, (size - nh) // 2
                expected = (np.array(g["coords"]) / 1000 * np.array([nw, nh]) + [ox, oy]) / size
                np.testing.assert_allclose(t["coords"].numpy(), expected, atol=1e-7)
                original = (t["coords"].numpy() * size - [ox, oy]) / [nw, nh] * 1000
                np.testing.assert_allclose(original, g["coords"], atol=1e-4)
                self.assertEqual(t["graph"], g)
                self.assertEqual(tuple(collate([(x, t), (x, t)])[0].shape), (2, 3, size, size))
            a, t = d[0]
            b, u = d[(0, None, 384)]
            np.testing.assert_array_equal(a.numpy(), b.numpy())
            self.assertEqual(t["letterbox"], u["letterbox"])

    def test_invalid_config_and_sampling_does_not_change_global_rng(self):
        for policy in [
            dict(POLICY, sizes=[384, 384, 768]),
            dict(POLICY, probabilities=[0.1, 0.2, 0.3]),
            dict(POLICY, probabilities=[0.5, float("nan"), 0.5]),
            dict(POLICY, selection="per_image"),
        ]:
            with self.assertRaises(ValueError):
                MultiScaleSchedule(policy, 1)
        np.random.seed(41)
        state = np.random.get_state()
        s = MultiScaleSchedule(POLICY, 1)
        for i in range(100):
            s.size(i)
        current = np.random.get_state()
        self.assertEqual(state[0], current[0])
        np.testing.assert_array_equal(state[1], current[1])
        self.assertEqual(state[2:], current[2:])


if __name__ == "__main__":
    unittest.main()
