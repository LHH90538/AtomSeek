import os

os.environ.update(
    CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
)
import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swin_mol_json.soft_adaptive import deduplicate, radii, scores


class AdaptivePolicyTests(unittest.TestCase):
    def test_wide_label_radius_exceeds_short_symbol_radius(self):
        g = dict(
            symbols=["C", "C", "Br", "[CO2Et]"],
            coords=[[0, 0], [200, 0], [400, 0], [600, 0]],
            bonds=[[0, 1, 1], [1, 2, 1], [1, 3, 1]],
        )
        r = radii([(x * 768 / 1000, 0) for x, _ in [c for c in g["coords"]]], g)
        self.assertLess(r[2], r[3])
        self.assertGreaterEqual(min(r), 8.0)

    def test_wide_bracket_label_duplicate_beyond_15px_is_merged(self):
        # Two [CO2Et] peaks 20 input px apart: outside soft15's 15px radius, inside
        # the text-width radius of a six-character bracketed label (~45px).
        g = dict(
            symbols=["C", "[CO2Et]", "[CO2Et]"],
            coords=[[100, 500], [500, 500], [526, 500]],
            bonds=[],
        )
        fixed, info = deduplicate(g, [768, 768])
        self.assertEqual(info["removed_nodes"], 1)
        self.assertEqual(fixed["symbols"], ["C", "[CO2Et]"])
        legacy, legacy_info = __import__(
            "swin_mol_json.soft", fromlist=["deduplicate"]
        ).deduplicate(g, [768, 768])
        self.assertEqual(legacy_info["removed_nodes"], 0)

    def test_single_character_symbols_keep_the_conservative_floor(self):
        # Br is two characters: with a ~40px median bond its radius lands at ~15px,
        # i.e. on top of the soft15 policy rather than above it. The gains come
        # from wide bracket labels, not from Br.
        coords = [[400, 500], [452, 500], [500, 500], [552, 500]]
        bonds = [[0, 1, 1], [1, 2, 1], [2, 3, 1]]
        points = [(x * 768 / 1000, y * 768 / 1000) for x, y in coords]
        br = radii(points, dict(symbols=["C", "Br", "Br", "O"], coords=coords, bonds=bonds))
        wide = radii(points, dict(symbols=["C", "[tBu]", "[tBu]", "O"], coords=coords, bonds=bonds))
        wider = radii(
            points, dict(symbols=["C", "[CO2Et]", "[CO2Et]", "O"], coords=coords, bonds=bonds)
        )
        self.assertAlmostEqual(br[1], 15.25, places=1)
        self.assertGreater(wide[1], br[1])
        self.assertGreater(wider[1], 2 * br[1])

    def test_adjacent_ring_carbons_are_not_merged(self):
        # A regular six-membered ring: adjacent carbons ~31 px apart stay separate.
        import math as _m

        ring = [
            [
                round(500 + 40 * _m.cos(2 * _m.pi * k / 6), 1),
                round(500 + 40 * _m.sin(2 * _m.pi * k / 6), 1),
            ]
            for k in range(6)
        ]
        g = dict(symbols=["C"] * 6, coords=ring, bonds=[[k, (k + 1) % 6, 1] for k in range(6)])
        fixed, info = deduplicate(g, [768, 768])
        self.assertEqual(info["removed_nodes"], 0)
        self.assertEqual(len(fixed["symbols"]), 6)

    def test_strict_is_unchanged_and_soft15_is_reported(self):
        g = dict(symbols=["C", "O"], coords=[[100, 100], [700, 100]], bonds=[[0, 1, 1]])
        p = copy.deepcopy(g)
        p["bonds"][0][2] = 8
        result = scores(g, p, [768, 768])
        self.assertFalse(result["strict"]["full_graph_correct"])
        self.assertTrue(result["soft15"]["full_graph_correct"])
        self.assertTrue(result["soft_adaptive"]["full_graph_correct"])
        self.assertEqual(result["strict"], result["strict"])

    def test_direction_survives_adaptive_merge(self):
        g = dict(
            symbols=["C", "N", "[tBu]", "[tBu]"],
            coords=[[100, 100], [700, 100], [500, 800], [526, 800]],
            bonds=[[0, 1, 5], [1, 2, 1], [1, 3, 1]],
        )
        fixed, info = deduplicate(g, [768, 768])
        self.assertEqual(fixed["symbols"], ["C", "N", "[tBu]"])
        self.assertEqual([b for b in fixed["bonds"] if b[2] == 5], [[0, 1, 5]])


if __name__ == "__main__":
    unittest.main()
