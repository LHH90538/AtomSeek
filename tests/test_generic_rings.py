import copy
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swin_mol_json.schema import (
    generic_ring_atom,
    canonicalize,
    label_text,
    node_class,
    LABEL_CLASS,
)
from swin_mol_json.soft_adaptive import deduplicate, text_width
from swin_mol_json.soft import deduplicate as fixed_deduplicate
from atomseek.postprocess import final_display_graph


def ring(family="Ar", radius=3):
    return {
        "symbols": [f"[{family}-C]"] * 6,
        "coords": [
            [
                round(500 + radius * math.cos(i * math.pi / 3), 1),
                round(500 + radius * math.sin(i * math.pi / 3), 1),
            ]
            for i in range(6)
        ],
        "bonds": [[i, (i + 1) % 6, 1 + (i % 2)] for i in range(6)],
        "brackets": [{"atoms": list(range(6)), "repeat": "n"}],
    }


class GenericRingTests(unittest.TestCase):
    def test_atomic_suffix_and_literal_identity(self):
        for symbol, expected in {
            "[Ar-C]": ("Ar", "C"),
            "[Het-N]": ("Het", "N"),
            "[Het-N+]": ("Het", "[N+]"),
            "[Ar-13C]": ("Ar", "[13C]"),
            "[Het-S•-]": ("Het", "[S•-]"),
        }.items():
            self.assertEqual(generic_ring_atom(symbol), expected)
            self.assertEqual(node_class(symbol), LABEL_CLASS)
            self.assertEqual(label_text(symbol), symbol[1:-1])
        for symbol in ["C", "[Ar]", "[Het]", "[Ar1]", "[Ar-CO2Et]", "[Het-Xx]", "[Ar-]", None]:
            self.assertIsNone(generic_ring_atom(symbol))

    def test_canonicalization_preserves_tags_bonds_and_repeats(self):
        g = ring(radius=100)
        g["symbols"][2] = "[Ar-N]"
        before = copy.deepcopy(g)
        out = canonicalize(g)
        self.assertEqual(g, before)
        self.assertEqual(sorted(out["symbols"]), sorted(g["symbols"]))
        self.assertEqual(len(out["bonds"]), 6)
        self.assertEqual(out["brackets"][0]["atoms"], list(range(6)))

    def test_dense_ring_vertices_survive_both_cleanup_modes(self):
        for family in ["Ar", "Het"]:
            g = ring(family)
            for cleanup in [deduplicate, fixed_deduplicate]:
                out, _ = cleanup(g, [768, 768])
                self.assertEqual(canonicalize(out), canonicalize(g))
            for molecular in [False, True]:
                out, _ = final_display_graph(g, [768, 768], molecular)
                self.assertEqual(canonicalize(out), canonicalize(g))

    def test_duplicate_vertex_still_merges_in_either_saved_order(self):
        for prepend in [False, True]:
            g = ring()
            p = [g["coords"][0][0] + 0.1, g["coords"][0][1]]
            if prepend:
                g["symbols"].insert(0, "[Ar-C]")
                g["coords"].insert(0, p)
                g["bonds"] = [[a + 1, b + 1, t] for a, b, t in g["bonds"]]
                g["brackets"][0]["atoms"] = list(range(1, 7))
            else:
                g["symbols"].append("[Ar-C]")
                g["coords"].append(p)
            for cleanup in [deduplicate, fixed_deduplicate]:
                out, info = cleanup(g, [768, 768])
                self.assertEqual(info["removed_nodes"], 1)
                self.assertEqual(len(out["symbols"]), 6)
                self.assertEqual(len(out["bonds"]), 6)
                self.assertEqual(len(out["brackets"][0]["atoms"]), 6)

    def test_prefix_is_not_printed_vertex_width(self):
        self.assertEqual(text_width("[Ar-C]", 30), 0)
        self.assertEqual(text_width("[Het-C]", 30), 0)
        self.assertEqual(text_width("[Het-N]", 30), text_width("N", 30))


if __name__ == "__main__":
    unittest.main()
