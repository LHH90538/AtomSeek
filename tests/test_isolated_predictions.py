import unittest
from copy import deepcopy

from atomseek.postprocess import final_display_graph, prune
from atomseek.mol_json_smiles.graph_postprocessing import standalone_aliases
from atomseek.mol_json_smiles import from_mol_json as convert


def graph(symbols):
    return dict(symbols=symbols, coords=[[50 * (i % 18), 50 * (i // 18)] for i in range(len(symbols))], bonds=[])


class IsolatedPredictions(unittest.TestCase):
    def test_annotations(self):
        g = graph(["[Phe]", "C", "[Gln]", "[L-Tyr]", "[1-Pd(I)]", "O", "[Phe]", "[cis]", "[trans]", "H"])
        g.update(bonds=[[5, 1, 5], [1, 6, 8]], brackets=[dict(atoms=[9], repeat="n")])
        original = deepcopy(g)
        for molecular in (True, False):
            result, info = final_display_graph(g, [768, 768], molecular=molecular)
            self.assertEqual(result["symbols"], ["C", "O", "[Phe]", "H"])
            self.assertIn([1, 0, 5], result["bonds"])
            self.assertIn([0, 2, 8], result["bonds"])
            self.assertEqual(result["brackets"][0]["atoms"], [3])
            self.assertEqual(info["isolated_ch"]["removed_raw_indices"], [0, 2, 3, 4, 7, 8])
            self.assertEqual(g, original)

    def test_standalone_table(self):
        labels = standalone_aliases()
        self.assertIn("HCl", labels)
        g = graph(["[" + x + "]" for x in sorted(labels)])
        self.assertEqual(prune(g)[0], g)

    def test_ions(self):
        g = graph(["[K+]", "[Cl-]", "[Fe3+]", "[35Cl-]", "[NH4+]", "[OH-]", "[BF4-]", "[NO3-]", "[HCl]"])
        self.assertEqual(prune(g)[0], g)
        self.assertEqual(convert(g)["removed_disallowed_isolated_nodes"], [])
        self.assertEqual(convert(graph(["[NH4+]"]))["canonical_smiles"], "[NH4+]")

    def test_display_only(self):
        g = graph(["[2HCl]", "[13C]", "[2H]", "Pd", "[H2O]", "[NaCl]"])
        self.assertEqual(prune(g)[0], g)
        result, info = prune(graph(["C", "H", "O", "N", "[C]", "[Gln]", "[L-ProII]", "[L-Ser]"]))
        self.assertIsNone(result)
        self.assertTrue(info["all_nodes_removed"])
