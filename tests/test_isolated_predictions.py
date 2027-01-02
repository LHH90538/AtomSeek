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

    def test_detached_aliases(self):
        for label in standalone_aliases():
            with self.subTest(label=label):
                result = convert(graph(["[" + label + "]"]))
                self.assertFalse(result["has_query_labels"])
                self.assertEqual(result["removed_disallowed_isolated_nodes"], [])
        self.assertEqual(convert(graph(["[TFA]"]))["canonical_smiles"], "O=C(O)C(F)(F)F")
        self.assertEqual(convert(graph(["[EtOH]"]))["canonical_smiles"], "CCO")
        self.assertEqual(convert(graph(["[NaCl]"]))["formal_charge"], 0)

    def test_coefficients_and_isotopes(self):
        for label in ("2[HCl]", "[2HCl]"):
            g = graph([label, "C", "C", "[35Cl-]", "[2H]", "[13C]"])
            g["bonds"] = [[1, 2, 1]]
            original = deepcopy(g)
            self.assertEqual(prune(g)[0], g)
            result = convert(g)
            self.assertCountEqual(result["canonical_smiles"].split("."),
                                  ["CC", "Cl", "Cl", "[35Cl-]", "[2H]", "[13C]"])
            self.assertEqual(g, original)
        self.assertEqual(convert(graph(["3[NH4+]", "3[Cl-]"]))["fragments"], 6)
        self.assertEqual(convert(graph(["2[BF4-]"]))["formal_charge"], -2)
        self.assertEqual(convert(graph(["[2TFA]"]))["fragments"], 2)
        self.assertEqual(convert(graph(["2[TFA]"]))["fragments"], 2)

    def test_unknown_components(self):
        g = graph(["C", "C", "[Unlisted]", "2[BArF-]", "[Rh(acac)(CO)2]", "[PF6]"])
        g["bonds"] = [[0, 1, 1]]
        self.assertEqual(prune(g)[0], g)
        result = convert(g)
        self.assertEqual(result["fragments"], 6)
        self.assertCountEqual(result["query_label_map"].values(), ["Unlisted", "BArF-", "Rh(acac)(CO)2", "PF6"])
        self.assertEqual(result["formal_charge"], 0)

    def test_invalid_coefficients(self):
        for label in ["0[Cl-]", "999999[HCl]", "2[HCl]"]:
            g = graph(["C", label])
            if label == "2[HCl]":
                g["bonds"] = [[0, 1, 1]]
            with self.assertRaises(ValueError):
                convert(g)

    def test_numbered_residue_captions(self):
        captions = ["Pro5", "Pro⁵", "Pro5′", "D-Phe4'", "D-Phe⁴", "Val1",
                    "Orn²", "Leu3", "D-Pro4", "Val¹′", "i+2", "i+1"]
        g = graph(["C", "O"] + ["[" + label + "]" for label in captions])
        g["bonds"] = [[0, 1, 1]]
        source = deepcopy(g)
        cleaned, info = final_display_graph(g, [768, 768])
        self.assertEqual(cleaned["symbols"], ["C", "O"])
        self.assertEqual(info["isolated_ch"]["removed_nodes"], len(captions))
        self.assertEqual(convert(g)["canonical_smiles"], "CO")
        self.assertEqual(g, source)

    def test_residue_guardrails(self):
        g = graph(["C", "[Proe]", "[Pro5]", "[Proline]", "[ProEt]", "[Pro+]",
                   "[I+2]", "[HCl]", "2[Cl-]", "[TFA]", "[Ornithine]", "[Unknown]"])
        g.update(bonds=[[0, 1, 1]], brackets=[dict(atoms=[2], repeat="n")])
        self.assertEqual(prune(g)[0], g)

    def test_noisy_captions_need_a_nearby_peptide(self):
        labels = ["[Proe]", "[Glne]", "[L-Vxl²]", "[D-Phec4′]"]
        kept = ["[Mes]", "[Trt]", "[ProEt]", "[Proline]", "[TFA]", "[HCl]", "[Pro+]", "2[Cl-]", "[Glyx]"]
        g = graph(["O", "C", "N", "C", "C", "O", "N"] + labels + kept)
        g["bonds"] = [[0, 1, 2], [1, 2, 1], [2, 3, 5], [3, 4, 1], [4, 5, 2], [4, 6, 1]]
        g["coords"] = [[100,100], [100,200], [200,200], [300,200], [400,200], [400,100], [500,200]]
        g["coords"] += [[90+60*i,350] for i in range(len(labels+kept)-1)] + [[990,990]]
        before = deepcopy(g)
        cleaned, info = final_display_graph(g, [768, 768])
        self.assertEqual(cleaned["symbols"], g["symbols"][:7] + kept)
        self.assertEqual(info["isolated_ch"]["removed_raw_indices"], [7, 8, 9, 10])
        self.assertEqual(convert(g)["removed_disallowed_isolated_nodes"], [7, 8, 9, 10])
        self.assertEqual(g, before)
        g["bonds"][4][2] = 1  # keep the atoms connected, break the second carbonyl
        self.assertEqual(prune(g)[0], g)
