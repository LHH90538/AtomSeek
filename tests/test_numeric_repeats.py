"""Fixed repeat brackets expand into concrete molecules without changing source Mol-JSON."""

import copy
import unittest
from rdkit import Chem
from atomseek.mol_json_smiles import from_mol_json, safe


def chain(symbols, brackets):
    return {
        "symbols": symbols,
        "coords": [[100 + i * 70, 100 + (i % 2) * 70] for i in range(len(symbols))],
        "bonds": [[i, i + 1, 1] for i in range(len(symbols) - 1)],
        "brackets": brackets,
    }


class NumericRepeatTests(unittest.TestCase):
    def assertSmiles(self, graph, expected):
        before = copy.deepcopy(graph)
        result = from_mol_json(graph)
        self.assertEqual(result["canonical_smiles"], Chem.MolToSmiles(Chem.MolFromSmiles(expected)))
        self.assertEqual(graph, before)
        return result

    def test_fixed_carbon_repeat(self):
        self.assertSmiles(chain(["C", "C", "O"], [{"atoms": [1], "repeat": "3"}]), "CCCCO")

    def test_condensed_labels_inside_numeric_brackets(self):
        for label, expected in [
            ("[CH2]", "CCCCO"),
            ("[CH2CH2]", "CCCCCCCO"),
            ("[C(CH3)2]", "CC(C)(C)C(C)(C)C(C)(C)O"),
        ]:
            self.assertSmiles(chain(["C", label, "O"], [{"atoms": [1], "repeat": "3"}]), expected)

    def test_external_wedge_on_repeated_alkene(self):
        # MeO-N(Me)-C(=O)-C*(OH)(Me)-(CH=CH)2-Et
        graph = {
            "symbols": ["[Me]", "N", "[MeO]", "C", "C", "O", "C", "C", "C", "C", "C", "O"],
            "coords": [
                [184, 494],
                [336, 388],
                [337, 182],
                [487, 486],
                [487, 691],
                [337, 799],
                [484, 872],
                [630, 777],
                [773, 691],
                [919, 772],
                [919, 932],
                [630, 402],
            ],
            "bonds": [
                [0, 1, 1],
                [1, 2, 1],
                [1, 3, 1],
                [3, 4, 1],
                [3, 11, 2],
                [4, 5, 1],
                [4, 6, 6],
                [4, 7, 5],
                [7, 8, 2],
                [8, 9, 1],
                [9, 10, 1],
            ],
            "brackets": [{"atoms": [7, 8], "repeat": "2"}],
        }
        for solid, hashed, tag in [(5, 6, "@@"), (6, 5, "@")]:
            graph["bonds"][6][2] = hashed
            graph["bonds"][7][2] = solid
            expected = f"CC/C=C/C=C/[C{tag}](C)(O)C(=O)N(C)OC"
            self.assertSmiles(graph, expected)
            # Reverse numbering so the wedge is on the exit instead of the entry.
            reverse = dict(
                symbols=graph["symbols"][::-1],
                coords=graph["coords"][::-1],
                bonds=[[11 - a, 11 - b, t] for a, b, t in graph["bonds"]],
                brackets=[{"atoms": [4, 3], "repeat": "2"}],
            )
            self.assertSmiles(reverse, expected)

    def test_ambiguous_repeat_wedge_remains_rejected(self):
        for count, bond in [("0", [0, 1, 5]), ("2", [1, 0, 5]), ("3", [1, 0, 6])]:
            graph = chain(["C", "C", "O"], [{"atoms": [1], "repeat": count}])
            graph["bonds"][0] = bond
            with self.assertRaisesRegex(
                ValueError, "repeat_attachment_bond_not_unambiguous_single"
            ):
                from_mol_json(graph)

    def test_style_only_bold_boundary(self):
        graph = chain(["C", "C", "O"], [{"atoms": [1], "repeat": "3"}])
        graph["bonds"][0][2] = 8
        self.assertSmiles(graph, "CCCCO")

    def test_two_port_heteroatom_repeat(self):
        self.assertSmiles(
            chain(["C", "C", "C", "O", "C"], [{"atoms": [1, 2, 3], "repeat": "2"}]), "CCCOCCOC"
        )

    def test_repeat_one(self):
        self.assertSmiles(chain(["C", "C", "O"], [{"atoms": [1], "repeat": "1"}]), "CCO")

    def test_repeat_zero(self):
        self.assertSmiles(chain(["C", "C", "O"], [{"atoms": [1], "repeat": "0"}]), "CO")

    def test_integer_count(self):
        self.assertSmiles(chain(["C", "C", "O"], [{"atoms": [1], "repeat": 3}]), "CCCCO")

    def test_multiple_separate_repeats(self):
        self.assertSmiles(
            chain(
                ["C", "C", "O", "C", "N"],
                [{"atoms": [1], "repeat": "2"}, {"atoms": [3], "repeat": "3"}],
            ),
            "CCCOCCCN",
        )

    def test_nested_repeats(self):
        self.assertSmiles(
            chain(
                ["C", "C", "C", "O"],
                [{"atoms": [1, 2], "repeat": "3"}, {"atoms": [2], "repeat": "2"}],
            ),
            "CCCCCCCCCCO",
        )

    def test_repeat_inside_a_saturated_ring(self):
        graph = chain(["C", "C", "C"], [{"atoms": [1], "repeat": "3"}])
        graph["bonds"].append([2, 0, 1])
        self.assertSmiles(graph, "C1CCCC1")

    def test_max_supported_count(self):
        result = self.assertSmiles(
            chain(["C", "C", "O"], [{"atoms": [1], "repeat": "256"}]), "C" * 257 + "O"
        )
        self.assertEqual(result["repeat_expansions"][0]["count"], 256)

    def test_member_and_bond_order_do_not_change_result(self):
        graph = chain(["C", "C", "C", "O", "C"], [{"atoms": [3, 1, 2], "repeat": "2"}])
        graph["bonds"].reverse()
        self.assertSmiles(graph, "CCCOCCOC")

    def test_nonrepeat_salt_is_preserved(self):
        graph = chain(["C", "C", "O"], [{"atoms": [1], "repeat": "3"}])
        graph["symbols"].append("[Cl-]")
        graph["coords"].append([700, 700])
        result = self.assertSmiles(graph, "CCCCO.[Cl-]")
        self.assertEqual(result["formal_charge"], -1)
        self.assertEqual(result["fragments"], 2)

    def test_invalid_numeric_forms_are_not_coerced(self):
        for count in [True, 3.5, "-1", "n=3"]:
            graph = chain(["C", "C", "O"], [{"atoms": [1], "repeat": count}])
            self.assertFalse(safe(from_mol_json, graph)["ok"])

    def test_mismatched_boundary_order_and_disconnected_units_fail(self):
        graph = chain(["C", "C", "O"], [{"atoms": [1], "repeat": "2"}])
        graph["bonds"][0][2] = 2
        self.assertFalse(safe(from_mol_json, graph)["ok"])
        graph = chain(["C"] * 5, [{"atoms": [1, 3], "repeat": "2"}])
        self.assertFalse(safe(from_mol_json, graph)["ok"])

    def test_variable_and_range_remain_non_smiles(self):
        for count in ["n", "m", "2-4", "3.5"]:
            graph = chain(["C", "C", "O"], [{"atoms": [1], "repeat": count}])
            self.assertFalse(safe(from_mol_json, graph)["ok"])

    def test_ambiguous_attachment_and_partial_overlap_fail(self):
        graph = chain(["C", "C", "O"], [{"atoms": [0], "repeat": "3"}])
        self.assertFalse(safe(from_mol_json, graph)["ok"])
        graph = chain(
            ["C"] * 5, [{"atoms": [1, 2], "repeat": "2"}, {"atoms": [2, 3], "repeat": "2"}]
        )
        self.assertFalse(safe(from_mol_json, graph)["ok"])

    def test_count_and_size_are_bounded(self):
        self.assertFalse(
            safe(from_mol_json, chain(["C", "C", "O"], [{"atoms": [1], "repeat": "257"}]))["ok"]
        )
        self.assertFalse(
            safe(from_mol_json, chain(["C"] * 10, [{"atoms": list(range(1, 9)), "repeat": "256"}]))[
                "ok"
            ]
        )

    def test_stereochemistry_outside_repeat_is_preserved(self):
        graph = {
            "symbols": ["F", "C", "Cl", "Br", "C", "C", "O"],
            "coords": [
                [100, 100],
                [200, 100],
                [200, 200],
                [200, 0],
                [300, 100],
                [400, 100],
                [500, 100],
            ],
            "bonds": [[1, 0, 5], [1, 2, 1], [1, 3, 1], [1, 4, 1], [4, 5, 1], [5, 6, 1]],
            "brackets": [{"atoms": [5], "repeat": "3"}],
        }
        original = copy.deepcopy(graph)
        original.pop("brackets")
        old = Chem.FindMolChiralCenters(
            Chem.MolFromSmiles(from_mol_json(original)["canonical_smiles"])
        )
        new = Chem.FindMolChiralCenters(
            Chem.MolFromSmiles(from_mol_json(graph)["canonical_smiles"])
        )
        self.assertTrue(old)
        self.assertEqual([label for _, label in old], [label for _, label in new])

    def test_double_bond_geometry_is_preserved_in_each_copy(self):
        graph = chain(["C"] * 4, [{"atoms": [1, 2], "repeat": "3"}])
        graph["coords"] = [[0, 0], [100, 100], [200, 100], [300, 0]]
        graph["bonds"][1][2] = 2
        original = copy.deepcopy(graph)
        original.pop("brackets")

        def stereo(value):
            mol = Chem.MolFromSmiles(from_mol_json(value)["canonical_smiles"])
            return [
                bond.GetStereo()
                for bond in mol.GetBonds()
                if bond.GetBondType() == Chem.BondType.DOUBLE
            ]

        self.assertEqual(stereo(original) * 3, stereo(graph))

    def test_chiral_repeat_with_nonparallel_attachment_vectors(self):
        graph = {
            "symbols": ["C", "C", "F", "Cl", "O"],
            "coords": [[100, 100], [200, 100], [200, 200], [200, 0], [300, 200]],
            "bonds": [[0, 1, 1], [1, 2, 5], [1, 3, 1], [1, 4, 1]],
            "brackets": [{"atoms": [1, 2, 3], "repeat": "2"}],
        }
        original = copy.deepcopy(graph)
        original.pop("brackets")
        old = Chem.FindMolChiralCenters(
            Chem.MolFromSmiles(from_mol_json(original)["canonical_smiles"])
        )
        new = Chem.FindMolChiralCenters(
            Chem.MolFromSmiles(from_mol_json(graph)["canonical_smiles"])
        )
        self.assertEqual([label for _, label in old] * 2, [label for _, label in new])

    def test_zero_repeat_preserves_both_external_stereocenters(self):
        graph = {
            "symbols": ["C", "F", "Cl", "Br", "C", "C", "F", "Cl", "Br"],
            "coords": [
                [100, 100],
                [100, 0],
                [0, 100],
                [100, 200],
                [200, 100],
                [300, 200],
                [300, 100],
                [400, 200],
                [300, 300],
            ],
            "bonds": [
                [0, 1, 5],
                [0, 2, 1],
                [0, 3, 1],
                [0, 4, 1],
                [4, 5, 1],
                [5, 6, 5],
                [5, 7, 1],
                [5, 8, 1],
            ],
            "brackets": [{"atoms": [4], "repeat": "0"}],
        }
        original = copy.deepcopy(graph)
        original.pop("brackets")
        old = Chem.FindMolChiralCenters(
            Chem.MolFromSmiles(from_mol_json(original)["canonical_smiles"])
        )
        new = Chem.FindMolChiralCenters(
            Chem.MolFromSmiles(from_mol_json(graph)["canonical_smiles"])
        )
        self.assertEqual(sorted(label for _, label in old), sorted(label for _, label in new))

    def test_internal_stereochemistry_is_copied(self):
        graph = {
            "symbols": ["C", "N", "C", "F", "C", "O", "C"],
            "coords": [
                [100, 0],
                [200, 100],
                [300, 200],
                [300, 300],
                [400, 100],
                [400, 0],
                [500, 200],
            ],
            "bonds": [[0, 1, 1], [1, 2, 1], [2, 3, 5], [2, 4, 1], [4, 5, 2], [4, 6, 1]],
            "brackets": [{"atoms": [1, 2, 3, 4, 5], "repeat": "2"}],
        }
        original = copy.deepcopy(graph)
        original.pop("brackets")
        old = Chem.FindMolChiralCenters(
            Chem.MolFromSmiles(from_mol_json(original)["canonical_smiles"])
        )
        new = Chem.FindMolChiralCenters(
            Chem.MolFromSmiles(from_mol_json(graph)["canonical_smiles"])
        )
        self.assertEqual(len(old), 1)
        self.assertEqual([old[0][1]] * 2, [label for _, label in new])


if __name__ == "__main__":
    unittest.main()
