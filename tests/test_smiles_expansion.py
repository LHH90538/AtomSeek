import unittest
from copy import deepcopy
from rdkit import Chem
from atomseek.mol_json_smiles import from_mol_json as convert


def molecule(label, order=1, neighbor="C"):
    return convert(
        dict(
            symbols=[neighbor, "[" + label + "]"],
            coords=[[200, 500], [700, 500]],
            bonds=[[0, 1, order]],
        )
    )


class AliasTests(unittest.TestCase):
    def test_amino_ester(self):
        graph = dict(
            symbols=[
                "[AcHN]",
                "C",
                "[CO2i-Pr]",
                "C",
                "[MeO]",
                "C",
                "[NHCbz]",
                "[CO2i-Pr]",
            ],
            coords=[
                [100, 50],
                [300, 200],
                [500, 50],
                [300, 440],
                [100, 600],
                [500, 650],
                [500, 900],
                [700, 550],
            ],
            bonds=[
                [0, 1, 1],
                [1, 2, 1],
                [1, 3, 6],
                [3, 4, 1],
                [3, 5, 1],
                [5, 6, 1],
                [5, 7, 1],
            ],
        )
        before = deepcopy(graph)
        output = convert(graph)
        self.assertEqual(graph, before)
        self.assertFalse(output["has_query_labels"])
        self.assertEqual(output["abbreviations_expanded"].count("CO2i-Pr"), 2)
        self.assertIn("@", output["canonical_smiles"])
        graph["symbols"] = [s.replace("i-Pr", "iPr") for s in graph["symbols"]]
        self.assertEqual(output["canonical_smiles"], convert(graph)["canonical_smiles"])

    def test_ester_ports(self):
        for label in ("CO2i-Pr", "COOi-Pr", "i-PrO2C", "i-PrOOC"):
            self.assertEqual(molecule(label)["canonical_smiles"], "CC(=O)OC(C)C")
        self.assertEqual(
            molecule("CO2n-Bu")["canonical_smiles"],
            molecule("CO2nBu")["canonical_smiles"],
        )

    def test_variable_identity(self):
        for label, order, expected in [
            ("OR2", 1, ["R2"]),
            ("N(R1)R2", 1, ["R1", "R2"]),
            ("NR2", 1, ["R", "R"]),
            ("NR2", 2, ["R2"]),
            ("OAr", 1, ["Ar"]),
        ]:
            r = molecule(label, order)
            m = Chem.MolFromSmiles(r["canonical_smiles"])
            labels = [
                r["query_label_map"][str(a.GetAtomMapNum())]
                for a in m.GetAtoms()
                if a.GetAtomicNum() == 0
            ]
            self.assertEqual(sorted(labels), expected)

    def test_port_guards(self):
        for label, order, atom in [
            ("PPh3", 1, "C"),
            ("PiPr2", 2, "C"),
            ("PiPr2", 1, "Pd"),
            ("PR2", 1, "Pd"),
            ("THF", 1, "C"),
        ]:
            r = molecule(label, order, atom)
            self.assertIn(label, r["query_label_map"].values())
            self.assertNotIn(label, r["abbreviations_expanded"])
        self.assertFalse(molecule("PPh3", 2)["has_query_labels"])
