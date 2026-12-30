"""The author table drives rooted chemistry, explicit ports, UI and native export."""

import unittest
import xml.etree.ElementTree as ET
from rdkit import Chem
from atomseek.mol_json_smiles import from_mol_json
from atomseek.mol_json_smiles.compat import TABLE, TABLE_LABELS, all_aliases, allows_external_bonds
from atomseek.abbreviations import abbreviation_entries
from atomseek.chemdraw import to_cdxml


def graph(label, orders):
    return {
        "symbols": ["[" + label + "]"] + ["C"] * len(orders),
        "coords": [[500, 500], [200, 500], [800, 500], [500, 200]][: len(orders) + 1],
        "bonds": [[0, i + 1, order] for i, order in enumerate(orders)],
    }


def expected(smiles, orders):
    rw = Chem.RWMol(Chem.MolFromSmiles(smiles))
    dummies = [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0]
    if dummies:
        (dummy,) = dummies
        root = rw.GetAtomWithIdx(dummy).GetNeighbors()[0].GetIdx()
        rw.RemoveAtom(dummy)
        root -= root > dummy
        for order in orders:
            index = rw.AddAtom(Chem.Atom("C"))
            rw.AddBond(
                root,
                index,
                {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}[order],
            )
    else:
        assert not orders
    m = rw.GetMol()
    Chem.SanitizeMol(m)
    return Chem.MolToSmiles(m)


class AuthorAbbreviationTests(unittest.TestCase):
    def test_all_author_aliases_convert_with_their_exact_structures_and_ports(self):
        self.assertTrue(TABLE_LABELS <= set(all_aliases()))
        for row in TABLE["groups"]:
            patterns = row.get(
                "external_bond_orders",
                [
                    [1] * degree
                    for degree in row.get("external_degrees", TABLE["default_external_degrees"])
                ],
            )
            for orders in patterns:
                target = expected(row["smiles"], orders)
                for label in row["aliases"]:
                    with self.subTest(label=label, orders=orders):
                        self.assertEqual(
                            from_mol_json(graph(label, orders))["canonical_smiles"], target
                        )

    def test_charged_iminium_accepts_exact_bond_patterns_only(self):
        for orders in ([2], [1, 1]):
            self.assertTrue(allows_external_bonds("NMe2+", orders))
            node = ET.fromstring(to_cdxml(graph("NMe2+", orders))).find(
                "./page/fragment/n[@id='100']"
            )
            self.assertEqual(node.get("NodeType"), "Fragment")
        for orders in ([], [1], [3], [1, 2]):
            self.assertFalse(allows_external_bonds("NMe2+", orders))
            with self.assertRaisesRegex(
                ValueError, "port_mismatch|empty_after_isolated_node_removal"
            ):
                from_mol_json(graph("NMe2+", orders))

    def test_no_hydrogen_labels_support_two_singles_or_one_double(self):
        labels = [
            "NBoc",
            "BocN",
            "NCbz",
            "CbzN",
            "NFmoc",
            "FmocN",
            "NMe",
            "MeN",
            "NCH3",
            "CH3N",
            "NEt",
            "EtN",
            "NOMe",
            "PMBN",
            "NPMB",
            "NPh",
            "PhN",
            "NCF3",
            "F3CN",
            "CO",
            "SO2",
            "O2S",
        ]
        for label in labels:
            for orders in ([1, 1], [2]):
                with self.subTest(label=label, orders=orders):
                    self.assertTrue(allows_external_bonds(label, orders))
                    captured = []
                    from_mol_json(graph(label, orders), capture_molecule=captured.append)
                    root = captured[0].GetAtomWithIdx(0)
                    self.assertEqual(root.GetTotalNumHs(), 0)
                    self.assertEqual(root.GetFormalCharge(), 0)
                    native = ET.fromstring(to_cdxml(graph(label, orders)))
                    self.assertEqual(
                        native.find("./page/fragment/n[@id='100']").get("NodeType"), "Fragment"
                    )
            for orders in ([1], [3], [1, 2]):
                with self.subTest(label=label, rejected=orders):
                    self.assertFalse(allows_external_bonds(label, orders))
                    with self.assertRaisesRegex(
                        ValueError, "port_mismatch|empty_after_isolated_node_removal"
                    ):
                        from_mol_json(graph(label, orders))

    def test_explicit_h_and_neutral_dialkyl_amines_do_not_gain_double_ports(self):
        for label in [
            "NHBoc",
            "NHMe",
            "NHOMe",
            "NHTs",
            "NHCbz",
            "NHFmoc",
            "NMe2",
            "NEt2",
            "NPh2",
            "N(Boc)2",
        ]:
            with self.subTest(label=label):
                self.assertFalse(allows_external_bonds(label, [2]))
                with self.assertRaisesRegex(
                    ValueError, "port_mismatch|empty_after_isolated_node_removal"
                ):
                    from_mol_json(graph(label, [2]))

    def test_shared_ui_and_native_definitions_include_new_spellings(self):
        rows = {r["abbreviation"]: r["replacement"] for r in abbreviation_entries()}
        self.assertEqual(TABLE_LABELS, set(rows))
        self.assertIn("=", rows["NMe2+"])
        self.assertNotIn("NH", rows["NMe2+"])
        for label in ("B(Pin)", "Tos", "nBu4N+", "F5C2"):
            with self.subTest(label=label):
                degrees = next(
                    r.get("external_degrees", [1]) for r in TABLE["groups"] if label in r["aliases"]
                )
                n = ET.fromstring(to_cdxml(graph(label, [1] * degrees[0]))).find(
                    "./page/fragment/n[@id='100']"
                )
                self.assertEqual(n.get("NodeType"), "Fragment")


if __name__ == "__main__":
    unittest.main()
