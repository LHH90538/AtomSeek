"""Display the author's explicit table, excluding parser-generated aliases."""

from functools import lru_cache
from collections import Counter
from rdkit import Chem
from .mol_json_smiles.compat import all_aliases, POLICIES, TABLE_LABELS, STANDALONE


def _replacement(fragment, root: int, degree: int, orders=None) -> str:
    molecule = Chem.RWMol(fragment)
    anchor = int(root)
    for order in orders if orders is not None else [1] * degree:
        anchor = molecule.AddAtom(Chem.Atom(0))
        molecule.AddBond(
            anchor,
            int(root),
            {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}[order],
        )
    molecule = molecule.GetMol()
    Chem.SanitizeMol(molecule)
    # Root the attached component separately so ionic counterions stay intact.
    mapping = []
    fragments = Chem.GetMolFrags(
        molecule, asMols=True, sanitizeFrags=False, fragsMolAtomMapping=mapping
    )
    attached = next(i for i, atoms in enumerate(mapping) if anchor in atoms)
    primary = Chem.MolToSmiles(
        fragments[attached], rootedAtAtom=mapping[attached].index(anchor), canonical=False
    )
    other = [Chem.MolToSmiles(value) for i, value in enumerate(fragments) if i != attached]
    return ".".join([primary, *other]).replace("*=", "=").replace("*#", "#").replace("*", "-")


@lru_cache(maxsize=1)
def abbreviation_entries() -> list[dict[str, str]]:
    rows = []
    aliases = all_aliases()
    for label in sorted(TABLE_LABELS, key=lambda label: (label.casefold(), label)):
        fragment, root = aliases[label]
        entry = POLICIES.get(label, {})
        degrees = entry.get("external_degrees", [1])
        patterns = entry.get("external_bond_orders", [[1] * degree for degree in degrees])
        replacements = list(
            dict.fromkeys(
                _replacement(fragment, root, len(pattern), pattern) for pattern in patterns
            )
        )
        alternatives = []
        for pattern in patterns:
            counts = Counter(pattern)
            text = (
                " + ".join(
                    f"{count} "
                    + {1: "single", 2: "double", 3: "triple"}[order]
                    + (" bond" if count == 1 else " bonds")
                    for order, count in sorted(counts.items())
                )
                if pattern
                else "Standalone"
            )
            if text not in alternatives:
                alternatives.append(text)
        if label in STANDALONE:
            alternatives.append("Standalone")
            replacements.append(Chem.MolToSmiles(STANDALONE[label]))
        rows.append(
            {
                "abbreviation": label,
                "replacement": " / ".join(replacements),
                "allowed_bonds": " or ".join(alternatives),
            }
        )
    return rows
