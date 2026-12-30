"""Explicit, target-independent Mol-JSON/extended-SMILES conversion for ACS evaluation.

No valence repair, salt stripping, tautomer merging, or GT-guided graph changes.
Query labels have stable atom-map IDs so R, R1, R2 and R' remain distinct.
"""

from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
from rdkit import Chem, rdBase
from rdkit.Geometry import Point3D
from swin_mol_json.schema import ELEMENTS, validate

RULE_PATH = Path(__file__).resolve().parent / "resources/abbreviations.json"
VERSION = "acs-mol-json-to-smiles-v1"
NEUTRAL_H = {
    "OH": "O",
    "HO": "O",
    "NH": "N",
    "HN": "N",
    "NH2": "N",
    "H2N": "N",
    "CH3": "C",
    "H3C": "C",
}
TOKEN = re.compile(r"\[([^\[\]]+)\]")
SEEN_MAPS = {}


class ConversionError(ValueError):
    pass


def normalize_label(label):
    return label.replace("’", "'").replace("′", "'").replace("″", "''")


def query_atom(text):
    label = normalize_label(text)
    number = 100000 + int(hashlib.sha256(label.encode()).hexdigest()[:7], 16)
    if number in SEEN_MAPS and SEEN_MAPS[number] != label:
        raise ConversionError("query_label_hash_collision")
    SEEN_MAPS[number] = label
    atom = Chem.Atom(0)
    atom.SetAtomMapNum(number)
    atom.SetProp("atomLabel", label)
    return atom


@lru_cache(maxsize=1)
def aliases():
    result = {}
    with rdBase.BlockLogs():
        for row in json.loads(RULE_PATH.read_text(encoding="utf-8"))["groups"]:
            mol = Chem.MolFromSmiles(row["smiles"])
            if mol is None:
                raise ConversionError("invalid_abbreviation:" + row["aliases"][0])
            dummies = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
            if dummies:
                if len(dummies) != 1 or mol.GetAtomWithIdx(dummies[0]).GetDegree() != 1:
                    continue
                dummy = dummies[0]
                root = mol.GetAtomWithIdx(dummy).GetNeighbors()[0].GetIdx()
                rw = Chem.RWMol(mol)
                rw.RemoveAtom(dummy)
                root -= root > dummy
                mol = rw.GetMol()
            else:
                root = 0
            mol.GetAtomWithIdx(root).SetNumRadicalElectrons(0)
            for label in row["aliases"]:
                if label in result:
                    raise ConversionError("ambiguous_abbreviation:" + label)
                result[label] = (mol, root)
    return result


def atom_for_symbol(symbol):
    if symbol in ELEMENTS:
        return Chem.Atom(symbol), None
    text = normalize_label(symbol[1:-1])
    if text in NEUTRAL_H:
        return Chem.Atom(NEUTRAL_H[text]), None
    if text in aliases():
        return Chem.Atom(0), text
    if text == "*":
        return Chem.Atom(0), None
    if text in ("D", "T"):
        atom = Chem.Atom("H")
        atom.SetIsotope(2 if text == "D" else 3)
        return atom, None
    m = re.fullmatch(r"(\d+)?([A-Z][a-z]?)(•{0,2})(?:(\d*)([+-]))?", text)
    if m and m[2] in ELEMENTS and (m[1] or m[3] or m[5]):
        atom = Chem.Atom(m[2])
        if m[1]:
            atom.SetIsotope(int(m[1]))
        if m[3]:
            atom.SetNumRadicalElectrons(len(m[3]))
        if m[5]:
            atom.SetFormalCharge(int(m[4] or 1) * (1 if m[5] == "+" else -1))
        return atom, None
    # Bare bracketed element labels are not Mol-JSON radical notation: [N] is
    # an unrecognized literal label, not the SMILES three-radical nitrogen.
    # Actual Mol-JSON radicals require the explicit dot, e.g. [N•].
    if text not in ELEMENTS and not re.fullmatch(
        r"(R\d*|R\'+|X\d*|Y\d*|Z\d*|Ar\d*|G|M|L|EDG|EWG|TAG\w*)", text
    ):
        with rdBase.BlockLogs():
            p = Chem.SmilesParserParams()
            p.removeHs = False
            mol = Chem.MolFromSmiles("[" + text + "]", p)
        if mol is not None and mol.GetNumAtoms() == 1:
            return Chem.Atom(mol.GetAtomWithIdx(0)), None
    return query_atom(text), None


def expand_at(rw, index, label, positions=None):
    fragment, root = aliases()[label]
    touching = list(rw.GetAtomWithIdx(index).GetBonds())
    if len(touching) != 1 or touching[0].GetBondType() != Chem.BondType.SINGLE:
        raise ConversionError("abbreviation_not_single_port:" + label)
    rw.ReplaceAtom(index, Chem.Atom(fragment.GetAtomWithIdx(root)))
    mapping = {root: index}
    for atom in fragment.GetAtoms():
        if atom.GetIdx() != root:
            mapping[atom.GetIdx()] = rw.AddAtom(Chem.Atom(atom))
    for bond in fragment.GetBonds():
        rw.AddBond(
            mapping[bond.GetBeginAtomIdx()], mapping[bond.GetEndAtomIdx()], bond.GetBondType()
        )
    if positions is not None:
        origin = positions[index]
        conf = fragment.GetConformer()
        p = conf.GetAtomPosition(root)
        for old, new in mapping.items():
            if old == root:
                continue
            q = conf.GetAtomPosition(old)
            positions[new] = (origin[0] + 20 * (q.x - p.x), origin[1] + 20 * (q.y - p.y), 0.0)


def canonical_forms(mol):
    with rdBase.BlockLogs():
        Chem.SanitizeMol(mol)
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        # Molecular identity normalization; preserve isotopic H and all fragments.
        mol = Chem.RemoveHs(mol)
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        strict = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        connectivity = Chem.Mol(mol)
        Chem.RemoveStereochemistry(connectivity)
        plain = Chem.Mol(mol)
        labels = {}
        for atom in plain.GetAtoms():
            if atom.HasProp("atomLabel"):
                labels[str(atom.GetAtomMapNum())] = atom.GetProp("atomLabel")
            atom.SetAtomMapNum(0)
        params = Chem.SmilesWriteParams()
        params.canonical = True
        params.doIsomericSmiles = True
        cx = Chem.MolToCXSmiles(plain, params, Chem.CXSmilesFields.CX_ATOM_LABELS)
        return {
            "canonical_smiles": strict,
            "connectivity_smiles": Chem.MolToSmiles(
                connectivity, canonical=True, isomericSmiles=True
            ),
            "display_smiles": Chem.MolToSmiles(plain, canonical=True, isomericSmiles=True),
            "display_cxsmiles": cx,
            "query_label_map": labels,
            "has_query_labels": bool(labels),
            "atoms_after_abbreviation_expansion": mol.GetNumAtoms(),
            "assigned_tetrahedral_centers": sum(
                a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED for a in mol.GetAtoms()
            ),
            "assigned_double_bond_stereo": sum(
                b.GetStereo() not in (Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY)
                for b in mol.GetBonds()
            ),
            "formal_charge": sum(a.GetFormalCharge() for a in mol.GetAtoms()),
            "fragments": len(Chem.GetMolFrags(mol)),
        }


def from_reference(smiles):
    pending = {}
    counter = 0

    def replace(match):
        nonlocal counter
        text = normalize_label(match[1])
        if (
            text in aliases()
            or text == "Ar"
            or re.fullmatch(r"(R\d*|R\'+|X\d*|Y\d*|Z\d*|Ar\d*|G|M|L|EDG|EWG|TAG\w*)", text)
        ):
            counter += 1
            number = 500000000 + counter
            pending[number] = text
            return "[*:" + str(number) + "]"
        with rdBase.BlockLogs():
            p = Chem.SmilesParserParams()
            p.removeHs = False
            p.sanitize = False
            atom = Chem.MolFromSmiles("[" + text + "]", p)
        if atom is None or atom.GetNumAtoms() != 1:
            counter += 1
            number = 500000000 + counter
            pending[number] = text
            return "[*:" + str(number) + "]"
        return match[0]

    rewritten = TOKEN.sub(replace, smiles)
    with rdBase.BlockLogs():
        p = Chem.SmilesParserParams()
        p.removeHs = False
        p.sanitize = False
        mol = Chem.MolFromSmiles(rewritten, p)
    if mol is None:
        raise ConversionError("reference_smiles_syntax_error")
    rw = Chem.RWMol(mol)
    expansions = []
    for atom in list(rw.GetAtoms()):
        number = atom.GetAtomMapNum()
        if number in pending:
            text = pending[number]
            index = atom.GetIdx()
            if text in aliases():
                expansions.append((index, text))
            else:
                rw.ReplaceAtom(index, query_atom(text))
        else:
            atom.SetAtomMapNum(0)
    for index, text in expansions:
        expand_at(rw, index, text)
    result = canonical_forms(rw.GetMol())
    result["abbreviations_expanded"] = [t for i, t in expansions]
    return result


def from_mol_json(graph, image_size=(768, 768)):
    validate(graph)
    if any(t == 14 for a, b, t in graph["bonds"]):
        raise ConversionError("arc_bond_has_no_defined_molecular_order")
    if graph.get("brackets"):
        raise ConversionError("repeat_units_not_representable_as_single_molecular_smiles")
    if any(t in (7, 9) for a, b, t in graph["bonds"]):
        raise ConversionError("query_or_alternative_bond_not_single_molecular_smiles")
    rw = Chem.RWMol()
    positions = {}
    expansions = []
    width, height = image_size
    for i, (symbol, (x, y)) in enumerate(zip(graph["symbols"], graph["coords"])):
        atom, alias = atom_for_symbol(symbol)
        rw.AddAtom(atom)
        positions[i] = (x * width / 1000.0, -y * height / 1000.0, 0.0)
        if alias:
            expansions.append((i, alias))
    types = {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
        4: Chem.BondType.AROMATIC,
        5: Chem.BondType.SINGLE,
        6: Chem.BondType.SINGLE,
        8: Chem.BondType.SINGLE,
        10: Chem.BondType.SINGLE,
        11: Chem.BondType.DOUBLE,
        12: Chem.BondType.DATIVE,
        13: Chem.BondType.SINGLE,
    }
    for a, b, t in graph["bonds"]:
        rw.AddBond(a, b, types[t])
        bond = rw.GetBondBetweenAtoms(a, b)
        if t == 4:
            rw.GetAtomWithIdx(a).SetIsAromatic(True)
            rw.GetAtomWithIdx(b).SetIsAromatic(True)
        if t == 5:
            bond.SetBondDir(Chem.BondDir.BEGINWEDGE)
        elif t == 6:
            bond.SetBondDir(Chem.BondDir.BEGINDASH)
        elif t == 10:
            bond.SetBondDir(Chem.BondDir.UNKNOWN)
        elif t == 11:
            bond.SetStereo(Chem.BondStereo.STEREOANY)
    for index, label in expansions:
        expand_at(rw, index, label, positions)
    mol = rw.GetMol()
    conf = Chem.Conformer(mol.GetNumAtoms())
    conf.Set3D(False)
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, Point3D(*positions[i]))
    mol.AddConformer(conf, assignId=True)
    with rdBase.BlockLogs():
        Chem.SanitizeMol(mol)
        Chem.AssignChiralTypesFromBondDirs(mol, confId=0, replaceExistingTags=True)
        assigned = 0
        ambiguous = 0
        for a, b, t in graph["bonds"]:
            bond = mol.GetBondBetweenAtoms(a, b)
            if t != 2 or bond.GetBondType() != Chem.BondType.DOUBLE:
                continue
            if bond.IsInRing() and mol.GetRingInfo().MinBondRingSize(bond.GetIdx()) < 8:
                continue
            left = [n.GetIdx() for n in mol.GetAtomWithIdx(a).GetNeighbors() if n.GetIdx() != b]
            right = [n.GetIdx() for n in mol.GetAtomWithIdx(b).GetNeighbors() if n.GetIdx() != a]
            if not left or not right:
                continue
            p, q = positions[a], positions[b]
            dx, dy = q[0] - p[0], q[1] - p[1]
            choices = []
            for l in left:
                for r in right:
                    u, v = positions[l], positions[r]
                    c1 = dx * (u[1] - p[1]) - dy * (u[0] - p[0])
                    c2 = dx * (v[1] - q[1]) - dy * (v[0] - q[0])
                    den1 = math.hypot(dx, dy) * math.hypot(u[0] - p[0], u[1] - p[1])
                    den2 = math.hypot(dx, dy) * math.hypot(v[0] - q[0], v[1] - q[1])
                    quality = min(abs(c1) / max(den1, 1e-8), abs(c2) / max(den2, 1e-8))
                    choices.append((quality, l, r, c1 * c2))
            quality, l, r, sign = max(choices)
            if quality < 0.05:
                ambiguous += 1
                continue
            bond.SetStereoAtoms(l, r)
            bond.SetStereo(Chem.BondStereo.STEREOCIS if sign > 0 else Chem.BondStereo.STEREOTRANS)
            assigned += 1
        Chem.SetDoubleBondNeighborDirections(mol)
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        result = canonical_forms(mol)
    result.update(
        abbreviations_expanded=[t for i, t in expansions],
        double_stereo_geometry_candidates=assigned,
        ambiguous_double_geometry=ambiguous,
        wedges=sum(t in (5, 6) for a, b, t in graph["bonds"]),
        style_only_bonds_mapped_to_single=sum(t in (8, 13) for a, b, t in graph["bonds"]),
    )
    return result


def safe(function, *args):
    try:
        return {"ok": True, **function(*args)}
    except (ValueError, RuntimeError, KeyError, IndexError, TypeError) as exc:
        return {"ok": False, "reason": str(exc), "error_type": type(exc).__name__}


def policy():
    return {
        "version": VERSION,
        "rdkit_version": rdBase.rdkitVersion,
        "rule_table": str(RULE_PATH),
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "abbreviation_rules_sha256": hashlib.sha256(RULE_PATH.read_bytes()).hexdigest(),
        "reference_handling": "Parse supplied SMILES with removable explicit-H normalization; frozen single-port abbreviations expanded on both sides; nonstandard query labels mapped to stable, label-specific dummy atom maps",
        "query_label_policy": "R/R1/R2/R-prime distinct; Ar is an aryl placeholder here; curly and straight prime glyphs normalized; named dummy atom-map IDs are comparison metadata, not chemistry",
        "canonicalization": "Canonical isomeric RDKit SMILES, aromaticity normalization, retain salts/fragments/charge/isotopes/radicals; no tautomer merging, neutralization, largest-fragment selection or valence repair",
        "stereo": "Tetrahedral stereo from5/6 narrow-to-wide wedges and y-inverted2D coordinates; E/Z from definite2 double-bond substituent geometry; retain uncertain10/11 as unassigned",
        "bonds": "1/2/3/4 conventional;5/6 single with tetra stereo;8/13 single visual styles;12 directed dative;7/9 or repeats fail conversion explicitly",
        "secondary_metric": "Remove stereochemistry only, preserving isotope and charge information",
        "mol_json_predictions_modified": False,
        "reference_used_to_repair_predictions": False,
        "documentation": [
            "https://www.rdkit.org/docs/RDKit_Book.html",
            "https://rdkit.org/docs/cppapi/classRDKit_1_1Bond.html",
            "https://rdkit.org/docs/cppapi/structRDKit_1_1SmilesWriteParams.html",
        ],
    }
