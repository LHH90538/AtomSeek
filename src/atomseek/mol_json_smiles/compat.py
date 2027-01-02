"""Molecular adapter; abbreviations are defined by packaged resources/abbreviations.json."""

import importlib.util, hashlib, json, re
from pathlib import Path
from functools import lru_cache
from rdkit import Chem, rdBase
from rdkit.Chem import rdDepictor
from rdkit.Geometry import Point3D
import swin_mol_json

ROOT = Path(swin_mol_json.__file__).resolve().parent
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_compat_molecular_base", ROOT / "molecular.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
VERSION = "molecular-compat-unified-table-v7"
VARIABLE = re.compile(r"(?:Ar(?:\d+|'+)?|R(?:\d+|'+)?|[XYZ]\d*)")
TABLE_PATH = ROOT / "resources/abbreviations.json"
TABLE = json.loads(TABLE_PATH.read_text(encoding="utf-8"))
if TABLE["version"] != "mol-json-abbreviations-1":
    raise ValueError("Unsupported abbreviation-table format")
SPECS = []
EXTRAS = {}
POLICIES = {}
for row in TABLE["groups"]:
    degrees = row.get("external_degrees", TABLE["default_external_degrees"])
    if not degrees or any(type(n) is not int or n not in (0, 1, 2) for n in degrees):
        raise ValueError("Invalid external bond count")
    with rdBase.BlockLogs():
        m = Chem.MolFromSmiles(row["smiles"])
    if m is None:
        raise ValueError("Invalid abbreviation SMILES: " + row["smiles"])
    dummies = [a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0]
    if degrees == [0]:
        if dummies:
            raise ValueError("Standalone component cannot have an attachment dummy")
        root = 0
    else:
        if len(dummies) != 1 or m.GetAtomWithIdx(dummies[0]).GetDegree() != 1:
            raise ValueError("Expected one terminal attachment dummy")
        dummy = dummies[0]
        root = m.GetAtomWithIdx(dummy).GetNeighbors()[0].GetIdx()
        rw = Chem.RWMol(m)
        rw.RemoveAtom(dummy)
        root -= root > dummy
        m = rw.GetMol()
    m.GetAtomWithIdx(root).SetNumRadicalElectrons(0)
    with rdBase.BlockLogs():
        rdDepictor.Compute2DCoords(m)
    orders = row.get("external_bond_orders", [[1] * n for n in degrees])
    if not orders or any(
        len(v) not in degrees or any(type(o) is not int or o not in (1, 2, 3) for o in v)
        for v in orders
    ):
        raise ValueError("Invalid external bond orders")
    entry = dict(
        preserve_unmatched=row.get("preserve_unmatched", False),
        labels=row["aliases"],
        attachment_smiles=row["smiles"],
        external_degrees=degrees,
        external_bond_orders=orders,
    )
    SPECS.append(entry)
    for label in row["aliases"]:
        if not isinstance(label, str) or not label or label in EXTRAS:
            raise ValueError("Duplicate/invalid abbreviation: " + str(label))
        EXTRAS[label] = (m, root)
        POLICIES[label] = entry
TABLE_LABELS = set(EXTRAS)
FIXED_ALIAS_COUNT = len(EXTRAS)
LINEAR_ALKYL = TABLE.get("formula_rules", {}).get("linear_alkyl")
if LINEAR_ALKYL:
    maximum = LINEAR_ALKYL["max_carbons"]
    if (
        type(maximum) is not int
        or not 1 <= maximum <= 256
        or LINEAR_ALKYL["external_bond_orders"] != [[1]]
    ):
        raise ValueError("Invalid linear-alkyl formula contract")
    for n in range(1, maximum + 1):
        carbon = "C" + (str(n) if n > 1 else "")
        hydrogen = "H" + str(2 * n + 1)
        labels = [carbon + hydrogen]
        if LINEAR_ALKYL.get("reversed_formula"):
            labels.append(hydrogen + carbon)
        labels = [label for label in labels if label not in EXTRAS]
        if not labels:
            continue
        with rdBase.BlockLogs():
            m = Chem.MolFromSmiles("*" + "C" * n)
        rw = Chem.RWMol(m)
        rw.RemoveAtom(0)
        m = rw.GetMol()
        m.GetAtomWithIdx(0).SetNumRadicalElectrons(0)
        conf = Chem.Conformer(n)
        for i in range(n):
            conf.SetAtomPosition(i, Point3D(i * 1.299038105676658, (i % 2) * 0.75, 0))
        m.AddConformer(conf)
        entry = dict(
            labels=labels,
            attachment_smiles="*" + "C" * n,
            external_degrees=[1],
            external_bond_orders=[[1]],
            linear_alkyl_carbons=n,
        )
        SPECS.append(entry)
        for label in labels:
            EXTRAS[label] = (m, 0)
            POLICIES[label] = entry


@lru_cache(maxsize=1)
def all_aliases():
    return dict(EXTRAS)


def embeddable_aliases():
    return {
        k: v
        for k, v in EXTRAS.items()
        if POLICIES[k]["external_degrees"] == [1] and POLICIES[k]["external_bond_orders"] == [[1]]
    }


def condensed_aliases():
    return {k: v for k, v in EXTRAS.items() if condensed_port_count(k) is not None}


def condensed_port_count(label):
    patterns = [
        p
        for p in POLICIES[label]["external_bond_orders"]
        if len(p) in (1, 2) and all(t == 1 for t in p)
    ]
    return len(patterns[0]) if len(patterns) == 1 else None


VARIABLE_SPECS = TABLE.get("variable_groups", [])
VARIABLE_PATTERNS = [
    (re.compile(pattern), row) for row in VARIABLE_SPECS for pattern in row["patterns"]
]


@lru_cache(maxsize=2048)
def variable_match(label):
    if len(label) > 256:
        return None
    matches = [
        (row, match.groupdict())
        for pattern, row in VARIABLE_PATTERNS
        if (match := pattern.fullmatch(label))
    ]
    if len(matches) > 1:
        raise base.ConversionError("ambiguous_variable_abbreviation:" + label)
    return matches[0] if matches else None


@lru_cache(maxsize=2048)
def variable_definition(label, orders_hint=()):
    match = variable_match(label)
    if match is None:
        raise KeyError(label)
    row, captures = match
    # Terminal NR2 carries two R groups. At a bridge or an imine the
    # same printed 2 can identify the single substituent R2.
    if "indexed_variant" in row:
        if list(orders_hint) in row["indexed_variant"]["external_bond_orders"]:
            row = row["indexed_variant"]
        else:
            captures = dict(captures, v=captures["v"].removesuffix(row["strip_multiplier"]))
    with rdBase.BlockLogs():
        m = Chem.MolFromSmiles(row["smiles"])
    if m is None:
        raise base.ConversionError("invalid_variable_abbreviation_template:" + label)
    attachments = [
        a.GetIdx() for a in m.GetAtoms() if a.GetAtomicNum() == 0 and not a.GetAtomMapNum()
    ]
    if len(attachments) != 1 or m.GetAtomWithIdx(attachments[0]).GetDegree() != 1:
        raise base.ConversionError("invalid_variable_attachment:" + label)
    rw = Chem.RWMol(m)
    seen = set()
    for atom in m.GetAtoms():
        number = atom.GetAtomMapNum()
        if not number:
            continue
        if atom.GetAtomicNum() != 0 or str(number) not in row["query_labels"]:
            raise base.ConversionError("invalid_variable_query_port:" + label)
        text = row["query_labels"][str(number)].format(**captures)
        if not VARIABLE.fullmatch(text):
            raise base.ConversionError("invalid_variable_label:" + text)
        rw.ReplaceAtom(atom.GetIdx(), base.query_atom(text))
        seen.add(str(number))
    if seen != set(row["query_labels"]):
        raise base.ConversionError("unused_variable_query_label:" + label)
    dummy = attachments[0]
    root = m.GetAtomWithIdx(dummy).GetNeighbors()[0].GetIdx()
    rw.RemoveAtom(dummy)
    root -= root > dummy
    m = rw.GetMol()
    m.GetAtomWithIdx(root).SetNumRadicalElectrons(0)
    with rdBase.BlockLogs():
        rdDepictor.Compute2DCoords(m)
    degrees = row.get("external_degrees", TABLE["default_external_degrees"])
    orders = row.get("external_bond_orders", [[1] * n for n in degrees])
    return (m, root), dict(external_degrees=degrees, external_bond_orders=orders)


# Legacy import names remain aliases of the single table; they define no rules.
original_aliases = all_aliases
AUDITED_PATH = TABLE_PATH
base.RULE_PATH = TABLE_PATH
base.aliases = all_aliases


METALS = (
    {3, 4, 11, 12, 13, 19, 20, 31, 37, 38, 49, 50, 55, 56, 81, 82, 83, 87, 88}
    | set(range(21, 31))
    | set(range(39, 49))
    | set(range(57, 81))
    | set(range(89, 113))
)


# A label such as TFA or PPh3 can also have a different bonded template.
STANDALONE = {key: Chem.MolFromSmiles(smiles)
              for key, smiles in TABLE.get("standalone_variants", {}).items()}
for _fragment in STANDALONE.values():
    rdDepictor.Compute2DCoords(_fragment)


def expand(rw, index, label, positions=None):
    touch = list(rw.GetAtomWithIdx(index).GetBonds())
    orders = sorted(b.GetBondTypeAsDouble() for b in touch)
    (frag, root), entry = (
        (EXTRAS[label], POLICIES[label])
        if label in EXTRAS
        else variable_definition(label, tuple(orders))
    )
    # A ligand bound to a metal may denote a donor rather than a covalent port.
    if not touch and label in STANDALONE:
        frag, root = STANDALONE[label], 0
        entry = {"external_bond_orders": [[]]}
    if frag.GetAtomWithIdx(root).GetAtomicNum() == 15 and (
        entry.get("preserve_unmatched") or label not in EXTRAS
    ):
        if any(
            b.GetBondType() == Chem.BondType.DATIVE
            or b.GetOtherAtom(rw.GetAtomWithIdx(index)).GetAtomicNum() in METALS | {0}
            for b in touch
        ):
            rw.ReplaceAtom(index, base.query_atom(label))
            return
    if (
        orders not in [sorted(v) for v in entry["external_bond_orders"]]
        or any(b.GetBondType() == Chem.BondType.DATIVE for b in touch)
        and entry.get("preserve_unmatched")
    ):
        if entry.get("preserve_unmatched"):
            rw.ReplaceAtom(index, base.query_atom(label))
            return
        raise base.ConversionError("abbreviation_external_port_mismatch:" + label)
    rw.ReplaceAtom(index, Chem.Atom(frag.GetAtomWithIdx(root)))
    mapping = {root: index}
    for atom in frag.GetAtoms():
        if atom.GetIdx() != root:
            mapping[atom.GetIdx()] = rw.AddAtom(Chem.Atom(atom))
    for b in frag.GetBonds():
        rw.AddBond(mapping[b.GetBeginAtomIdx()], mapping[b.GetEndAtomIdx()], b.GetBondType())
    if positions is not None:
        origin = positions[index]
        conf = frag.GetConformer()
        p = conf.GetAtomPosition(root)
        for old, new in mapping.items():
            if old != root:
                q = conf.GetAtomPosition(old)
                positions[new] = (origin[0] + 20 * (q.x - p.x), origin[1] + 20 * (q.y - p.y), 0.0)


base.expand_at = expand


def from_mol_json(g, size):
    return base.from_mol_json(g, size)


def from_reference(s):
    return base.from_reference(s)


def safe(f, *a):
    return base.safe(f, *a)


def normalize(result, stereo=True, variables=True):
    """Normalize only declared variables and equivalent oxygen-alkali salt spelling."""
    if not result.get("ok"):
        return None
    with rdBase.BlockLogs():
        m = Chem.MolFromSmiles(result["canonical_smiles"])
    if m is None:
        return None
    named = result.get("query_label_map", {})
    tokens = {}
    unknown = []
    rw = Chem.RWMol(m)
    changed = []
    for b in list(rw.GetBonds()):
        a, c = b.GetBeginAtom(), b.GetEndAtom()
        o, metal = (a, c) if a.GetAtomicNum() == 8 else (c, a)
        if (
            o.GetAtomicNum() == 8
            and metal.GetAtomicNum() in (3, 11, 19)
            and metal.GetDegree() == 1
            and o.GetDegree() == 2
            and o.GetFormalCharge() == metal.GetFormalCharge() == 0
            and b.GetBondType() == Chem.BondType.SINGLE
        ):
            changed.append((o.GetIdx(), metal.GetIdx()))
    for oi, mi in changed:
        rw.RemoveBond(oi, mi)
        rw.GetAtomWithIdx(oi).SetFormalCharge(-1)
        rw.GetAtomWithIdx(mi).SetFormalCharge(1)
    m = rw.GetMol()
    for a in m.GetAtoms():
        if a.GetAtomicNum() != 0:
            continue
        label = named.get(str(a.GetAtomMapNum()))
        if not variables:
            continue
        if label is not None and VARIABLE.fullmatch(label):
            tokens[a.GetIdx()] = ("name", label)
            a.SetAtomMapNum(0)
            a.SetIsotope(0)
        elif label is None:
            tokens[a.GetIdx()] = (
                ("number", a.GetIsotope()) if a.GetIsotope() else ("anonymous", None)
            )
            a.SetAtomMapNum(0)
            a.SetIsotope(0)
        else:
            unknown.append(label)  # Unexpanded/unknown chemical labels remain distinct.
    if not stereo:
        Chem.RemoveStereochemistry(m)
    try:
        with rdBase.BlockLogs():
            Chem.SanitizeMol(m)
            Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    except (ValueError, RuntimeError):
        return None
    return {
        "mol": m,
        "smiles": Chem.MolToSmiles(m, canonical=True, isomericSmiles=True),
        "tokens": tokens,
        "unknown_labels": unknown,
        "oxygen_alkali_bonds_normalized": len(changed),
    }


def identity(reference, prediction, stereo=True):
    ref = normalize(reference, stereo)
    pred = normalize(prediction, stereo)
    if ref is None or pred is None:
        return False
    if ref["smiles"] != pred["smiles"]:
        return False
    named = any(t[0] == "name" for t in ref["tokens"].values())
    numbered = {i: t[1] for i, t in ref["tokens"].items() if t[0] == "number"}
    if not named and len(numbered) <= 1:
        return True
    # Explicit named variables must match; numbered groups retain identity relations.
    # Anonymous gold cannot validate the literal R/R1/X/port label: report this scope.
    matches = pred["mol"].GetSubstructMatches(
        ref["mol"], useChirality=stereo, uniquify=False, maxMatches=4096
    )
    for mapping in matches:
        ok = True
        num_to_token = {}
        token_to_num = {}
        for i, token in ref["tokens"].items():
            pt = pred["tokens"].get(mapping[i])
            if token[0] == "name" and pt != token:
                ok = False
                break
            if token[0] == "number":
                # A supplied variable ID must not collapse/split repeated numbered identities.
                key = pt if pt and pt[0] != "anonymous" else ("anonymous-site", mapping[i])
                num = token[1]
                if (
                    num in num_to_token
                    and num_to_token[num] != key
                    or key in token_to_num
                    and token_to_num[key] != num
                ):
                    ok = False
                    break
                num_to_token[num] = key
                token_to_num[key] = num
        if ok:
            return True
    return False


def policy():
    return {
        "version": VERSION,
        "abbreviation_table": str(TABLE_PATH),
        "abbreviation_table_version": TABLE["version"],
        "abbreviation_table_sha256": hashlib.sha256(TABLE_PATH.read_bytes()).hexdigest(),
        "structure_rules": len(TABLE["groups"]),
        "alias_count": FIXED_ALIAS_COUNT,
        "runtime_alias_count": len(EXTRAS),
        "derived_formula_alias_count": len(EXTRAS) - FIXED_ALIAS_COUNT,
        "linear_alkyl_formula_rule": LINEAR_ALKYL,
        "variable_template_rules": len(VARIABLE_SPECS),
        "variable_expansion": "Table-defined templates preserve named, numbered and primed R/Ar dummy identities; external arity/order restrictions apply.",
        "unknown_ambiguous_aliases": "CnH2n+1 uses the user-authorized terminal straight-chain convention; explicit fixed/branched/cyclic aliases take precedence. Clipped text, SP and OCN attachment direction remain unresolved. Bonded N2 only accepts one external double bond, N2+ one external single bond.",
        "placeholder_policy": "Anonymous gold accepts declared variables; explicit names and numbered identity relations preserved.",
        "salt_policy": "Only the existing oxygen-alkali bond normalization; retain all fragments and charge.",
        "base_code_sha256": hashlib.sha256((ROOT / "molecular.py").read_bytes()).hexdigest(),
        "adapter_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def allows_external_bonds(label, orders):
    if not orders and label in STANDALONE:
        return True
    entry = POLICIES.get(label, {})
    if len(orders) not in entry.get("external_degrees", [1]):
        return False
    patterns = entry.get("external_bond_orders")
    if patterns is not None:
        return sorted(orders) in [sorted(pattern) for pattern in patterns]
    sums = entry.get("external_bond_order_sums")
    if sums is not None:
        return all(order in (1, 2) for order in orders) and sum(orders) in sums
    return all(order == 1 for order in orders)
