"""Conservative display-only E-SMILES for query bonds, ring sites and SRUs.

Canonical molecular SMILES is deliberately unaffected. Alternative sites must
match a complete substitutable ring; no arbitrary attachment site is selected.
"""

import ast
import math
import re
from rdkit import Chem
from .mol_json_smiles.converter import from_mol_json


def from_graph(graph, image_size=(768, 768)):
    from swin_mol_json.schema import validate

    validate(graph)
    if len(image_size) != 2 or any(not math.isfinite(v) or v <= 0 for v in image_size):
        raise ValueError("Image dimensions must be finite and positive")
    groups = {}
    for a, b, kind in graph["bonds"]:
        if kind == 9:
            groups.setdefault(a, []).append(b)
    for source, targets in groups.items():
        label = graph["symbols"][source].strip("[]")
        if not re.fullmatch(r"(?:R\d*|R\'+|X\d*|Y\d*|Z\d*|Ar\d*)", label):
            raise ValueError("Unlocalized attachment requires an explicit variable label")
        if len(set(targets)) < 2 or any(t in groups for t in targets):
            raise ValueError("Invalid alternative attachment sites")
        if any(source in (a, b) and kind != 9 for a, b, kind in graph["bonds"]):
            raise ValueError("Variable attachment also has physical bonds")
    retained = [i for i in range(len(graph["symbols"])) if i not in groups]
    reduced_idx = {original: i for i, original in enumerate(retained)}
    reduced = {
        "symbols": [graph["symbols"][i] for i in retained],
        "coords": [graph["coords"][i] for i in retained],
        "bonds": [
            [reduced_idx[a], reduced_idx[b], kind] for a, b, kind in graph["bonds"] if kind != 9
        ],
    }
    captured = []
    from_mol_json(
        reduced,
        image_size,
        remove_isolated_h=False,
        allow_query_bonds=True,
        capture_molecule=captured.append,
    )
    mol = captured[0]
    for i in range(len(retained)):
        mol.GetAtomWithIdx(i).SetIntProp("_esmilesSource", retained[i])
    mol = Chem.RemoveHs(mol)
    labels = {}
    for atom in mol.GetAtoms():
        if atom.HasProp("atomLabel"):
            labels[atom.GetIdx()] = atom.GetProp("atomLabel")
        atom.SetAtomMapNum(0)
    smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    order = ast.literal_eval(mol.GetProp("_smilesAtomOutputOrder"))
    output_idx = {internal: external for external, internal in enumerate(order)}
    source_idx = {
        atom.GetIntProp("_esmilesSource"): output_idx[atom.GetIdx()]
        for atom in mol.GetAtoms()
        if atom.HasProp("_esmilesSource")
    }
    records = [f"<a>{output_idx[i]}:{label}</a>" for i, label in labels.items()]
    params = Chem.SmilesParserParams()
    params.removeHs = False
    parsed = Chem.MolFromSmiles(smi, params)
    rings = parsed.GetRingInfo().AtomRings()
    for source, targets in groups.items():
        expected = {source_idx[i] for i in targets}
        matches = [
            i
            for i, ring in enumerate(rings)
            if {a for a in ring if parsed.GetAtomWithIdx(a).GetNumImplicitHs() > 0} == expected
        ]
        if len(matches) != 1:
            raise ValueError("Alternative sites do not match one complete substitutable ring")
        records.append(f"<r>{matches[0]}:{graph['symbols'][source].strip('[]')}</r>")
    seen = set()
    for bracket in graph.get("brackets", []):
        members = set(bracket["atoms"])
        if members & (seen | set(groups)):
            raise ValueError("Overlapping repeat or variable attachment inside repeat")
        seen.update(members)
        count = str(bracket["repeat"])
        if not re.fullmatch(r"[a-z]|[1-9]\d*|[1-9]\d*-[1-9]\d*", count):
            raise ValueError("Unsupported repeat count")
        cuts = []
        adjacency = {i: set() for i in members}
        for a, b, kind in graph["bonds"]:
            if a in members and b in members:
                adjacency[a].add(b)
                adjacency[b].add(a)
            elif (a in members) != (b in members):
                if kind != 1:
                    raise ValueError("Repeat boundary must be an unambiguous single bond")
                cuts.append((a, b) if a in members else (b, a))
        reached = set()
        pending = [next(iter(members))]
        while pending:
            node = pending.pop()
            if node not in reached:
                reached.add(node)
                pending.extend(adjacency[node] - reached)
        if reached != members or len(cuts) != 2:
            raise ValueError("Repeat must be connected and have exactly two boundary ports")
        ports = ":".join(f"[{source_idx[a]}:{source_idx[b]}]" for a, b in cuts)
        records.append(f"<g>{ports}:|Sg:{count}|</g>")
    esmi = smi + "<sep>" + "".join(records)
    # Verify that the bundled toolkit accepts and preserves every special record.
    from models.molparser import load_toolkit

    toolkit = load_toolkit()
    if toolkit.Translator.parse_caption(esmi, return_mol=True) is None:
        raise ValueError("E-SMILES validation failed")
    return {"value": esmi, "format": "E-SMILES"}
