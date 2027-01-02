"""Evaluation-only Mol-JSON converter with condensed formulas and directed wedges.
Original Mol-JSON schema, training source, labels and checkpoints are unchanged.
"""

import copy, math, threading, hashlib
from pathlib import Path
from functools import lru_cache
from rdkit import Chem, rdBase
from rdkit.Geometry import Point3D
from . import compat
from . import condensed
from .repeats import normalize_numeric_counts, expand_numeric_repeats, MAX_ATOMS as MAX_REPEAT_ATOMS

base = compat.base
VERSION = "atomseek-parse-filter-20270102"
FROZEN = dict(compat.all_aliases())
# The long grammar shares fixed fragments, variable templates and identity
# allocation with the short-label converter, including two-port bridges.
EMBED = compat.condensed_aliases()
condensed.configure_aliases(
    EMBED,
    port_counts={k: compat.condensed_port_count(k) for k in EMBED},
    variable_match=compat.variable_match,
    variable_definition=compat.variable_definition,
    query_atom=base.query_atom,
    variable_pattern=compat.VARIABLE.pattern,
    normalize_label=base.normalize_label,
)
LOCAL = threading.local()


@lru_cache(maxsize=2048)
def parsed(text):
    if condensed.ELLIPSIS.search(text):
        return None, "incomplete_condensed_formula_ellipsis"
    if not condensed.candidate(text):
        return None, "not_condensed_formula"
    try:
        return condensed.parse_condensed(text), None
    except condensed.CondensedError as e:
        return None, str(e)


class ParserAliases(dict):
    def __contains__(self, key):
        if super().__contains__(key):
            return True
        if compat.variable_match(key):
            return True
        if getattr(LOCAL, "reference", False):
            with rdBase.BlockLogs():
                params = Chem.SmilesParserParams()
                params.removeHs = False
                atom = Chem.MolFromSmiles("[" + key + "]", params)
            if atom is not None and atom.GetNumAtoms() == 1:
                return False
        f, error = parsed(key)
        if f is None and error != "not_condensed_formula" and hasattr(LOCAL, "unresolved"):
            LOCAL.unresolved[key] = error
        return f is not None

    def __getitem__(self, key):
        if super().__contains__(key):
            return super().__getitem__(key)
        if compat.variable_match(key):
            return compat.variable_definition(key)[0]
        f, error = parsed(key)
        if f is None:
            raise KeyError(key)
        return f.mol, f.ports[0]


ALIASES = ParserAliases(FROZEN)
base.aliases = lambda: ALIASES


def expand_at(rw, index, label, positions=None):
    if label in FROZEN or compat.variable_match(label):
        return compat.expand(rw, index, label, positions)
    f, error = parsed(label)
    if not rw.GetAtomWithIdx(index).GetDegree():
        f = condensed.component_fragment(label)
    if f is None:
        raise base.ConversionError("condensed_parse_failed:" + str(error))
    touching = list(rw.GetAtomWithIdx(index).GetBonds())
    if len(touching) != len(f.ports) or any(
        b.GetBondType() != Chem.BondType.SINGLE for b in touching
    ):
        raise base.ConversionError("condensed_external_port_mismatch:" + label)
    neighbors = [b.GetOtherAtomIdx(index) for b in touching]
    explicit = getattr(LOCAL, "port_orders", {}).get(index)
    if len(set(f.ports)) > 1:
        if explicit is not None:
            if sorted(explicit) != sorted(neighbors):
                raise base.ConversionError("condensed_invalid_port_order:" + label)
            neighbors = list(explicit)
        elif len(f.ports) == 2 and f.symmetric_two_ports():
            neighbors = sorted(neighbors)
        else:
            raise base.ConversionError("condensed_external_orientation_ambiguous:" + label)
    root = f.ports[0] if f.ports else f.first
    frag = f.copy_mol()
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
        # Preserve the direction seen by external stereocenters at both attachment
        # ends. Generated internal fragment layout must not invent E/Z or chirality.
        for port in f.ports:
            positions[mapping[port]] = origin
    for neighbor, port in zip(neighbors, f.ports):
        actual = mapping[port]
        if actual == index:
            continue
        bond = rw.GetBondBetweenAtoms(index, neighbor)
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        direction = bond.GetBondDir()
        btype = bond.GetBondType()
        rw.RemoveBond(index, neighbor)
        rw.AddBond(actual if begin == index else begin, actual if end == index else end, btype)
        rw.GetBondBetweenAtoms(actual, neighbor).SetBondDir(direction)
        if hasattr(LOCAL, "routes"):
            LOCAL.routes[index, neighbor] = actual
    if hasattr(LOCAL, "parses"):
        LOCAL.parses.append(
            {
                "label": label,
                "nodes": f.mol.GetNumAtoms(),
                "ports": list(f.ports),
                "capped_smiles": f.capped_smiles,
                "segments": list(f.segments),
            }
        )


base.expand_at = expand_at


def mol_with_coordinates(rw, positions):
    m = rw.GetMol()
    conf = Chem.Conformer(m.GetNumAtoms())
    conf.Set3D(False)
    for i in range(m.GetNumAtoms()):
        conf.SetAtomPosition(i, Point3D(*positions[i]))
    m.AddConformer(conf, assignId=True)
    with rdBase.BlockLogs():
        Chem.SanitizeMol(m)
    return m


def set_wedge_direction(rw, center, other, direction):
    bond = rw.GetBondBetweenAtoms(center, other)
    if bond.GetBeginAtomIdx() != center:
        typ = bond.GetBondType()
        rw.RemoveBond(center, other)
        rw.AddBond(center, other, typ)
    rw.GetBondBetweenAtoms(center, other).SetBondDir(direction)


def cip_at(m, center):
    with rdBase.BlockLogs():
        Chem.AssignChiralTypesFromBondDirs(m, confId=0, replaceExistingTags=True)
        Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    atom = m.GetAtomWithIdx(center)
    return atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else None


def infer_wedges(rw, positions, edges, collapsed_centers, *, infer_type13):
    if not any(t == 13 for _, _, t in edges):
        return [], []
    wedge_types = {8: (5, Chem.BondDir.BEGINWEDGE)}
    if infer_type13:
        wedge_types[13] = (6, Chem.BondDir.BEGINDASH)
    initial = mol_with_coordinates(rw, positions)
    with rdBase.BlockLogs():
        Chem.AssignChiralTypesFromBondDirs(initial, confId=0, replaceExistingTags=True)
        Chem.AssignStereochemistry(initial, cleanIt=True, force=True)
        info = Chem.FindPotentialStereo(initial, cleanIt=False, flagPossible=True)
    potential = {
        s.centeredOn
        for s in info
        if s.type == Chem.StereoType.Atom_Tetrahedral
        and initial.GetAtomWithIdx(s.centeredOn).GetAtomicNum() == 6
    }
    records = {t: [] for t in wedge_types}
    proposals = {t: [] for t in wedge_types}
    for x, y, t in edges:
        if t not in wedge_types:
            continue
        target_type, direction = wedge_types[t]
        candidates = [i for i in (x, y) if i in potential]
        entry = {"bond": [x, y, t], "candidate_carbon_centers": candidates}
        records[t].append(entry)
        if len(candidates) != 1:
            entry.update(
                status="unresolved",
                reason="no_potential_chiral_carbon"
                if not candidates
                else "both_ends_potential_chiral_carbons",
            )
            continue
        center = candidates[0]
        if center in collapsed_centers:
            entry.update(status="unresolved", reason="collapsed_center_geometry_unavailable")
            continue
        other = y if center == x else x
        trial = Chem.RWMol(initial)
        # Inspect this wedge independently of any other local stereobonds; otherwise
        # RDKit may ignore a contradictory secondary wedge instead of flagging it.
        for bond in trial.GetAtomWithIdx(center).GetBonds():
            bond.SetBondDir(Chem.BondDir.NONE)
        set_wedge_direction(trial, center, other, direction)
        candidate = cip_at(trial.GetMol(), center)
        baseline = (
            initial.GetAtomWithIdx(center).GetProp("_CIPCode")
            if initial.GetAtomWithIdx(center).HasProp("_CIPCode")
            else None
        )
        if candidate is None:
            entry.update(status="unresolved", reason="degenerate_2d_geometry")
            continue
        if baseline is not None and baseline != candidate:
            entry.update(
                status="unresolved",
                reason="conflicts_with_existing_stereobond",
                existing_cip=baseline,
                candidate_cip=candidate,
            )
            continue
        entry.update(
            center=center,
            other=other,
            oriented_bond=[center, other, target_type],
            candidate_cip=candidate,
        )
        proposals[t].append(entry)
    chosen = {}
    # Direct hashed-wedge evidence takes precedence over contextual bold styling.
    for t in (13, 8):
        bycenter = {}
        for entry in proposals.get(t, []):
            bycenter.setdefault(entry["center"], []).append(entry)
        for center, entries in bycenter.items():
            cips = {entry["candidate_cip"] for entry in entries}
            for entry in entries:
                if center in chosen and entry["candidate_cip"] != chosen[center]:
                    entry.update(status="unresolved", reason="conflicts_with_type13_indicator")
                    continue
                if center not in chosen and len(cips) != 1:
                    entry.update(status="unresolved", reason=f"conflicting_type{t}_indicators")
                    continue
                entry["status"] = "inferred"
                set_wedge_direction(rw, center, entry["other"], wedge_types[t][1])
            if t == 13 and len(cips) == 1:
                chosen[center] = next(iter(cips))
    return records.get(13, []), records[8]


def from_mol_json(
    graph,
    image_size=(768, 768),
    *,
    port_orders=None,
    infer_type13=True,
    remove_isolated_h=True,
    allow_query_bonds=False,
    capture_molecule=None,
):
    graph = normalize_numeric_counts(graph)
    base.validate(graph)
    if any(t == 14 for a, b, t in graph["bonds"]):
        raise base.ConversionError("arc_bond_has_no_defined_molecular_order")
    removed_h = []
    removed_isolated = []
    if remove_isolated_h:
        # Apply the same narrow annotation filter as the prediction display.
        # Reference/evaluation adapters can disable it and run their own input stage.
        from .graph_postprocessing import remove_disallowed_isolated_nodes

        original_symbols = list(graph["symbols"])
        graph, removed_isolated = remove_disallowed_isolated_nodes(graph)
        removed_h = [i for i in removed_isolated if original_symbols[i] in ("H", "[H]")]
        if not graph["symbols"]:
            raise base.ConversionError("empty_after_isolated_node_removal")
        if removed_isolated and port_orders is not None:
            raise base.ConversionError("explicit_ports_with_removed_nodes_require_remapping")
    graph, repeat_expansions = expand_numeric_repeats(graph, port_orders=port_orders)
    if any(t == 9 or (t == 7 and not allow_query_bonds) for x, y, t in graph["bonds"]):
        raise base.ConversionError("query_or_alternative_bond_not_single_molecular_smiles")
    LOCAL.unresolved = {}
    LOCAL.parses = []
    LOCAL.routes = {}
    LOCAL.port_orders = port_orders or {}
    try:
        rw = Chem.RWMol()
        positions = {}
        expansions = []
        width, height = image_size
        from .graph_postprocessing import component_inputs, component_atom

        nodes, attached = component_inputs(graph, MAX_REPEAT_ATOMS)
        for i, (symbol, (x, y)) in enumerate(nodes):
            atom, alias = (
                base.atom_for_symbol(symbol)
                if i in attached
                else component_atom(symbol, base, FROZEN, len(nodes) == 1)
            )
            rw.AddAtom(atom)
            positions[i] = (x * width / 1000.0, -y * height / 1000.0, 0.0)
            if alias:
                expansions.append((i, alias))
        types = {
            7: Chem.BondType.UNSPECIFIED,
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
        for x, y, t in graph["bonds"]:
            rw.AddBond(x, y, types[t])
            bond = rw.GetBondBetweenAtoms(x, y)
            if t == 4:
                rw.GetAtomWithIdx(x).SetIsAromatic(True)
                rw.GetAtomWithIdx(y).SetIsAromatic(True)
            if t == 5:
                bond.SetBondDir(Chem.BondDir.BEGINWEDGE)
            elif t == 6:
                bond.SetBondDir(Chem.BondDir.BEGINDASH)
            elif t == 10:
                bond.SetBondDir(Chem.BondDir.UNKNOWN)
            elif t == 11:
                bond.SetStereo(Chem.BondStereo.STEREOANY)
        for i, label in expansions:
            expand_at(rw, i, label, positions)
            if rw.GetNumAtoms() > MAX_REPEAT_ATOMS:
                raise base.ConversionError("repeat_expansion_molecular_atom_limit")
        edges = [
            (LOCAL.routes.get((x, y), x), LOCAL.routes.get((y, x), y), t)
            for x, y, t in graph["bonds"]
        ]
        source_geometry = set(range(len(graph["symbols"]))) | set(LOCAL.routes.values())
        records, bold_records = infer_wedges(
            rw, positions, edges, {i for i, label in expansions}, infer_type13=infer_type13
        )
        mol = mol_with_coordinates(rw, positions)
        with rdBase.BlockLogs():
            Chem.AssignChiralTypesFromBondDirs(mol, confId=0, replaceExistingTags=True)
            assigned = 0
            ambiguous = 0
            # Only original explicit double bonds supply E/Z geometry. Coordinates made
            # up to display expanded condensed fragments never determine their stereo.
            for x, y, t in edges:
                bond = mol.GetBondBetweenAtoms(x, y)
                if t != 2 or bond.GetBondType() != Chem.BondType.DOUBLE:
                    continue
                if bond.IsInRing() and mol.GetRingInfo().MinBondRingSize(bond.GetIdx()) < 8:
                    continue
                left = [
                    a.GetIdx()
                    for a in mol.GetAtomWithIdx(x).GetNeighbors()
                    if a.GetIdx() != y and a.GetIdx() in source_geometry
                ]
                right = [
                    a.GetIdx()
                    for a in mol.GetAtomWithIdx(y).GetNeighbors()
                    if a.GetIdx() != x and a.GetIdx() in source_geometry
                ]
                if not left or not right:
                    continue
                p, q = positions[x], positions[y]
                dx, dy = q[0] - p[0], q[1] - p[1]
                choices = []
                for l in left:
                    for r in right:
                        u, v = positions[l], positions[r]
                        c1 = dx * (u[1] - p[1]) - dy * (u[0] - p[0])
                        c2 = dx * (v[1] - q[1]) - dy * (v[0] - q[0])
                        d1 = math.hypot(dx, dy) * math.hypot(u[0] - p[0], u[1] - p[1])
                        d2 = math.hypot(dx, dy) * math.hypot(v[0] - q[0], v[1] - q[1])
                        choices.append(
                            (min(abs(c1) / max(d1, 1e-8), abs(c2) / max(d2, 1e-8)), l, r, c1 * c2)
                        )
                quality, l, r, sign = max(choices)
                if quality < 0.05:
                    ambiguous += 1
                    continue
                bond.SetStereoAtoms(l, r)
                bond.SetStereo(
                    Chem.BondStereo.STEREOCIS if sign > 0 else Chem.BondStereo.STEREOTRANS
                )
                assigned += 1
            # Tetrahedral tags were already assigned from the original wedge directions.
            # RDKit cannot also use a wedged single bond as a double-bond slash hint:
            # leaving it wedged here can erase a neighboring, explicitly assigned E/Z.
            # Release only those consumed drawing hints, retaining the atom chiral tags,
            # uncertain bonds and all original Mol-JSON bond types/directions.
            for bond in mol.GetBonds():
                if bond.GetBondDir() in (Chem.BondDir.BEGINWEDGE, Chem.BondDir.BEGINDASH):
                    bond.SetBondDir(Chem.BondDir.NONE)
            Chem.SetDoubleBondNeighborDirections(mol)
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
            result = base.canonical_forms(mol)
            if capture_molecule is not None:
                if LOCAL.routes:
                    raise base.ConversionError(
                        "extended_atom_mapping_requires_unambiguous_alias_ports"
                    )
                capture_molecule(Chem.Mol(mol))
        inferred_type13_count = sum(e["status"] == "inferred" for e in records)
        inferred_type8_count = sum(e["status"] == "inferred" for e in bold_records)
        result.update(
            converter_version=VERSION,
            abbreviations_expanded=[
                s for i, s in expansions if rw.GetAtomWithIdx(i).GetAtomicNum() != 0
            ],
            abbreviations_preserved=[
                s for i, s in expansions if rw.GetAtomWithIdx(i).GetAtomicNum() == 0
            ],
            condensed_parses=copy.deepcopy(LOCAL.parses),
            unresolved_condensed_groups=copy.deepcopy(LOCAL.unresolved),
            type13_interpretations=records,
            inferred_type13_count=inferred_type13_count,
            unresolved_type13_count=len(records) - inferred_type13_count,
            type8_interpretations=bold_records,
            inferred_type8_count=inferred_type8_count,
            unresolved_type8_count=len(bold_records) - inferred_type8_count,
            double_stereo_geometry_candidates=assigned,
            ambiguous_double_geometry=ambiguous,
            wedges=sum(t in (5, 6) for x, y, t in edges),
            style_only_bonds_mapped_to_single=sum(t in (8, 13) for x, y, t in edges)
            - inferred_type13_count
            - inferred_type8_count,
        )
        result["removed_isolated_hydrogen_nodes"] = removed_h
        if remove_isolated_h:
            result["removed_disallowed_isolated_nodes"] = removed_isolated
        result["repeat_expansions"] = repeat_expansions
        return result
    finally:
        for attr in ["unresolved", "parses", "routes", "port_orders", "reference"]:
            if hasattr(LOCAL, attr):
                delattr(LOCAL, attr)


def from_reference(smiles):
    LOCAL.unresolved = {}
    LOCAL.parses = []
    LOCAL.routes = {}
    LOCAL.port_orders = {}
    LOCAL.reference = True
    try:
        result = base.from_reference(smiles)
        result.update(
            converter_version=VERSION,
            condensed_parses=copy.deepcopy(LOCAL.parses),
            unresolved_condensed_groups=copy.deepcopy(LOCAL.unresolved),
        )
        return result
    finally:
        for attr in ["unresolved", "parses", "routes", "port_orders", "reference"]:
            if hasattr(LOCAL, attr):
                delattr(LOCAL, attr)


def safe(function, *args, **kwargs):
    try:
        return {"ok": True, **function(*args, **kwargs)}
    except (ValueError, RuntimeError, KeyError, IndexError, TypeError) as e:
        return {
            "ok": False,
            "reason": str(e),
            "error_type": type(e).__name__,
            "converter_version": VERSION,
        }


identity = compat.identity


def policy():
    return {
        "version": VERSION,
        "wedge_adjacent_ez": "Consume wedge directions into tetrahedral atom tags before generating double-bond neighbor directions; preserve both tetrahedral and E/Z stereo without changing Mol-JSON graphs.",
        "base_compatibility": compat.policy(),
        "type13": "Unique potential tetrahedral carbon endpoint becomes narrow/start endpoint of hashed wedge; no/both candidate endpoints, conflicting indicators or degenerate geometry remain unresolved. No gold-guided stereo inference.",
        "condensed": "Fallback after fixed abbreviation lookup; shared table templates plus named/numbered/primed R/Ar atoms compose with explicit-H, halogen, carbonyl, branch and numeric-repeat grammar. Fixed one/two-port fragments reuse their attachment contracts. No ellipsis completion or guessed formula branching. Two different external ports require symmetry or explicit neighbor order.",
        "bold8": "With a type 13 bond anywhere in the graph, infer a solid wedge from the unique potential tetrahedral carbon endpoint when the drawing geometry supports it and it agrees with explicit stereobonds and inferred type 13. Otherwise retain a single bond.",
        "numeric_repeats": "Fixed integer Mol-JSON counts 0..256 expand only with unambiguous two-port single-bond connections, nested groups and rigid rotations preserving local stereo. Symbolic counts, partial overlap and ambiguous stereo/ports are rejected; maximum 2048 graph and expanded molecular atoms.",
        "isolated_hydrogen": "Keep isolated ions, recognized formulas and abbreviation table entries. Remove unparsed isolated text. Expand detached coefficients separately from isotopes and polymer repeats.",
        "files": {
            name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in [
                "converter.py",
                "condensed.py",
                "compat.py",
                "graph_postprocessing.py",
                "repeats.py",
            ]
        },
    }
