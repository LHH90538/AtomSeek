"""Prediction-only molecular cleanup; source Mol-JSON graphs remain unchanged."""

import copy, json, re
from functools import lru_cache
from math import dist
from rdkit import Chem

ATOMIC_SYMBOLS = frozenset(Chem.GetPeriodicTable().GetElementSymbol(i) for i in range(1, 119)) | {
    "D",
    "T",
}
ATOM_ION = re.compile(
    r"^(?:\d+)?([A-Z][a-z]?)(?:•{0,2})(?:(?:[1-9]\d*)?[+-]|[+-](?:[1-9]\d*)?|\+{2,3}|-{2,3})$"
)


def is_single_atom_ion(symbol, charge=None):
    """Atomic symbols with explicit nonzero charge are not abbreviation groups."""
    text = symbol[1:-1] if symbol.startswith("[") and symbol.endswith("]") else symbol
    if text in ATOMIC_SYMBOLS and isinstance(charge, (int, float)) and charge != 0:
        return True
    match = ATOM_ION.fullmatch(text)
    return bool(match and match[1] in ATOMIC_SYMBOLS)


@lru_cache(maxsize=1)
def standalone_aliases():
    """Only explicit table aliases whose attachment contract admits zero bonds."""
    from importlib.resources import files

    table = json.loads(
        files("swin_mol_json").joinpath("resources/abbreviations.json").read_text(encoding="utf-8")
    )
    allowed = set()
    for row in table["groups"]:
        degrees = row.get("external_degrees", table["default_external_degrees"])
        orders = row.get("external_bond_orders", [[1] * n for n in degrees])
        if 0 in degrees and [] in orders:
            allowed.update(row["aliases"])
    return frozenset(allowed | set(table.get("standalone_variants", {})))



def standalone_component(symbol, charge=None):
    """Accept zero-port aliases and explicitly charged components, including NH4+."""
    text = symbol[1:-1] if symbol.startswith("[") and symbol.endswith("]") else symbol
    text = text.replace("’", "'").replace("′", "'").replace("″", "''")
    if text in standalone_aliases() or is_single_atom_ion(symbol, charge):
        return True
    # Unlisted counterions must survive even when their connectivity is unknown.
    # Require a terminal charge, not an internal hyphen as in L-Tyr or 1-Pd(I).
    return bool(re.search(r"[A-Z]", text) and re.search(r"[+−-](?:[1-9]\d*)?$", text))


OUTER = re.compile(r"([1-9][0-9]*)\[([^\s\[\]]+)\]")
LEGACY = re.compile(r"\[([1-9][0-9]*)(HCl|ClH|HBr|BrH|HF|FH|HI|IH|BF4-|TFA)\]")


# Keep the vocabulary independent of OCR errors. Normalize printed residue
# indices and stereochemical prefixes, not chemical labels in the graph.
RESIDUES = frozenset(
    "Ala Arg Asn Asp Cys Gln Glu Gly His Ile Leu Lys Met Orn Phe Pro Ser Thr Trp Tyr Val".split()
)
RESIDUE_CAPTION = re.compile(
    r"(?:[LD][-‐‑–])?([A-Z][a-z]{2,3})(?:I{1,3}|IV|V|\^?[0-9⁰¹²³⁴⁵⁶⁷⁸⁹]+)?['′’″]{0,2}"
)
SEQUENCE_OFFSET = re.compile(r"i\s*[+−-]\s*[0-9]+")


def _near_residue(word):
    # One substitution or an extra OCR glyph. Never fuzzy-match two-letter
    # element symbols, digits, mixed-case formulas or charge marks.
    if len(word) == 4:
        return any(word[:i] + word[i+1:] in RESIDUES for i in range(4))
    return any(sum(a != b for a, b in zip(word, code)) == 1 for code in RESIDUES)


def _peptide_sites(graph):
    """Find alpha carbons flanked by two amides: O=C-N-Cα-C(=O)-N."""
    atoms = [s.strip("[]") for s in graph["symbols"]]
    adjacent = [set() for _ in atoms]
    carbonyl = set()
    for a, b, kind in graph["bonds"]:
        if kind in (1, 5, 6, 8, 13):
            adjacent[a].add(b)
            adjacent[b].add(a)
        elif kind == 2 and {atoms[a], atoms[b]} == {"C", "O"}:
            carbonyl.add(a if atoms[a] == "C" else b)
    nitrogens = {i for i, atom in enumerate(atoms) if atom in {"N", "NH", "HN"}}
    amides = {c for c in carbonyl if adjacent[c] & nitrogens}
    xy = graph["coords"]
    for c in amides:
        for alpha in adjacent[c]:
            if atoms[alpha] != "C" or alpha in carbonyl:
                continue
            for n in adjacent[alpha] & nitrogens:
                if (adjacent[n] & amides) - {c}:
                    span = (dist(xy[c], xy[alpha]) + dist(xy[n], xy[alpha])) / 2
                    if span:
                        yield xy[alpha], span
                    break


def isolated_annotations(graph):
    """Share identical removal decisions between recognition and conversion."""
    from .compat import TABLE_LABELS

    used = {i for a, b, _ in graph["bonds"] for i in (a, b)}
    used.update(i for br in graph.get("brackets", []) for i in br["atoms"])
    charges = graph.get("charges") or [None] * len(graph["symbols"])
    sites = None
    for i, symbol in enumerate(graph["symbols"]):
        if i in used or charges[i] or OUTER.fullmatch(symbol) or standalone_component(symbol):
            continue
        text = symbol.strip("[]").strip()
        if text in {"C", "H", "O", "N", "1-Pd(I)", "cis", "trans"} or SEQUENCE_OFFSET.fullmatch(text) or text.isdecimal():
            yield i
            continue
        match = RESIDUE_CAPTION.fullmatch(text)
        if not match:
            continue
        word = match[1]
        if word in TABLE_LABELS or text in TABLE_LABELS:
            continue
        if word in RESIDUES:
            yield i
        elif _near_residue(word):
            if sites is None:
                sites = list(_peptide_sites(graph))
            # Leave uncertain text far from the peptide (e.g. another component).
            if any(dist(graph["coords"][i], xy) <= 5 * span for xy, span in sites):
                yield i


def component_inputs(graph, limit):
    """Append extra copies after source atoms so atom indices remain stable."""
    used = {i for a, b, _ in graph["bonds"] for i in (a, b)}
    members = {i for br in graph.get("brackets", []) for i in br["atoms"]}
    nodes = list(zip(graph["symbols"], graph["coords"]))
    for i, symbol in enumerate(graph["symbols"]):
        if i in used or i in members:
            continue
        match = OUTER.fullmatch(symbol) or LEGACY.fullmatch(symbol)
        if match:
            if len(match[1]) > len(str(limit)):
                raise ValueError("component_expansion_limit")
            count = int(match[1])
            if len(nodes) + count - 1 > limit:
                raise ValueError("component_expansion_limit")
            nodes[i] = ("[" + match[2] + "]", nodes[i][1])
            nodes.extend([nodes[i]] * (count - 1))
    return nodes, used | members


def component_atom(symbol, base, table, strict_ports):
    """Only exact independent structures and explicit atom notation are expanded."""
    text = symbol[1:-1] if symbol.startswith("[") and symbol.endswith("]") else symbol
    if text in standalone_aliases():
        return Chem.Atom(0), text
    if text in {"D", "T"}:
        return base.atom_for_symbol("[" + text + "]")
    if text in {"Ar", "Ac", "Pr", "Y", "Rf", "Ts"} and symbol.startswith("["):
        return base.query_atom(text), None
    if text in ATOMIC_SYMBOLS:
        atom = Chem.Atom(text)
        atom.SetNoImplicit(True)
        return atom, None
    # Never move a leading isotope to the coefficient position.
    m = re.fullmatch(r"([0-9]+)([A-Z][a-z]?)", text)
    if m and m[2] in base.ELEMENTS and 0 < int(m[1]) <= 65535:
        atom = Chem.Atom(m[2])
        atom.SetIsotope(int(m[1]))
        atom.SetNoImplicit(True)
        return atom, None
    if is_single_atom_ion(symbol) or re.fullmatch(r"\d*[A-Z][a-z]?•{1,2}", text):
        return base.atom_for_symbol("[" + text + "]")
    # Validate a lone known fragment against its required attachment ports.
    # In a mixture keep unresolved fragments as queries to preserve the scaffold.
    if strict_ports and text in table:
        return base.atom_for_symbol(symbol)
    return base.query_atom(text), None


def remove_disallowed_isolated_nodes(graph):
    """Remove only known annotations, never unresolved components or repeat members."""
    removed = set(isolated_annotations(graph))
    result = copy.deepcopy(graph)
    if not removed:
        return result, []
    kept = [i for i in range(len(graph["symbols"])) if i not in removed]
    mapping = {old: new for new, old in enumerate(kept)}
    for key in [
        "symbols",
        "coords",
        "charges",
        "isotopes",
        "radicals",
        "valences",
        "attach_points",
    ]:
        if key in graph:
            if len(graph[key]) != len(graph["symbols"]):
                raise ValueError("invalid_node_field_length:" + key)
            result[key] = [graph[key][i] for i in kept]
    result["bonds"] = [[mapping[a], mapping[b], t] for a, b, t in graph["bonds"]]
    if graph.get("brackets"):
        result["brackets"] = []
        for bracket in graph["brackets"]:
            members = [mapping[i] for i in bracket["atoms"] if i in mapping]
            if members:
                result["brackets"].append(dict(bracket, atoms=members))
    return result, sorted(removed)


def remove_isolated_hydrogen(graph):
    used = {i for a, b, _ in graph["bonds"] for i in (a, b)}
    removed = {
        i for i, symbol in enumerate(graph["symbols"]) if symbol in ("H", "[H]") and i not in used
    }
    if not removed:
        return graph, []
    if any(removed.intersection(br["atoms"]) for br in graph.get("brackets", [])):
        raise ValueError("isolated_hydrogen_is_repeat_member")
    kept = [i for i in range(len(graph["symbols"])) if i not in removed]
    indices = {old: new for new, old in enumerate(kept)}
    result = copy.deepcopy(graph)
    result["symbols"] = [graph["symbols"][i] for i in kept]
    result["coords"] = [graph["coords"][i] for i in kept]
    result["bonds"] = [[indices[a], indices[b], t] for a, b, t in graph["bonds"]]
    for br in result.get("brackets", []):
        br["atoms"] = [indices[i] for i in br["atoms"]]
    return result, sorted(removed)
