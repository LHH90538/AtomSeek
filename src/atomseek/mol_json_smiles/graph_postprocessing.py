"""Prediction-only molecular cleanup; source Mol-JSON graphs remain unchanged."""

import copy, json, re
from functools import lru_cache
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
    return frozenset(allowed)


def remove_disallowed_isolated_nodes(graph):
    """Preserve atomic ions; apply table contracts only to abbreviation groups."""
    used = {i for a, b, _ in graph["bonds"] for i in (a, b)}

    def label(symbol):
        text = symbol[1:-1] if symbol.startswith("[") and symbol.endswith("]") else symbol
        return text.replace("’", "'").replace("′", "'").replace("″", "''")

    charges = graph.get("charges") or [None] * len(graph["symbols"])
    removed = {
        i
        for i, symbol in enumerate(graph["symbols"])
        if i not in used
        and not is_single_atom_ion(symbol, charges[i])
        and label(symbol) not in standalone_aliases()
    }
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
