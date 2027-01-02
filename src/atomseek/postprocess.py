"""Prediction-only bracket spelling normalization for unmodified metal symbols."""

import copy

# An explicit set excludes nonmetals, metalloids and arbitrary label strings.
METALS = frozenset(
    "Li Be Na Mg Al K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv".split()
)
# Preserve established chemical abbreviations and variable spellings.
RESERVED_LABELS = frozenset({"Ac", "Pr", "Y", "Rf"})
NORMALIZABLE_METALS = METALS - RESERVED_LABELS
METAL_VERSION = "prediction-neutral-metal-brackets-v1"


def normalize(graph):
    if graph is None:
        return None, dict(version=METAL_VERSION, changes=[])
    changes = []
    for i, s in enumerate(graph["symbols"]):
        if s.startswith("[") and s.endswith("]") and s[1:-1] in NORMALIZABLE_METALS:
            changes.append(dict(index=i, before=s, after=s[1:-1]))
    if not changes:
        return graph, dict(version=METAL_VERSION, changes=[])
    result = copy.deepcopy(graph)
    for entry in changes:
        result["symbols"][entry["index"]] = entry["after"]
    return result, dict(version=METAL_VERSION, changes=changes)


"""Remove isolated annotation text after prediction deduplication."""

from swin_mol_json.schema import validate

from .mol_json_smiles.graph_postprocessing import keep_isolated_prediction

ISOLATED_VERSION = "prediction-isolated-annotations-v3"


def prune(graph):
    info = dict(
        version=ISOLATED_VERSION,
        removed_indices=[],
        retained_indices=[],
        removed_nodes=0,
        all_nodes_removed=False,
    )
    if graph is None:
        return None, info
    validate(graph)
    connected = {i for a, b, _ in graph["bonds"] for i in (a, b)}
    members = {i for bracket in graph.get("brackets", []) for i in bracket["atoms"]}
    removed = [
        i for i, symbol in enumerate(graph["symbols"])
        if i not in connected and i not in members and not keep_isolated_prediction(symbol)
    ]
    removed_set = set(removed)
    keep = [i for i in range(len(graph["symbols"])) if i not in removed_set]
    info.update(
        removed_indices=removed,
        retained_indices=keep,
        removed_nodes=len(removed),
        all_nodes_removed=not keep,
    )
    if not removed:
        return graph, info
    if not keep:
        return None, info
    mapping = {old: new for new, old in enumerate(keep)}
    result = copy.deepcopy(graph)
    result["symbols"] = [graph["symbols"][i] for i in keep]
    result["coords"] = [graph["coords"][i] for i in keep]
    result["bonds"] = [[mapping[a], mapping[b], t] for a, b, t in graph["bonds"]]
    for bracket in result.get("brackets", []):
        bracket["atoms"] = [mapping[i] for i in bracket["atoms"]]
    validate(result)
    return result, info


def after_dedup(graph, info):
    result, cleanup = prune(graph)
    previous = info.get("retained_indices", [])
    cleanup["removed_raw_indices"] = (
        [previous[i] for i in cleanup["removed_indices"]] if previous else []
    )
    combined = {
        **info,
        "isolated_ch": cleanup,
        "removed_nodes": info.get("removed_nodes", 0) + cleanup["removed_nodes"],
    }
    if previous:
        combined["retained_indices"] = [previous[i] for i in cleanup["retained_indices"]]
    return result, combined


"""Final prediction cleanup, preserving every surviving original bond type."""
from swin_mol_json.soft_adaptive import deduplicate as adaptive_deduplicate
from swin_mol_json.soft import deduplicate as fixed_deduplicate

VERSION = "display-dedup-neutral-metal-isolated-annotations-preserve-bonds-v4"


def final_display_graph(graph, image_size, molecular=False):
    prepared, metal_info = normalize(graph)
    dedup = fixed_deduplicate if molecular else adaptive_deduplicate
    # No equivalent()/8->1/6->13: remap endpoints and drop duplicate/self
    # edges during dedup, but retain original edge type and directed order.
    result, info = dedup(prepared, image_size)
    result, info = after_dedup(result, info)
    return result, {
        **info,
        "version": VERSION,
        "neutral_metal_normalization": metal_info,
        "bond_types_preserved": True,
    }
