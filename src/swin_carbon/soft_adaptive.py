"""Prediction-only label-aware deduplication; strict and soft15 stay untouched.

Ports the adaptive_c rule validated on Dino-ViT-DirectText LHH-993 (81.57% ->
82.78%, 12 fixed / 0 broken) into Swin-CARBON as a separate view. The radius is
per-node instead of a single 15px constant:

    radius(symbol) = max(floor, 0.55 * width(symbol))
    width(symbol)  = nominal * 0.56 * len(symbol)   for bracketed labels
                   = nominal * 0.55                 for single characters
    nominal        = clamp(0.62 * median_bond_px, 14, 56)
    radius('C')    = max(radius, 0.35 * median_bond_px)   (implicit carbon)

A fixed radius cannot satisfy both of its jobs at once: wide labels such as
[CO2Et] need a radius above ~16px to suppress the second peak, while adjacent
ring carbons separated by ~20px need one below ~10px to avoid a false merge.
Splitting the radius per symbol lets both hold at the same time.

Nothing here is used for training; it never touches prediction, only scoring.
"""

import copy
import math

from .soft import equivalent, deduplicate as base_deduplicate
from .schema import validate, generic_ring_atom
from .metrics import compare
from .registry import BONDS

# `floor` mirrors the 8px minimum of the DirectText A/B. Exposed so the same
# rule can be scored against Swin-CARBON's existing 15px baseline.
POLICY = dict(
    version="literal-bond18-bond613-adaptive-input768-v1",
    radius="per-symbol text width, floor 8px, C floor 0.35*median bond",
    pixel_space="768 letterboxed input",
    same_symbol_only=True,
    reference_dedup=False,
    equivalent_bonds=[[1, 8], [6, 13]],
    merge="saved_node_order",
)


def median_bond(points, graph):
    lengths = [math.dist(points[a], points[b]) for a, b, _ in graph["bonds"]]
    return float(sorted(lengths)[len(lengths) // 2]) if lengths else 40.0


def text_width(symbol, nominal):
    """Rough printed width of a node glyph, in input px."""
    generic = generic_ring_atom(symbol)
    if generic:
        symbol = generic[1]
    if symbol == "C":
        return 0.0  # implicit carbon: no printed text at all
    if symbol.startswith("[") and symbol.endswith("]"):
        return nominal * 0.56 * max(1, len(symbol) - 2)
    if len(symbol) == 1:
        return nominal * 0.55
    return nominal * 0.56 * len(symbol)


def radii(points, graph, floor=8.0, text_scale=0.55, carbon_scale=0.35):
    """Per-node suppression radius, in letterboxed input pixels."""
    nominal = max(14.0, min(0.62 * median_bond(points, graph), 56.0))
    result = []
    for i, symbol in enumerate(graph["symbols"]):
        generic = generic_ring_atom(symbol)
        radius = max(floor, text_scale * text_width(symbol, nominal))
        if symbol == "C" or generic and generic[1] == "C":
            radius = max(radius, carbon_scale * median_bond(points, graph))
        if generic:
            # Ar-C/Het-C are skeletal vertices, not wide printed labels.
            # A small ring must survive even below the ordinary 8px text floor.
            incident = [
                math.dist(points[a], points[b])
                for a, b, t in graph["bonds"]
                if t != 9 and i in (a, b)
            ]
            if incident:
                radius = min(radius, carbon_scale * min(incident))
        result.append(radius)
    return result


def deduplicate(graph, image_size, input_size=768, **kwargs):
    """Same remap/merge machinery as soft.deduplicate, with a per-node radius."""
    if graph is None:
        return None, dict(removed_nodes=0)
    validate(graph)
    width, height = image_size
    factor = input_size / max(width, height)
    dimensions = [max(1, round(width * factor)), max(1, round(height * factor))]
    points = [[x * dimensions[0] / 1000, y * dimensions[1] / 1000] for x, y in graph["coords"]]
    limit = radii(points, graph, **kwargs)
    keep = []
    remap = {}
    for i in range(len(points)):
        threshold = min if generic_ring_atom(graph["symbols"][i]) else max
        candidates = [
            j
            for j in keep
            if graph["symbols"][i] == graph["symbols"][j]
            and math.dist(points[i], points[j]) <= threshold(limit[i], limit[j])
        ]
        if candidates:
            remap[i] = min(candidates, key=lambda j: (math.dist(points[i], points[j]), j))
        else:
            keep.append(i)
            remap[i] = i
    inverse = {old: new for new, old in enumerate(keep)}
    result = dict(
        symbols=[graph["symbols"][i] for i in keep],
        coords=[graph["coords"][i] for i in keep],
        bonds=[],
    )
    seen = {}
    conflict = False
    for a, b, t in graph["bonds"]:
        a, b = inverse[remap[a]], inverse[remap[b]]
        if a == b:
            continue
        edge = (a, b, t) if BONDS[t].direction != "undirected" else (min(a, b), max(a, b), t)
        key = tuple(sorted((a, b)))
        if key in seen and seen[key] != edge:
            conflict = True
        elif key not in seen:
            seen[key] = edge
            result["bonds"].append(list(edge))
    if graph.get("brackets"):
        result["brackets"] = []
        for b in graph["brackets"]:
            bracket = dict(
                repeat=b["repeat"], atoms=sorted({inverse[remap[i]] for i in b["atoms"]})
            )
            if bracket not in result["brackets"]:
                result["brackets"].append(bracket)
    generic = any(generic_ring_atom(s) for s in graph["symbols"])
    policy = (
        {
            **POLICY,
            "generic_ring_vertices": "atomic glyph width; radius capped at 0.35 of shortest incident bond",
        }
        if generic
        else POLICY
    )
    info = dict(
        removed_nodes=len(points) - len(keep),
        retained_indices=keep,
        edge_conflict=conflict,
        radii=limit,
        **policy,
        **{f"param_{k}": v for k, v in kwargs.items()},
    )
    if conflict:
        return None, info
    validate(result)
    return result, info


def equivalent_613(graph):
    """Normalize 8->1 and 6->13 before merging, matching soft_policy_613."""
    if graph is None:
        return None
    result = copy.deepcopy(graph)
    for bond in result["bonds"]:
        if bond[2] == 8:
            bond[2] = 1
        elif bond[2] == 6:
            bond[2] = 13
    return result


def scores(reference, prediction, image_size, strict=None, **kwargs):
    transformed, info = deduplicate(equivalent_613(prediction), image_size, **kwargs)
    raw = compare(reference, prediction, *image_size) if strict is None else strict
    soft15_graph, soft15_info = base_deduplicate(equivalent(prediction), image_size)
    soft_adaptive = compare(equivalent_613(reference), transformed, *image_size)
    return dict(
        strict=raw,
        soft15=compare(equivalent(reference), soft15_graph, *image_size),
        soft_adaptive=soft_adaptive,
        soft_adaptive_graph=transformed,
        postprocessing={"adaptive": info, "soft15": soft15_info},
    )
