"""Prediction-only deduplication; literal Mol-JSON comparison otherwise unchanged."""

import copy
import math
from .schema import validate, generic_ring_atom
from .metrics import compare

POLICY = dict(
    version="literal-bond18-dedup15-input768-v1",
    radius_px=15,
    pixel_space="768 letterboxed input",
    same_symbol_only=True,
    reference_dedup=False,
    equivalent_bonds=[1, 8],
    merge="saved_node_order",
)


def equivalent(graph):
    if graph is None:
        return None
    graph = copy.deepcopy(graph)
    for edge in graph["bonds"]:
        if edge[2] == 8:
            edge[2] = 1
    return graph


def deduplicate(graph, image_size, radius_px=15, input_size=768):
    if graph is None:
        return None, dict(removed_nodes=0)
    validate(graph)
    width, height = image_size
    factor = input_size / max(width, height)
    dimensions = [max(1, round(width * factor)), max(1, round(height * factor))]
    points = [[x * dimensions[0] / 1000, y * dimensions[1] / 1000] for x, y in graph["coords"]]
    limits = [radius_px] * len(points)
    for i, symbol in enumerate(graph["symbols"]):
        if generic_ring_atom(symbol):
            incident = [
                math.dist(points[a], points[b])
                for a, b, t in graph["bonds"]
                if t != 9 and i in (a, b)
            ]
            if incident:
                limits[i] = min(radius_px, 0.35 * min(incident))
    keep = []
    remap = {}
    for i, symbol in enumerate(graph["symbols"]):
        threshold = min if generic_ring_atom(symbol) else max
        candidates = [
            j
            for j in keep
            if symbol == graph["symbols"][j]
            and math.dist(points[i], points[j]) <= threshold(limits[i], limits[j])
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
        # Merge only identical edge semantics, preserving directed endpoint order.
        from .registry import BONDS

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
    info = dict(
        removed_nodes=len(points) - len(keep),
        retained_indices=keep,
        edge_conflict=conflict,
        **POLICY,
    )
    if any(generic_ring_atom(s) for s in graph["symbols"]):
        info["generic_ring_vertices"] = "radius capped at 0.35 of shortest incident bond"
    if conflict:
        return None, info
    validate(result)
    return result, info


def scores(reference, prediction, image_size):
    # Normalize 1/8 before merging to avoid inventing a conflict between equivalent edges.
    transformed, info = deduplicate(equivalent(prediction), image_size)
    strict = compare(reference, prediction, *image_size)
    soft = compare(equivalent(reference), transformed, *image_size)
    return dict(strict=strict, soft15=soft, soft_graph=transformed, postprocessing=info)
