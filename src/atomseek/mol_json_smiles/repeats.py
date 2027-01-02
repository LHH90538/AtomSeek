"""Bounded, conversion-only expansion of fixed Mol-JSON repeat brackets.

Do not assign a length to polymers or infer missing/ambiguous attachment ports.
Expanded coordinates are internal to conversion; source drawing data stays intact.
"""

import copy
import math
import re
import unicodedata

MAX_REPEAT = 256
MAX_ATOMS = 2048


def normalize_numeric_counts(graph):
    """Accept JSON integer counts without relaxing the annotation schema."""
    if not isinstance(graph, dict) or not isinstance(graph.get("brackets"), list):
        return graph
    if not any(isinstance(br, dict) and type(br.get("repeat")) is int for br in graph["brackets"]):
        return graph
    result = copy.deepcopy(graph)
    for bracket in result["brackets"]:
        if isinstance(bracket, dict) and type(bracket.get("repeat")) is int:
            bracket["repeat"] = str(bracket["repeat"])
    return result


def _count(label):
    text = unicodedata.normalize("NFKC", label).strip()
    if not re.fullmatch(r"[0-9]+", text):
        raise ValueError("repeat_count_not_fixed_integer:" + label[:64])
    digits = text.lstrip("0") or "0"
    if len(digits) > 3 or int(digits) > MAX_REPEAT:
        raise ValueError("repeat_count_limit")
    return int(digits)


def _component(start, bonds, excluded):
    neighbors = {}
    for a, b, _ in bonds:
        if a not in excluded and b not in excluded:
            neighbors.setdefault(a, []).append(b)
            neighbors.setdefault(b, []).append(a)
    seen = {start}
    pending = [start]
    while pending:
        for neighbor in neighbors.get(pending.pop(), []):
            if neighbor not in seen:
                seen.add(neighbor)
                pending.append(neighbor)
    return seen


def _sensitive(atom, bonds):
    """Whether changing an incident vector could change assigned stereochemistry."""
    degrees = {}
    for a, b, _ in bonds:
        degrees[a] = degrees.get(a, 0) + 1
        degrees[b] = degrees.get(b, 0) + 1
    contextual_wedges = any(kind == 13 for _, _, kind in bonds)
    for a, b, kind in bonds:
        if atom not in (a, b):
            continue
        if kind in (5, 6) or (contextual_wedges and kind in (8, 13)):
            return True
        if kind == 2 and degrees[a] > 1 and degrees[b] > 1:
            return True
    return False


def _parallel(first, second):
    norm = math.hypot(*first) * math.hypot(*second)
    return (
        norm > 1e-10
        and first[0] * second[0] + first[1] * second[1] > 0
        and abs(first[0] * second[1] - first[1] * second[0]) <= norm * 1e-8
    )


def _rotate(vector, pose):
    cosine, sine = pose[:2]
    return [cosine * vector[0] - sine * vector[1], sine * vector[0] + cosine * vector[1]]


def _point(point, pose):
    rotated = _rotate(point, pose)
    return [rotated[axis] + pose[axis + 2] for axis in (0, 1)]


def _poses(graph, head, tail, before, after, count):
    """Rigid rotations preserve internal stereo and align both attachment vectors.

    Copies need not be parallel on a page: orient each next unit so its entry
    direction matches the preceding exit direction. Never reflect a unit.
    """
    p = graph["coords"]
    incoming = [p[head][axis] - p[before][axis] for axis in (0, 1)]
    outgoing = [p[after][axis] - p[tail][axis] for axis in (0, 1)]
    degenerate = min(math.hypot(*incoming), math.hypot(*outgoing)) < 1e-8
    if count == 0:
        if degenerate and any(_sensitive(i, graph["bonds"]) for i in (before, after)):
            raise ValueError("repeat_attachment_geometry_is_degenerate")
        angle = (
            0
            if degenerate
            else math.atan2(incoming[1], incoming[0]) - math.atan2(outgoing[1], outgoing[0])
        )
        pose = [math.cos(angle), math.sin(angle), 0, 0]
        rotated = _rotate(p[after], pose)
        pose[2:] = [p[head][axis] - rotated[axis] for axis in (0, 1)]
        return [pose]
    if degenerate and any(_sensitive(i, graph["bonds"]) for i in (head, tail, after)):
        raise ValueError("repeat_attachment_geometry_is_degenerate")
    angle = (
        0
        if degenerate
        else math.atan2(outgoing[1], outgoing[0]) - math.atan2(incoming[1], incoming[0])
    )
    step = (
        incoming
        if math.hypot(*incoming) > 1e-8
        else outgoing
        if math.hypot(*outgoing) > 1e-8
        else [100, 0]
    )
    poses = [[1, 0, 0, 0]]
    for number in range(1, count):
        pose = [math.cos(number * angle), math.sin(number * angle), 0, 0]
        if degenerate:
            previous_tail = _point(p[tail], poses[-1])
            target = [previous_tail[axis] + step[axis] for axis in (0, 1)]
        else:
            target = _point(p[after], poses[-1])
        rotated = _rotate(p[head], pose)
        pose[2:] = [target[axis] - rotated[axis] for axis in (0, 1)]
        poses.append(pose)
    return poses


def _ports(graph, members, count):
    boundaries = []
    internal = []
    for index, (a, b, kind) in enumerate(graph["bonds"]):
        if a in members and b in members:
            internal.append([a, b, kind])
        elif (a in members) != (b in members):
            boundaries.append((a if a in members else b, b if a in members else a, kind, index))
    if len(boundaries) != 2:
        raise ValueError("repeat_requires_two_attachment_bonds")
    allowed = {1} if any(kind == 13 for _, _, kind in graph["bonds"]) else {1, 8}
    for _, outside_atom, kind, index in boundaries:
        if kind in allowed:
            continue
        # A wedge starting outside the unit belongs to that external center.
        # Expansion preserves its directed outer bond and only joins copies
        # with plain singles. Zero copies would discard the wedged bond.
        if count > 1 and kind in (5, 6) and graph["bonds"][index][0] == outside_atom:
            continue
        raise ValueError("repeat_attachment_bond_not_unambiguous_single")
    if _component(min(members), internal, set()) != members:
        raise ValueError("repeat_unit_is_disconnected")
    # Choose the direction that preserves all existing local stereo vectors.
    boundaries.sort(key=lambda port: (port[1], port[0]))
    for entry, exit in (boundaries, boundaries[::-1]):
        head, before, _, _ = entry
        tail, after, _, _ = exit
        outside = _component(after, graph["bonds"], members)
        cyclic = before in outside
        p = graph["coords"]
        incoming = (p[head][0] - p[before][0], p[head][1] - p[before][1])
        outgoing = (p[after][0] - p[tail][0], p[after][1] - p[tail][1])
        poses = _poses(graph, head, tail, before, after, count)
        if cyclic:
            if count == 0:
                direction = [p[after][axis] - p[before][axis] for axis in (0, 1)]
                if _sensitive(before, graph["bonds"]) and not _parallel(direction, incoming):
                    continue
                if _sensitive(after, graph["bonds"]) and not _parallel(
                    [-v for v in direction], [-v for v in outgoing]
                ):
                    continue
            else:
                last_tail = _point(p[tail], poses[-1])
                direction = [p[after][axis] - last_tail[axis] for axis in (0, 1)]
                if _sensitive(tail, graph["bonds"]) and not _parallel(
                    direction, _rotate(outgoing, poses[-1])
                ):
                    continue
                if _sensitive(after, graph["bonds"]) and not _parallel(
                    [-v for v in direction], [-v for v in outgoing]
                ):
                    continue
        return entry, exit, internal, outside, cyclic, poses
    raise ValueError("repeat_attachment_stereochemistry_ambiguous")


def expand_numeric_repeats(graph, *, port_orders=None):
    if not graph.get("brackets"):
        return graph, []
    result = copy.deepcopy(graph)
    groups = [
        {
            "atoms": set(br["atoms"]),
            "source_atoms": list(br["atoms"]),
            "count": _count(br["repeat"]),
        }
        for br in result.pop("brackets")
    ]
    for i, first in enumerate(groups):
        for second in groups[i + 1 :]:
            a, b = first["atoms"], second["atoms"]
            if a & b and not (a < b or b < a):
                raise ValueError("overlapping_repeat_brackets")
    if port_orders and any(group["count"] != 1 for group in groups):
        raise ValueError("explicit_ports_with_repeat_expansion_require_remapping")
    records = []
    while groups:
        group = min(groups, key=lambda item: len(item["atoms"]))
        groups.remove(group)
        members, count = group["atoms"], group["count"]
        if len(result["symbols"]) + (count - 1) * len(members) > MAX_ATOMS:
            raise ValueError("repeat_expansion_atom_limit")
        records.append(
            {
                "atoms": group["source_atoms"],
                "count": count,
                "unit_atom_count": len(members),
                "expanded_atom_count": count * len(members),
            }
        )
        if count == 1 or not members:
            continue
        entry, exit, internal, outside, cyclic, poses = _ports(result, members, count)
        head, before, _, _ = entry
        tail, after, _, exit_index = exit
        if not cyclic:
            for atom in outside:
                result["coords"][atom] = _point(result["coords"][atom], poses[-1])
        if count == 0:
            if before == after or any({a, b} == {before, after} for a, b, _ in result["bonds"]):
                raise ValueError("zero_repeat_would_create_duplicate_or_self_bond")
            bonds = [bond for bond in result["bonds"] if not members.intersection(bond[:2])]
            bonds.append([before, after, 1])
            kept = [i for i in range(len(result["symbols"])) if i not in members]
            mapping = {old: new for new, old in enumerate(kept)}
            result["symbols"] = [result["symbols"][i] for i in kept]
            result["coords"] = [result["coords"][i] for i in kept]
            result["bonds"] = [[mapping[a], mapping[b], kind] for a, b, kind in bonds]
            for remaining in groups:
                remaining["atoms"] = {mapping[i] for i in remaining["atoms"] if i in mapping}
            continue
        previous = {atom: atom for atom in members}
        added = set()
        for number in range(1, count):
            mapping = {}
            for atom in sorted(members):
                index = len(result["symbols"])
                mapping[atom] = index
                result["symbols"].append(result["symbols"][atom])
                result["coords"].append(_point(result["coords"][atom], poses[number]))
                added.add(index)
            result["bonds"].extend([[mapping[a], mapping[b], kind] for a, b, kind in internal])
            result["bonds"].append([previous[tail], mapping[head], 1])
            previous = mapping
        a, b, kind = result["bonds"][exit_index]
        result["bonds"][exit_index] = [
            previous[a] if a in members else a,
            previous[b] if b in members else b,
            kind,
        ]
        for remaining in groups:
            if members <= remaining["atoms"]:
                remaining["atoms"].update(added)
    return result, records
