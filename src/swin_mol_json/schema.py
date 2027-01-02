"""Mol-JSON public graph, optional repeats and one-decimal coordinates."""

import math
import re
from .registry import ACTIVE_BONDS, BONDS

ELEMENTS = tuple(
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split()
)
LABEL_CLASS = len(ELEMENTS)
MARKERS = tuple(
    "[" + s + "]"
    for s in (
        "Red",
        "Orange",
        "Pink",
        "Yellow",
        "Green",
        "Blue",
        "Purple",
        "Grey",
        "Black",
        "*",
        "?",
    )
)
BACKGROUND_CLASS = LABEL_CLASS + 1 + len(MARKERS)
NODE_CLASSES = BACKGROUND_CLASS + 1
SCHEMA_VERSION = "mol-json-v1"


COMPONENT = re.compile(r"[1-9][0-9]*\[[^\s\[\]]+\]")


def decode_label(text):
    return text if COMPONENT.fullmatch(text) else "[" + text + "]"


def validate(graph, active=None, max_nodes=256, allow_empty=False):
    active = tuple(BONDS) if active is None else active
    if (
        not isinstance(graph, dict)
        or not {"symbols", "coords", "bonds"} <= set(graph)
        or set(graph) - {"symbols", "coords", "bonds", "brackets"}
    ):
        raise ValueError("Expected symbols, coords, bonds, and optional brackets")
    symbols, coords, bonds = (graph[k] for k in ("symbols", "coords", "bonds"))
    if not all(isinstance(v, list) for v in (symbols, coords, bonds)):
        raise ValueError("Graph fields must be lists")
    if not (0 if allow_empty else 1) <= len(symbols) <= max_nodes or len(coords) != len(symbols):
        raise ValueError("Invalid node count or coordinate length")
    for s, xy in zip(symbols, coords):
        if (
            not isinstance(s, str)
            or not s
            or (
                s not in ELEMENTS
                and not COMPONENT.fullmatch(s)
                and not (s.startswith("[") and s.endswith("]") and len(s) > 2)
            )
        ):
            raise ValueError("Invalid node symbol")
        if (
            not isinstance(xy, list)
            or len(xy) != 2
            or any(
                type(v) not in (int, float)
                or not math.isfinite(v)
                or not 0 <= v <= 1000
                or abs(v * 10 - round(v * 10)) > 1e-6
                for v in xy
            )
        ):
            raise ValueError("Coordinates must be pairs in 0..1000 with at most one decimal place")
    seen = set()
    for b in bonds:
        if not isinstance(b, list) or len(b) != 3 or any(type(v) is not int for v in b):
            raise ValueError("Invalid bond record")
        a, c, t = b
        if not (0 <= a < len(symbols) and 0 <= c < len(symbols)) or a == c or t not in active:
            raise ValueError("Invalid bond endpoint/type")
        edge = tuple(sorted((a, c)))
        if edge in seen:
            raise ValueError("Duplicate bond")
        seen.add(edge)
    for bracket in graph.get("brackets", []):
        if (
            not isinstance(bracket, dict)
            or set(bracket) != {"atoms", "repeat"}
            or not isinstance(bracket["repeat"], str)
            or not bracket["repeat"]
        ):
            raise ValueError("Invalid repeat bracket")
        atoms = bracket["atoms"]
        if (
            not isinstance(atoms, list)
            or not atoms
            or any(type(i) is not int or not 0 <= i < len(symbols) for i in atoms)
            or len(set(atoms)) != len(atoms)
        ):
            raise ValueError("Invalid repeat members")
    components = {i for i, symbol in enumerate(symbols) if COMPONENT.fullmatch(symbol)}
    if components and (
        any(a in components or b in components for a, b, _ in bonds)
        or any(components.intersection(br["atoms"]) for br in graph.get("brackets", []))
    ):
        raise ValueError("Coefficient requires a detached component")
    return graph


def canonicalize(graph, active=None, max_nodes=256):
    """Quantize to one decimal BEFORE deciding traversal order; preserve directions."""
    xy = []
    for point in graph["coords"]:
        if len(point) != 2 or any(not math.isfinite(float(v)) or not 0 <= v <= 1000 for v in point):
            raise ValueError("Invalid unquantized coordinates")
        xy.append([round(float(v), 1) for v in point])
    g = {
        "symbols": list(graph["symbols"]),
        "coords": xy,
        "bonds": [list(b) for b in graph["bonds"]],
    }
    if graph.get("brackets"):
        g["brackets"] = graph["brackets"]
    validate(g, active, max_nodes)
    neighbors = [[] for _ in xy]
    for a, b, _ in g["bonds"]:
        neighbors[a].append(b)
        neighbors[b].append(a)
    key = lambda i: (*xy[i], g["symbols"][i], i)
    order = []
    seen = set()
    # Iterative DFS also supports future salts/disconnected components.
    for root in sorted(range(len(xy)), key=key):
        if root in seen:
            continue
        stack = [root]
        while stack:
            i = stack.pop()
            if i in seen:
                continue
            seen.add(i)
            order.append(i)
            stack.extend(reversed(sorted((j for j in neighbors[i] if j not in seen), key=key)))
    inverse = {old: new for new, old in enumerate(order)}
    edges = []
    for a, b, t in g["bonds"]:
        a, b = inverse[a], inverse[b]
        if BONDS[t].direction == "undirected":
            a, b = sorted((a, b))
        edges.append([a, b, t])
    result = {
        "symbols": [g["symbols"][i] for i in order],
        "coords": [xy[i] for i in order],
        "bonds": sorted(edges),
    }
    if g.get("brackets"):
        result["brackets"] = [
            {"atoms": sorted(inverse[i] for i in b["atoms"]), "repeat": b["repeat"]}
            for b in g["brackets"]
        ]
    return result


def generic_ring_atom(symbol):
    """Return (Ar/Het, atomic symbol) for a tagged ring vertex, or None.

    The complete bracketed label remains the learned/literal node identity.
    This view is only for drawing and geometric prediction cleanup.
    """
    if not isinstance(symbol, str):
        return None
    match = re.fullmatch(r"\[(Ar|Het)-((?:\d+)?([A-Z][a-z]?)(?:•{0,2})(?:\d*[+-])?)\]", symbol)
    if match is None or match[3] not in ELEMENTS:
        return None
    atom = match[2]
    return match[1], atom if atom in ELEMENTS else "[" + atom + "]"


def label_text(symbol):
    return symbol[1:-1] if symbol.startswith("[") and symbol.endswith("]") else symbol


def node_class(symbol):
    return (
        ELEMENTS.index(symbol)
        if symbol in ELEMENTS
        else LABEL_CLASS + 1 + MARKERS.index(symbol)
        if symbol in MARKERS
        else LABEL_CLASS
    )


def to_wild(graph, width=512, height=512, active=ACTIVE_BONDS):
    validate(graph, active)
    out = {
        k: []
        for k in (
            "symbols",
            "charges",
            "radicals",
            "valences",
            "isotopes",
            "attach_points",
            "coords",
            "bonds",
            "brackets",
        )
    }
    for s, (x, y) in zip(graph["symbols"], graph["coords"]):
        charge = None
        isotope = None
        radical = None
        m = re.fullmatch(r"\[(\d+)?([A-Z][a-z]?)(•{0,2})(?:(\d*)([+-]))?\]", s)
        if m and m[2] in ELEMENTS and (m[1] or m[3] or m[5]):
            isotope = int(m[1]) if m[1] else None
            radical = len(m[3]) or None
            charge = int(m[4] or 1) * (1 if m[5] == "+" else -1) if m[5] else None
            s = m[2]
        out["symbols"].append(s)
        out["charges"].append(charge)
        out["radicals"].append(radical)
        out["isotopes"].append(isotope)
        out["valences"].append(None)
        out["attach_points"].append(None)
        out["coords"].append([x * width / 1000, y * height / 1000])
    for a, b, t in graph["bonds"]:
        if BONDS[t].wild_id is None:
            raise ValueError("No lossless Wild mapping")
        out["bonds"].append([a, b, BONDS[t].wild_id])
    return out
