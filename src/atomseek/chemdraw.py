"""Mol-JSON to native, editable ChemDraw objects without recomputing source layout."""

from __future__ import annotations
import math
import re
import statistics
import xml.etree.ElementTree as ET
from rdkit import Chem
from swin_mol_json.schema import ELEMENTS, validate
from .mol_json_smiles.compat import all_aliases, allows_external_bonds, STANDALONE

COLORS = {
    "Red": "#e32124",
    "Orange": "#f28b16",
    "Pink": "#e87ab0",
    "Yellow": "#e8cd12",
    "Green": "#149329",
    "Blue": "#1648d8",
    "Purple": "#8c37b3",
    "Grey": "#828282",
    "Black": "#181818",
}
BOND_STYLE = {
    1: {},
    2: {"Order": "2"},
    3: {"Order": "3"},
    4: {"Order": "1.5"},
    5: {"Display": "WedgeBegin"},
    6: {"Display": "WedgedHashBegin"},
    7: {"Order": "any", "Display": "Dash", "ShowBondQuery": "no"},
    8: {"Display": "Bold"},
    10: {"Display": "Wavy"},
    11: {"Order": "2", "Display": "Wavy"},
    12: {"Order": "dative"},
    13: {"Display": "Hash"},
}
REVERSED = {
    "HOOC",
    "HO2C",
    "F3C",
    "Cl3C",
    "Br3C",
    "H3C",
    "H3CO",
    "CH3O",
    "MeO",
    "EtO",
    "MeS",
    "MeOOC",
    "MeO2C",
    "EtO2C",
    "O2N",
    "OHC",
    "iPrO",
    "i-PrO",
    "Me2N",
    "H2N",
}
ATOM = re.compile(r"^(\d*)([A-Z][a-z]?)(H(\d*))?(•{0,2})(\d*[+-])?$")


def to_cdxml(graph: dict, image_size=(1000, 1000)) -> str:
    """Retain the graph, source coordinates, directed bond ends and literal labels.

    Styles absent from Mol-JSON (source fonts, individual bond colors and exact
    bracket geometry) cannot be recovered. No SMILES layout or chemical cleanup.
    """
    validate(graph, max_nodes=2000)
    if any(len(s) > 128 for s in graph["symbols"]):
        raise ValueError("Atom label is too long")
    if any(len(b["repeat"]) > 64 for b in graph.get("brackets", [])):
        raise ValueError("Repeat label is too long")
    if len(graph["bonds"]) > 20000:
        raise ValueError("Too many bonds for clipboard export")
    if len(image_size) != 2 or any(
        type(v) not in (int, float) or not math.isfinite(v) or v <= 0 or v > 100000
        for v in image_size
    ):
        raise ValueError("Invalid source image dimensions")
    coords = [[x * image_size[0] / 1000, y * image_size[1] / 1000] for x, y in graph["coords"]]
    lengths = [math.dist(coords[a], coords[b]) for a, b, k in graph["bonds"] if k != 9]
    if any(length <= 1e-6 for length in lengths):
        raise ValueError("Connected atoms have coincident coordinates")
    scale = 24 / (statistics.median(lengths) if lengths else 60)
    left, top = min(p[0] for p in coords), min(p[1] for p in coords)
    coords = [[20 + (x - left) * scale, 20 + (y - top) * scale] for x, y in coords]
    root = ET.Element(
        "CDXML",
        {
            "CreationProgram": "AtomSeek",
            "BondLength": "24",
            "LineWidth": ".672",
            "BoldWidth": "3.2",
            "HashSpacing": "2.5",
            "LabelFont": "3",
            "LabelSize": "9.36",
            "CaptionFont": "3",
            "CaptionSize": "9.36",
            "ShowBondQuery": "no",
            "LabelFace": "0",
            "color": "2",
        },
    )
    fonts = ET.SubElement(root, "fonttable")
    ET.SubElement(fonts, "font", {"id": "3", "charset": "utf-8", "name": "Arial"})
    table = ET.SubElement(root, "colortable")
    colors = list(dict.fromkeys(["#000000", "#ffffff", *COLORS.values()]))
    color_ids = {color: str(index + 2) for index, color in enumerate(colors)}
    for color in colors:
        ET.SubElement(
            table,
            "color",
            {
                key: str(int(color[1 + i * 2 : 3 + i * 2], 16) / 255)
                for i, key in enumerate(("r", "g", "b"))
            },
        )
    page = ET.SubElement(
        root,
        "page",
        {
            "id": "1",
            "BoundingBox": f"0 0 {max(p[0] for p in coords) + 60:.4f} {max(p[1] for p in coords) + 60:.4f}",
        },
    )
    fragment = ET.SubElement(page, "fragment", {"id": "2"})
    next_id = 1000000

    def uid():
        nonlocal next_id
        next_id += 1
        return str(next_id)

    def point(p):
        return f"{p[0]:.6f} {p[1]:.6f}"

    def text(parent, label, color="2", generic=False):
        t = ET.SubElement(
            parent, "t", {"LabelJustification": "Right" if label in REVERSED else "Left"}
        )
        for part in re.findall(r"\d+|\D+", label):
            face = (
                ("64" if generic else "32")
                if part.isdigit() and not re.match(r"^\d+-", label)
                else "0"
            )
            ET.SubElement(
                t, "s", {"font": "3", "size": "9.36", "face": face, "color": color}
            ).text = part
        return t

    def graphic(kind, bounds, **attributes):
        return ET.SubElement(
            page,
            "graphic",
            {
                "id": uid(),
                "GraphicType": kind,
                "color": "2",
                "BoundingBox": " ".join(f"{v:.6f}" for v in bounds),
                **attributes,
            },
        )

    def circle(center, radius, **attributes):
        x, y = center
        return graphic(
            "Oval",
            [x + radius, y + radius, x - radius, y - radius],
            Center3D=f"{x:.6f} {y:.6f} 0",
            MajorAxisEnd3D=f"{x + radius:.6f} {y:.6f} 0",
            MinorAxisEnd3D=f"{x:.6f} {y + radius:.6f} 0",
            **attributes,
        )

    incident = {i: [] for i in range(len(coords))}
    for j, (a, b, k) in enumerate(graph["bonds"]):
        if k != 9:
            incident[a].append((j, b, k))
            incident[b].append((j, a, k))
    # ChemDraw drops alternative-position metadata if its candidates are not
    # part of one connected structure; refuse that conversion rather than silently
    # turning an uncertain attachment into a definite carbon connection.
    import networkx as nx

    topology = nx.Graph()
    topology.add_edges_from((a, b) for a, b, k in graph["bonds"] if k != 9)
    candidates_by_source = {}
    for a, b, k in graph["bonds"]:
        if k == 9:
            candidates_by_source.setdefault(a, []).append(b)
    for candidates in candidates_by_source.values():
        connected = (
            nx.node_connected_component(topology, candidates[0])
            if candidates[0] in topology
            else {candidates[0]}
        )
        if not set(candidates) <= connected:
            raise ValueError(
                "Unlocalized attachment candidates must belong to one connected structure"
            )
    aromatic_graph = nx.Graph()
    aromatic_graph.add_edges_from((a, b) for a, b, k in graph["bonds"] if k == 4)
    if any(True for _ in nx.bridges(aromatic_graph)):
        raise ValueError("An aromatic bond outside a complete ring cannot be copied faithfully")
    aromatic_orders = {}
    for members in nx.connected_components(aromatic_graph):
        rw = Chem.RWMol()
        mapping = {}
        for index in sorted(members):
            body = graph["symbols"][index].strip("[]")
            match = ATOM.fullmatch(body)
            if not match or match[2] not in ELEMENTS:
                raise ValueError("An aromatic atom cannot be represented unambiguously in ChemDraw")
            atom = Chem.Atom(match[2])
            atom.SetIsAromatic(True)
            if match[1]:
                atom.SetIsotope(int(match[1]))
            if match[3]:
                atom.SetNumExplicitHs(int(match[4] or "1"))
            if match[6]:
                atom.SetFormalCharge(int(match[6][:-1] or "1") * (1 if match[6][-1] == "+" else -1))
            mapping[index] = rw.AddAtom(atom)
        for j, (a, b, k) in enumerate(graph["bonds"]):
            if k == 4 and a in members:
                rw.AddBond(mapping[a], mapping[b], Chem.BondType.AROMATIC)
            elif k != 9 and ((a in members) != (b in members)):
                inside = a if a in members else b
                if k == 12:
                    continue
                ghost = rw.AddAtom(Chem.Atom(0))
                rw.AddBond(
                    mapping[inside],
                    ghost,
                    {
                        2: Chem.BondType.DOUBLE,
                        3: Chem.BondType.TRIPLE,
                        11: Chem.BondType.DOUBLE,
                    }.get(k, Chem.BondType.SINGLE),
                )
        molecule = rw.GetMol()
        try:
            from rdkit import rdBase

            with rdBase.BlockLogs():
                Chem.SanitizeMol(molecule)
                Chem.Kekulize(molecule, clearAromaticFlags=True)
        except (ValueError, RuntimeError) as exc:
            raise ValueError(
                "The aromatic ring cannot be converted without changing its chemistry"
            ) from exc
        for j, (a, b, k) in enumerate(graph["bonds"]):
            if k == 4 and a in members:
                aromatic_orders[j] = str(
                    int(molecule.GetBondBetweenAtoms(mapping[a], mapping[b]).GetBondTypeAsDouble())
                )

    def atomic_hydrogens(index, match):
        if match[3]:
            return int(match[4] or "1")
        # Any-order / variable attachments and radicals do not determine a
        # unique valence. Preserve those without inventing hydrogen atoms.
        if match[5] or any(k in (7, 9) and index in (a, b) for a, b, k in graph["bonds"]):
            return 0
        atom = Chem.Atom(match[2])
        if match[6]:
            atom.SetFormalCharge(int(match[6][:-1] or "1") * (1 if match[6][-1] == "+" else -1))
        rw = Chem.RWMol()
        rw.AddAtom(atom)
        for edge, other, kind in incident[index]:
            ghost = rw.AddAtom(Chem.Atom(0))
            if kind == 12:
                begin, end = (0, ghost) if graph["bonds"][edge][0] == index else (ghost, 0)
                rw.AddBond(begin, end, Chem.BondType.DATIVE)
            else:
                order = (
                    int(aromatic_orders[edge]) if kind == 4 else {2: 2, 3: 3, 11: 2}.get(kind, 1)
                )
                rw.AddBond(
                    0,
                    ghost,
                    {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}[
                        order
                    ],
                )
        try:
            from rdkit import rdBase

            with rdBase.BlockLogs():
                molecule = rw.GetMol()
                molecule.UpdatePropertyCache(strict=True)
                return molecule.GetAtomWithIdx(0).GetNumImplicitHs()
        except (ValueError, RuntimeError):
            return 0

    aliases = all_aliases()

    def nickname(node, label):
        node.set("NodeType", "GenericNickname")
        node.set("GenericNickname", label)
        node.set("LabelDisplay", "Right" if label in REVERSED else "Left")
        text(node, label, generic=bool(re.fullmatch(r"(R|Ar|X|Y|Z)\d*", label)))

    for i, (symbol, p) in enumerate(zip(graph["symbols"], coords)):
        attrs = {"id": str(100 + i), "p": point(p)}
        body = symbol[1:-1] if symbol.startswith("[") else symbol
        node = ET.SubElement(fragment, "n", attrs)
        if body in COLORS and symbol.startswith("["):
            node.set("NodeType", "GenericNickname")
            node.set("GenericNickname", "R")
            node.set("LabelDisplay", "Hide")
            text(node, "R")
            r = 24 * 0.27
            circle(p, r, OvalType="Circle Filled", color=color_ids[COLORS[body]])
            continue
        if body == "*":
            node.set("NodeType", "Unspecified")
            node.set("LabelDisplay", "Hide")
            neighbors = incident[i]
            if neighbors:
                q = coords[neighbors[0][1]]
                dx, dy = q[0] - p[0], q[1] - p[1]
                length = math.hypot(dx, dy)
                nx, ny = -dy / length * 6, dx / length * 6
                graphic("Line", [p[0] - nx, p[1] - ny, p[0] + nx, p[1] + ny], LineType="Wavy")
            continue
        match = ATOM.fullmatch(body)
        if body in ("D", "T"):
            match = None
            node.set("Element", "1")
            node.set("Isotope", "2" if body == "D" else "3")
            text(node, body)
            continue
        if match and match[2] in ELEMENTS and not (symbol.startswith("[") and body in aliases):
            element = match[2]
            node.set("Element", str(Chem.GetPeriodicTable().GetAtomicNumber(element)))
            if match[1]:
                node.set("Isotope", match[1])
            hydrogen_count = (
                atomic_hydrogens(i, match)
                if element != "C"
                else (int(match[4] or "1") if match[3] else None)
            )
            if hydrogen_count is not None:
                node.set("NumHydrogens", str(hydrogen_count))
            if match[3]:
                node.set("LabelDisplay", "Right" if body in REVERSED else "Left")
            if match[5]:
                node.set("Radical", "Doublet" if len(match[5]) == 1 else "Triplet")
            if match[6]:
                node.set(
                    "Charge", str(int(match[6][:-1] or "1") * (1 if match[6][-1] == "+" else -1))
                )
            color = "2"
            node.set("color", color)
            if element != "C" or symbol.startswith("["):
                # Explicit text overrides ChemDraw's inferred H/charge label, so
                # its visible content must agree with the native atom properties.
                hydrogen_label = match[3] or (
                    ("H" + (str(hydrogen_count) if hydrogen_count > 1 else ""))
                    if hydrogen_count
                    else ""
                )
                label = text(node, element + hydrogen_label, color)
                if match[6]:
                    ET.SubElement(
                        label, "s", {"font": "3", "size": "9.36", "face": "64", "color": color}
                    ).text = match[6]
            continue
        if body not in aliases:
            nickname(node, body)
            continue
        orders = [
            k if k in (1, 2, 3) else (2 if k == 11 else (1 if k in (5, 6, 8, 10, 13) else 0))
            for _, _, k in incident[i]
        ]
        if not allows_external_bonds(body, orders):
            nickname(node, body)
            continue
        molecule, anchor = (
            (STANDALONE[body], 0) if not orders and body in STANDALONE else aliases[body]
        )
        molecule = Chem.Mol(molecule)
        # Removing the alias attachment dummy leaves a stale implicit-valence cache.
        molecule.UpdatePropertyCache(strict=False)
        Chem.Kekulize(molecule, clearAromaticFlags=True)
        # Exact alias structures are embedded behind their visible label. Each
        # outer bond receives its own port; unknown formulas stay named queries.
        node.set("NodeType", "Fragment")
        node.set("LabelDisplay", "Right" if body in REVERSED else "Left")
        inner = ET.SubElement(node, "fragment", {"id": uid()})
        ids = {atom.GetIdx(): uid() for atom in molecule.GetAtoms()}
        conf = molecule.GetConformer() if molecule.GetNumConformers() else None
        origin = conf.GetAtomPosition(anchor) if conf else None
        for atom in molecule.GetAtoms():
            q = conf.GetAtomPosition(atom.GetIdx()) if conf else None
            loc = [p[0] + (q.x - origin.x) * 12, p[1] - (q.y - origin.y) * 12] if q else p
            a = {"id": ids[atom.GetIdx()], "p": point(loc), "Element": str(atom.GetAtomicNum())}
            if atom.GetFormalCharge():
                a["Charge"] = str(atom.GetFormalCharge())
            if atom.GetIsotope():
                a["Isotope"] = str(atom.GetIsotope())
            ET.SubElement(inner, "n", a)
        for bond in molecule.GetBonds():
            ET.SubElement(
                inner,
                "b",
                {
                    "id": uid(),
                    "B": ids[bond.GetBeginAtomIdx()],
                    "E": ids[bond.GetEndAtomIdx()],
                    "Order": "1.5"
                    if bond.GetIsAromatic()
                    else str(int(bond.GetBondTypeAsDouble())),
                },
            )
        ports = []
        for j, other, k in incident[i]:
            port = uid()
            ports.append(port)
            ET.SubElement(
                inner,
                "n",
                {"id": port, "p": point(coords[other]), "NodeType": "ExternalConnectionPoint"},
            )
            ET.SubElement(
                inner,
                "b",
                {
                    "id": uid(),
                    "B": port,
                    "E": ids[anchor],
                    "Order": str(k if k in (1, 2, 3) else 1),
                },
            )
        if ports:
            inner.set("ConnectionOrder", " ".join(ports))
            node.set("BondOrdering", " ".join(str(10000 + j) for j, _, _ in incident[i]))
        text(node, body)
    queries = {}
    for j, (a, b, k) in enumerate(graph["bonds"]):
        if k == 9:
            queries.setdefault(a, []).append(b)
            continue
        bond = ET.SubElement(
            fragment,
            "b",
            {
                "id": str(10000 + j),
                "B": str(100 + a),
                "E": str(100 + b),
                "Order": "1",
                **BOND_STYLE[k],
            },
        )
        if k == 4:
            # Native aromatic import is version-dependent. Keep an explicit
            # Kekule chemical graph and editable circular-depiction graphics.
            bond.set("Order", aromatic_orders[j])
            bond.set("Visible", "no")
            graphic("Line", [*coords[a], *coords[b]], LineType="Solid")
        if k == 7:
            # ChemDraw renders an any-order bond as a solid line plus 'Any'.
            # Retain its query semantics invisibly and show an editable dashed line.
            bond.set("Visible", "no")
            graphic("Line", [*coords[a], *coords[b]], LineType="Dashed")
    for source, candidates in queries.items():
        center = [sum(coords[i][axis] for i in candidates) / len(candidates) for axis in (0, 1)]
        helper = uid()
        ET.SubElement(
            fragment,
            "n",
            {
                "id": helper,
                "p": point(center),
                "NodeType": "VariableAttachment",
                "Attachments": " ".join(str(100 + i) for i in candidates),
            },
        )
        ET.SubElement(
            fragment, "b", {"id": uid(), "B": helper, "E": str(100 + source), "Order": "1"}
        )
    # Editable native circles retain the aromatic depiction.
    import networkx as nx

    aromatic = nx.Graph()
    aromatic.add_edges_from((a, b) for a, b, k in graph["bonds"] if k == 4)
    for cycle in nx.minimum_cycle_basis(aromatic):
        center = [sum(coords[i][axis] for i in cycle) / len(cycle) for axis in (0, 1)]
        radius = min(math.dist(center, coords[i]) for i in cycle) * 0.61
        # A ChemDraw oval inside a ring changes native bond orders on import.
        # An open Bezier with coincident ends avoids that automatic reinterpretation.
        points = []
        kappa = 0.5522847498307936
        for angle in (0, math.pi / 2, math.pi, 3 * math.pi / 2, 2 * math.pi):
            x = center[0] + radius * math.cos(angle)
            y = center[1] + radius * math.sin(angle)
            dx = -radius * kappa * math.sin(angle)
            dy = radius * kappa * math.cos(angle)
            points.extend([[x - dx, y - dy], [x, y], [x + dx, y + dy]])
        ET.SubElement(
            page,
            "curve",
            {
                "id": uid(),
                "color": "2",
                "CurveType": "0",
                "Closed": "no",
                "CurvePoints": " ".join(point(p) for p in points),
            },
        )
    for bracket in graph.get("brackets", []):
        members = set(bracket["atoms"])
        positions = [coords[i] for i in members]
        boundary = [
            (j, a if a in members else b)
            for j, (a, b, k) in enumerate(graph["bonds"])
            if k != 9 and ((a in members) != (b in members))
        ]
        x1 = min(p[0] for p in positions) - 6
        x2 = max(p[0] for p in positions) + 6
        y1 = min(p[1] for p in positions) - 9
        y2 = max(p[1] for p in positions) + 9
        brackets = [
            graphic("Bracket", [x1, y2, x1, y1], BracketType="Round"),
            graphic("Bracket", [x2, y1, x2, y2], BracketType="Round"),
        ]
        repeat = bracket["repeat"]
        numeric = bool(re.fullmatch(r"[0-9]+", repeat))
        usage = "MultipleGroup" if numeric else "SRU"
        brackets[-1].set("BracketUsage", usage)
        tag = ET.SubElement(
            brackets[-1], "objecttag", {"TagType": "Unknown", "Name": "bracketusage"}
        )
        t = text(tag, repeat)
        for run in t:
            run.set("face", "0")
        group = ET.SubElement(
            page,
            "bracketedgroup",
            {
                "id": uid(),
                "BracketedObjectIDs": " ".join(str(100 + i) for i in sorted(members)),
                "BracketUsage": usage,
                ("RepeatCount" if numeric else "SRULabel"): repeat,
            },
        )
        boundary.sort(key=lambda edge: coords[edge[1]][0])
        for bracket_graphic, (edge, inside) in zip(brackets, boundary):
            attach = ET.SubElement(
                group, "bracketattachment", {"id": uid(), "GraphicID": bracket_graphic.get("id")}
            )
            ET.SubElement(
                attach,
                "crossingbond",
                {"id": uid(), "BondID": str(10000 + edge), "InnerAtomID": str(100 + inside)},
            )
    for bond in root.iter("b"):
        bond.set("color", "2")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode")
