"""ID-invariant exact graphs, all-node localization, and per-bond diagnostics."""

import collections
import numpy as np
import networkx as nx
from scipy.optimize import linear_sum_assignment
from .schema import validate, label_text
from .registry import BONDS


def network(graph, simplified=False):
    g = nx.DiGraph()
    # Local charge simplification must not require a Wild mapping for bond 9.
    if simplified:
        from .schema import ELEMENTS
        import re

        symbols = []
        for symbol in graph["symbols"]:
            match = re.fullmatch(r"\[(\d+)?([A-Z][a-z]?)(•{0,2})(?:(\d*)([+-]))?\]", symbol)
            symbols.append(
                match[2]
                if match and match[2] in ELEMENTS and (match[1] or match[3] or match[5])
                else symbol
            )
    else:
        symbols = graph["symbols"]
    for i, s in enumerate(symbols):
        g.add_node(i, symbol=s)
    for a, b, t in graph["bonds"]:
        if simplified:
            t = 1 if t in (5, 6) else t
        g.add_edge(a, b, type=t)
        if BONDS[t].direction == "undirected":
            g.add_edge(b, a, type=t)
    for index, bracket in enumerate(graph.get("brackets", [])):
        node = ("repeat", index)
        g.add_node(node, symbol=("repeat", bracket["repeat"]))
        for atom in bracket["atoms"]:
            g.add_edge(node, atom, type="repeat_member")
            g.add_edge(atom, node, type="repeat_member")
    return g


def exact_graph(a, b, simplified=False):
    validate(a)
    validate(b)
    if len(a["symbols"]) != len(b["symbols"]) or len(a["bonds"]) != len(b["bonds"]):
        return False
    if not simplified and collections.Counter(a["symbols"]) != collections.Counter(b["symbols"]):
        return False
    return nx.is_isomorphic(
        network(a, simplified),
        network(b, simplified),
        node_match=lambda x, y: x["symbol"] == y["symbol"],
        edge_match=lambda x, y: x["type"] == y["type"],
    )


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def compare(gt, pred, width=512, height=512):
    valid = False
    error = None
    if pred is not None:
        try:
            validate(pred)
            valid = True
        except (ValueError, TypeError, KeyError) as exc:
            error = str(exc)
    n = len(gt["symbols"])
    m = len(pred["symbols"]) if valid else 0
    result = {
        "structure_valid": valid,
        "full_graph_correct": exact_graph(gt, pred) if valid else False,
        "simplified_graph_correct": exact_graph(gt, pred, True) if valid else False,
        "atom_count_correct": valid and n == m,
        "gt_nodes": n,
        "pred_nodes": m,
        "matched_nodes": 0,
        "correct_label_nodes": 0,
        "coordinate_errors_px": [],
        "label_char_errors": 0,
        "label_char_total": 0,
        "label_correct": 0,
        "label_total": 0,
        "bond_counts": {},
        "wedge_direction_correct": 0,
        "wedge_direction_matched": 0,
        "gt_wedges": 0,
        "error": error,
        "repeat_tp": 0,
        "repeat_fp": 0,
        "repeat_fn": len(gt.get("brackets", [])),
    }
    lookup = {}
    matched_dist = {}
    if n and m:
        scale = np.array([width, height]) / 1000
        a = np.asarray(gt["coords"]) * scale
        b = np.asarray(pred["coords"]) * scale
        cost = np.linalg.norm(a[:, None] - b[None, :], axis=-1)
        left, right = linear_sum_assignment(cost)
        result["coordinate_errors_px"] = [float(cost[i, j]) for i, j in zip(left, right)]
        for i, j in zip(left, right):
            if cost[i, j] <= 8:
                lookup[int(j)] = int(i)
                matched_dist[int(i)] = int(j)
        result["matched_nodes"] = len(lookup)
        result["correct_label_nodes"] = sum(
            pred["symbols"][j] == gt["symbols"][i] for j, i in lookup.items()
        )
    for i, s in enumerate(gt["symbols"]):
        if s == "C":
            continue
        text = label_text(s)
        guess = label_text(pred["symbols"][matched_dist[i]]) if i in matched_dist else ""
        result["label_total"] += 1
        result["label_correct"] += text == guess
        result["label_char_total"] += len(text)
        result["label_char_errors"] += edit_distance(text, guess)
    gold = {tuple(sorted((a, b))): (a, b, t) for a, b, t in gt["bonds"]}
    hits = set()
    counts = {t: {"tp": 0, "fp": 0, "fn": 0, "support": 0} for t in BONDS}
    for a, b, t in gt["bonds"]:
        counts[t]["support"] += 1
        if t in (5, 6):
            result["gt_wedges"] += 1
    if valid:
        for a, b, t in pred["bonds"]:
            key = tuple(sorted((lookup[a], lookup[b]))) if a in lookup and b in lookup else None
            target = gold.get(key)
            directed_ok = target is not None and (
                BONDS[t].direction == "undirected" or (lookup[a], lookup[b]) == target[:2]
            )
            if target is not None and target[2] == t and (t in (5, 6) or directed_ok):
                counts[t]["tp"] += 1
                hits.add(key)
                if t in (5, 6):
                    result["wedge_direction_matched"] += 1
                    result["wedge_direction_correct"] += (lookup[a], lookup[b]) == target[:2]
            else:
                counts[t]["fp"] += 1
    for key, (_, _, t) in gold.items():
        if key not in hits:
            counts[t]["fn"] += 1
    expected = collections.Counter(
        (b["repeat"], tuple(sorted(b["atoms"]))) for b in gt.get("brackets", [])
    )
    if valid:
        for bracket in pred.get("brackets", []):
            key = (
                (bracket["repeat"], tuple(sorted(lookup[i] for i in bracket["atoms"])))
                if all(i in lookup for i in bracket["atoms"])
                else None
            )
            if expected[key] > 0:
                expected[key] -= 1
                result["repeat_tp"] += 1
                result["repeat_fn"] -= 1
            else:
                result["repeat_fp"] += 1
    result["bond_counts"] = counts
    return result


def summarize(records):
    n = len(records)
    if not n:
        return {"samples": 0}
    count = lambda k: sum(r.get(k, 0) for r in records)
    rate = lambda a, b: a / b if b else None
    errors = [e for r in records for e in r["coordinate_errors_px"]]
    matched_errors = [
        e for r in records if r["full_graph_correct"] for e in r["coordinate_errors_px"]
    ]
    types = {}
    for t in BONDS:
        c = {
            k: sum(
                r["bond_counts"].get(t, r["bond_counts"].get(str(t), {})).get(k, 0) for r in records
            )
            for k in ("tp", "fp", "fn", "support")
        }
        precision = rate(c["tp"], c["tp"] + c["fp"])
        recall = rate(c["tp"], c["tp"] + c["fn"])
        types[str(t)] = {
            **c,
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall
            else 0.0
            if c["support"]
            else None,
        }
    return {
        "samples": n,
        "missing_node_images": sum(r["pred_nodes"] < r["gt_nodes"] for r in records),
        "extra_node_images": sum(r["pred_nodes"] > r["gt_nodes"] for r in records),
        **{
            k: count(k) / n
            for k in (
                "structure_valid",
                "full_graph_correct",
                "simplified_graph_correct",
                "atom_count_correct",
            )
        },
        "node_precision": rate(count("correct_label_nodes"), count("pred_nodes")),
        "node_recall": rate(count("correct_label_nodes"), count("gt_nodes")),
        "coordinate_mean_error_px_all_assignments": sum(errors) / len(errors) if errors else None,
        "coordinate_assignment_count": len(errors),
        "coordinate_gt_coverage_8px": rate(count("matched_nodes"), count("gt_nodes")),
        "coordinate_mean_error_px_full_graph_only": sum(matched_errors) / len(matched_errors)
        if matched_errors
        else None,
        "label_exact_accuracy": rate(count("label_correct"), count("label_total")),
        "character_error_rate": rate(count("label_char_errors"), count("label_char_total")),
        "wedge_direction_accuracy_given_correct_type": rate(
            count("wedge_direction_correct"), count("wedge_direction_matched")
        ),
        "wedge_direction_end_to_end_recall": rate(
            count("wedge_direction_correct"), count("gt_wedges")
        ),
        "bond_types": types,
        "repeat_brackets": {
            "tp": count("repeat_tp"),
            "fp": count("repeat_fp"),
            "fn": count("repeat_fn"),
            "precision": rate(count("repeat_tp"), count("repeat_tp") + count("repeat_fp")),
            "recall": rate(count("repeat_tp"), count("repeat_tp") + count("repeat_fn")),
        },
    }


def grouped_summary(records):
    groups = collections.defaultdict(list)
    for r in records:
        groups["all"].append(r)
        groups["combination:" + r.get("combination", "unknown")].append(r)
        groups[
            "nodes:1-16"
            if r["gt_nodes"] <= 16
            else "nodes:17-32"
            if r["gt_nodes"] <= 32
            else "nodes:33-128"
            if r["gt_nodes"] <= 128
            else "nodes:129-256"
        ].append(r)
        for low, high in [(17, 24), (25, 32), (33, 40), (41, 48), (49, 64), (65, 128), (129, 256)]:
            if low <= r["gt_nodes"] <= high:
                groups[f"detail_nodes:{low}-{high}"].append(r)
        features = r.get("features", {})
        for feature, present in (
            features.items() if isinstance(features, dict) else ((f, True) for f in features)
        ):
            if present:
                groups["feature:" + feature].append(r)
    return {key: summarize(value) for key, value in groups.items()}
