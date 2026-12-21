# Adapted from the supplied Swin-CARBON inference decoder.
# Identical thresholds and graph rules; transfer scalar-read tensors together
# instead of synchronizing CUDA once for every atom, bond and repeat member.
"""Prediction is independent of ground-truth boxes, coordinates and node counts."""

import torch
from swin_carbon.model import repeat_vocabulary
from swin_carbon.schema import BACKGROUND_CLASS, LABEL_CLASS, ELEMENTS, MARKERS, canonicalize
from swin_carbon.registry import class_mapping, BONDS


@torch.no_grad()
def decode_batch(
    model, images, vocabulary, transforms=None, node_threshold=0.5, node_condition_scale=1.0
):
    model.eval()
    out = model(images)
    mapping = class_mapping(model.config.active_bonds)
    results = []
    for b in range(len(images)):
        probability = out["logits"][b].float().softmax(-1)
        scores, classes = probability[:, :BACKGROUND_CLASS].max(-1)
        keep = (
            (
                (scores >= node_threshold)
                & (classes != BACKGROUND_CLASS)
                & (probability.argmax(-1) != BACKGROUND_CLASS)
            )
            .nonzero()
            .flatten()
        )
        if not len(keep):
            results.append({"graph": None, "status": "empty_prediction", "node_count": 0})
            continue
        if len(keep) > model.config.max_nodes:
            results.append(
                {"graph": None, "status": "node_capacity_exceeded", "node_count": len(keep)}
            )
            continue
        kept_classes = classes[keep].tolist()
        symbols = [
            ELEMENTS[c]
            if c < LABEL_CLASS
            else MARKERS[c - LABEL_CLASS - 1]
            if c > LABEL_CLASS
            else None
            for c in kept_classes
        ]
        text_positions = [i for i, c in enumerate(kept_classes) if c == LABEL_CLASS]
        text_confidence = []
        if text_positions:
            text_ids = keep[torch.tensor(text_positions, device=images.device)]
            decoded = model.direct_text.generate(
                out["features"],
                out["states"][b, text_ids],
                out["coords"][b, text_ids],
                torch.full_like(text_ids, b),
                vocabulary,
                node_condition_scale=node_condition_scale,
            )
            for position, text in zip(text_positions, decoded):
                symbols[position] = "[" + text["text"] + "]" if text["status"] == "ok" else None
                text_confidence.append(text["confidence"])
        if any(s is None for s in symbols):
            results.append(
                {"graph": None, "status": "label_decoding_failed", "node_count": len(keep)}
            )
            continue
        xy = out["coords"][b, keep].float()
        edge = model.bonds(out["features"], out["states"][b, keep], xy, b)
        bonds = []
        edge_conf = []
        edge_probabilities = edge["types"].float().softmax(-1).cpu()
        edge_directions = edge["direction"].argmax(-1).tolist()
        for pair, p, direction in zip(edge["pairs"].tolist(), edge_probabilities, edge_directions):
            index = int(p.argmax())
            public = mapping[index]
            if public is None:
                continue
            a, c = pair
            if BONDS[public].direction != "undirected" and direction == 1:
                a, c = c, a
            bonds.append([a, c, public])
            edge_conf.append(float(p[index]))
        if transforms is not None:
            t = transforms[b]
            w, h = t["original_size"]
            lb = t["letterbox"]
            size = lb["size"]
            scale = lb["scale"]
            ox, oy = lb["offset"]
            pixels = (xy * size - xy.new_tensor([ox, oy])) / xy.new_tensor(scale)
            normalized = pixels / xy.new_tensor([w, h]) * 1000
        else:
            normalized = xy * 1000
        if ((normalized < -0.001) | (normalized > 1000.001)).any():
            results.append(
                {"graph": None, "status": "node_in_letterbox_padding", "node_count": len(keep)}
            )
            continue
        normalized = normalized.clamp(0, 1000)
        graph = {"symbols": symbols, "coords": normalized.tolist(), "bonds": bonds}
        if "repeats" in out:
            vocabulary_tokens = repeat_vocabulary(model.config)
            brackets = []
            repeat_tokens = out["repeats"]["text"][b].argmax(-1).tolist()
            repeat_members = out["repeats"]["members"][b][:, keep].sigmoid().ge(0.5).cpu()
            for token, members in zip(repeat_tokens, repeat_members):
                if token == 0:
                    continue
                atoms = members.nonzero().flatten().tolist()
                if not atoms:
                    brackets = None
                    break
                bracket = {"atoms": atoms, "repeat": vocabulary_tokens[token]}
                if bracket not in brackets:
                    brackets.append(bracket)
            if brackets is None:
                results.append(
                    {"graph": None, "status": "invalid_repeat_members", "node_count": len(keep)}
                )
                continue
            if brackets:
                graph["brackets"] = brackets
        try:
            graph = canonicalize(graph, model.config.active_bonds, model.config.max_nodes)
        except ValueError as exc:
            results.append(
                {
                    "graph": None,
                    "status": "invalid_graph",
                    "error": str(exc),
                    "node_count": len(keep),
                }
            )
            continue
        results.append(
            {
                "graph": graph,
                "status": "ok",
                "node_count": len(keep),
                "node_confidence_mean": float(scores[keep].mean()),
                "label_confidence_mean": sum(text_confidence) / len(text_confidence)
                if text_confidence
                else None,
                "bond_confidence_mean": sum(edge_conf) / len(edge_conf) if edge_conf else None,
            }
        )
    return results
