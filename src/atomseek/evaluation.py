"""Evaluate immutable predictions against a prepared validation manifest."""

import json
from pathlib import Path

from PIL import Image
from swin_mol_json.data import read_jsonl
from swin_mol_json.soft import scores


def evaluate(predictor, dataset, split="valid", output=None):
    rows = list(read_jsonl(Path(dataset) / f"{split}.jsonl"))
    if not rows:
        raise ValueError("Evaluation split is empty")
    strict, soft, invalid = 0, 0, 0
    records = []
    for offset in range(0, len(rows), predictor.batch_size):
        group = rows[offset : offset + predictor.batch_size]
        images = []
        for row in group:
            with Image.open(row["image"]) as image:
                images.append(image.convert("RGB"))
        for row, prediction in zip(group, predictor.predict_many(images)):
            graph = prediction.get("mol_json")
            if graph is None:
                invalid += 1
                comparison = None
            else:
                comparison = scores(row["graph"], graph, row["image_size"])
                strict += int(comparison["strict"]["full_graph_correct"])
                soft += int(comparison["soft15"]["full_graph_correct"])
            records.append(dict(id=row["id"], comparison=comparison, prediction=prediction))
    result = dict(
        samples=len(rows),
        invalid=invalid,
        strict_accuracy=strict / len(rows),
        soft_accuracy=soft / len(rows),
        soft_policy="swin_mol_json.soft",
        prediction_graph="postprocessed_bond_types_preserved",
        model=predictor.details,
    )
    if output:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        output.with_suffix(".predictions.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8"
        )
    return result
