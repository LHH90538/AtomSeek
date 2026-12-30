"""Build deterministic indexed datasets from user-owned Mol-JSON manifests."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
from PIL import Image
from swin_mol_json.data import Vocabulary, atomic_json, sha256
from swin_mol_json.schema import label_text, validate


def prepare_dataset(train, output, valid=None, vocabulary=None):
    """Validate all rows before publishing a new directory; never overwrite data."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    identifiers, images, characters = set(), set(), set()
    pools, counts = defaultdict(list), {}
    try:
        for split, manifest in [("train", train), ("valid", valid)]:
            if manifest is None:
                continue
            manifest = Path(manifest).resolve()
            offsets, bonds = [], Counter()
            with (
                manifest.open(encoding="utf-8") as source,
                (staging / f"{split}.jsonl").open("wb") as target,
            ):
                for line_number, line in enumerate(source, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        identifier = row["id"]
                        if (
                            not isinstance(identifier, str)
                            or not identifier
                            or identifier in identifiers
                        ):
                            raise ValueError("IDs must be nonempty and unique across all splits")
                        path = Path(row["image"]).expanduser()
                        path = (
                            (manifest.parent / path).resolve()
                            if not path.is_absolute()
                            else path.resolve()
                        )
                        if path in images:
                            raise ValueError(
                                "An image appears more than once or in multiple splits"
                            )
                        graph = row["graph"]
                        validate(graph, max_nodes=2000)
                        with Image.open(path) as image:
                            image.load()
                            size = list(image.size)
                        group = row.get("dataset_source", "default")
                        if not isinstance(group, str) or not re.fullmatch(
                            r"[A-Za-z][A-Za-z0-9_-]*", group
                        ):
                            raise ValueError(
                                "dataset_source must be a simple alphanumeric source name"
                            )
                        normalized = dict(
                            id=identifier,
                            image=str(path),
                            image_size=size,
                            dataset_source=group,
                            graph=graph,
                        )
                        if split == "train":
                            pools[group].append(len(offsets))
                            for symbol in graph["symbols"]:
                                characters.update(label_text(symbol))
                        offsets.append(target.tell())
                        target.write(
                            (json.dumps(normalized, ensure_ascii=False) + "\n").encode("utf-8")
                        )
                        bonds.update(str(t) for _, _, t in graph["bonds"])
                        identifiers.add(identifier)
                        images.add(path)
                    except (KeyError, TypeError, ValueError, OSError) as exc:
                        raise ValueError(f"{manifest.name}:{line_number}: {exc}") from exc
            if not offsets:
                raise ValueError(f"{split} manifest is empty")
            np.save(staging / f"{split}_offsets.npy", np.asarray(offsets, dtype=np.int64))
            counts[split] = dict(samples=len(offsets), bonds=dict(bonds))
        vocab = Vocabulary.load(vocabulary) if vocabulary else Vocabulary(characters)
        unknown = characters.difference(vocab.characters)
        if unknown:
            raise ValueError(
                f"Training labels contain characters missing from vocabulary: {sorted(unknown)}"
            )
        atomic_json(staging / "characters.json", vocab.dump())
        for source, indices in pools.items():
            np.save(staging / f"train_{source}.npy", np.asarray(indices, dtype=np.int64))
        total = counts["train"]["samples"]
        audit = dict(
            version="atomseek-dataset-v1",
            splits=counts,
            source_sampling={source: len(indices) / total for source, indices in pools.items()},
        )
        atomic_json(staging / "audit.json", audit)
        atomic_json(
            staging / "READY.json",
            dict(
                audit_sha256=sha256(staging / "audit.json"),
                files={p.name: sha256(p) for p in staging.iterdir() if p.is_file()},
            ),
        )
        staging.rename(output)
        return audit
    except BaseException:
        shutil.rmtree(staging)
        raise
