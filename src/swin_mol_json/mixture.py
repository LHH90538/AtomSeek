"""Random-access JSONL, original-image geometry and resumable source cursors."""

import copy
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .data import letterbox_image
from .tight_crop import decision as tight_decision, crop as tight_crop
from .augmentation import (
    validate_policy,
    plan as augmentation_plan,
    rotate,
    photometric,
    shrink_canvas,
    highlight_plan,
    highlight_carbon_nodes,
)
from .schema import node_class, label_text, MARKERS


class MultiScaleSchedule:
    """Stateless per-global-microbatch sizes, independent of data/model RNG.

    Passing sizes in sampler specs makes prefetched workers and both DDP ranks
    agree, including after restoring the last committed source cursors.
    """

    def __init__(self, config, seed):
        self.seed = seed
        self.sizes = tuple(config["sizes"])
        self.probabilities = np.asarray(config["probabilities"], dtype=float)
        if (
            not self.sizes
            or len(set(self.sizes)) != len(self.sizes)
            or any(type(s) is not int or s <= 0 for s in self.sizes)
        ):
            raise ValueError("Invalid multiscale sizes")
        if (
            len(self.probabilities) != len(self.sizes)
            or not np.isfinite(self.probabilities).all()
            or np.any(self.probabilities <= 0)
            or not np.isclose(self.probabilities.sum(), 1)
        ):
            raise ValueError("Invalid multiscale probabilities")
        if config.get("selection") != "per_global_microbatch":
            raise ValueError("Unsupported multiscale selection")

    def size(self, microbatch):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(microbatch), 70561]))
        return int(rng.choice(self.sizes, p=self.probabilities))


class Dataset:
    def __init__(
        self,
        path,
        split="train",
        image_size=768,
        tight_crop_policy=None,
        seed=20261111,
        augmentation_policy=None,
    ):
        self.path = Path(path)
        self.split = split
        self.image_size = image_size
        self.tight_crop_policy = tight_crop_policy if split == "train" else None
        self.seed = seed
        self.augmentation_policy = augmentation_policy if split == "train" else None
        validate_policy(self.augmentation_policy)
        self.offsets = np.load(self.path / (split + "_offsets.npy"), mmap_mode="r")
        self.stream = None

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def __del__(self):
        if getattr(self, "stream", None) is not None:
            self.close()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["stream"] = None
        return state

    def __len__(self):
        return len(self.offsets)

    def row(self, index):
        if self.stream is None:
            self.stream = (self.path / (self.split + ".jsonl")).open("rb")
        self.stream.seek(int(self.offsets[index]))
        return json.loads(self.stream.readline())

    def __getitem__(self, spec):
        if isinstance(spec, tuple):
            index, state = spec[:2]
            image_size = spec[2] if len(spec) == 3 else self.image_size
        else:
            index, state, image_size = spec, None, self.image_size
        r = self.row(index)
        g = r["graph"]
        with Image.open(r["image"]) as source:
            image = source.convert("RGB")
        source_size = image.size
        width, height = image.size
        pixels = np.asarray(g["coords"], dtype=np.float64) / 1000 * [width, height]
        selected, crop_seed = tight_decision(
            self.tight_crop_policy, self.seed, index, state["next_microbatch"] - 1 if state else 0
        )
        crop_info = dict(selected=False, applied=False)
        if selected:
            image, pixels, crop_info = tight_crop(image, pixels, self.tight_crop_policy, crop_seed)
            width, height = image.size
        augmentation = augmentation_plan(
            self.augmentation_policy,
            self.seed,
            index,
            state["next_microbatch"] - 1 if state else 0,
            g["symbols"],
        )
        readable = (self.augmentation_policy or {}).get("preaugmented_readable")
        if (
            augmentation["enabled"]
            and readable
            and r["dataset_source"] in readable["sources"]
            and r.get("clarity_policy") == readable["version"]
        ):
            augmentation.update(
                sigma=0.0, threshold=None, shrink_scale=1.0, preaugmented_readable=True
            )
        if self.augmentation_policy and self.augmentation_policy.get("drug1_highlight", {}).get(
            "enabled"
        ):
            highlight = highlight_plan(
                self.augmentation_policy,
                self.seed,
                index,
                state["next_microbatch"] - 1 if state else 0,
                r,
            )
            if highlight["selected"]:
                settings = self.augmentation_policy["drug1_highlight"]
                if highlight.get("level") == "medium":
                    settings = {**settings, **settings["medium"]}
                image, circles = highlight_carbon_nodes(image, pixels, g, settings)
                highlight.update(applied=bool(circles), circles=circles)
                if circles and augmentation["threshold"] is not None:
                    augmentation["threshold"] = None
                    highlight["binarize_cancelled"] = True
            augmentation["highlight"] = highlight
        if augmentation["angle"]:
            image, pixels, geometry = rotate(image, pixels, augmentation["angle"])
            augmentation["rotation"] = geometry
            width, height = image.size
        canvas, geo = letterbox_image(image, image_size)
        lb = geo["letterbox"]
        scale = np.asarray(lb["scale"])
        offset = np.asarray(lb["offset"])
        # Preserve bitwise legacy coordinates for all unselected samples.
        xy = (
            (pixels * scale + offset)
            if selected or augmentation["angle"]
            else np.asarray(g["coords"], dtype=np.float32) / 1000 * [width, height] * scale + offset
        )
        if augmentation["shrink_scale"] < 1:
            canvas, xy, geometry = shrink_canvas(canvas, xy, augmentation["shrink_scale"])
            augmentation["shrink_geometry"] = geometry
        classes = [node_class(s) for s in g["symbols"]]
        target = dict(
            id=r["id"],
            image=r["image"],
            dataset_source=r["dataset_source"],
            graph=g,
            classes=torch.tensor(classes),
            coords=torch.tensor(xy / image_size, dtype=torch.float32),
            texts=[label_text(s) if s not in MARKERS and s != "C" else "" for s in g["symbols"]],
            symbols=g["symbols"],
            bonds=torch.tensor(g["bonds"], dtype=torch.long).reshape(-1, 3),
            brackets=g.get("brackets", []),
            original_size=[width, height],
            source_original_size=list(source_size),
            tight_crop=crop_info,
            augmentation=augmentation,
            letterbox=lb,
            input_size=image_size,
            features=r.get("features", {}),
            combination=r["dataset_source"],
        )
        if state is not None:
            target["sampling_state_after"] = state
        canvas = photometric(canvas, augmentation)
        array = np.asarray(canvas, dtype=np.float32) / 255
        return torch.from_numpy(array.copy()).permute(2, 0, 1), target


def collate(batch):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


class BatchSampler:
    def __init__(
        self, path, weights, batch_size, seed, state=None, rank=0, world=1, multi_scale=None
    ):
        if batch_size % world:
            raise ValueError("Global microbatch must divide world size")
        self.sources = list(weights)
        self.weights = np.asarray(list(weights.values()), dtype=float)
        if not np.isclose(self.weights.sum(), 1) or np.any(self.weights < 0):
            raise ValueError("Sampling weights must sum to one")
        self.pools = {
            s: np.load(Path(path) / ("train_" + s + ".npy"), mmap_mode="r") for s in self.sources
        }
        if any(not len(v) for v in self.pools.values()):
            raise ValueError("Empty training source")
        self.batch_size = batch_size
        self.seed = seed
        self.rank = rank
        self.world = world
        self.cache = {}
        self.multi_scale = MultiScaleSchedule(multi_scale, seed) if multi_scale else None
        self.state = (
            copy.deepcopy(state)
            if state
            else dict(next_microbatch=0, source_positions=dict.fromkeys(self.sources, 0))
        )

    def __iter__(self):
        while True:
            batch = self.state["next_microbatch"]
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, batch, 991]))
            choices = rng.choice(len(self.sources), self.batch_size, p=self.weights)
            indices = []
            for source_index in choices:
                source = self.sources[int(source_index)]
                pool = self.pools[source]
                position = self.state["source_positions"][source]
                cycle, offset = divmod(position, len(pool))
                if source not in self.cache or self.cache[source][0] != cycle:
                    permutation = np.random.default_rng(
                        np.random.SeedSequence([self.seed, int(source_index), cycle, 5521])
                    ).permutation(len(pool))
                    self.cache[source] = (cycle, permutation)
                indices.append(int(pool[self.cache[source][1][offset]]))
                self.state["source_positions"][source] += 1
            self.state["next_microbatch"] += 1
            state = copy.deepcopy(self.state)
            width = self.batch_size // self.world
            selected = indices[self.rank * width : (self.rank + 1) * width]
            if self.multi_scale:
                size = self.multi_scale.size(batch)
                yield [(index, state, size) for index in selected]
            else:
                yield [(index, state) for index in selected]

    def __len__(self):
        return 10**9
