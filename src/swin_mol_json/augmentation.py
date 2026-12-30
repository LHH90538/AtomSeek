"""Optional training augmentation; decisions depend only on committed sample identity."""

import hashlib
import math
import random

import numpy as np
from PIL import Image, ImageDraw

VERSION = "blur-binary-rotate-v1"
BALL_MARKERS = frozenset(
    f"[{name}]"
    for name in ("Red", "Orange", "Pink", "Yellow", "Green", "Blue", "Purple", "Grey", "Black")
)
DEFAULT_POLICY = dict(
    version=VERSION,
    enabled=True,
    blur=dict(probability=0.1, sigma=[0.3, 0.8]),
    binarize=dict(probability=0.1, threshold=180),
    rotate=dict(probability=0.2, degrees=[-5.0, 5.0]),
    shrink=dict(enabled=True, probability=0.1, scales=[0.7, 0.95]),
    skip_ball_markers=True,
)
HIGHLIGHT_VERSION = "drug1-carbon-highlight-v1"
HIGHLIGHT_TIERS_VERSION = "drug1-carbon-highlight-v2"
DRUG1_PREFIXES = ("Drug500k_", "Drug1Add20261217_", "Drug1Na20261217_")
HIGHLIGHT_COLORS = ((105, 85, 245), (35, 235, 135), (65, 155, 245))


def validate_policy(policy):
    if policy is None:
        return
    if policy.get("version") != VERSION or type(policy.get("enabled")) is not bool:
        raise ValueError("Invalid augmentation version or enabled flag")
    if policy.get("skip_ball_markers") is not True:
        raise ValueError("Ball-marker protection is mandatory")
    for name in ("blur", "binarize", "rotate"):
        p = policy[name]["probability"]
        if not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("Invalid augmentation probability")
    for name, key in [("blur", "sigma"), ("rotate", "degrees")]:
        values = policy[name][key]
        if len(values) != 2 or not all(math.isfinite(v) for v in values) or values[0] > values[1]:
            raise ValueError("Invalid augmentation range")
    if not 0 < policy["blur"]["sigma"][0] <= policy["blur"]["sigma"][1] <= 3:
        raise ValueError("Invalid blur strength")
    if not -15 <= policy["rotate"]["degrees"][0] <= policy["rotate"]["degrees"][1] <= 15:
        raise ValueError("Rotation exceeds small-angle bounds")
    if (
        type(policy["binarize"]["threshold"]) is not int
        or not 1 <= policy["binarize"]["threshold"] <= 254
    ):
        raise ValueError("Invalid binary threshold")
    shrink = policy.get("shrink")
    if shrink is not None:
        if type(shrink.get("enabled")) is not bool:
            raise ValueError("Invalid shrink enabled flag")
        probability = shrink["probability"]
        scales = shrink["scales"]
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Invalid shrink probability")
        if (
            len(scales) != 2
            or not all(math.isfinite(v) for v in scales)
            or not 0 < scales[0] <= scales[1] <= 1
        ):
            raise ValueError("Invalid shrink scales")
    readable = policy.get("preaugmented_readable")
    if (
        readable is not None
        and readable
        != dict(version="drug4-readable-v3", sources=["drug4"], skip_photometric_and_shrink=True)
        and readable
        != dict(
            version="drug4-readable-v3",
            sources=["drug4", "write"],
            skip_photometric_and_shrink=True,
        )
    ):
        raise ValueError("Invalid preaugmented readable source policy")
    highlight = policy.get("drug1_highlight")
    if highlight is not None:
        if (
            highlight.get("version") not in (HIGHLIGHT_VERSION, HIGHLIGHT_TIERS_VERSION)
            or type(highlight.get("enabled")) is not bool
        ):
            raise ValueError("Invalid Drug1 highlight version or flag")
        if not math.isfinite(highlight["probability"]) or not 0 <= highlight["probability"] <= 1:
            raise ValueError("Invalid Drug1 highlight probability")
        # Fixed reviewed light style; add a new version for any different geometry/style.
        if (
            highlight.get("radius_to_bond") != 0.22
            or highlight.get("alpha") != 0.30
            or highlight.get("max_points") != 3
        ):
            raise ValueError("Drug1 highlight must use reviewed light style")
        if highlight["version"] == HIGHLIGHT_TIERS_VERSION:
            medium = highlight["medium"]
            if not math.isfinite(medium["probability"]) or not 0 <= medium["probability"] <= 1:
                raise ValueError("Invalid Drug1 medium highlight probability")
            if highlight["probability"] + medium["probability"] > 1:
                raise ValueError("Drug1 highlight tiers must be mutually exclusive probabilities")
            if medium.get("radius_to_bond") != 0.30 or medium.get("alpha") != 0.42:
                raise ValueError("Drug1 medium highlight must use reviewed medium style")


def plan(policy, seed, index, microbatch, symbols):
    info = dict(
        version=VERSION,
        enabled=bool(policy and policy.get("enabled")),
        skipped_ball=False,
        angle=0.0,
        sigma=0.0,
        threshold=None,
        shrink_scale=1.0,
    )
    if not info["enabled"]:
        return info
    if BALL_MARKERS.intersection(symbols):
        return dict(info, skipped_ball=True)
    for name in ("rotate", "binarize", "blur"):
        key = f"{VERSION}:{seed}:{int(index)}:{int(microbatch)}:{name}".encode()
        rng = random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
        settings = policy[name]
        if rng.random() < settings["probability"]:
            if name == "rotate":
                info["angle"] = rng.uniform(*settings["degrees"])
            elif name == "blur":
                info["sigma"] = rng.uniform(*settings["sigma"])
            else:
                info["threshold"] = settings["threshold"]
    settings = policy.get("shrink")
    if settings and settings["enabled"]:
        # Separate seed preserves all previous decisions when shrink is disabled.
        key = f"{VERSION}:{seed}:{int(index)}:{int(microbatch)}:shrink".encode()
        rng = random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
        if rng.random() < settings["probability"]:
            info["shrink_scale"] = rng.uniform(*settings["scales"])
            if info["shrink_scale"] < 1:
                info["sigma"] = 0.0
                info["threshold"] = None
    return info


def highlight_plan(policy, seed, index, microbatch, row):
    """Identify the release, not the sampling channel; never consume global RNG."""
    settings = (policy or {}).get("drug1_highlight")
    enabled = bool(policy and policy.get("enabled") and settings and settings["enabled"])
    eligible = bool(
        enabled
        and row["dataset_source"] == "drug50k"
        and row["id"].startswith(DRUG1_PREFIXES)
        and not BALL_MARKERS.intersection(row["graph"]["symbols"])
    )
    selected = False
    level = None
    if eligible:
        # Retain the v1 draw, so all previously selected light inputs stay light.
        key = f"{HIGHLIGHT_VERSION}:{seed}:{int(index)}:{int(microbatch)}:select".encode()
        rng = random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
        value = rng.random()
        if value < settings["probability"]:
            selected, level = True, "light"
        elif (
            settings["version"] == HIGHLIGHT_TIERS_VERSION
            and value < settings["probability"] + settings["medium"]["probability"]
        ):
            selected, level = True, "medium"
    result = dict(
        version=settings["version"] if settings else HIGHLIGHT_VERSION,
        enabled=enabled,
        eligible=eligible,
        selected=selected,
        applied=False,
        binarize_cancelled=False,
        circles=[],
    )
    if settings and settings["version"] == HIGHLIGHT_TIERS_VERSION:
        result["level"] = level
    return result


def highlight_carbon_nodes(image, pixels, graph, settings):
    """Match the reviewed preview: C-node centers and local bond-relative disks."""
    xy = np.asarray(pixels, dtype=np.float64)
    lengths = np.asarray([np.linalg.norm(xy[a] - xy[b]) for a, b, *_ in graph["bonds"]])
    good = lengths[np.isfinite(lengths) & (lengths > 1)]
    if not len(good):
        return image, []
    median = float(np.median(good))
    neighbors = {i: [] for i in range(len(xy))}
    doubled = set()
    for a, b, kind, *_ in graph["bonds"]:
        neighbors[a].append(b)
        neighbors[b].append(a)
        if kind == 2:
            doubled.update((a, b))
    candidates = [i for i, s in enumerate(graph["symbols"]) if s == "C" and len(neighbors[i]) >= 2]
    candidates.sort(key=lambda i: (i not in doubled, -len(neighbors[i]), i))
    selected = []
    for i in candidates:
        if any(np.linalg.norm(xy[i] - xy[j]) < median * 0.8 for j in selected):
            continue
        selected.append(i)
        if len(selected) == settings["max_points"]:
            break
    if not selected:
        return image, []
    array = np.asarray(image, dtype=np.float64).copy()
    details = []
    for number, index in enumerate(selected):
        incident = [float(np.linalg.norm(xy[index] - xy[j])) for j in neighbors[index]]
        incident = [v for v in incident if 0.5 * median <= v <= 1.8 * median]
        length = float(np.median(incident)) if incident else median
        radius = length * settings["radius_to_bond"]
        x, y = map(float, xy[index])
        mask = Image.new("L", (image.width * 4, image.height * 4), 0)
        ImageDraw.Draw(mask).ellipse(
            tuple(v * 4 for v in (x - radius, y - radius, x + radius, y + radius)), fill=255
        )
        coverage = (
            np.asarray(mask.resize(image.size, Image.Resampling.LANCZOS), dtype=float)[..., None]
            / 255
        )
        opacity = coverage * settings["alpha"]
        color = HIGHLIGHT_COLORS[number % len(HIGHLIGHT_COLORS)]
        array = array * (1 - opacity) + np.asarray(color) * opacity
        details.append(
            dict(
                node_index=index,
                symbol="C",
                center_px=[x, y],
                local_bond_length_px=length,
                radius_px=radius,
                radius_to_bond=settings["radius_to_bond"],
                alpha=settings["alpha"],
                rgb=list(color),
            )
        )
    return Image.fromarray(np.rint(array).clip(0, 255).astype(np.uint8)), details


def shrink_canvas(image, pixels, scale):
    """Shrink the final input canvas, retaining its size and exact rounded geometry."""
    width, height = image.size
    nw, nh = max(1, round(width * scale)), max(1, round(height * scale))
    offset = np.array([(width - nw) // 2, (height - nh) // 2])
    actual_scale = np.array([nw / width, nh / height])
    result = Image.new("RGB", image.size, "white")
    result.paste(image.resize((nw, nh), Image.Resampling.BICUBIC), tuple(offset))
    points = np.asarray(pixels, dtype=np.float64) * actual_scale + offset
    return (
        result,
        points,
        dict(scale=actual_scale.tolist(), offset=offset.tolist(), resized_size=[nw, nh]),
    )


def rotate(image, pixels, angle):
    """Forward geometry and inverse raster map use the same continuous affine."""
    width, height = image.size
    a = math.radians(angle)
    matrix = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    size = np.ceil(np.abs(matrix) @ [width, height]).astype(int)
    center = np.array([width, height], dtype=float) / 2
    new_center = size / 2
    offset = new_center - matrix @ center
    inverse = matrix.T
    translation = -inverse @ offset
    affine = np.column_stack([inverse, translation]).reshape(-1)
    result = image.transform(
        tuple(size),
        Image.Transform.AFFINE,
        affine,
        resample=Image.Resampling.BICUBIC,
        fillcolor="white",
    )
    points = np.asarray(pixels, dtype=np.float64) @ matrix.T + offset
    return result, points, dict(matrix=matrix.tolist(), offset=offset.tolist(), size=size.tolist())


def gaussian_blur(image, sigma):
    """Discrete separable Gaussian, RGB channels independent, sigma in output pixels."""
    radius = max(1, math.ceil(3 * sigma))
    distance = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-distance * distance / (2 * sigma * sigma))
    kernel /= kernel.sum()
    array = np.asarray(image, dtype=np.float32)
    for axis in (0, 1):
        padding = [(0, 0)] * 3
        padding[axis] = (radius, radius)
        padded = np.pad(array, padding, mode="edge")
        result = np.zeros_like(array)
        for i, weight in enumerate(kernel):
            region = [slice(None)] * 3
            region[axis] = slice(i, i + array.shape[axis])
            result += weight * padded[tuple(region)]
        array = result
    return Image.fromarray(np.clip(np.rint(array), 0, 255).astype(np.uint8), "RGB")


def photometric(image, info):
    # Binarization precedes blur, so simultaneous selection does not cancel blur.
    if info["threshold"] is not None:
        gray = np.asarray(image.convert("L"))
        image = Image.fromarray(
            np.where(gray < info["threshold"], 0, 255).astype(np.uint8), "L"
        ).convert("RGB")
    if info["sigma"]:
        image = gaussian_blur(image, info["sigma"])
    return image
