"""Training-only deterministic white-margin crop, independent of process RNG."""

import hashlib
import math
import random
import numpy as np

VERSION = "train-tight-crop-10pct-1to3px-ref384-v1"
POLICY = dict(
    version=VERSION,
    probability=0.1,
    margin_range=[1, 3],
    reference_size=384,
    preserve="all nonwhite pixels and annotation anchors",
    stress_zero_margin=False,
)


def decision(policy, seed, index, microbatch):
    if not policy or not policy.get("probability", 0):
        return False, 0
    if policy.get("version") != VERSION or not 0 <= policy["probability"] <= 1:
        raise ValueError("Unsupported tight-crop policy")
    key = f"{VERSION}:{seed}:{int(index)}:{int(microbatch)}".encode()
    number = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    return random.Random(number).random() < policy["probability"], number


def crop(image, pixels, policy, seed):
    image = image.convert("RGB")
    width, height = image.size
    points = np.asarray(pixels, dtype=np.float64)
    info = dict(version=VERSION, selected=True, applied=False, original_size=[width, height])
    if (
        not len(points)
        or not np.isfinite(points).all()
        or np.any(points < 0)
        or np.any(points > [width, height])
    ):
        return image, points, {**info, "reason": "invalid_source_anchor"}
    ys, xs = np.nonzero(np.any(np.asarray(image) != 255, axis=-1))
    if not len(xs):
        return image, points, {**info, "reason": "empty_source"}
    ink = [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]
    guard = [
        max(0, min(ink[0], math.floor(points[:, 0].min()))),
        max(0, min(ink[1], math.floor(points[:, 1].min()))),
        min(width, max(ink[2], math.ceil(points[:, 0].max()) + 1)),
        min(height, max(ink[3], math.ceil(points[:, 1].max()) + 1)),
    ]
    rng = random.Random(seed ^ 0x71C021)
    margins = [rng.randint(*policy["margin_range"]) for _ in range(4)]
    longest = max(guard[2] - guard[0], guard[3] - guard[1])
    native = [
        math.ceil(m * longest / (policy["reference_size"] - 2 * max(margins))) for m in margins
    ]
    left, top, right, bottom = native
    box = [
        max(0, guard[0] - left),
        max(0, guard[1] - top),
        min(width, guard[2] + right),
        min(height, guard[3] + bottom),
    ]
    assert box[0] <= ink[0] and box[1] <= ink[1] and box[2] >= ink[2] and box[3] >= ink[3]
    shifted = points - box[:2]
    size = np.asarray([box[2] - box[0], box[3] - box[1]])
    assert np.all(shifted >= 0) and np.all(shifted <= size)
    result = image.crop(box)
    return (
        result,
        shifted,
        {
            **info,
            "applied": box != [0, 0, width, height],
            "crop_box": box,
            "target_margins_ltrb_ref384": margins,
            "cropped_size": list(result.size),
        },
    )
