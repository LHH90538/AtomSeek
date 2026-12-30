"""Multiscale point-set graph model with a box-free node-conditioned text decoder."""

from dataclasses import dataclass, asdict
import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F
from .registry import ACTIVE_BONDS, LEGACY_BONDS, class_mapping
from .schema import NODE_CLASSES, BACKGROUND_CLASS
from .text import NodeTextDecoder


@dataclass
class ModelConfig:
    backbone: str = "base"
    hidden_dim: int = 256
    queries: int = 256
    max_nodes: int = 256
    decoder_layers: int = 6
    heads: int = 8
    sample_points: int = 4
    feedforward: int = 1024
    relation_layers: int = 2
    dropout: float = 0.1
    character_classes: int = 77
    text_decoder_layers: int = 3
    text_chunk_size: int = 16
    text_memory_grid: tuple = (7, 25)
    text_memory_radii: tuple = (0.12, 0.24, 0.48, 0.96)
    text_global_grid: int = 8
    max_text_length: int = 32
    active_bonds: tuple = ACTIVE_BONDS
    pretrained_path: str | None = None
    dn_groups: int = 2
    dn_noise: float = 0.02
    repeat_queries: int = 4
    max_repeat_count: int = 256
    repeat_symbols: tuple = ("m", "n", "x", "y", "z")
    heatmap_guidance: bool = True
    heatmap_queries: int = 256
    strip_bonds: bool = True
    gradient_checkpointing: bool = True

    def dump(self):
        return asdict(self)

    @classmethod
    def load(cls, value):
        value = dict(value)
        # Serialized legacy configs may omit this field. Fresh constructors use all 14.
        value["active_bonds"] = tuple(value.get("active_bonds", LEGACY_BONDS))
        if "repeat_symbols" in value:
            value["repeat_symbols"] = tuple(value["repeat_symbols"])
        return cls(**value)


def mlp(inputs, hidden, outputs, layers=2):
    parts = []
    for i in range(layers):
        parts.append(
            nn.Linear(inputs if i == 0 else hidden, outputs if i == layers - 1 else hidden)
        )
        if i < layers - 1:
            parts.append(nn.GELU())
    return nn.Sequential(*parts)


def inverse_sigmoid(x):
    return torch.logit(x.clamp(1e-5, 1 - 1e-5))


class VisualBackbone(nn.Module):
    """Swin encoder stages before downsampling; explicit checkpoint key audit."""

    def __init__(self, config):
        super().__init__()
        from transformers import SwinConfig, SwinBackbone
        from safetensors.torch import load_file
        from pathlib import Path

        tiny = config.backbone == "test"
        cfg = SwinConfig(
            image_size=768 if not tiny else 64,
            patch_size=4,
            window_size=12 if not tiny else 4,
            embed_dim=128 if not tiny else 16,
            depths=[2, 2, 18, 2] if not tiny else [1, 1, 1, 1],
            num_heads=[4, 8, 16, 32] if not tiny else [1, 2, 4, 8],
            drop_path_rate=0.1 if not tiny else 0.0,
            out_features=["stage1", "stage2", "stage3", "stage4"],
        )
        self.encoder = SwinBackbone(cfg)
        if config.pretrained_path:
            saved = load_file(str(Path(config.pretrained_path) / "encoder.safetensors"))
            info = self.encoder.load_state_dict(saved, strict=False)
            expected = {
                k for k in self.encoder.state_dict() if k.startswith("hidden_states_norms.")
            }
            if set(info.missing_keys) != expected or info.unexpected_keys:
                raise ValueError("Incomplete Swin checkpoint: " + str(info))
            self.pretrained_loading_info = {
                "missing_keys": list(info.missing_keys),
                "unexpected_keys": info.unexpected_keys,
                "new_modules": "Four stage output LayerNorms (not in classification checkpoint)",
            }
        if config.gradient_checkpointing:
            self.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        channels = [16, 32, 64, 128] if tiny else [128, 256, 512, 1024]
        d = config.hidden_dim
        groups = min(32, d)
        while d % groups:
            groups -= 1
        self.lateral = nn.ModuleList(
            [nn.Sequential(nn.Conv2d(c, d, 1), nn.GroupNorm(groups, d)) for c in channels]
        )
        self.smooth = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(d, d, 3, padding=1, groups=d), nn.Conv2d(d, d, 1), nn.GELU()
                )
                for _ in channels
            ]
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))

    def forward(self, images):
        features = self.encoder((images - self.mean) / self.std).feature_maps
        result = [layer(f) for layer, f in zip(self.lateral, features)]
        for i in range(2, -1, -1):
            result[i] = result[i] + F.interpolate(
                result[i + 1], size=result[i].shape[-2:], mode="nearest"
            )
        return [layer(f) for layer, f in zip(self.smooth, result)]


class MultiscaleAttention(nn.Module):
    """Reference deformable attention using grid_sample; no custom CUDA dependency."""

    def __init__(self, d, heads, points, levels=4):
        super().__init__()
        self.heads = heads
        self.points = points
        self.levels = levels
        self.d = d
        if d % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.offsets = nn.Linear(d, heads * levels * points * 2)
        self.weights = nn.Linear(d, heads * levels * points)
        self.values = nn.ModuleList([nn.Conv2d(d, d, 1) for _ in range(levels)])
        self.output = nn.Linear(d, d)
        nn.init.zeros_(self.offsets.weight)
        nn.init.zeros_(self.weights.weight)
        nn.init.zeros_(self.weights.bias)
        theta = torch.arange(heads) * 2 * math.pi / heads
        rays = torch.stack((theta.cos(), theta.sin()), -1)
        rays = rays / rays.abs().amax(-1, keepdim=True)
        pattern = (
            rays[:, None, None, :].repeat(1, levels, points, 1)
            * torch.arange(1, points + 1)[None, None, :, None]
        )
        with torch.no_grad():
            self.offsets.bias.copy_(pattern.flatten())

    def forward(self, query, reference, features):
        b, q, d = query.shape
        heads = self.heads
        points = self.points
        offsets = self.offsets(query).reshape(b, q, heads, self.levels, points, 2)
        weights = (
            self.weights(query)
            .reshape(b, q, heads, self.levels * points)
            .softmax(-1)
            .reshape(b, q, heads, self.levels, points)
        )
        result = query.new_zeros(b, q, heads, d // heads)
        for level, (feature, projection) in enumerate(zip(features, self.values)):
            h, w = feature.shape[-2:]
            value = (
                projection(feature)
                .reshape(b, heads, d // heads, h, w)
                .reshape(b * heads, d // heads, h, w)
            )
            grid = reference[:, :, None, None, :] + offsets[:, :, :, level] / query.new_tensor(
                [w, h]
            )
            grid = (grid * 2 - 1).permute(0, 2, 1, 3, 4).reshape(b * heads, q, points, 2)
            # CPU grid_sample has no BF16 implementation; FP32 also improves coordinate stability.
            sampled = F.grid_sample(
                value.float(), grid.float(), align_corners=False, padding_mode="zeros"
            )
            sampled = (
                sampled.reshape(b, heads, d // heads, q, points)
                .permute(0, 3, 1, 4, 2)
                .to(query.dtype)
            )
            result = result + (sampled * weights[:, :, :, level, :, None]).sum(-2)
        return self.output(result.reshape(b, q, d))


class PointDecoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.hidden_dim
        self.self_attention = nn.MultiheadAttention(d, c.heads, c.dropout, batch_first=True)
        self.cross_attention = MultiscaleAttention(d, c.heads, c.sample_points)
        self.ffn = nn.Sequential(
            nn.Linear(d, c.feedforward),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.feedforward, d),
        )
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(3)])
        self.drop = nn.Dropout(c.dropout)

    def forward(self, state, position, reference, features, mask=None, padding_mask=None):
        q = state + position
        state = self.norms[0](
            state
            + self.drop(
                self.self_attention(
                    q, q, state, attn_mask=mask, key_padding_mask=padding_mask, need_weights=False
                )[0]
            )
        )
        state = self.norms[1](
            state + self.drop(self.cross_attention(state + position, reference, features))
        )
        return self.norms[2](state + self.drop(self.ffn(state)))


class MeanBondPredictor(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.hidden_dim
        self.active = c.active_bonds
        if c.relation_layers:
            layer = nn.TransformerEncoderLayer(
                d, c.heads, c.feedforward, c.dropout, batch_first=True, norm_first=True
            )
            self.context = nn.TransformerEncoder(
                layer, c.relation_layers, enable_nested_tensor=False
            )
        else:
            self.context = nn.Identity()
        self.pair = mlp(d * 6 + 4, d, d)
        self.types = nn.Linear(d, len(class_mapping(c.active_bonds)))
        self.direction = nn.Linear(d, 2)

    def forward(self, features, states, coords, image_index=0):
        n = len(coords)
        pairs = torch.triu_indices(n, n, 1, device=coords.device).T
        states = self.context(states[None])[0]
        if not len(pairs):
            return {
                "pairs": pairs,
                "types": states.new_empty((0, self.types.out_features)),
                "direction": states.new_empty((0, 2)),
            }
        outputs = []
        directions = []
        feature = features[0][image_index : image_index + 1]
        for sub in pairs.split(512):
            a, b = sub.unbind(-1)
            p, q = coords[a], coords[b]
            delta = q - p
            length = delta.norm(dim=-1).clamp_min(1e-5)
            normal = torch.stack((-delta[:, 1], delta[:, 0]), -1) / length[:, None]
            along = torch.linspace(0, 1, 16, device=coords.device)
            center = p[:, None, :] + along[None, :, None] * delta[:, None, :]
            offsets = coords.new_tensor([-1.0, 0.0, 1.0]) / (feature.shape[-1])
            grid = center[:, :, None, :] + normal[:, None, None, :] * offsets[None, None, :, None]
            sampled = F.grid_sample(
                feature.float(),
                (grid * 2 - 1).reshape(1, len(sub), 48, 2).float(),
                align_corners=False,
            )
            line = (
                sampled[0]
                .permute(1, 2, 0)
                .reshape(len(sub), 16, 3, -1)
                .mean(1)
                .flatten(1)
                .to(states.dtype)
            )
            geometry = torch.cat((delta, length[:, None], (length + 1e-5).log()[:, None]), -1)
            pair = self.pair(
                torch.cat((states[a], states[b], states[a] * states[b], line, geometry), -1)
            )
            outputs.append(self.types(pair))
            directions.append(self.direction(pair))
        return {"pairs": pairs, "types": torch.cat(outputs), "direction": torch.cat(directions)}


class BondPredictor(nn.Module):
    """Ordered 32x5 strip evidence, with full pair coverage and checkpointed chunks."""

    def __init__(self, c):
        super().__init__()
        d = c.hidden_dim
        self.checkpointing = c.gradient_checkpointing
        self.context = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d, c.heads, c.feedforward, c.dropout, batch_first=True, norm_first=True
            ),
            c.relation_layers,
            enable_nested_tensor=False,
        )
        self.strip_cnn = nn.Sequential(
            nn.Conv2d(d, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 64, 3, padding=1), nn.GELU()
        )
        self.strip_project = nn.Linear(64 * 5, d)
        self.strip_position = nn.Parameter(torch.randn(1, 33, d) * 0.02)
        self.strip_cls = nn.Parameter(torch.zeros(1, 1, d))
        self.strip_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d, c.heads, c.feedforward, c.dropout, batch_first=True, norm_first=True
            ),
            2,
            enable_nested_tensor=False,
        )
        self.pair = mlp(4 * d + 4, d, d)
        self.types = nn.Linear(d, len(class_mapping(c.active_bonds)))
        self.direction = nn.Linear(d, 2)

    def chunk(self, feature, states, coords, sub):
        a, b = sub.unbind(-1)
        p, q = coords[a], coords[b]
        delta = q - p
        length = delta.norm(dim=-1).clamp_min(1e-5)
        normal = torch.stack((-delta[:, 1], delta[:, 0]), -1) / length[:, None]
        along = torch.linspace(0, 1, 32, device=coords.device)
        center = p[:, None, :] + along[None, :, None] * delta[:, None, :]
        scale = coords.new_tensor([feature.shape[-1], feature.shape[-2]])
        grid = (
            center[:, :, None, :]
            + normal[:, None, None, :]
            * torch.arange(-2, 3, device=coords.device)[None, None, :, None]
            / scale
        )
        samples = F.grid_sample(
            feature.float(),
            (grid * 2 - 1).reshape(1, len(sub) * 32, 5, 2).float(),
            align_corners=False,
        )
        samples = (
            samples[0]
            .reshape(feature.shape[1], len(sub), 32, 5)
            .permute(1, 0, 2, 3)
            .to(states.dtype)
        )
        x = self.strip_cnn(samples).permute(0, 2, 1, 3).flatten(2)
        x = self.strip_project(x)
        x = torch.cat((self.strip_cls.expand(len(sub), -1, -1), x), 1) + self.strip_position
        line = self.strip_encoder(x)[:, 0]
        geometry = torch.cat((delta, length[:, None], length.log()[:, None]), -1)
        pair = self.pair(
            torch.cat((states[a], states[b], states[a] * states[b], line, geometry), -1)
        )
        return self.types(pair), self.direction(pair)

    def forward(self, features, states, coords, image_index=0):
        pairs = torch.triu_indices(len(coords), len(coords), 1, device=coords.device).T
        states = self.context(states[None])[0]
        types = []
        directions = []
        if not len(pairs):
            return {
                "pairs": pairs,
                "types": states.new_empty((0, self.types.out_features)),
                "direction": states.new_empty((0, 2)),
            }
        for sub in pairs.split(512):
            args = (features[0][image_index : image_index + 1], states, coords, sub)
            t, d = (
                checkpoint(self.chunk, *args, use_reentrant=False)
                if self.training and self.checkpointing
                else self.chunk(*args)
            )
            types.append(t)
            directions.append(d)
        return {"pairs": pairs, "types": torch.cat(types), "direction": torch.cat(directions)}


def repeat_vocabulary(config):
    """A fixed output alphabet; never derived from held-out labels."""
    symbols = tuple(config.repeat_symbols)
    if len(set(symbols)) != len(symbols) or any(
        not isinstance(s, str) or not s or s.isdecimal() for s in symbols
    ):
        raise ValueError("Repeat symbols must be unique nonnumeric strings")
    return (None, *(str(i) for i in range(1, config.max_repeat_count + 1)), *symbols)


class RepeatPredictor(nn.Module):
    """Set prediction of visible repeat text and membership of atom queries."""

    def __init__(self, c):
        super().__init__()
        d = c.hidden_dim
        self.queries = nn.Embedding(c.repeat_queries, d)
        self.position = mlp(2, d, d)
        self.attention = nn.MultiheadAttention(d, c.heads, c.dropout, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.text = nn.Linear(d, len(repeat_vocabulary(c)))
        self.member_query = nn.Linear(d, d)
        self.member_atom = nn.Linear(d, d)

    def forward(self, features, states):
        feature = features[0]
        height, width = feature.shape[-2:]
        feature = F.adaptive_avg_pool2d(feature, (min(height, 32), min(width, 32)))
        height, width = feature.shape[-2:]
        y = (torch.arange(height, device=feature.device, dtype=feature.dtype) + 0.5) / height
        x = (torch.arange(width, device=feature.device, dtype=feature.dtype) + 0.5) / width
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        memory = feature.flatten(2).transpose(1, 2) + self.position(
            torch.stack((xx, yy), -1).reshape(1, -1, 2)
        )
        query = self.queries.weight[None].expand(len(feature), -1, -1)
        query = self.norm(query + self.attention(query, memory, memory, need_weights=False)[0])
        members = torch.einsum(
            "bkd,bqd->bkq", self.member_query(query), self.member_atom(states)
        ) / math.sqrt(states.shape[-1])
        return {"text": self.text(query), "members": members}


class AtomSeekModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        d = config.hidden_dim
        class_mapping(config.active_bonds)
        if config.queries < config.max_nodes:
            raise ValueError("Queries cannot be below node capacity")
        self.backbone = VisualBackbone(config)
        self.query = nn.Embedding(config.queries, d)

        def grid(count):
            columns = math.ceil(math.sqrt(count))
            rows = math.ceil(count / columns)
            x = (torch.arange(columns) + 0.5) / columns
            y = (torch.arange(rows) + 0.5) / rows
            return torch.stack(torch.meshgrid(x, y, indexing="xy"), -1).reshape(-1, 2)[:count]

        guided = min(config.heatmap_queries, config.queries) if config.heatmap_guidance else 0
        # Each fallback bank spans the full canvas, rather than the bottom half of a 256-grid.
        reference = (
            torch.cat((grid(guided), grid(config.queries - guided)), 0)
            if 0 < guided < config.queries
            else grid(config.queries)
        )
        self.references = nn.Parameter(inverse_sigmoid(reference))
        self.position = mlp(2, d, d)
        self.layers = nn.ModuleList(
            [PointDecoderLayer(config) for _ in range(config.decoder_layers)]
        )
        self.classes = nn.Linear(d, NODE_CLASSES)
        self.coordinates = nn.ModuleList([mlp(d, d, 2) for _ in self.layers])
        for coord in self.coordinates:
            nn.init.zeros_(coord[-1].weight)
            nn.init.zeros_(coord[-1].bias)
        self.heatmap = nn.Sequential(nn.Conv2d(d, d, 3, padding=1), nn.GELU(), nn.Conv2d(d, 1, 1))
        nn.init.constant_(self.heatmap[-1].bias, -2.19)
        self.heatmap_offset = nn.Conv2d(d, 2, 1)
        self.proposal_content = nn.Linear(d, d)
        self.dn_embedding = nn.Embedding(NODE_CLASSES, d)
        self.direct_text = NodeTextDecoder(config)
        self.bonds = (BondPredictor if config.strip_bonds else MeanBondPredictor)(config)
        self.repeats = RepeatPredictor(config)

    def denoising(self, targets, device):
        b = len(targets)
        n = max(len(t["coords"]) for t in targets)
        g = self.config.dn_groups
        coords = torch.full((b, g * n, 2), 0.5, device=device)
        classes = torch.full((b, g * n), BACKGROUND_CLASS, device=device, dtype=torch.long)
        valid = torch.zeros((b, g * n), device=device, dtype=torch.bool)
        gold = coords.clone()
        for i, t in enumerate(targets):
            for j in range(g):
                sl = slice(j * n, j * n + len(t["coords"]))
                gold[i, sl] = t["coords"].to(device)
                classes[i, sl] = t["classes"].to(device)
                valid[i, sl] = True
        coords = (gold + (torch.rand_like(gold) * 2 - 1) * self.config.dn_noise).clamp(0.001, 0.999)
        noisy = classes.clone()
        corrupt = (torch.rand_like(coords[..., 0]) < 0.2) & valid
        noisy[corrupt] = torch.randint(BACKGROUND_CLASS, (int(corrupt.sum()),), device=device)
        total = self.config.queries + g * n
        mask = torch.zeros((total, total), device=device, dtype=torch.bool)
        mask[: self.config.queries, self.config.queries :] = True
        for j in range(g):
            start = self.config.queries + j * n
            mask[start : start + n, self.config.queries :] = True
            mask[start : start + n, start : start + n] = False
        return (
            self.dn_embedding(noisy),
            coords,
            mask,
            {"coords": gold, "classes": classes, "valid": valid},
        )

    def forward(self, images, targets=None, denoising=False):
        features = self.backbone(images)
        b = len(images)
        state = self.query.weight[None].expand(b, -1, -1)
        reference = self.references.sigmoid()[None].expand(b, -1, -1)
        heatmap = self.heatmap(features[0])
        offsets = self.heatmap_offset(features[0]).sigmoid()
        if self.config.heatmap_guidance:
            k = min(self.config.heatmap_queries, self.config.queries)
            h, w = heatmap.shape[-2:]
            prob = heatmap[:, 0].sigmoid()
            peaks = prob.eq(F.max_pool2d(prob[:, None], 3, 1, 1)[:, 0])
            scores, indices = prob.masked_fill(~peaks, -1).flatten(1).topk(min(k, h * w), dim=1)
            off = offsets.flatten(2).gather(2, indices[:, None].expand(-1, 2, -1)).transpose(1, 2)
            xy = (torch.stack((indices % w, indices // w), -1) + off) / off.new_tensor([w, h])
            content = (
                features[0]
                .flatten(2)
                .gather(2, indices[:, None].expand(-1, features[0].shape[1], -1))
                .transpose(1, 2)
            )
            count = indices.shape[1]
            valid = scores >= 0
            reference = torch.cat(
                (
                    torch.where(valid[:, :, None], xy.detach(), reference[:, :count]),
                    reference[:, count:],
                ),
                1,
            )
            state = torch.cat(
                (
                    state[:, :count] + self.proposal_content(content) * valid[:, :, None],
                    state[:, count:],
                ),
                1,
            )
        mask = None
        dn_gold = None
        padding_mask = None
        if denoising and targets and self.config.dn_groups:
            ds, dr, mask, dn_gold = self.denoising(targets, images.device)
            state = torch.cat((state, ds), 1)
            reference = torch.cat((reference, dr), 1)
            padding_mask = torch.cat(
                (
                    torch.zeros(b, self.config.queries, device=images.device, dtype=torch.bool),
                    ~dn_gold["valid"],
                ),
                dim=1,
            )
        outputs = []
        dn_outputs = []
        for index, layer in enumerate(self.layers):
            state = (
                checkpoint(
                    layer,
                    state,
                    self.position(reference),
                    reference,
                    features,
                    mask,
                    padding_mask,
                    use_reentrant=False,
                )
                if self.training and self.config.gradient_checkpointing
                else layer(state, self.position(reference), reference, features, mask, padding_mask)
            )
            coords = (inverse_sigmoid(reference) + self.coordinates[index](state)).sigmoid()
            result = {"logits": self.classes(state), "coords": coords, "states": state}
            outputs.append({k: v[:, : self.config.queries] for k, v in result.items()})
            if dn_gold is not None:
                dn_outputs.append({k: v[:, self.config.queries :] for k, v in result.items()})
            reference = coords.detach()
        return {
            **outputs[-1],
            "aux": outputs[:-1],
            "features": features,
            "dn": dn_outputs,
            "dn_gold": dn_gold,
            "heatmap": heatmap,
            "heatmap_offset": offsets,
            "repeats": self.repeats(features, outputs[-1]["states"]),
        }
