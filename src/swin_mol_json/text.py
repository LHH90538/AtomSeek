"""Node-conditioned text generation from shared visual features, without boxes.

Local feature grids at four scales retain detail near each node. A pooled full
image memory supplies context outside those grids. No raw image is cropped and
no target/predicted text rectangle is used. Coordinates are detached so character
supervision cannot move the graph's coordinate anchors.
"""

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TextTokens:
    """Preserve the old character IDs; append BOS/EOS, reserve 0 for padding."""

    base_classes: int
    pad: int = 0
    unknown: int = 1

    @property
    def bos(self):
        return self.base_classes

    @property
    def eos(self):
        return self.base_classes + 1

    @property
    def size(self):
        return self.base_classes + 2

    def teacher_batch(self, texts, vocabulary, max_length, device):
        if len(vocabulary.tokens) != self.base_classes:
            raise ValueError("Character vocabulary differs from the direct text head")
        encoded = [vocabulary.encode(text) for text in texts]
        if any(not ids or len(ids) > max_length or any(i < 2 for i in ids) for ids in encoded):
            raise ValueError("Empty, overlength or unknown-character text target")
        width = max(len(ids) for ids in encoded) + 1
        inputs = torch.full((len(texts), width), self.pad, device=device, dtype=torch.long)
        targets = inputs.clone()
        for row, ids in enumerate(encoded):
            inputs[row, : len(ids) + 1] = torch.tensor([self.bos, *ids], device=device)
            targets[row, : len(ids) + 1] = torch.tensor([*ids, self.eos], device=device)
        return inputs, targets


class NodeTextDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.hidden_dim
        self.tokens = TextTokens(config.character_classes)
        self.max_length = config.max_text_length
        self.chunk_size = config.text_chunk_size
        self.grid_height, self.grid_width = config.text_memory_grid
        self.radii = tuple(config.text_memory_radii)
        if len(self.radii) != 4 or min(self.grid_height, self.grid_width, self.chunk_size) < 1:
            raise ValueError("Direct text memory requires four scales and positive sizes")
        self.global_size = config.text_global_grid
        if self.global_size < 1:
            raise ValueError("Global text context must not be empty")
        self.embedding = nn.Embedding(self.tokens.size, d, padding_idx=self.tokens.pad)
        self.position = nn.Embedding(self.max_length + 1, d)
        self.node_condition = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d))
        self.anchor_condition = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.memory_position = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        self.level_embedding = nn.Embedding(5, d)
        self.memory_norm = nn.LayerNorm(d)
        layer = nn.TransformerDecoderLayer(
            d, config.heads, config.feedforward, config.dropout, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(
            layer, config.text_decoder_layers, norm=nn.LayerNorm(d)
        )
        self.classifier = nn.Linear(d, self.tokens.size)

    def memory(self, features, coords, batch_indices):
        """Sample shared maps once per source image, rather than duplicate maps per label."""
        coords = coords.detach().float()
        values, masks = [], []
        gy = torch.linspace(-1, 1, self.grid_height, device=coords.device)
        gx = torch.linspace(-1, 1, self.grid_width, device=coords.device)
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        template = torch.stack((xx, yy), -1)
        for level, (feature, radius) in enumerate(zip(features, self.radii)):
            # Horizontal labels get a wider field, while later scales cover the full image.
            grid = coords[:, None, None, :] + template[None] * coords.new_tensor(
                [radius, radius / 2]
            )
            chunks, order = [], []
            for batch in batch_indices.unique(sorted=True).tolist():
                selected = (batch_indices == batch).nonzero().flatten()
                sample_grid = grid[selected].reshape(1, -1, self.grid_width, 2)
                sampled = F.grid_sample(
                    feature[batch : batch + 1].float(),
                    sample_grid * 2 - 1,
                    align_corners=False,
                    padding_mode="zeros",
                )
                sampled = sampled[0].reshape(feature.shape[1], len(selected), -1).permute(1, 2, 0)
                chunks.append(sampled.to(feature.dtype))
                order.append(selected)
            inverse = torch.argsort(torch.cat(order))
            sampled = torch.cat(chunks)[inverse]
            absolute = grid.flatten(1, 2)
            relative = absolute - coords[:, None, :]
            position = self.memory_position(torch.cat((absolute, relative), -1).to(sampled.dtype))
            values.append(sampled + position + self.level_embedding.weight[level])
            masks.append(((absolute < 0) | (absolute > 1)).any(-1))
        feature = features[2]
        side = self.global_size
        pooled = F.adaptive_avg_pool2d(feature, (side, side)).flatten(2).transpose(1, 2)
        global_values = pooled[batch_indices]
        axis = (torch.arange(side, device=coords.device) + 0.5) / side
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        absolute = torch.stack((xx, yy), -1).reshape(1, -1, 2).expand(len(coords), -1, -1)
        position = self.memory_position(
            torch.cat((absolute, absolute - coords[:, None]), -1).to(feature.dtype)
        )
        values.append(global_values + position + self.level_embedding.weight[4])
        masks.append(torch.zeros(global_values.shape[:2], dtype=torch.bool, device=coords.device))
        return self.memory_norm(torch.cat(values, 1)), torch.cat(masks, 1)

    def decode(self, memory, memory_mask, states, coords, inputs, node_condition_scale=1.0):
        if inputs.shape[1] > self.max_length + 1:
            raise ValueError("Text prefix exceeds configured capacity")
        position = self.position(torch.arange(inputs.shape[1], device=inputs.device))
        condition = self.node_condition(states) * node_condition_scale + self.anchor_condition(
            coords.detach().to(states.dtype)
        )
        query = self.embedding(inputs) + position[None] + condition[:, None]
        causal = torch.ones(
            inputs.shape[1], inputs.shape[1], device=inputs.device, dtype=torch.bool
        ).triu(1)
        result = self.decoder(
            query,
            memory,
            tgt_mask=causal,
            tgt_key_padding_mask=inputs.eq(self.tokens.pad),
            memory_key_padding_mask=memory_mask,
        )
        return self.classifier(result)

    def teacher_logits(self, features, states, coords, batch_indices, inputs):
        memory, mask = self.memory(features, coords, batch_indices)
        return self.decode(memory, mask, states, coords, inputs)

    @torch.no_grad()
    def generate(
        self, features, states, coords, batch_indices, vocabulary, node_condition_scale=1.0
    ):
        """Generate text labels for each node.

        node_condition_scale: multiplier applied to the node_condition term
            inside decode() during inference only.  1.0 is the trained
            behaviour; values < 1.0 reduce the graph-state prior and let
            image cross-attention dominate, which helps on rare / unseen
            abbreviations whose node state has no meaningful content signal.
            teacher_logits (training) is unaffected.
        """
        if len(vocabulary.tokens) != self.tokens.base_classes:
            raise ValueError("Inference vocabulary differs from direct text head")
        result = []
        for start in range(0, len(states), self.chunk_size):
            sl = slice(start, start + self.chunk_size)
            state, xy = states[sl], coords[sl]
            memory, mask = self.memory(features, xy, batch_indices[sl])
            prefix = torch.full(
                (len(state), 1), self.tokens.bos, device=state.device, dtype=torch.long
            )
            done = torch.zeros(len(state), device=state.device, dtype=torch.bool)
            sequences, confidence = [], []
            # One extra step lets a maximum-length label emit EOS.
            for _ in range(self.max_length + 1):
                logits = self.decode(
                    memory, mask, state, xy, prefix, node_condition_scale=node_condition_scale
                )[:, -1].float()
                logits[:, [self.tokens.pad, self.tokens.bos]] = -torch.inf
                probabilities = logits.softmax(-1)
                score, token = probabilities.max(-1)
                token = torch.where(done, self.tokens.eos, token)
                sequences.append(token)
                confidence.append(score)
                done = done | token.eq(self.tokens.eos)
                prefix = torch.cat((prefix, token[:, None]), 1)
                if done.all():
                    break
            sequences = torch.stack(sequences, 1).tolist()
            scores = torch.stack(confidence, 1).tolist()
            for ids, scores in zip(sequences, scores):
                ended = self.tokens.eos in ids
                end = ids.index(self.tokens.eos) if ended else len(ids)
                ids = ids[:end]
                text = "".join(
                    vocabulary.tokens[i] if i != self.tokens.unknown else "�" for i in ids
                )
                status = (
                    "ok"
                    if ended and text and "�" not in text and len(ids) <= self.max_length
                    else "missing_eos"
                    if not ended
                    else "invalid_text"
                )
                result.append(
                    {
                        "text": text,
                        "status": status,
                        "confidence": sum(scores[: end + 1]) / max(1, end + 1),
                    }
                )
        return result
