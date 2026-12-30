"""Set matching, directed bonds and box-free autoregressive literal text."""

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from .schema import BACKGROUND_CLASS, LABEL_CLASS, label_text
from .registry import class_mapping, BONDS
from .model import repeat_vocabulary


class Criterion:
    def __init__(self, model, vocabulary, bond_counts=None):
        self.model = model
        self.vocabulary = vocabulary
        self.mapping = class_mapping(model.config.active_bonds)
        counts = {
            int(k): v
            for k, v in (bond_counts or {1: 384127, 2: 136214, 3: 865, 5: 8255, 6: 8643}).items()
        }
        self.bond_weights = [0.1] + [
            min(5.0, (counts.get(1, 1) / max(counts.get(t, 0), 1)) ** 0.5) for t in self.mapping[1:]
        ]

    def repeat_loss(self, output, targets, matches):
        prediction = output["repeats"]
        logits = prediction["text"]
        membership = prediction["members"]
        vocabulary = repeat_vocabulary(self.model.config)
        values = []
        for batch, (target, (pred, gt)) in enumerate(zip(targets, matches)):
            brackets = target.get("brackets", target.get("graph", {}).get("brackets", []))
            if len(brackets) > logits.shape[1]:
                raise ValueError("Repeat query capacity exceeded")
            classes = torch.zeros(logits.shape[1], device=logits.device, dtype=torch.long)
            masks = torch.zeros_like(membership[batch], dtype=torch.float32)
            inverse = dict(zip(gt.detach().cpu().tolist(), pred.detach().cpu().tolist()))
            if brackets:
                text_ids = torch.tensor(
                    [vocabulary.index(b["repeat"]) for b in brackets], device=logits.device
                )
                gold = torch.zeros((len(brackets), membership.shape[-1]), device=logits.device)
                for index, bracket in enumerate(brackets):
                    gold[index, [inverse[i] for i in bracket["atoms"]]] = 1
                probabilities = membership[batch].float().sigmoid()
                bce = F.binary_cross_entropy_with_logits(
                    membership[batch, :, None, :].float().expand(-1, len(brackets), -1),
                    gold[None].expand(logits.shape[1], -1, -1),
                    reduction="none",
                ).mean(-1)
                dice = 1 - (2 * torch.einsum("kq,nq->kn", probabilities, gold) + 1) / (
                    probabilities.sum(-1)[:, None] + gold.sum(-1)[None] + 1
                )
                cost = -logits[batch].float().softmax(-1)[:, text_ids] + bce + dice
                rows, cols = linear_sum_assignment(cost.detach().cpu().numpy())
                rows = torch.as_tensor(rows, device=logits.device)
                cols = torch.as_tensor(cols, device=logits.device)
                classes[rows] = text_ids[cols]
                masks[rows] = gold[cols]
            weights = logits.new_ones(logits.shape[-1])
            weights[0] = 0.15
            classification = F.cross_entropy(logits[batch], classes, weight=weights)
            # Sparse memberships need explicit positive weighting and a Dice term.
            member = F.binary_cross_entropy_with_logits(
                membership[batch].float(), masks.float(), pos_weight=membership.new_tensor(10.0)
            )
            positive = classes != 0
            if positive.any():
                p = membership[batch, positive].float().sigmoid()
                g = masks[positive].float()
                member = (
                    member + (1 - (2 * (p * g).sum(-1) + 1) / (p.sum(-1) + g.sum(-1) + 1)).mean()
                )
            values.append(classification + member)
        return torch.stack(values).mean()

    def match(self, output, targets):
        matches = []
        for i, t in enumerate(targets):
            classes = t["classes"].to(output["logits"].device)
            xy = t["coords"].to(output["coords"].device)
            cost = -2 * output["logits"][i].float().softmax(-1)[:, classes] + 5 * torch.cdist(
                output["coords"][i].float(), xy.float(), p=1
            )
            a, b = linear_sum_assignment(cost.detach().cpu().numpy())
            matches.append(
                (
                    torch.as_tensor(a, device=classes.device),
                    torch.as_tensor(b, device=classes.device),
                )
            )
        return matches

    def node_losses(self, output, targets, matches):
        device = output["logits"].device
        gold = torch.full(
            output["logits"].shape[:2], BACKGROUND_CLASS, device=device, dtype=torch.long
        )
        coords = []
        for i, ((p, g), t) in enumerate(zip(matches, targets)):
            gold[i, p] = t["classes"].to(device)[g]
            coords.append(F.l1_loss(output["coords"][i, p], t["coords"].to(device)[g]))
        weights = output["logits"].new_ones(output["logits"].shape[-1])
        weights[-1] = 0.1
        zero = output["logits"].sum() * 0
        classification = F.cross_entropy(
            output["logits"].transpose(1, 2), gold, weight=weights, reduction="none"
        )
        classification = (classification.sum(-1) / weights[gold].sum(-1).clamp_min(1e-8)).mean()
        return {
            "node": classification,
            "coordinate": torch.stack(coords).mean() if coords else zero,
        }

    def __call__(self, output, targets, images, epoch=0):
        matches = self.match(output, targets)
        loss = self.node_losses(output, targets, matches)
        device = images.device
        type_losses = []
        direction_losses = []
        for i, ((pred, gt), target) in enumerate(zip(matches, targets)):
            coords = output["coords"][i, pred]
            states = output["states"][i, pred]
            edge = self.model.bonds(output["features"], states, coords, i)
            local = {int(g): j for j, g in enumerate(gt.tolist())}
            gold = {}
            directional_loss = output["states"][i].sum() * 0
            for a, b, t in target["bonds"].tolist():
                a, b = local[a], local[b]
                key = tuple(sorted((a, b)))
                gold[key] = (
                    self.mapping.index(t),
                    0 if a == key[0] else 1,
                    BONDS[t].direction != "undirected",
                )
            if len(edge["pairs"]):
                values = [gold.get(tuple(pair), (0, 0, False)) for pair in edge["pairs"].tolist()]
                type_target = torch.tensor([v[0] for v in values], device=device)
                type_losses.append(
                    F.cross_entropy(
                        edge["types"], type_target, weight=images.new_tensor(self.bond_weights)
                    )
                )
                directional = torch.tensor([v[2] for v in values], device=device, dtype=torch.bool)
                if directional.any():
                    directional_loss = F.cross_entropy(
                        edge["direction"][directional],
                        torch.tensor([v[1] for v in values], device=device)[directional],
                    )
            else:
                type_losses.append(output["states"][i].sum() * 0)
            direction_losses.append(directional_loss)
        zero = output["logits"].sum() * 0
        loss["bond"] = torch.stack(type_losses).mean() if type_losses else zero
        loss["direction"] = torch.stack(direction_losses).mean() if direction_losses else zero
        loss["character"] = self.character_loss(output, targets, matches)
        aux = []
        for item in output["aux"]:
            partial = self.node_losses(item, targets, self.match(item, targets))
            aux.append(partial["node"] + 5 * partial["coordinate"])
        loss["auxiliary"] = torch.stack(aux).mean() if aux else zero
        dn = []
        if output["dn_gold"] is not None:
            gold = output["dn_gold"]
            mask = gold["valid"]
            for item in output["dn"]:
                dn.append(
                    torch.stack(
                        [
                            F.cross_entropy(item["logits"][i, mask[i]], gold["classes"][i, mask[i]])
                            + 5 * F.l1_loss(item["coords"][i, mask[i]], gold["coords"][i, mask[i]])
                            for i in range(len(targets))
                        ]
                    ).mean()
                )
        loss["denoising"] = torch.stack(dn).mean() if dn else zero
        loss["repeat"] = self.repeat_loss(output, targets, matches)
        loss.update(self.heatmap_losses(output, targets))
        loss["total"] = (
            loss["heatmap"]
            + loss["offset"]
            + loss["node"]
            + 5 * loss["coordinate"]
            + loss["character"]
            + 2 * loss["bond"]
            + loss["direction"]
            + 0.5 * loss["auxiliary"]
            + loss["denoising"]
            + loss["repeat"]
        )
        if not torch.isfinite(loss["total"]):
            raise FloatingPointError("Non-finite graph loss")
        return loss

    def character_loss(self, output, targets, matches):
        # Supervise literal Mol-JSON text on LABEL_CLASS nodes, even with no box.
        # Ordinary elements and semantic colour/port markers use node classification.
        states = []
        coords = []
        images = []
        texts = []
        device = output["states"].device
        for batch, ((pred, gt), target) in enumerate(zip(matches, targets)):
            mask = target["classes"].to(device)[gt].eq(LABEL_CLASS)
            selected = gt[mask].tolist()
            if not selected:
                continue
            symbols = target.get("symbols", target.get("graph", {}).get("symbols"))
            if symbols is None:
                raise ValueError("Direct text supervision requires Mol-JSON symbols")
            states.append(output["states"][batch, pred[mask]])
            coords.append(output["coords"][batch, pred[mask]])
            images.extend([batch] * len(selected))
            texts.extend(label_text(symbols[g]) for g in selected)
        zero = output["logits"].sum() * 0
        if not states:
            return zero
        states = torch.cat(states)
        coords = torch.cat(coords)
        image_ids = torch.tensor(images, device=device, dtype=torch.long)
        per_image = [[] for _ in targets]
        head = self.model.direct_text
        for start in range(0, len(texts), head.chunk_size):
            sl = slice(start, start + head.chunk_size)
            inputs, gold = head.tokens.teacher_batch(
                texts[sl], self.vocabulary, head.max_length, device
            )
            logits = head.teacher_logits(
                output["features"], states[sl], coords[sl], image_ids[sl], inputs
            )
            values = F.cross_entropy(
                logits.float().transpose(1, 2), gold, ignore_index=head.tokens.pad, reduction="none"
            )
            values = values.sum(1) / gold.ne(head.tokens.pad).sum(1)
            for value, batch in zip(values, images[sl]):
                per_image[batch].append(value)
        return torch.stack([torch.stack(v).mean() if v else zero for v in per_image]).mean()

    def heatmap_losses(self, output, targets):
        logits = output["heatmap"].float()
        b, _, h, w = logits.shape
        gold = torch.zeros_like(logits)
        offset = []
        positives = []
        yy, xx = torch.meshgrid(
            torch.arange(h, device=logits.device),
            torch.arange(w, device=logits.device),
            indexing="ij",
        )
        for i, t in enumerate(targets):
            xy = t["coords"].to(logits.device) * logits.new_tensor([w, h])
            ij = xy.floor().long()
            ij[:, 0].clamp_(0, w - 1)
            ij[:, 1].clamp_(0, h - 1)
            for point in ij:
                g = torch.exp(-((xx - point[0]) ** 2 + (yy - point[1]) ** 2) / (2 * 1.5**2))
                gold[i, 0] = torch.maximum(gold[i, 0], g)
            offset.append(
                F.smooth_l1_loss(
                    output["heatmap_offset"][i, :, ij[:, 1], ij[:, 0]].T.float(),
                    (xy - ij).clamp(0, 1),
                )
            )
            positives.append(max(1, len(xy)))
        p = logits.sigmoid().clamp(1e-5, 1 - 1e-5)
        pos = gold.eq(1)
        # Every objective is an image mean, so DDP/accumulation and tail weights
        # remain exact when microbatches have different node-count distributions.
        per_image = (
            -(torch.log(p) * (1 - p) ** 2 * pos + torch.log1p(-p) * p**2 * (1 - gold) ** 4 * (~pos))
            .flatten(1)
            .sum(1)
        )
        focal = (per_image / logits.new_tensor(positives)).mean()
        return {"heatmap": focal, "offset": torch.stack(offset).mean()}
