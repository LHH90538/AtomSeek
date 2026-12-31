"""DDP mixture training; hourly immutable snapshots are evaluated independently."""

import argparse
import copy
import datetime
import hashlib
import json
import math
import os
import random
import signal
import time
import traceback
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from safetensors.torch import load_file, save_file
from .model import AtomSeekModel, ModelConfig
from .bond_upgrade import upgrade_mol_json_state
from .registry import LEGACY_BONDS
from .losses import Criterion
from .mixture import Dataset, BatchSampler, collate, MultiScaleSchedule
from .data import Vocabulary, atomic_json, sha256
from .augmentation import validate_policy


class TrainingGraph(nn.Module):
    def __init__(self, model, vocabulary, bond_counts):
        super().__init__()
        self.model = model
        self.criterion = Criterion(model, vocabulary, bond_counts)

    def forward(self, images, targets, epoch):
        return self.criterion(self.model(images, targets, denoising=True), targets, images, epoch)


def learning_rate_ratio(config, started, now):
    """Retain the old schedule, or continue from an explicitly saved LR anchor.

    A budget extension must not implicitly reheat a nearly converged model.
    The saved optimizer ratio is continuous at the anchor and decays to the
    same floor at the explicitly authorized new deadline.
    """
    continuation = config.get("lr_continuation")
    if continuation:
        if continuation["version"] != "anchored-cosine-v1":
            raise ValueError("Unknown LR continuation")
        anchor, deadline, ratio = (
            float(continuation[k]) for k in ["anchor_at", "deadline_at", "anchor_ratio"]
        )
        floor = float(config["minimum_lr_ratio"])
        if (
            not all(math.isfinite(v) for v in [anchor, deadline, ratio, floor])
            or deadline <= anchor
            or not 0 <= floor <= ratio <= 1
        ):
            raise ValueError("Invalid LR continuation")
        progress = min(1.0, max(0.0, (now - anchor) / (deadline - anchor)))
        return floor + (ratio - floor) * 0.5 * (1 + math.cos(math.pi * progress))
    fraction = (now - started) / config["budget_seconds"]
    warm = config["warmup_fraction"]
    return min(1.0, max(1e-4, fraction / warm)) * (
        config["minimum_lr_ratio"]
        + (1 - config["minimum_lr_ratio"])
        * 0.5
        * (1 + math.cos(math.pi * min(1, max(0, (fraction - warm) / (1 - warm)))))
    )


def source_weights(config, audit):
    """Preserve the dataset pool order used to seed each source permutation."""
    pools = audit["source_sampling"]
    weights = config.get("source_sampling")
    if weights is None:
        return pools
    if not isinstance(weights, dict) or set(weights) != set(pools):
        raise ValueError("source_sampling must name every prepared training source exactly once")
    if any(
        type(w) not in (float, int) or not math.isfinite(w) or w < 0 for w in weights.values()
    ) or not math.isclose(sum(weights.values()), 1.0):
        raise ValueError("source_sampling must contain nonnegative probabilities summing to one")
    return {name: weights[name] for name in pools}


def validate_launch(config):
    if config.get("max_steps", 0) <= 0:
        raise ValueError("max_steps must be positive")
    if (
        not config.get("budget_seconds")
        or config["budget_seconds"] <= 0
        or not config.get("gpu_uuids")
    ):
        raise ValueError("A positive time budget and explicit device identifiers are required")
    if config["world_size"] != len(config["gpu_uuids"]):
        raise ValueError("GPU/world size mismatch")
    if len(set(config["gpu_uuids"])) != len(config["gpu_uuids"]):
        raise ValueError("Duplicate training GPU UUID")
    if config["global_microbatch"] * config["accumulation"] != config["effective_batch"]:
        raise ValueError("Effective batch mismatch")
    if config.get("multi_scale"):
        MultiScaleSchedule(config["multi_scale"], config["seed"])
    validate_policy(config.get("augmentation"))
    if config.get("lr_continuation"):
        learning_rate_ratio(config, 0, config["lr_continuation"]["anchor_at"])


def rng_state(device):
    n = np.random.get_state()
    return dict(
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        python=random.getstate(),
        numpy=dict(
            kind=n[0],
            state=torch.from_numpy(n[1].astype(np.int64)),
            position=n[2],
            has_gauss=n[3],
            cached=n[4],
        ),
    )


def restore_rng(r, device):
    torch.set_rng_state(r["torch"])
    random.setstate(r["python"])
    if device.type == "cuda" and r["cuda"] is not None:
        torch.cuda.set_rng_state(r["cuda"], device)
    n = r["numpy"]
    np.random.set_state(
        (
            n["kind"],
            n["state"].numpy().astype(np.uint32),
            n["position"],
            n["has_gauss"],
            n["cached"],
        )
    )


def train(config_path, resume=None):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate_launch(config)
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    if world != config["world_size"] or os.environ.get("CUDA_VISIBLE_DEVICES") != ",".join(
        config["gpu_uuids"]
    ):
        raise ValueError(
            "Launch using atomseek train so distributed settings match the configuration"
        )
    torch.set_num_threads(config["cpu_threads_per_rank"])
    use_cuda = config.get("device", "cuda") == "cuda"
    if use_cuda:
        torch.cuda.set_device(local)
    device = torch.device("cuda", local) if use_cuda else torch.device("cpu")
    torch.manual_seed(config["seed"] + rank)
    random.seed(config["seed"] + rank)
    np.random.seed(config["seed"] + rank)
    dist.init_process_group("nccl" if use_cuda else "gloo", timeout=datetime.timedelta(minutes=20))
    torch.backends.cuda.matmul.allow_tf32 = True
    run = Path(config["run"])
    run.mkdir(parents=True, exist_ok=True)
    ready = json.loads((Path(config["dataset"]) / "READY.json").read_text(encoding="utf-8"))
    audit_path = Path(config["dataset"]) / "audit.json"
    if sha256(audit_path) != ready["audit_sha256"]:
        raise ValueError("Dataset audit changed")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    vocabulary = Vocabulary.load(Path(config["dataset"]) / "characters.json")
    mc = ModelConfig.load(config["model"])
    mc.character_classes = len(vocabulary.tokens)
    mc.pretrained_path = None
    model = AtomSeekModel(mc).to(device)
    # A full resume checkpoint supplies every parameter, including expanded heads.
    if not resume:
        initial_path = config.get("initial_weights")
        initial = load_file(initial_path) if initial_path else None
    if not resume and initial is not None:
        rows = initial["bonds.types.bias"].shape[0]
        if rows != len(mc.active_bonds) + 1:
            if rows != len(LEGACY_BONDS) + 1:
                raise ValueError("Unknown initial bond vocabulary")
            initial = upgrade_mol_json_state(initial, LEGACY_BONDS, mc.active_bonds)
        model.load_state_dict(initial)
    encoder = list(model.backbone.encoder.parameters())
    ids = {id(p) for p in encoder}
    optimizer = torch.optim.AdamW(
        [
            dict(params=encoder, lr=config["lr_encoder"], base_lr=config["lr_encoder"]),
            dict(
                params=[p for p in model.parameters() if id(p) not in ids],
                lr=config["lr_heads"],
                base_lr=config["lr_heads"],
            ),
        ],
        weight_decay=config["weight_decay"],
    )
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    sampling = source_weights(config, audit)
    state = dict(next_microbatch=0, source_positions=dict.fromkeys(sampling, 0))
    step = 0
    code = {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")}
    resume_rng = None
    if resume:
        checkpoint = Path(resume)
        meta = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
        latest = json.loads((run / "latest.json").read_text(encoding="utf-8"))
        if checkpoint.resolve() != Path(latest["checkpoint"]).resolve():
            raise ValueError("Only the latest checkpoint may resume")
        if meta["code_sha256"] != code or meta["dataset_audit_sha256"] != ready["audit_sha256"]:
            raise ValueError("Pinned training code or dataset changed")
        if meta["config"] != config:
            raise ValueError("Resume configuration changed; explicit migration required")
        for name, digest in meta["files"].items():
            if sha256(checkpoint / name) != digest:
                raise ValueError("Checkpoint checksum mismatch")
        model.load_state_dict(load_file(str(checkpoint / "model.safetensors")))
        ema = {k: v.to(device) for k, v in load_file(str(checkpoint / "ema.safetensors")).items()}
        saved = torch.load(checkpoint / "training_state.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(saved["optimizer"])
        resume_rng = saved["rank_rng"][rank]
        restore_rng(resume_rng, device)
        state = meta["sampler_state"]
        step = meta["step"]
        started = meta["started_at"]
        deadline = meta["deadline_at"]
        if deadline - started != config["budget_seconds"]:
            raise ValueError("Resume cannot extend the deadline")
        if config.get("lr_continuation") and config["lr_continuation"]["deadline_at"] != deadline:
            raise ValueError("LR continuation deadline mismatch")
    else:
        if (run / "latest.json").exists():
            raise FileExistsError("Existing run requires explicit resume")
        clock = [time.time() if rank == 0 else None]
        dist.broadcast_object_list(clock, src=0)
        started = clock[0]
        deadline = started + config["budget_seconds"]
    wrapper = DistributedDataParallel(
        TrainingGraph(model, vocabulary, audit["splits"]["train"]["bonds"]),
        device_ids=[local] if use_cuda else None,
        find_unused_parameters=True,
    )
    training = Dataset(
        config["dataset"],
        image_size=config["image_size"],
        tight_crop_policy=config.get("tight_crop"),
        seed=config["seed"],
        augmentation_policy=config.get("augmentation"),
    )
    sampler = BatchSampler(
        config["dataset"],
        sampling,
        config["global_microbatch"],
        config["seed"],
        state,
        rank,
        world,
        multi_scale=config.get("multi_scale"),
    )
    loader = torch.utils.data.DataLoader(
        training,
        batch_sampler=sampler,
        num_workers=config["workers_per_rank"],
        collate_fn=collate,
        pin_memory=True,
        prefetch_factor=2 if config["workers_per_rank"] else None,
        multiprocessing_context="spawn" if config["workers_per_rank"] else None,
    )
    iterator = iter(loader)
    stop = {"requested": False}
    # DataLoader construction consumes a CPU base seed; restore committed RNG
    # after recreating the iterator, before the next model computation.
    if resume_rng is not None:
        restore_rng(resume_rng, device)
    for sig in [signal.SIGUSR1, signal.SIGTERM, signal.SIGINT]:
        signal.signal(sig, lambda *_: stop.update(requested=True))
    pids = [None] * world
    dist.all_gather_object(pids, os.getpid())
    if rank == 0:
        atomic_json(
            run / "config.json",
            {**config, "model": mc.dump(), "source_sampling": sampling, "code_sha256": code},
        )
        atomic_json(
            run / "started.json", dict(started_at=started, deadline_at=deadline, rank_pids=pids)
        )
    next_save = time.time() + config["checkpoint_every_seconds"]
    history = (
        (run / "history.jsonl").open("a", buffering=1, encoding="utf-8") if rank == 0 else None
    )

    def publish(status, **extra):
        if rank == 0:
            atomic_json(
                run / "status.json",
                dict(
                    state=status,
                    step=step,
                    samples_seen=step * config["effective_batch"],
                    started_at=started,
                    deadline_at=deadline,
                    active_wall_seconds=time.time() - started,
                    updated_at=time.time(),
                    rank_pids=pids,
                    source_positions=state["source_positions"],
                    multi_scale=config.get("multi_scale"),
                    **extra,
                ),
            )

    def snapshot(kind):
        local_rng = rng_state(device)
        rank_rng = [None] * world
        dist.all_gather_object(rank_rng, local_rng)
        checkpoint = run / "checkpoints" / f"{kind}_step_{step:07d}"
        if rank == 0:
            if checkpoint.exists():
                checkpoint = checkpoint.with_name(checkpoint.name + "_" + str(time.time_ns()))
            temporary = checkpoint.with_name(checkpoint.name + ".incomplete")
            temporary.mkdir(parents=True, exist_ok=False)
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
                str(temporary / "model.safetensors"),
            )
            save_file(
                {k: v.detach().cpu().contiguous() for k, v in ema.items()},
                str(temporary / "ema.safetensors"),
            )
            torch.save(
                dict(optimizer=optimizer.state_dict(), rank_rng=rank_rng),
                temporary / "training_state.pt",
            )
            meta = dict(
                step=step,
                kind=kind,
                started_at=started,
                deadline_at=deadline,
                sampler_state=state,
                config=config,
                model_config=mc.dump(),
                vocabulary=vocabulary.dump(),
                dataset_audit_sha256=ready["audit_sha256"],
                code_sha256=code,
                files={p.name: sha256(p) for p in temporary.iterdir()},
            )
            atomic_json(temporary / "metadata.json", meta)
            temporary.rename(checkpoint)
            atomic_json(
                run / "latest.json", dict(checkpoint=str(checkpoint), step=step, time=time.time())
            )
        dist.barrier()
        return checkpoint

    def verify_replicas(name):
        h = hashlib.sha256()
        for key, value in sorted(model.state_dict().items()):
            h.update(key.encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
        digests = [None] * world
        dist.all_gather_object(digests, h.hexdigest())
        if len(set(digests)) != 1:
            raise RuntimeError("Model replicas diverged")
        traces = [None] * world
        dist.all_gather_object(traces, resolution_trace)
        if any(t != traces[0] for t in traces):
            raise RuntimeError("Replica input size schedules diverged")
        if rank == 0:
            atomic_json(
                run / (name + ".json"),
                dict(step=step, replicas=digests, passed=True, input_size_traces=traces),
            )

    resumed_step = step
    resolution_trace = []
    tight_crop_trace = []
    augmentation_trace = []
    try:
        verify_replicas("initial_replicas")
        if not resume:
            snapshot("initial")
        while True:
            flag = torch.tensor(
                int(
                    stop["requested"]
                    or time.time() >= deadline - config.get("checkpoint_reserve_seconds", 30)
                    or step >= config["max_steps"]
                ),
                device=device,
            )
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            if flag.item():
                break
            wrapper.train()
            optimizer.zero_grad(set_to_none=True)
            losses = {}
            update_started = time.time()
            input_sizes = []
            if use_cuda:
                torch.cuda.reset_peak_memory_stats(device)
            lr = learning_rate_ratio(config, started, time.time())
            shared_lr = torch.tensor(lr, device=device, dtype=torch.float64)
            dist.broadcast(shared_lr, src=0)
            lr = shared_lr.item()
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * lr
            for micro in range(config["accumulation"]):
                images, targets = next(iterator)
                images = images.to(device, non_blocking=True)
                expected = (
                    sampler.multi_scale.size(state["next_microbatch"])
                    if sampler.multi_scale
                    else config["image_size"]
                )
                if tuple(images.shape[-2:]) != (expected, expected) or any(
                    t["input_size"] != expected for t in targets
                ):
                    raise ValueError(
                        "Input image size does not match committed microbatch schedule"
                    )
                if any(
                    t["sampling_state_after"]["next_microbatch"] != state["next_microbatch"] + 1
                    for t in targets
                ):
                    raise ValueError("Uncommitted sampling state")
                input_sizes.append(expected)
                if step < resumed_step + 20:
                    resolution_trace.append(
                        dict(microbatch=state["next_microbatch"], size=expected)
                    )
                    tight_crop_trace.append(
                        dict(
                            microbatch=state["next_microbatch"],
                            input_size=expected,
                            samples=[dict(id=t["id"], **t["tight_crop"]) for t in targets],
                        )
                    )
                    augmentation_trace.append(
                        dict(
                            microbatch=state["next_microbatch"],
                            samples=[dict(id=t["id"], **t["augmentation"]) for t in targets],
                        )
                    )
                with nullcontext() if micro == config["accumulation"] - 1 else wrapper.no_sync():
                    with (
                        torch.autocast("cuda", dtype=torch.bfloat16) if use_cuda else nullcontext()
                    ):
                        values = wrapper(images, targets, 2)
                    (values["total"] / config["accumulation"]).backward()
                for k, v in values.items():
                    losses[k] = losses.get(k, 0) + float(v.detach()) / config["accumulation"]
                state = copy.deepcopy(targets[0]["sampling_state_after"])
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite gradient")
            optimizer.step()
            step += 1
            with torch.no_grad():
                decay = min(config["ema_decay"], (1 + step + 12346) / (10 + step + 12346))
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        ema[k].lerp_(v.detach(), 1 - decay)
                    else:
                        ema[k].copy_(v)
            if step == resumed_step + 20:
                verify_replicas("after20_replicas")
                atomic_json(
                    run / f"tight_crop_first20_rank{rank}.json",
                    dict(
                        step=step,
                        rank=rank,
                        policy=config.get("tight_crop"),
                        trace=tight_crop_trace,
                    ),
                )
                atomic_json(
                    run / f"augmentation_first20_rank{rank}.json",
                    dict(
                        step=step,
                        rank=rank,
                        policy=config.get("augmentation"),
                        trace=augmentation_trace,
                    ),
                )
            if step % 10 == 0 or step == 1:
                names = sorted(losses)
                values = torch.tensor([losses[k] for k in names], device=device)
                dist.all_reduce(values)
                values /= world
                if rank == 0:
                    record = dict(
                        step=step,
                        time=time.time(),
                        losses=dict(zip(names, values.tolist())),
                        seconds_per_step=time.time() - update_started,
                        source_positions=state["source_positions"],
                        learning_rates=[g["lr"] for g in optimizer.param_groups],
                        image_size=input_sizes[-1],
                        input_sizes=input_sizes,
                        global_microbatch=config["global_microbatch"],
                        next_microbatch=state["next_microbatch"],
                        gpu_peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 1024**3
                        if use_cuda
                        else 0,
                        gpu_peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 1024**3
                        if use_cuda
                        else 0,
                    )
                    history.write(json.dumps(record) + "\n")
                    publish(
                        "training",
                        losses=record["losses"],
                        seconds_per_step=record["seconds_per_step"],
                        input_sizes=input_sizes,
                        next_microbatch=state["next_microbatch"],
                        gpu_peak_allocated_gib=record["gpu_peak_allocated_gib"],
                        gpu_peak_reserved_gib=record["gpu_peak_reserved_gib"],
                    )
                    print(json.dumps(record), flush=True)
            due = [time.time() >= next_save if rank == 0 else None]
            dist.broadcast_object_list(due, src=0)
            if due[0]:
                snapshot("periodic")
                next_save = time.time() + config["checkpoint_every_seconds"]
        kind = (
            "completed"
            if time.time() >= deadline - config.get("checkpoint_reserve_seconds", 30)
            or step >= config["max_steps"]
            else "paused"
        )
        snapshot(kind)
        publish(kind)
    except BaseException:
        publish("failed", traceback=traceback.format_exc())
        raise
    finally:
        if history:
            history.close()
        if hasattr(iterator, "_shutdown_workers"):
            iterator._shutdown_workers()
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--resume")
    a = p.parse_args()
    train(a.config, a.resume)
