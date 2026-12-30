# Training and evaluation

The training and inference packages use the same `swin_mol_json` model classes.
This repository starts training only when you explicitly run `atomseek train`;
it does not install services or control other processes.

## Configure a run

1. Prepare your data using the [manifest guide](data-format.md).
2. Edit `configs/train.json`. Relative paths resolve against the config file.
3. Set `devices` to visible device identifiers, for example `["0"]` or `["0","1"]`.
4. Choose `global_microbatch`, `accumulation`, and `effective_batch` such that
   `effective_batch = global_microbatch × accumulation`. The global microbatch
   must divide evenly across devices.
5. Set `max_steps`, `budget_seconds`, and checkpoint interval. The first reached
   step or time limit ends the run. A small time reserve is kept for checkpointing.

The `"release"` model uses 256 heatmap-guided queries and accepts up to 256
nodes. The default input size is 384 pixels, including for 768-pixel source
images. Set `initial_weights` separately to initialize from a checkpoint.

For mixed training, `configs/train-drug5.json` assigns 5% of draws to
`drug5` and 20% to `chemdraw`. The optional `source_sampling` map must name
every training `dataset_source` exactly once, with nonnegative probabilities
summing to one. Omit it for sample-count-proportional sampling. To replicate
the large-molecule validation split, reserve 500 distinct Drug-5 molecules
with 129–256 nodes for validation and exclude all renderings of those molecules
from training. The data and split manifest are distributed separately.

`model` defaults to `"release"`.
You may instead supply a model object or the path to a model JSON file. The
training vocabulary determines the character-head size. A small `backbone: "test"`
configuration exists for pipeline tests and has no released recognition weights.

```bash
atomseek train --config configs/train.json --dry-run
atomseek train --config configs/train.json
```

Dry-run validates indexed-data checksums, batch settings, node/text/repeat
capacity, and active bond types without initializing CUDA or a training process.
Training uses PyTorch's distributed launcher, including for a single device.
The full model is intended for CUDA; CPU mode is useful for tiny pipeline tests.

## Initialization and fine-tuning

`initial_weights: null` initializes a fresh random model. To fine-tune, set
`initial_weights` to an authorized full model/EMA `.safetensors` file and use
its matching vocabulary and architecture. Loading is strict. A fresh fine-tuning
run creates a new optimizer and schedule; this differs from full-state resume.
The implementation retains explicit legacy-to-14-bond head expansion.

## Checkpoints and resume

Each snapshot contains model weights, EMA weights, optimizer state, per-rank RNG,
committed sampler cursors, model/configuration metadata, and file checksums.
`latest.json` points to the latest complete checkpoint. Incomplete writes are not
published as complete checkpoints.

```bash
atomseek train --config configs/train.json \
  --resume runs/atomseek/checkpoints/paused_step_0001000
```

Resume requires the latest checkpoint, the same configuration, matching training
source fingerprints, unchanged indexed data, and the original time budget. It
restores full state rather than resetting the optimizer or sampler. Config,
source, dataset, or device-count changes require an explicitly prepared new run;
there is no automatic checkpoint migration service.

The launcher owns a `.launch.lock` file for the lifetime of the run. If a machine
crash leaves a stale lock, first verify that the original run is stopped, then
remove that run's lock before resuming. Do not remove an active run's lock.

Run outputs include `history.jsonl`, `status.json`, checkpoints, and generated
`model.json`, `characters.json`, and `inference.json` for subsequent inference.

## Evaluate

```bash
atomseek evaluate --data data/prepared --split valid \
  --config runs/atomseek/inference.json \
  --weights runs/atomseek/checkpoints/completed_step_0100000/ema.safetensors \
  --output results/validation.json
```

The report includes strict/soft graph accuracy and invalid counts. All samples
remain in the denominator, including invalid predictions. Per-sample predictions
and comparisons are written beside the report as `.predictions.jsonl`. Evaluation
uses displayed postprocessing that preserves surviving original bond types;
soft equivalence is defined in `swin_mol_json.soft`. It does not silently select
checkpoints or alter labels. Evaluation manifests and molecules should be held
out from training according to your intended scientific protocol.
