# Model weights

Model weights are distributed separately and are not included in Git, wheels,
or source archives. Contact [the maintainer](https://github.com/LHH90538) for
availability and applicable weight terms. There is currently no anonymous
weight download promised by this repository.

The default architecture supports 256 nodes and guides all 256 queries
with heatmap peaks. Learned fallback positions remain available when peaks
are scarce. Weight shapes alone cannot identify the query split.

## Legacy EMA 814004

Use `--config configs/inference-ema814004.json` with `--weights` for this
checkpoint. It guides 128 of its 256 queries with heatmap peaks.

| Field | Value |
| --- | --- |
| Checkpoint | EMA 814004 |
| Input | RGB, 384-pixel aspect-preserving letterbox |
| Precision | FP32 inference |
| Queries / maximum nodes | 256 / 128 |
| Bond types | 1–14 |
| EMA SHA-256 | `a77722d84e65e05550e7759df8ec3a24f3c0ab7f43781c8c25e3547b3b1a7165` |

This records compatibility and artifact identity, not a benchmark result.
For another checkpoint, supply its model JSON and character vocabulary in your
inference configuration. Checkpoint metadata, when adjacent to weights, supplies
the step reported in predictions.

The code license does not grant redistribution or commercial rights to weights
or source datasets. Obtain and observe their respective terms separately.
