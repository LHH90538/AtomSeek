"""Explicit append-only bond-head migration, including AdamW moments.

Does not rewrite checkpoints or relax the trainer's provenance/resume checks.
"""

import copy
import torch


def expand_state(state, old_channels, new_channels, heads):
    """Return state with new output rows; heads maps parameter names to residual flags.

    Existing rows are exact. New main logits start at -12 (zero weights),
    while new additive visual residuals start at zero.
    """
    old_channels, new_channels = list(old_channels), list(new_channels)
    if new_channels[: len(old_channels)] != old_channels or len(set(new_channels)) != len(
        new_channels
    ):
        raise ValueError("Bond migration must append unique channels without renumbering")
    result = dict(state)
    for name, residual in heads.items():
        value = state[name]
        if value.ndim not in (1, 2) or value.shape[0] != len(old_channels):
            raise ValueError(f"Unexpected bond parameter shape: {name}")
        target = value.new_zeros((len(new_channels), *value.shape[1:]))
        if value.ndim == 1 and not residual:
            target.fill_(-12)
        target[: len(old_channels)].copy_(value)
        result[name] = target
    return result


def expand_optimizer(optimizer, parameter_names, old_state, new_state):
    """Preserve groups/steps/old moments and zero only appended AdamW rows.

    parameter_names must follow the original optimizer's group/parameter order.
    The caller builds this order from the original model, never state_dict order.
    """
    result = copy.deepcopy(optimizer)
    ids = [i for group in result["param_groups"] for i in group["params"]]
    if len(ids) != len(parameter_names) or len(set(parameter_names)) != len(parameter_names):
        raise ValueError("Optimizer parameter names do not match groups")
    for identifier, name in zip(ids, parameter_names):
        before, after = old_state[name], new_state[name]
        if before.shape == after.shape:
            continue
        if (
            before.ndim < 1
            or after.shape[1:] != before.shape[1:]
            or after.shape[0] < before.shape[0]
        ):
            raise ValueError(f"Unsupported optimizer parameter expansion: {name}")
        for key, value in result["state"].get(identifier, {}).items():
            if key == "step" or not torch.is_tensor(value):
                continue
            if value.shape != before.shape:
                raise ValueError(f"Unexpected optimizer state shape: {name}/{key}")
            expanded = value.new_zeros(after.shape)
            expanded[: before.shape[0]].copy_(value)
            result["state"][identifier][key] = expanded
    return result


def upgrade_mol_json_state(state, old_active, new_active):
    return expand_state(
        state,
        [None, *old_active],
        [None, *new_active],
        {"bonds.types.weight": False, "bonds.types.bias": False},
    )
