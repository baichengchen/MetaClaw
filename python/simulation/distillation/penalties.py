"""Physics-residual penalty hooks for the mesh multiphysics surrogate.

These plug into :class:`~distillation.train.SurrogateTrainer` via its
``physical_penalty_hooks`` argument and are gated by ``physical_penalty_weights``
(family key ``"smoothness"`` / ``"passivity"``), exactly like the built-in
``constraint_penalty_hook``.  They are the concrete start of Section 4.4 of
``research/rf_generative_field_pretraining_design.md`` -- encoding EM physics as
soft constraints rather than hoping it emerges.

* :func:`field_smoothness_penalty_hook` -- graph-Laplacian (Dirichlet energy) of each
  predicted field over the mesh edges.  A weak, always-available proxy for the Helmholtz
  smoothness of near-fields; penalizes non-physical node-to-node roughness.
* :func:`passivity_penalty_hook` -- penalizes magnitude-bounded quantities (``|value| <=
  bound``, default ``1``) that exceed the bound, e.g. reflection-style scalar QoIs.  Opt-in
  and validity-gated through ``batch["physics_constraints"]["passivity"]``.

Reciprocity (``S = Sᵀ``) needs an S-matrix-structured QoI head, which the generic layout
does not yet expose, so it is intentionally omitted until S-parameter QoIs are wired.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

import torch
from torch import Tensor

from .train import _constraint_entries, _select_prediction


def field_smoothness_penalty_hook(
    outputs: Mapping[str, Any], batch: Mapping[str, Any]
) -> Optional[Mapping[str, Tensor]]:
    """Mean squared node-to-node field difference over mesh edges, per field."""

    edge_index = batch.get("edge_index")
    if edge_index is None:
        return None
    edges = torch.as_tensor(edge_index)
    if edges.ndim != 2 or edges.shape[0] != 2 or edges.shape[1] == 0:
        return None

    penalties: Dict[str, Tensor] = {}
    for name, prediction in outputs.get("fields", {}).items():
        mean = prediction["mean"]
        node_count = mean.shape[0]
        source = edges[0].to(mean.device).long()
        target = edges[1].to(mean.device).long()
        if node_count == 0 or int(source.max()) >= node_count or int(target.max()) >= node_count:
            continue
        difference = mean.index_select(0, source) - mean.index_select(0, target)
        value = difference.square().sum(dim=-1).mean()
        if torch.isfinite(value):
            penalties[f"smoothness_{name}"] = value
    return penalties or None


def passivity_penalty_hook(
    outputs: Mapping[str, Any], batch: Mapping[str, Any]
) -> Optional[Mapping[str, Tensor]]:
    """Penalize magnitude-bounded quantities that exceed their passive bound.

    Reads ``batch["physics_constraints"]["passivity"]`` entries, each of which must carry
    ``valid=True`` and ``units_consistent=True``.  Supported keys: ``head`` (an output head
    name), optional ``indices``, and optional ``bound`` (default ``1.0``).
    """

    constraints = batch.get("physics_constraints")
    if not isinstance(constraints, Mapping):
        return None

    penalties: Dict[str, Tensor] = {}
    for index, spec in enumerate(_constraint_entries(constraints.get("passivity"))):
        if spec.get("valid") is not True or spec.get("units_consistent") is not True:
            continue
        prediction = _select_prediction(outputs, str(spec.get("head", "")))
        if prediction is None:
            continue
        if spec.get("indices") is not None:
            prediction = prediction.index_select(
                0, torch.as_tensor(spec["indices"], device=prediction.device, dtype=torch.long)
            )
        bound = float(spec.get("bound", 1.0))
        if bound < 0:
            continue
        excess = (prediction.abs() - bound).clamp_min(0.0)
        value = excess.square().mean()
        if torch.isfinite(value):
            penalties[f"passivity_{index}"] = value
    return penalties or None


def physics_penalty_hooks() -> list:
    """Convenience bundle of the physics hooks for ``SurrogateTrainer``.

    The built-in ``constraint_penalty_hook`` is included first so explicit boundary /
    coupling / conservation constraints keep working alongside the physics residuals.
    """

    from .train import constraint_penalty_hook

    return [constraint_penalty_hook, field_smoothness_penalty_hook, passivity_penalty_hook]


__all__ = [
    "field_smoothness_penalty_hook",
    "passivity_penalty_hook",
    "physics_penalty_hooks",
]
