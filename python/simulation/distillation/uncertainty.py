"""Calibrated uncertainty aggregation and applicability-domain checks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class OODResult:
    is_ood: bool
    score: float
    reasons: Sequence[str]
    signals: Mapping[str, Any]
    applicability_domain: str
    recommended_escalation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_ood": self.is_ood,
            "score": self.score,
            "reasons": list(self.reasons),
            "signals": dict(self.signals),
            "applicability_domain": self.applicability_domain,
            "recommended_escalation": self.recommended_escalation,
        }


class EnsemblePredictor:
    """Deep-ensemble inference with aleatoric/epistemic decomposition."""

    def __init__(self, models: Sequence[nn.Module]) -> None:
        if not models:
            raise ValueError("EnsemblePredictor requires at least one model.")
        self.models = list(models)

    @torch.no_grad()
    def predict(self, batch: Mapping[str, Any]) -> Dict[str, Any]:
        was_training = [model.training for model in self.models]
        try:
            for model in self.models:
                model.eval()
            members = [model(batch) for model in self.models]
        finally:
            for model, training in zip(self.models, was_training):
                model.train(training)

        field_names = set(members[0].get("fields", {}))
        if any(set(member.get("fields", {})) != field_names for member in members[1:]):
            raise ValueError("All ensemble members must expose identical field heads.")

        prediction_fields: Dict[str, Dict[str, Tensor]] = {}
        uncertainty_fields: Dict[str, Dict[str, Tensor]] = {}
        for name in sorted(field_names):
            means = torch.stack([member["fields"][name]["mean"] for member in members])
            variances = torch.stack([member["fields"][name]["variance"] for member in members])
            prediction_fields[name], uncertainty_fields[name] = _decompose(means, variances)

        scalar_means = torch.stack([member["scalars"]["mean"] for member in members])
        scalar_variances = torch.stack([member["scalars"]["variance"] for member in members])
        prediction_scalars, uncertainty_scalars = _decompose(scalar_means, scalar_variances)

        node_embeddings = torch.stack([member["node_embeddings"] for member in members]).mean(dim=0)
        graph_embeddings = torch.stack([member["graph_embeddings"] for member in members]).mean(dim=0)
        return {
            "prediction": {"fields": prediction_fields, "scalars": prediction_scalars},
            "uncertainty": {"fields": uncertainty_fields, "scalars": uncertainty_scalars},
            "node_embeddings": node_embeddings,
            "graph_embeddings": graph_embeddings,
            "masks": dict(members[0].get("masks", {})),
            "ensemble_size": len(members),
        }


def _decompose(means: Tensor, aleatoric_variances: Tensor) -> tuple[Dict[str, Tensor], Dict[str, Tensor]]:
    ensemble_mean = means.mean(dim=0)
    aleatoric = aleatoric_variances.mean(dim=0).clamp_min(0.0)
    epistemic = means.var(dim=0, unbiased=False).clamp_min(0.0)
    total = aleatoric + epistemic
    prediction = {
        "mean": ensemble_mean,
        "variance": total,
        "log_variance": total.clamp_min(torch.finfo(total.dtype).tiny).log(),
    }
    uncertainty = {
        "aleatoric": aleatoric,
        "epistemic": epistemic,
        "total": total,
        "standard_deviation": total.sqrt(),
    }
    return prediction, uncertainty


class ConformalCalibrator:
    """Finite-sample split-conformal calibration for each output component."""

    def __init__(self, alpha: float = 0.1, normalized: bool = True) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be between zero and one.")
        self.alpha = float(alpha)
        self.normalized = bool(normalized)
        self.quantiles: Dict[str, Tensor] = {}
        self.sample_counts: Dict[str, List[int]] = {}

    @property
    def is_fitted(self) -> bool:
        return bool(self.quantiles)

    def fit(
        self,
        predictions: Mapping[str, Tensor],
        targets: Mapping[str, Tensor],
        standard_deviations: Optional[Mapping[str, Tensor]] = None,
        masks: Optional[Mapping[str, Tensor]] = None,
    ) -> "ConformalCalibrator":
        standard_deviations = standard_deviations or {}
        masks = masks or {}
        quantiles: Dict[str, Tensor] = {}
        sample_counts: Dict[str, List[int]] = {}
        for name, prediction in predictions.items():
            if name not in targets:
                continue
            target = targets[name].to(prediction)
            if prediction.shape != target.shape or prediction.ndim == 0:
                raise ValueError(f"Conformal tensors for {name!r} must share a non-scalar shape.")
            residual = (target - prediction).abs()
            if self.normalized:
                if name not in standard_deviations:
                    raise ValueError(f"Normalized conformal calibration requires std for {name!r}.")
                scale = standard_deviations[name].to(prediction).clamp_min(torch.finfo(prediction.dtype).eps)
                if scale.shape != prediction.shape:
                    raise ValueError(f"Standard deviation shape mismatch for {name!r}.")
                residual = residual / scale
            valid = torch.isfinite(residual)
            if name in masks:
                valid &= _broadcast_mask(masks[name], prediction)
            flattened = residual.reshape(-1, residual.shape[-1])
            valid_flat = valid.reshape_as(flattened)
            component_quantiles: List[Tensor] = []
            component_counts: List[int] = []
            for component in range(flattened.shape[-1]):
                scores = flattened[:, component][valid_flat[:, component]]
                count = int(scores.numel())
                if count == 0:
                    raise ValueError(
                        f"Conformal calibration for {name!r} component {component} has no valid samples."
                    )
                # Split-conformal finite-sample correction using the conservative
                # "higher" empirical quantile.
                rank = min(count, math.ceil((count + 1) * (1.0 - self.alpha)))
                component_quantiles.append(scores.sort().values[rank - 1])
                component_counts.append(count)
            quantiles[name] = torch.stack(component_quantiles).detach().cpu()
            sample_counts[name] = component_counts
        if not quantiles:
            raise ValueError("No overlapping finite prediction/target values were supplied for calibration.")
        self.quantiles = quantiles
        self.sample_counts = sample_counts
        return self

    def interval(
        self,
        name: str,
        mean: Tensor,
        standard_deviation: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        if name not in self.quantiles:
            raise KeyError(f"No conformal calibration is available for {name!r}.")
        quantile = self.quantiles[name].to(mean)
        if quantile.numel() != mean.shape[-1]:
            raise ValueError(f"Calibrator dimension for {name!r} does not match the prediction.")
        if self.normalized:
            if standard_deviation is None:
                raise ValueError("Normalized conformal intervals require a standard deviation.")
            radius = quantile * standard_deviation.to(mean)
        else:
            radius = quantile.expand_as(mean)
        return {"lower": mean - radius, "upper": mean + radius, "radius": radius}

    def state_dict(self) -> Dict[str, Any]:
        return {
            "alpha": self.alpha,
            "normalized": self.normalized,
            "quantiles": {name: value.clone() for name, value in self.quantiles.items()},
            "sample_counts": {name: list(values) for name, values in self.sample_counts.items()},
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.alpha = float(state["alpha"])
        self.normalized = bool(state["normalized"])
        self.quantiles = {
            str(name): torch.as_tensor(value).detach().cpu() for name, value in dict(state["quantiles"]).items()
        }
        self.sample_counts = {
            str(name): [int(item) for item in values]
            for name, values in dict(state.get("sample_counts", {})).items()
        }


class OODDetector:
    """Combines range, latent-distance, topology, uncertainty and physics signals."""

    def __init__(
        self,
        *,
        uncertainty_threshold: float = 1.0,
        latent_distance_threshold: float = 5.0,
        physical_residual_thresholds: Optional[Mapping[str, float]] = None,
        covariance_regularization: float = 1e-5,
    ) -> None:
        if uncertainty_threshold <= 0 or latent_distance_threshold <= 0:
            raise ValueError("OOD thresholds must be positive.")
        if covariance_regularization <= 0:
            raise ValueError("covariance_regularization must be positive.")
        self.uncertainty_threshold = float(uncertainty_threshold)
        self.latent_distance_threshold = float(latent_distance_threshold)
        self.physical_residual_thresholds = {
            str(key): float(value) for key, value in (physical_residual_thresholds or {}).items()
        }
        self.covariance_regularization = float(covariance_regularization)
        self.input_min: Optional[Tensor] = None
        self.input_max: Optional[Tensor] = None
        self.latent_mean: Optional[Tensor] = None
        self.latent_precision: Optional[Tensor] = None
        self.known_template_ids: Set[str] = set()
        self.known_topologies: Set[str] = set()

    @property
    def is_fitted(self) -> bool:
        return self.input_min is not None or self.latent_mean is not None

    def fit(
        self,
        *,
        input_features: Optional[Tensor] = None,
        latent_embeddings: Optional[Tensor] = None,
        template_ids: Optional[Iterable[str]] = None,
        topology_signatures: Optional[Iterable[str]] = None,
    ) -> "OODDetector":
        if input_features is not None:
            matrix = _finite_matrix(input_features, "input_features")
            self.input_min = matrix.amin(dim=0).detach().cpu()
            self.input_max = matrix.amax(dim=0).detach().cpu()
        if latent_embeddings is not None:
            matrix = _finite_matrix(latent_embeddings, "latent_embeddings")
            self.latent_mean = matrix.mean(dim=0).detach().cpu()
            centered = matrix - matrix.mean(dim=0, keepdim=True)
            denominator = max(1, matrix.shape[0] - 1)
            covariance = centered.T @ centered / denominator
            covariance = covariance + torch.eye(
                covariance.shape[0], device=covariance.device, dtype=covariance.dtype
            ) * self.covariance_regularization
            self.latent_precision = torch.linalg.pinv(covariance).detach().cpu()
        if template_ids is not None:
            self.known_template_ids = {str(item) for item in template_ids}
        if topology_signatures is not None:
            self.known_topologies = {str(item) for item in topology_signatures}
        if not self.is_fitted and not self.known_template_ids and not self.known_topologies:
            raise ValueError("OOD fit requires numeric reference data or categorical applicability identifiers.")
        return self

    def detect(
        self,
        *,
        input_features: Optional[Tensor] = None,
        latent_embeddings: Optional[Tensor] = None,
        uncertainty: Optional[Any] = None,
        template_id: Optional[str] = None,
        topology_signature: Optional[str] = None,
        physical_residuals: Optional[Mapping[str, Any]] = None,
        input_tolerance: float = 0.0,
    ) -> OODResult:
        if input_tolerance < 0:
            raise ValueError("input_tolerance cannot be negative.")
        reasons: List[str] = []
        signals: Dict[str, Any] = {}
        normalized_scores: List[float] = []

        if input_features is not None and self.input_min is not None and self.input_max is not None:
            values = torch.as_tensor(input_features, dtype=torch.float64).detach().cpu()
            if values.shape[-1] != self.input_min.numel():
                raise ValueError("Input feature dimension does not match the fitted applicability domain.")
            span = (self.input_max - self.input_min).clamp_min(torch.finfo(values.dtype).eps)
            lower = self.input_min - input_tolerance * span
            upper = self.input_max + input_tolerance * span
            below = ((lower - values) / span).clamp_min(0.0)
            above = ((values - upper) / span).clamp_min(0.0)
            violation = torch.maximum(below, above)
            maximum = float(violation.max().item()) if violation.numel() else 0.0
            fraction = float((violation > 0).float().mean().item()) if violation.numel() else 0.0
            signals["input_range"] = {"maximum_relative_violation": maximum, "fraction_outside": fraction}
            normalized_scores.append(1.0 + maximum if maximum > 0 else 0.0)
            if maximum > 0:
                reasons.append("input_range_violation")

        if latent_embeddings is not None and self.latent_mean is not None and self.latent_precision is not None:
            values = torch.as_tensor(latent_embeddings, dtype=torch.float64).detach().cpu()
            if values.shape[-1] != self.latent_mean.numel():
                raise ValueError("Latent dimension does not match the fitted applicability domain.")
            flat = values.reshape(-1, values.shape[-1])
            delta = flat - self.latent_mean
            squared = torch.einsum("bi,ij,bj->b", delta, self.latent_precision, delta).clamp_min(0.0)
            maximum = float(squared.sqrt().max().item()) if squared.numel() else 0.0
            signals["latent_distance"] = maximum
            normalized_scores.append(maximum / self.latent_distance_threshold)
            if maximum > self.latent_distance_threshold:
                reasons.append("latent_distance_exceeded")

        uncertainty_value = _maximum_finite_value(uncertainty)
        if uncertainty_value is not None:
            signals["predictive_standard_deviation"] = uncertainty_value
            normalized_scores.append(uncertainty_value / self.uncertainty_threshold)
            if uncertainty_value > self.uncertainty_threshold:
                reasons.append("predictive_uncertainty_exceeded")

        if template_id is not None and self.known_template_ids:
            mismatch = str(template_id) not in self.known_template_ids
            signals["template_mismatch"] = mismatch
            if mismatch:
                normalized_scores.append(1.0)
                reasons.append("coupling_template_mismatch")

        if topology_signature is not None and self.known_topologies:
            mismatch = str(topology_signature) not in self.known_topologies
            signals["topology_mismatch"] = mismatch
            if mismatch:
                normalized_scores.append(1.0)
                reasons.append("geometry_topology_mismatch")

        residual_signals: Dict[str, float] = {}
        for name, threshold in self.physical_residual_thresholds.items():
            if not physical_residuals or name not in physical_residuals:
                continue
            value = _maximum_finite_value(physical_residuals[name])
            if value is None:
                continue
            residual_signals[name] = value
            normalized_scores.append(value / threshold)
            if value > threshold:
                reasons.append(f"physical_residual_exceeded:{name}")
        if residual_signals:
            signals["physical_residuals"] = residual_signals

        score = max(normalized_scores, default=0.0)
        is_ood = bool(reasons)
        domain = (
            "outside calibrated applicability domain: " + ", ".join(reasons)
            if is_ood
            else "within all evaluated applicability-domain checks"
        )
        return OODResult(
            is_ood=is_ood,
            score=float(score),
            reasons=tuple(reasons),
            signals=signals,
            applicability_domain=domain,
            recommended_escalation="comsol" if is_ood else "none",
        )

    def state_dict(self) -> Dict[str, Any]:
        return {
            "uncertainty_threshold": self.uncertainty_threshold,
            "latent_distance_threshold": self.latent_distance_threshold,
            "physical_residual_thresholds": dict(self.physical_residual_thresholds),
            "covariance_regularization": self.covariance_regularization,
            "input_min": self.input_min,
            "input_max": self.input_max,
            "latent_mean": self.latent_mean,
            "latent_precision": self.latent_precision,
            "known_template_ids": sorted(self.known_template_ids),
            "known_topologies": sorted(self.known_topologies),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.uncertainty_threshold = float(state["uncertainty_threshold"])
        self.latent_distance_threshold = float(state["latent_distance_threshold"])
        self.physical_residual_thresholds = {
            str(key): float(value) for key, value in dict(state.get("physical_residual_thresholds", {})).items()
        }
        self.covariance_regularization = float(state.get("covariance_regularization", 1e-5))
        for name in ("input_min", "input_max", "latent_mean", "latent_precision"):
            value = state.get(name)
            setattr(self, name, None if value is None else torch.as_tensor(value).detach().cpu())
        self.known_template_ids = {str(item) for item in state.get("known_template_ids", [])}
        self.known_topologies = {str(item) for item in state.get("known_topologies", [])}


def _broadcast_mask(mask: Tensor, reference: Tensor) -> Tensor:
    value = torch.as_tensor(mask, device=reference.device)
    while value.ndim < reference.ndim:
        value = value.unsqueeze(-1)
    try:
        return torch.broadcast_to(value, reference.shape).bool()
    except RuntimeError as exc:
        raise ValueError(f"Mask shape {tuple(mask.shape)} cannot broadcast to {tuple(reference.shape)}.") from exc


def _finite_matrix(value: Tensor, name: str) -> Tensor:
    matrix = torch.as_tensor(value, dtype=torch.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty [samples, features] matrix.")
    if not torch.isfinite(matrix).all():
        raise ValueError(f"{name} must contain only finite values.")
    return matrix


def _maximum_finite_value(value: Any) -> Optional[float]:
    tensors: List[Tensor] = []

    def collect(item: Any) -> None:
        if isinstance(item, Tensor):
            tensors.append(item.detach())
        elif isinstance(item, Mapping):
            for child in item.values():
                collect(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                collect(child)
        elif isinstance(item, (int, float)):
            tensors.append(torch.tensor(float(item)))

    collect(value)
    maxima: List[float] = []
    for tensor in tensors:
        finite = tensor[torch.isfinite(tensor)]
        if finite.numel():
            maxima.append(float(finite.abs().max().item()))
    return max(maxima) if maxima else None


__all__ = ["ConformalCalibrator", "EnsemblePredictor", "OODDetector", "OODResult"]
