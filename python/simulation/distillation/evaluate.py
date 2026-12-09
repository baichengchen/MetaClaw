"""Scientific evaluation and inference routing for distilled surrogates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional

import torch
from torch import Tensor, nn

from .train import move_batch_to_device
from .uncertainty import ConformalCalibrator, EnsemblePredictor, OODDetector


@dataclass
class _MetricAccumulator:
    absolute_error: float = 0.0
    squared_error: float = 0.0
    target_squared: float = 0.0
    count: int = 0
    covered: int = 0
    coverage_count: int = 0

    def update(
        self,
        prediction: Tensor,
        target: Tensor,
        mask: Optional[Tensor],
        interval: Optional[Mapping[str, Tensor]] = None,
    ) -> None:
        valid = torch.isfinite(prediction) & torch.isfinite(target)
        if mask is not None:
            valid &= _broadcast_mask(mask, prediction)
        if not bool(valid.any()):
            return
        error = prediction - target
        selected_error = error.masked_select(valid).detach().double()
        selected_target = target.masked_select(valid).detach().double()
        self.absolute_error += float(selected_error.abs().sum().cpu())
        self.squared_error += float(selected_error.square().sum().cpu())
        self.target_squared += float(selected_target.square().sum().cpu())
        self.count += int(selected_error.numel())
        if interval is not None:
            lower = interval["lower"]
            upper = interval["upper"]
            covered = (target >= lower) & (target <= upper) & valid
            self.covered += int(covered.sum().detach().cpu())
            self.coverage_count += int(valid.sum().detach().cpu())

    def finalize(self) -> Dict[str, float]:
        if self.count == 0:
            return {"count": 0.0, "mae": float("nan"), "rmse": float("nan"), "relative_l2": float("nan")}
        result = {
            "count": float(self.count),
            "mae": self.absolute_error / self.count,
            "rmse": (self.squared_error / self.count) ** 0.5,
            "relative_l2": (self.squared_error / max(self.target_squared, 1e-24)) ** 0.5,
        }
        if self.coverage_count:
            result["conformal_coverage"] = self.covered / self.coverage_count
        return result


class SurrogateInferenceEngine:
    """Produces calibrated predictions plus explicit COMSOL escalation advice."""

    def __init__(
        self,
        model: nn.Module | EnsemblePredictor,
        *,
        calibrator: Optional[ConformalCalibrator] = None,
        ood_detector: Optional[OODDetector] = None,
        model_version: str = "unversioned",
        checkpoint_version: str = "unversioned",
        device: Optional[str | torch.device] = None,
    ) -> None:
        self.model = model
        self.calibrator = calibrator
        self.ood_detector = ood_detector or OODDetector()
        self.model_version = str(model_version)
        self.checkpoint_version = str(checkpoint_version)
        self.device = torch.device(device) if device is not None else _model_device(model)

    @torch.no_grad()
    def predict(self, batch: Mapping[str, Any]) -> Dict[str, Any]:
        moved = move_batch_to_device(batch, self.device)
        if isinstance(self.model, EnsemblePredictor):
            ensemble_result = self.model.predict(moved)
            prediction = ensemble_result["prediction"]
            uncertainty = ensemble_result["uncertainty"]
            graph_embeddings = ensemble_result["graph_embeddings"]
            ensemble_size = ensemble_result["ensemble_size"]
        else:
            was_training = self.model.training
            self.model.eval()
            try:
                output = self.model(moved)
            finally:
                self.model.train(was_training)
            prediction, uncertainty = _single_model_prediction(output)
            graph_embeddings = output["graph_embeddings"]
            ensemble_size = 1

        conformal_intervals = self._conformal_intervals(prediction, uncertainty)
        standardized_uncertainty = _standardized_uncertainty_tree(
            uncertainty, self.model
        )
        ood_result = self.ood_detector.detect(
            input_features=_optional_tensor(
                moved.get("ood_input_features", moved.get("parameter_features"))
            ),
            latent_embeddings=graph_embeddings,
            uncertainty=standardized_uncertainty,
            template_id=_optional_string(moved.get("template_id")),
            topology_signature=_optional_string(moved.get("topology_signature")),
            physical_residuals=moved.get("physical_residuals")
            if isinstance(moved.get("physical_residuals"), Mapping)
            else None,
        )
        return {
            "prediction": prediction,
            "uncertainty": {
                **uncertainty,
                "conformal_intervals": conformal_intervals,
                "ensemble_size": ensemble_size,
                "ood_standardized": standardized_uncertainty,
            },
            "ood": ood_result.to_dict(),
            "model_version": self.model_version,
            "checkpoint_version": self.checkpoint_version,
            "recommended_escalation": ood_result.recommended_escalation,
        }

    def _conformal_intervals(
        self, prediction: Mapping[str, Any], uncertainty: Mapping[str, Any]
    ) -> Dict[str, Any]:
        if self.calibrator is None or not self.calibrator.is_fitted:
            return {}
        intervals: Dict[str, Any] = {"fields": {}}
        for name, field_prediction in prediction["fields"].items():
            if name not in self.calibrator.quantiles:
                continue
            intervals["fields"][name] = self.calibrator.interval(
                name,
                field_prediction["mean"],
                uncertainty["fields"][name]["standard_deviation"],
            )
        if "scalar_qoi" in self.calibrator.quantiles:
            intervals["scalars"] = self.calibrator.interval(
                "scalar_qoi",
                prediction["scalars"]["mean"],
                uncertainty["scalars"]["standard_deviation"],
            )
        return intervals


class SurrogateEvaluator:
    """Accumulates masked field/QoI errors and conformal coverage."""

    def __init__(self, inference_engine: SurrogateInferenceEngine) -> None:
        self.inference_engine = inference_engine

    @torch.no_grad()
    def evaluate(self, batches: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
        metrics: Dict[str, _MetricAccumulator] = {}
        batch_count = 0
        escalation_count = 0
        ood_reason_counts: Dict[str, int] = {}
        for batch in batches:
            result = self.inference_engine.predict(batch)
            prediction = result["prediction"]
            intervals = result["uncertainty"].get("conformal_intervals", {})
            masks = _target_masks(batch)
            for name, target_value in _field_targets(batch).items():
                if name not in prediction["fields"]:
                    continue
                mean = prediction["fields"][name]["mean"]
                target = _target_tensor(target_value, mean)
                interval = intervals.get("fields", {}).get(name)
                metrics.setdefault(name, _MetricAccumulator()).update(mean, target, masks.get(name), interval)
            scalar_target = _scalar_target(batch)
            if scalar_target is not None:
                mean = prediction["scalars"]["mean"]
                target = _target_tensor(scalar_target, mean)
                metrics.setdefault("scalar_qoi", _MetricAccumulator()).update(
                    mean,
                    target,
                    masks.get("scalar_qoi", masks.get("scalars")),
                    intervals.get("scalars"),
                )
            if result["recommended_escalation"] == "comsol":
                escalation_count += 1
            for reason in result["ood"]["reasons"]:
                ood_reason_counts[reason] = ood_reason_counts.get(reason, 0) + 1
            batch_count += 1
        if batch_count == 0:
            raise ValueError("Evaluation iterable produced no batches.")
        return {
            "metrics": {name: accumulator.finalize() for name, accumulator in sorted(metrics.items())},
            "batch_count": batch_count,
            "comsol_escalation_rate": escalation_count / batch_count,
            "ood_reason_counts": ood_reason_counts,
            "model_version": self.inference_engine.model_version,
            "checkpoint_version": self.inference_engine.checkpoint_version,
        }

    @torch.no_grad()
    def fit_calibrator(self, batches: Iterable[Mapping[str, Any]]) -> ConformalCalibrator:
        calibrator = self.inference_engine.calibrator or ConformalCalibrator()
        predictions: Dict[str, List[Tensor]] = {}
        targets: Dict[str, List[Tensor]] = {}
        standard_deviations: Dict[str, List[Tensor]] = {}
        masks: Dict[str, List[Tensor]] = {}
        for batch in batches:
            result = self.inference_engine.predict(batch)
            batch_masks = _target_masks(batch)
            for name, target_value in _field_targets(batch).items():
                if name not in result["prediction"]["fields"]:
                    continue
                mean = result["prediction"]["fields"][name]["mean"].detach().cpu()
                predictions.setdefault(name, []).append(mean)
                targets.setdefault(name, []).append(_target_tensor(target_value, mean).detach().cpu())
                standard_deviations.setdefault(name, []).append(
                    result["uncertainty"]["fields"][name]["standard_deviation"].detach().cpu()
                )
                masks.setdefault(name, []).append(
                    _materialize_mask(batch_masks.get(name), mean).detach().cpu()
                )
            scalar_target = _scalar_target(batch)
            if scalar_target is not None:
                mean = result["prediction"]["scalars"]["mean"].detach().cpu()
                predictions.setdefault("scalar_qoi", []).append(mean)
                targets.setdefault("scalar_qoi", []).append(_target_tensor(scalar_target, mean).detach().cpu())
                standard_deviations.setdefault("scalar_qoi", []).append(
                    result["uncertainty"]["scalars"]["standard_deviation"].detach().cpu()
                )
                masks.setdefault("scalar_qoi", []).append(
                    _materialize_mask(batch_masks.get("scalar_qoi", batch_masks.get("scalars")), mean).detach().cpu()
                )
        if not predictions:
            raise ValueError("Calibration iterable contained no matching targets.")
        calibrator.fit(
            {name: torch.cat(values, dim=0) for name, values in predictions.items()},
            {name: torch.cat(values, dim=0) for name, values in targets.items()},
            {name: torch.cat(values, dim=0) for name, values in standard_deviations.items()},
            {name: torch.cat(values, dim=0) for name, values in masks.items()},
        )
        self.inference_engine.calibrator = calibrator
        return calibrator


def evaluate_model(
    model: nn.Module | EnsemblePredictor,
    batches: Iterable[Mapping[str, Any]],
    *,
    calibrator: Optional[ConformalCalibrator] = None,
    ood_detector: Optional[OODDetector] = None,
    model_version: str = "unversioned",
    checkpoint_version: str = "unversioned",
    device: Optional[str | torch.device] = None,
) -> Dict[str, Any]:
    engine = SurrogateInferenceEngine(
        model,
        calibrator=calibrator,
        ood_detector=ood_detector,
        model_version=model_version,
        checkpoint_version=checkpoint_version,
        device=device,
    )
    return SurrogateEvaluator(engine).evaluate(batches)


def _single_model_prediction(output: Mapping[str, Any]) -> tuple[Dict[str, Any], Dict[str, Any]]:
    prediction_fields: Dict[str, Any] = {}
    uncertainty_fields: Dict[str, Any] = {}
    for name, field in output["fields"].items():
        variance = field["variance"]
        prediction_fields[name] = dict(field)
        uncertainty_fields[name] = {
            "aleatoric": variance,
            "epistemic": torch.zeros_like(variance),
            "total": variance,
            "standard_deviation": variance.clamp_min(0.0).sqrt(),
        }
    scalar_variance = output["scalars"]["variance"]
    return (
        {"fields": prediction_fields, "scalars": dict(output["scalars"])},
        {
            "fields": uncertainty_fields,
            "scalars": {
                "aleatoric": scalar_variance,
                "epistemic": torch.zeros_like(scalar_variance),
                "total": scalar_variance,
                "standard_deviation": scalar_variance.clamp_min(0.0).sqrt(),
            },
        },
    )


def _model_device(model: nn.Module | EnsemblePredictor) -> torch.device:
    module = model.models[0] if isinstance(model, EnsemblePredictor) else model
    try:
        return next(module.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _field_targets(batch: Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(batch.get("field_targets"), Mapping):
        return batch["field_targets"]
    targets = batch.get("targets")
    if not isinstance(targets, Mapping):
        return {}
    return targets["fields"] if isinstance(targets.get("fields"), Mapping) else targets


def _scalar_target(batch: Mapping[str, Any]) -> Any:
    for key in ("scalar_targets", "scalar_target"):
        if key in batch:
            return batch[key]
    targets = batch.get("targets")
    if isinstance(targets, Mapping):
        for key in ("scalar_qoi", "scalars"):
            if key in targets:
                value = targets[key]
                if isinstance(value, Mapping):
                    return value.get("value", value.get("mean"))
                return value
    return None


def _target_masks(batch: Mapping[str, Any]) -> Mapping[str, Tensor]:
    value = batch.get("masks", batch.get("target_masks"))
    return value if isinstance(value, Mapping) else {}


def _target_tensor(value: Any, reference: Tensor) -> Tensor:
    if isinstance(value, Mapping):
        for key in ("value", "target", "mean"):
            if key in value:
                value = value[key]
                break
    target = torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
    if target.shape != reference.shape:
        raise ValueError(f"Target shape {tuple(target.shape)} does not match prediction {tuple(reference.shape)}.")
    return target


def _broadcast_mask(mask: Tensor, reference: Tensor) -> Tensor:
    value = torch.as_tensor(mask, device=reference.device)
    while value.ndim < reference.ndim:
        value = value.unsqueeze(-1)
    return torch.broadcast_to(value, reference.shape).bool()


def _materialize_mask(mask: Optional[Tensor], reference: Tensor) -> Tensor:
    return torch.ones_like(reference, dtype=torch.bool) if mask is None else _broadcast_mask(mask, reference)


def _optional_tensor(value: Any) -> Optional[Tensor]:
    return value if isinstance(value, Tensor) else None


def _optional_string(value: Any) -> Optional[str]:
    return str(value) if isinstance(value, (str, int)) else None


def _standardized_uncertainty_tree(
    uncertainty: Mapping[str, Any], model: nn.Module | EnsemblePredictor
) -> Dict[str, Any]:
    """Express predictive standard deviations in training-scale units.

    Comparing Kelvin, pascals, and metres to one numeric threshold is invalid.
    Every production surrogate owns per-head affine target normalizers, so OOD
    routing divides each physical standard deviation by its checkpointed target
    scale before applying the dimensionless uncertainty threshold.
    """

    reference = model.models[0] if isinstance(model, EnsemblePredictor) else model
    normalizers = getattr(reference, "target_normalizers", None)
    if normalizers is None:
        raise ValueError(
            "OOD uncertainty routing requires checkpointed target normalizers"
        )

    fields: Dict[str, Tensor] = {}
    for name, values in uncertainty.get("fields", {}).items():
        if not isinstance(values, Mapping) or "standard_deviation" not in values:
            continue
        if name not in normalizers:
            raise ValueError(f"Missing target normalizer for uncertainty head {name!r}")
        scale = getattr(normalizers[name], "scale", None)
        if not isinstance(scale, Tensor):
            raise ValueError(f"Target normalizer for {name!r} has no tensor scale")
        standard_deviation = values["standard_deviation"]
        fields[str(name)] = standard_deviation / scale.to(standard_deviation).clamp_min(
            torch.finfo(standard_deviation.dtype).eps
        )

    scalar_values = uncertainty.get("scalars", {})
    scalar_standard_deviation = None
    if isinstance(scalar_values, Mapping) and isinstance(
        scalar_values.get("standard_deviation"), Tensor
    ):
        if "scalar_qoi" not in normalizers:
            raise ValueError("Missing target normalizer for scalar_qoi uncertainty")
        scale = getattr(normalizers["scalar_qoi"], "scale", None)
        if not isinstance(scale, Tensor):
            raise ValueError("Target normalizer for scalar_qoi has no tensor scale")
        physical = scalar_values["standard_deviation"]
        scalar_standard_deviation = physical / scale.to(physical).clamp_min(
            torch.finfo(physical.dtype).eps
        )
    return {
        "basis": "checkpointed_target_standard_deviation",
        "fields": fields,
        "scalars": scalar_standard_deviation,
    }


__all__ = ["SurrogateEvaluator", "SurrogateInferenceEngine", "evaluate_model"]
