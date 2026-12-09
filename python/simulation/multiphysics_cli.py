"""Machine-readable CLI for the COMSOL-to-surrogate multiphysics workflow.

The CLI deliberately emits exactly one versioned YAML document on stdout for every
non-help invocation.  Solver, dataset, and checkpoint failures are represented
as structured non-zero results; no command substitutes synthetic data or a
placeholder success when a capability is unavailable.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import importlib
from metaclaw_core import yaml_io
import math
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Callable

try:  # Package import (``python -m simulation.multiphysics_cli``).
    from .modules.comsol_integration import comsol_doctor, run_comsol_problem
    from .multiphysics_ir import list_coupling_templates
except ImportError:  # Direct script/import from ``python/simulation``.
    from modules.comsol_integration import comsol_doctor, run_comsol_problem
    from multiphysics_ir import list_coupling_templates


CLI_SCHEMA_VERSION = "metaclaw.multiphysics-cli/2.0"
CLI_ENCODING = "metaclaw.multiphysics-cli-yaml/2"
_CHECKPOINT_ALIASES = frozenset({"latest", "best"})
_SPLITS = ("train", "validation", "test")


class CLIError(RuntimeError):
    """Expected command failure with a stable machine-readable error code."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
        exit_code: int = 2,
    ) -> None:
        super().__init__(message)
        self.code = str(code)
        self.details = dict(details or {})
        self.exit_code = int(exit_code)


class _MachineArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise CLIError(
            "usage_error",
            message,
            details={"usage": self.format_usage().strip()},
            exit_code=2,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = _MachineArgumentParser(
        prog="metaclaw-multiphysics",
        description="COMSOL dataset generation and multiphysics surrogate operations.",
    )
    commands = parser.add_subparsers(dest="scope", required=True)

    comsol = commands.add_parser("comsol", help="COMSOL capability operations")
    comsol_commands = comsol.add_subparsers(dest="comsol_command", required=True)
    doctor = comsol_commands.add_parser("doctor", help="diagnose the real COMSOL installation")
    doctor.add_argument(
        "--no-gpu-probe",
        action="store_true",
        help="skip the NVIDIA hardware probe",
    )
    doctor.set_defaults(_handler=_command_comsol_doctor, _command="comsol.doctor")

    templates = commands.add_parser(
        "templates",
        aliases=["template"],
        help="inspect licensed-coupling template contracts",
    )
    template_commands = templates.add_subparsers(dest="template_command", required=True)
    template_list = template_commands.add_parser("list", help="list multiphysics templates")
    template_list.add_argument(
        "--full",
        action="store_true",
        help="include complete template contracts instead of concise metadata",
    )
    template_list.set_defaults(_handler=_command_template_list, _command="templates.list")

    dataset = commands.add_parser("dataset", help="dataset inspection and split operations")
    dataset_commands = dataset.add_subparsers(dest="dataset_command", required=True)
    dataset_summary = dataset_commands.add_parser("summary", help="show manifest metadata")
    dataset_summary.add_argument("--root", required=True)
    dataset_summary.set_defaults(_handler=_command_dataset_summary, _command="dataset.summary")

    dataset_validate = dataset_commands.add_parser("validate", help="verify shards and checksums")
    dataset_validate.add_argument("--root", required=True)
    dataset_validate.set_defaults(_handler=_command_dataset_validate, _command="dataset.validate")

    dataset_splits = dataset_commands.add_parser(
        "splits", help="build deterministic leakage-resistant grouped splits"
    )
    dataset_splits.add_argument("--root", required=True)
    dataset_splits.add_argument("--train", type=float, default=0.8)
    dataset_splits.add_argument("--validation", type=float, default=0.1)
    dataset_splits.add_argument("--test", type=float, default=0.1)
    dataset_splits.add_argument("--seed", type=int, default=0)
    dataset_splits.add_argument("--group-key", default="geometry_family")
    dataset_splits.set_defaults(_handler=_command_dataset_splits, _command="dataset.splits")

    generate = commands.add_parser(
        "generate", help="run COMSOL cases through the resource scheduler"
    )
    generate.add_argument("--cases", required=True, help="YAML SimulationCase mapping, list or document stream")
    generate.add_argument("--dataset-root", required=True)
    generate.add_argument("--work-root", required=True)
    generate.add_argument(
        "--backend",
        help="optional module:callable backend; defaults to the strict COMSOL backend",
    )
    generate.add_argument("--dataset-id")
    generate.add_argument("--shard-capacity", type=int, default=64)
    generate.add_argument("--license-slots", type=int, required=True)
    generate.add_argument("--cpus-per-job", type=int, default=1)
    generate.add_argument("--reserve-cpus", type=int)
    generate.add_argument("--memory-per-job-bytes", type=int)
    generate.add_argument("--scratch-dir")
    generate.add_argument("--gpu", action="store_true")
    generate.add_argument("--comsol-gpu-supported", action="store_true")
    generate.add_argument("--allow-unverified-windows-affinity", action="store_true")
    generate.set_defaults(_handler=_command_generate, _command="generate")

    train = commands.add_parser("train", help="train and checkpoint a mesh-aware surrogate")
    _add_dataset_model_arguments(train, include_checkpoint=False)
    train.add_argument("--checkpoint-root", required=True)
    train.add_argument("--experiment-id", required=True)
    train.add_argument("--training-config", help="YAML TrainingConfig fields")
    train.add_argument("--train-split", choices=(*_SPLITS, "all"), default="train")
    train.add_argument(
        "--validation-split", choices=(*_SPLITS, "all", "none"), default="validation"
    )
    train.add_argument("--batch-size", type=int, default=1)
    train.add_argument("--num-workers", type=int, default=0)
    train.add_argument("--epochs", type=int)
    train.add_argument("--learning-rate", type=float)
    train.add_argument("--device")
    train.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--ddp", action=argparse.BooleanOptionalAction, default=None)
    train.add_argument("--normalization", action=argparse.BooleanOptionalAction, default=True)
    train.add_argument("--keep-last", type=int, default=3)
    train.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        help="resume from latest, best, or an explicit checkpoint path",
    )
    train.set_defaults(_handler=_command_train, _command="train")

    evaluate = commands.add_parser("evaluate", help="evaluate a registered surrogate checkpoint")
    _add_dataset_model_arguments(evaluate, include_checkpoint=True)
    evaluate.add_argument("--split", choices=(*_SPLITS, "all"), default="test")
    evaluate.add_argument("--batch-size", type=int, default=1)
    evaluate.add_argument("--num-workers", type=int, default=0)
    evaluate.add_argument("--device", default="auto")
    evaluate.set_defaults(_handler=_command_evaluate, _command="evaluate")

    simulate = commands.add_parser(
        "simulate", help="run surrogate inference for a verified dataset mesh sample"
    )
    _add_dataset_model_arguments(simulate, include_checkpoint=True)
    simulate.add_argument("--sample-id", required=True)
    simulate.add_argument("--device", default="auto")
    simulate.set_defaults(_handler=_command_simulate, _command="simulate")

    jobs = commands.add_parser(
        "jobs", aliases=["job"], help="inspect or cancel durable background jobs"
    )
    job_commands = jobs.add_subparsers(dest="job_command", required=True)
    job_status = job_commands.add_parser("status", help="show one job manifest")
    job_status.add_argument("--root", required=True)
    job_status.add_argument("--job-id", required=True)
    job_status.add_argument("--no-refresh", action="store_true")
    job_status.set_defaults(_handler=_command_job_status, _command="jobs.status")

    job_list = job_commands.add_parser("list", help="list durable job manifests")
    job_list.add_argument("--root", required=True)
    job_list.add_argument("--no-refresh", action="store_true")
    job_list.set_defaults(_handler=_command_job_list, _command="jobs.list")

    job_cancel = job_commands.add_parser("cancel", help="cancel a verified process identity")
    job_cancel.add_argument("--root", required=True)
    job_cancel.add_argument("--job-id", required=True)
    job_cancel.add_argument("--timeout-seconds", type=float, default=10.0)
    job_cancel.set_defaults(_handler=_command_job_cancel, _command="jobs.cancel")
    return parser


def _add_dataset_model_arguments(
    parser: argparse.ArgumentParser, *, include_checkpoint: bool
) -> None:
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--pipeline-config", help="YAML MeshBatchConfig fields")
    parser.add_argument("--model-config", help="YAML SurrogateConfig fields")
    if include_checkpoint:
        parser.add_argument("--checkpoint-root", required=True)
        parser.add_argument("--experiment-id", required=True)
        parser.add_argument("--checkpoint", default="best")


def _command_comsol_doctor(args: argparse.Namespace) -> Mapping[str, Any]:
    report = comsol_doctor(probe_gpu=not args.no_gpu_probe)
    if not bool(report.get("available")):
        raise CLIError(
            "comsol_unavailable",
            "COMSOL batch execution is unavailable on this host.",
            details={"doctor": report},
            exit_code=3,
        )
    return report


def _command_template_list(args: argparse.Namespace) -> Mapping[str, Any]:
    templates = list_coupling_templates()
    if not args.full:
        templates = [
            {
                key: item.get(key)
                for key in (
                    "id",
                    "version",
                    "title",
                    "description",
                    "required_modules",
                    "fidelity_levels",
                )
            }
            for item in templates
        ]
    return {"count": len(templates), "templates": templates, "full": bool(args.full)}


def _command_dataset_summary(args: argparse.Namespace) -> Mapping[str, Any]:
    dataset = _open_dataset(args.root)
    return dataset.manifest_summary()


def _command_dataset_validate(args: argparse.Namespace) -> Mapping[str, Any]:
    dataset = _open_dataset(args.root)
    report = dataset.validate_integrity().to_dict()
    if not report["ok"]:
        raise CLIError(
            "dataset_integrity_failed",
            "Dataset integrity validation found one or more errors.",
            details={"report": report},
            exit_code=3,
        )
    return report


def _command_dataset_splits(args: argparse.Namespace) -> Mapping[str, Any]:
    dataset = _open_dataset(args.root)
    if not str(args.group_key).strip():
        raise CLIError("invalid_input", "--group-key cannot be empty")
    result = dataset.build_grouped_splits(
        {
            "train": args.train,
            "validation": args.validation,
            "test": args.test,
        },
        seed=args.seed,
        group_key=str(args.group_key),
    )
    return {
        "dataset": dataset.manifest_summary(),
        "splits": result,
    }


def _command_generate(args: argparse.Namespace) -> Mapping[str, Any]:
    api = _distillation_generation_api()
    cases_path = _existing_file(args.cases, "cases")
    dataset_root = _directory(args.dataset_root, "dataset root")
    work_root = _directory(args.work_root, "work root")
    if dataset_root == work_root:
        raise CLIError(
            "invalid_path",
            "Dataset and COMSOL work roots must be distinct directories.",
        )
    if args.scratch_dir is not None:
        scratch_path = _directory(args.scratch_dir, "scratch directory")
        scratch_dir = str(scratch_path)
    else:
        scratch_path = None
        scratch_dir = None
    if args.shard_capacity <= 0:
        raise CLIError("invalid_input", "--shard-capacity must be positive")

    cases = [api["SimulationCase"].from_mapping(item) for item in _read_case_records(cases_path)]
    if not cases:
        raise CLIError("invalid_input", "The cases file contains no simulation cases.")
    backend: Callable[..., Any]
    backend_name: str
    if args.backend:
        backend = _load_callable(args.backend)
        backend_name = args.backend
    else:
        backend = run_comsol_problem
        backend_name = "modules.comsol_integration:run_comsol_problem"

    inventory = api["ResourceInventory"].capture()
    assignments = api["ResourcePlanner"](inventory).plan(
        cpus_per_job=args.cpus_per_job,
        license_slots=args.license_slots,
        reserve_logical_cpus=args.reserve_cpus,
        memory_per_job_bytes=args.memory_per_job_bytes,
        gpu_requested=bool(args.gpu),
        comsol_gpu_supported=bool(args.comsol_gpu_supported),
        scratch_dir=scratch_dir,
        allow_unverified_windows_affinity=bool(args.allow_unverified_windows_affinity),
    )
    _directory(dataset_root, "dataset root", create=True)
    _directory(work_root, "work root", create=True)
    if scratch_path is not None:
        _directory(scratch_path, "scratch directory", create=True)
    dataset = api["DistillationDataset"](
        dataset_root,
        dataset_id=args.dataset_id,
        shard_capacity=args.shard_capacity,
    )
    runner = api["ComsolDatasetRunner"](backend, dataset, work_root)
    report = api["SimulationScheduler"](runner, assignments).run(cases).to_dict()
    result = {
        "backend": backend_name,
        "dataset": dataset.manifest_summary(),
        "inventory": inventory.to_dict(),
        "resource_assignments": [item.to_dict() for item in assignments],
        "schedule": report,
    }
    if int(report.get("failed", 0)):
        raise CLIError(
            "generation_failed",
            f"{report['failed']} of {report['total']} simulation cases failed.",
            details=result,
            exit_code=3,
        )
    return result


def _command_train(args: argparse.Namespace) -> Mapping[str, Any]:
    api = _distillation_training_api()
    _validate_loader_options(args.batch_size, args.num_workers)
    dataset = _open_dataset(args.dataset_root)
    checkpoint_root = _directory(args.checkpoint_root, "checkpoint root")
    pipeline_path = _optional_existing_file(args.pipeline_config, "pipeline config")
    model_path = _optional_existing_file(args.model_config, "model config")
    training_path = _optional_existing_file(args.training_config, "training config")
    resume = _validate_checkpoint_reference(args.resume) if args.resume else None
    if resume and not checkpoint_root.is_dir():
        raise CLIError(
            "checkpoint_not_found",
            f"Checkpoint root does not exist for resume: {checkpoint_root}",
            details={"path": str(checkpoint_root)},
        )

    pipeline = _load_pipeline_config(api, pipeline_path)
    train_split = _split_value(args.train_split)
    validation_split = (
        None
        if args.validation_split == "none"
        else _split_value(args.validation_split)
    )
    train_dataset = api["DistillationTorchDataset"](dataset, pipeline, split=train_split)
    validation_dataset = (
        api["DistillationTorchDataset"](dataset, pipeline, split=validation_split)
        if args.validation_split != "none"
        else None
    )
    train_batches = api["build_dataloader"](
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=api["collate_mesh_batches"],
    )
    validation_batches = (
        api["build_dataloader"](
            validation_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=api["collate_mesh_batches"],
        )
        if validation_dataset is not None
        else None
    )

    training_config = _load_training_config(api, training_path, args)
    _resolve_device(training_config.device)
    _directory(checkpoint_root, "checkpoint root", create=True)
    manager = api["CheckpointManager"](
        checkpoint_root,
        str(args.experiment_id),
        keep_last=args.keep_last,
    )
    resume_record = _resolve_checkpoint_record(manager, resume, required=False) if resume else None
    statistics = api["normalization_statistics"](train_batches) if args.normalization else None
    model_config = _build_model_config(
        api,
        pipeline,
        model_path,
        statistics=statistics,
        registry_record=resume_record,
    )
    model = api["MeshMultiphysicsSurrogate"](model_config)
    trainer = api["SurrogateTrainer"](
        model,
        training_config,
        checkpoint_manager=manager,
    )
    pipeline_payload = _pipeline_config_to_dict(pipeline)
    report = trainer.fit(
        train_batches,
        validation_batches,
        resume_from=resume,
        checkpoint_metadata={
            "dataset_id": dataset.dataset_id,
            "dataset_root": str(dataset.root),
            "pipeline": pipeline_payload,
        },
    )
    return {
        "dataset": dataset.manifest_summary(),
        "checkpoint_root": str(checkpoint_root),
        "experiment_id": str(args.experiment_id),
        "pipeline_config": pipeline_payload,
        "model_config": model_config.to_dict(),
        "training_config": training_config.to_dict(),
        "training": report,
    }


def _command_evaluate(args: argparse.Namespace) -> Mapping[str, Any]:
    api = _distillation_training_api()
    _validate_loader_options(args.batch_size, args.num_workers)
    dataset = _open_dataset(args.dataset_root)
    manager, model, record, resume_state, device = _load_registered_model(api, args)
    del manager
    pipeline = _pipeline_for_checkpoint(api, args.pipeline_config, record)
    split = _split_value(args.split)
    torch_dataset = api["DistillationTorchDataset"](dataset, pipeline, split=split)
    batches = api["build_dataloader"](
        torch_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=api["collate_mesh_batches"],
    )
    metrics = api["evaluate_model"](
        model,
        batches,
        model_version=str(args.experiment_id),
        checkpoint_version=str(record.get("version") or resume_state.path.stem),
        device=device,
    )
    return {
        "dataset": dataset.manifest_summary(),
        "split": args.split,
        "checkpoint": _checkpoint_identity(record, resume_state),
        "evaluation": metrics,
    }


def _command_simulate(args: argparse.Namespace) -> Mapping[str, Any]:
    api = _distillation_training_api()
    dataset = _open_dataset(args.dataset_root)
    if not dataset.contains(str(args.sample_id)):
        raise CLIError(
            "sample_not_found",
            f"Dataset sample does not exist: {args.sample_id}",
            details={"dataset_root": str(dataset.root), "sample_id": str(args.sample_id)},
        )
    manager, model, record, resume_state, device = _load_registered_model(api, args)
    del manager
    pipeline = _pipeline_for_checkpoint(api, args.pipeline_config, record)
    sample = dataset.load_sample(str(args.sample_id))
    batch = api["sample_to_mesh_batch"](sample, pipeline)
    batch["parameter_features"] = batch["node_features"][:1]
    batch["template_id"] = sample.template_id
    if batch.get("topology_signatures"):
        batch["topology_signature"] = batch["topology_signatures"][0]
    engine = api["SurrogateInferenceEngine"](
        model,
        model_version=str(args.experiment_id),
        checkpoint_version=str(record.get("version") or resume_state.path.stem),
        device=device,
    )
    prediction = engine.predict(batch)
    return {
        "dataset_id": dataset.dataset_id,
        "sample_id": sample.resolved_sample_id,
        "geometry_family": sample.geometry_family,
        "template_id": sample.template_id,
        "checkpoint": _checkpoint_identity(record, resume_state),
        "simulation": prediction,
    }


def _command_job_status(args: argparse.Namespace) -> Mapping[str, Any]:
    manager = _job_manager(args.root)
    return manager.status(str(args.job_id), refresh=not args.no_refresh)


def _command_job_list(args: argparse.Namespace) -> Mapping[str, Any]:
    manager = _job_manager(args.root)
    jobs = manager.list(refresh=not args.no_refresh)
    return {"count": len(jobs), "jobs": jobs}


def _command_job_cancel(args: argparse.Namespace) -> Mapping[str, Any]:
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        raise CLIError("invalid_input", "--timeout-seconds must be finite and positive")
    manager = _job_manager(args.root)
    manifest = manager.cancel(str(args.job_id), timeout_seconds=args.timeout_seconds)
    if manifest.get("status") == "cancellation_failed":
        raise CLIError(
            "job_cancellation_failed",
            f"Background job {args.job_id!r} could not be cancelled safely.",
            details={"job": manifest},
            exit_code=3,
        )
    return manifest


def _open_dataset(value: str):
    root = _directory(value, "dataset root", must_exist=True)
    if not os.path.lexists(root / "manifest.yaml") and not os.path.lexists(root / "manifest.json"):
        raise CLIError(
            "dataset_not_found",
            f"Dataset manifest not found: {root / 'manifest.yaml'} (or original read-only manifest.json)",
            details={"path": str(root)},
        )
    try:
        from .distillation.dataset import DistillationDataset
    except ImportError:
        from distillation.dataset import DistillationDataset
    return DistillationDataset(root, create=False)


def _job_manager(value: str):
    root = _directory(value, "job root", must_exist=True)
    try:
        from .distillation.scheduler import BackgroundJobManager
    except ImportError:
        from distillation.scheduler import BackgroundJobManager
    return BackgroundJobManager(root)


def _distillation_generation_api() -> dict[str, Any]:
    try:
        try:
            from .distillation.comsol_runner import ComsolDatasetRunner, SimulationCase
            from .distillation.dataset import DistillationDataset
            from .distillation.resources import ResourceInventory, ResourcePlanner
            from .distillation.scheduler import SimulationScheduler
        except ImportError:
            from distillation.comsol_runner import ComsolDatasetRunner, SimulationCase
            from distillation.dataset import DistillationDataset
            from distillation.resources import ResourceInventory, ResourcePlanner
            from distillation.scheduler import SimulationScheduler
    except ImportError as exc:
        raise CLIError(
            "capability_unavailable",
            f"Dataset generation dependencies are unavailable: {exc}",
        ) from exc
    return {
        "ComsolDatasetRunner": ComsolDatasetRunner,
        "DistillationDataset": DistillationDataset,
        "ResourceInventory": ResourceInventory,
        "ResourcePlanner": ResourcePlanner,
        "SimulationCase": SimulationCase,
        "SimulationScheduler": SimulationScheduler,
    }


def _distillation_training_api() -> dict[str, Any]:
    try:
        try:
            from .distillation.checkpoints import CheckpointManager
            from .distillation.evaluate import SurrogateInferenceEngine, evaluate_model
            from .distillation.model import MeshMultiphysicsSurrogate, SurrogateConfig
            from .distillation.pipeline import (
                DistillationTorchDataset,
                FieldTarget,
                JOULE_THERMAL_STRUCTURAL_CONFIG,
                MeshBatchConfig,
                ParameterFeature,
                ScalarQOI,
                collate_mesh_batches,
                normalization_statistics,
                sample_to_mesh_batch,
            )
            from .distillation.train import SurrogateTrainer, TrainingConfig, build_dataloader
        except ImportError:
            from distillation.checkpoints import CheckpointManager
            from distillation.evaluate import SurrogateInferenceEngine, evaluate_model
            from distillation.model import MeshMultiphysicsSurrogate, SurrogateConfig
            from distillation.pipeline import (
                DistillationTorchDataset,
                FieldTarget,
                JOULE_THERMAL_STRUCTURAL_CONFIG,
                MeshBatchConfig,
                ParameterFeature,
                ScalarQOI,
                collate_mesh_batches,
                normalization_statistics,
                sample_to_mesh_batch,
            )
            from distillation.train import SurrogateTrainer, TrainingConfig, build_dataloader
    except ImportError as exc:
        raise CLIError(
            "capability_unavailable",
            f"Surrogate training dependencies are unavailable: {exc}",
        ) from exc
    return {
        "CheckpointManager": CheckpointManager,
        "DistillationTorchDataset": DistillationTorchDataset,
        "FieldTarget": FieldTarget,
        "JOULE_THERMAL_STRUCTURAL_CONFIG": JOULE_THERMAL_STRUCTURAL_CONFIG,
        "MeshBatchConfig": MeshBatchConfig,
        "MeshMultiphysicsSurrogate": MeshMultiphysicsSurrogate,
        "ParameterFeature": ParameterFeature,
        "ScalarQOI": ScalarQOI,
        "SurrogateConfig": SurrogateConfig,
        "SurrogateInferenceEngine": SurrogateInferenceEngine,
        "SurrogateTrainer": SurrogateTrainer,
        "TrainingConfig": TrainingConfig,
        "build_dataloader": build_dataloader,
        "collate_mesh_batches": collate_mesh_batches,
        "evaluate_model": evaluate_model,
        "normalization_statistics": normalization_statistics,
        "sample_to_mesh_batch": sample_to_mesh_batch,
    }


def _load_pipeline_config(
    api: Mapping[str, Any],
    path: Path | None,
    *,
    fallback: Mapping[str, Any] | None = None,
):
    if path is None and fallback is None:
        return api["JOULE_THERMAL_STRUCTURAL_CONFIG"]
    payload: Any = _read_yaml(path) if path is not None else dict(fallback or {})
    if isinstance(payload, Mapping) and isinstance(payload.get("pipeline"), Mapping):
        payload = payload["pipeline"]
    if not isinstance(payload, Mapping):
        raise CLIError("invalid_config", "Pipeline configuration must be a YAML mapping.")
    allowed = {
        "parameter_features",
        "field_targets",
        "scalar_qois",
        "physics_id_map",
        "coupling_id_map",
        "position_scale_m",
    }
    _reject_unknown(payload, allowed, "pipeline configuration")
    try:
        parameter_features = tuple(
            api["ParameterFeature"](**item)
            for item in _configuration_items(
                payload.get("parameter_features", []),
                "parameter feature",
                {"name", "scale_si", "default_si"},
            )
        )
        field_targets = []
        for item in _configuration_items(
            payload.get("field_targets", []),
            "field target",
            {"name", "sources", "include_imaginary"},
        ):
            sources = item.get("sources")
            if not isinstance(sources, Sequence) or isinstance(sources, (str, bytes)):
                raise CLIError(
                    "invalid_config",
                    "Each field target sources value must be an array of field names.",
                )
            if any(not isinstance(source, str) or not source.strip() for source in sources):
                raise CLIError(
                    "invalid_config",
                    "Each field target source must be a nonempty string.",
                )
            include_imaginary = item.get("include_imaginary", False)
            if not isinstance(include_imaginary, bool):
                raise CLIError(
                    "invalid_config",
                    "Field target include_imaginary must be a boolean.",
                )
            field_targets.append(
                api["FieldTarget"](
                    name=str(item.get("name") or ""),
                    sources=tuple(sources),
                    include_imaginary=include_imaginary,
                )
            )
        scalar_qois = tuple(
            api["ScalarQOI"](**item)
            for item in _configuration_items(
                payload.get("scalar_qois", []),
                "scalar QoI",
                {"name", "field_target", "reduction"},
            )
        )
        physics_id_map = payload.get("physics_id_map") or {}
        coupling_id_map = payload.get("coupling_id_map") or {}
        if not isinstance(physics_id_map, Mapping) or not isinstance(coupling_id_map, Mapping):
            raise CLIError(
                "invalid_config",
                "physics_id_map and coupling_id_map must be YAML mappings.",
            )
        return api["MeshBatchConfig"](
            parameter_features=parameter_features,
            field_targets=tuple(field_targets),
            scalar_qois=scalar_qois,
            physics_id_map=dict(physics_id_map),
            coupling_id_map=dict(coupling_id_map),
            position_scale_m=float(payload.get("position_scale_m", 1.0)),
        )
    except CLIError:
        raise
    except (TypeError, ValueError) as exc:
        raise CLIError("invalid_config", f"Invalid pipeline configuration: {exc}") from exc


def _pipeline_for_checkpoint(api: Mapping[str, Any], value: str | None, record: Mapping[str, Any]):
    path = _optional_existing_file(value, "pipeline config")
    metadata = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
    fallback = metadata.get("pipeline") if isinstance(metadata.get("pipeline"), Mapping) else None
    return _load_pipeline_config(api, path, fallback=fallback)


def _pipeline_config_to_dict(config: Any) -> dict[str, Any]:
    return {
        "parameter_features": [dataclasses.asdict(item) for item in config.parameter_features],
        "field_targets": [
            {
                "name": item.name,
                "sources": list(item.sources),
                "include_imaginary": item.include_imaginary,
            }
            for item in config.field_targets
        ],
        "scalar_qois": [dataclasses.asdict(item) for item in config.scalar_qois],
        "physics_id_map": dict(config.physics_id_map),
        "coupling_id_map": dict(config.coupling_id_map),
        "position_scale_m": config.position_scale_m,
    }


def _build_model_config(
    api: Mapping[str, Any],
    pipeline: Any,
    path: Path | None,
    *,
    statistics: Mapping[str, Any] | None,
    registry_record: Mapping[str, Any] | None = None,
):
    if not pipeline.field_targets:
        raise CLIError("invalid_config", "Training requires at least one pipeline field target.")
    if not pipeline.scalar_qois:
        raise CLIError("invalid_config", "Training requires at least one scalar QoI target.")
    payload: dict[str, Any] = {}
    if registry_record and path is None:
        payload.update(_record_model_config(registry_record))
    if path is not None:
        loaded = _read_yaml(path)
        if not isinstance(loaded, Mapping):
            raise CLIError("invalid_config", "Model configuration must be a YAML mapping.")
        model_payload = loaded.get("model", loaded)
        if not isinstance(model_payload, Mapping):
            raise CLIError("invalid_config", "The model configuration block must be an object.")
        payload.update(model_payload)

    payload.setdefault("node_input_dim", pipeline.node_input_dim)
    payload.setdefault("field_dims", pipeline.field_dims)
    payload.setdefault("scalar_qoi_dim", len(pipeline.scalar_qois))
    if statistics is not None:
        payload.setdefault("input_mean", statistics.get("input_mean"))
        payload.setdefault("input_std", statistics.get("input_std"))
        payload.setdefault("target_stats", statistics.get("target_stats"))
    try:
        config = api["SurrogateConfig"].from_dict(_plain_data(payload))
    except (TypeError, ValueError) as exc:
        raise CLIError("invalid_config", f"Invalid model configuration: {exc}") from exc
    if config.node_input_dim != pipeline.node_input_dim:
        raise CLIError(
            "incompatible_config",
            "Model node_input_dim does not match the pipeline parameter features.",
            details={"model": config.node_input_dim, "pipeline": pipeline.node_input_dim},
        )
    if dict(config.field_dims) != dict(pipeline.field_dims):
        raise CLIError(
            "incompatible_config",
            "Model field_dims do not match the pipeline field targets.",
            details={"model": dict(config.field_dims), "pipeline": dict(pipeline.field_dims)},
        )
    if config.scalar_qoi_dim != len(pipeline.scalar_qois):
        raise CLIError(
            "incompatible_config",
            "Model scalar_qoi_dim does not match the pipeline scalar QoIs.",
            details={"model": config.scalar_qoi_dim, "pipeline": len(pipeline.scalar_qois)},
        )
    return config


def _load_training_config(api: Mapping[str, Any], path: Path | None, args: argparse.Namespace):
    payload: dict[str, Any] = {}
    if path is not None:
        loaded = _read_yaml(path)
        if not isinstance(loaded, Mapping):
            raise CLIError("invalid_config", "Training configuration must be a YAML mapping.")
        training_payload = loaded.get("training", loaded)
        if not isinstance(training_payload, Mapping):
            raise CLIError("invalid_config", "The training configuration block must be an object.")
        payload.update(training_payload)
    overrides = {
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "device": args.device,
        "amp": args.amp,
        "ddp": args.ddp,
    }
    payload.update({key: value for key, value in overrides.items() if value is not None})
    try:
        return api["TrainingConfig"](**payload)
    except (TypeError, ValueError) as exc:
        raise CLIError("invalid_config", f"Invalid training configuration: {exc}") from exc


def _load_registered_model(api: Mapping[str, Any], args: argparse.Namespace):
    checkpoint_root = _directory(args.checkpoint_root, "checkpoint root", must_exist=True)
    reference = _validate_checkpoint_reference(args.checkpoint)
    manager = api["CheckpointManager"](checkpoint_root, str(args.experiment_id))
    record = _resolve_checkpoint_record(manager, reference, required=True)
    model_path = _optional_existing_file(args.model_config, "model config")
    model_config = _build_model_config(
        api,
        _pipeline_for_checkpoint(api, args.pipeline_config, record),
        model_path,
        statistics=None,
        registry_record=record,
    )
    model = api["MeshMultiphysicsSurrogate"](model_config)
    device = _resolve_device(args.device)
    resume_state = manager.load(
        model,
        Path(str(record["checkpoint_path"])),
        map_location=device,
        restore_rng=False,
    )
    model.to(device)
    model.eval()
    return manager, model, record, resume_state, device


def _resolve_checkpoint_record(manager: Any, reference: str | None, *, required: bool):
    if reference is None:
        return None
    if reference in _CHECKPOINT_ALIASES:
        try:
            return manager.registry.resolve(manager.experiment_id, reference, verify_checksum=True)
        except (FileNotFoundError, KeyError) as exc:
            if not required:
                return None
            raise CLIError("checkpoint_not_found", str(exc)) from exc
    path = _existing_file(reference, "checkpoint")
    for item in manager.registry.list(manager.experiment_id, existing_only=True):
        if Path(str(item.get("checkpoint_path"))).resolve() == path:
            manager.registry.verify(item)
            return item
    if required:
        raise CLIError(
            "checkpoint_not_registered",
            "Explicit checkpoints must be registered for verified model configuration loading.",
            details={"path": str(path), "experiment_id": manager.experiment_id},
        )
    return None


def _record_model_config(record: Mapping[str, Any]) -> dict[str, Any]:
    value = record.get("model_config")
    if not isinstance(value, Mapping):
        raise CLIError("invalid_checkpoint", "Checkpoint registry record lacks model_config.")
    nested = value.get("model", value)
    if not isinstance(nested, Mapping):
        raise CLIError("invalid_checkpoint", "Checkpoint model configuration is malformed.")
    return dict(nested)


def _checkpoint_identity(record: Mapping[str, Any], resume_state: Any) -> dict[str, Any]:
    return {
        "experiment_id": record.get("experiment_id"),
        "version": record.get("version"),
        "path": str(resume_state.path),
        "sha256": record.get("sha256"),
        "epoch": resume_state.epoch,
        "global_step": resume_state.global_step,
        "metrics": dict(resume_state.metrics),
    }


def _resolve_device(value: str | None):
    try:
        import torch
    except ImportError as exc:
        raise CLIError("capability_unavailable", "PyTorch is unavailable.") from exc
    requested = str(value or "auto").strip().lower()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        device = torch.device(requested)
    except (TypeError, RuntimeError) as exc:
        raise CLIError("invalid_input", f"Invalid PyTorch device {value!r}: {exc}") from exc
    if device.type == "cuda" and not torch.cuda.is_available():
        raise CLIError("capability_unavailable", "CUDA was requested but is not available.")
    if (
        device.type == "cuda"
        and device.index is not None
        and device.index >= torch.cuda.device_count()
    ):
        raise CLIError(
            "capability_unavailable",
            f"CUDA device index {device.index} does not exist; detected "
            f"{torch.cuda.device_count()} device(s).",
        )
    return device


def _validate_checkpoint_reference(value: str) -> str:
    text = str(value).strip()
    if not text:
        raise CLIError("invalid_input", "Checkpoint reference cannot be empty.")
    if text in _CHECKPOINT_ALIASES:
        return text
    return str(_existing_file(text, "checkpoint"))


def _read_case_records(path: Path) -> list[Mapping[str, Any]]:
    raw = _read_text(path)
    if path.suffix.lower() == ".jsonl":
        # Explicit read-only import of original line-framed case inputs.
        try:
            documents = [yaml_io.loads(line) for line in raw.splitlines() if line.strip()]
        except ValueError as exc:
            raise CLIError("invalid_yaml", f"Invalid original case stream in {path}: {exc}") from exc
    else:
        try:
            documents = yaml_io.load_all(raw)
        except ValueError as exc:
            raise CLIError("invalid_yaml", f"Invalid YAML case stream in {path}: {exc}") from exc
    value = documents[0] if len(documents) == 1 else documents
    if isinstance(value, Mapping) and "cases" in value:
        value = value["cases"]
    elif isinstance(value, Mapping):
        value = [value]
    if not isinstance(value, list) or any(not isinstance(item, Mapping) for item in value):
        raise CLIError(
            "invalid_input",
            "Cases YAML must be a mapping, a list, {cases: [...]}, or a document stream of mappings",
        )
    return value


def _load_callable(specification: str) -> Callable[..., Any]:
    module_name, separator, attribute_name = str(specification).partition(":")
    if not separator or not module_name or not attribute_name:
        raise CLIError("invalid_input", "--backend must use module:callable syntax")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise CLIError(
            "backend_unavailable",
            f"Could not import backend module {module_name!r}: {exc}",
        ) from exc
    value: Any = module
    for component in attribute_name.split("."):
        if not component:
            raise CLIError("invalid_input", "Backend callable path contains an empty component.")
        try:
            value = getattr(value, component)
        except AttributeError as exc:
            raise CLIError(
                "backend_unavailable",
                f"Backend callable {specification!r} does not exist.",
            ) from exc
    if not callable(value):
        raise CLIError("backend_unavailable", f"Backend target {specification!r} is not callable.")
    return value


def _read_text(path: Path | None) -> str:
    if path is None:
        raise CLIError("invalid_path", "A YAML path is required.")
    if path.is_symlink() or not path.is_file():
        raise CLIError("invalid_path", "A regular YAML input file is required.")
    with path.open("rb") as stream:
        raw = stream.read(yaml_io.MAX_BYTES + 1)
    if len(raw) > yaml_io.MAX_BYTES:
        raise CLIError("invalid_yaml", "YAML input exceeds its size limit.")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CLIError("invalid_yaml", "YAML input must be UTF-8.") from exc


def _read_yaml(path: Path | None) -> Any:
    try:
        return yaml_io.loads(_read_text(path))
    except ValueError as exc:
        raise CLIError("invalid_yaml", f"Invalid YAML in {path}: {exc}", details={"path": str(path)}) from exc


def _coerce_path(value: str | os.PathLike[str], label: str) -> Path:
    text = os.fspath(value).strip()
    if not text or "\x00" in text:
        raise CLIError("invalid_path", f"{label.capitalize()} path is empty or invalid.")
    try:
        return Path(text).expanduser().resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise CLIError("invalid_path", f"Invalid {label} path {text!r}: {exc}") from exc


def _existing_file(value: str | os.PathLike[str], label: str) -> Path:
    path = _coerce_path(value, label)
    if not path.is_file():
        raise CLIError(
            "path_not_found",
            f"{label.capitalize()} file not found: {path}",
            details={"path": str(path), "kind": "file"},
        )
    return path


def _optional_existing_file(value: str | None, label: str) -> Path | None:
    return _existing_file(value, label) if value is not None else None


def _directory(
    value: str | os.PathLike[str],
    label: str,
    *,
    must_exist: bool = False,
    create: bool = False,
) -> Path:
    path = _coerce_path(value, label)
    if path.exists() and not path.is_dir():
        raise CLIError(
            "invalid_path",
            f"{label.capitalize()} is not a directory: {path}",
            details={"path": str(path), "kind": "directory"},
        )
    if must_exist and not path.is_dir():
        raise CLIError(
            "path_not_found",
            f"{label.capitalize()} directory not found: {path}",
            details={"path": str(path), "kind": "directory"},
        )
    if create:
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise CLIError("path_unwritable", f"Could not create {label} {path}: {exc}") from exc
    return path


def _split_value(value: str) -> str | None:
    return None if value == "all" else value


def _validate_loader_options(batch_size: int, num_workers: int) -> None:
    if batch_size <= 0:
        raise CLIError("invalid_input", "--batch-size must be positive")
    if num_workers < 0:
        raise CLIError("invalid_input", "--num-workers cannot be negative")


def _mapping_item(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise CLIError("invalid_config", f"Each {label} must be a YAML mapping.")
    return dict(value)


def _configuration_items(value: Any, label: str, allowed: set[str]) -> list[dict[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise CLIError("invalid_config", f"{label.capitalize()} entries must be a YAML list.")
    result: list[dict[str, Any]] = []
    for item in value:
        mapping = _mapping_item(item, label)
        _reject_unknown(mapping, allowed, label)
        result.append(mapping)
    return result


def _reject_unknown(value: Mapping[str, Any], allowed: set[str], label: str) -> None:
    unknown = sorted(str(key) for key in value if key not in allowed)
    if unknown:
        raise CLIError(
            "invalid_config",
            f"Unknown {label} fields: {', '.join(unknown)}",
            details={"unknown_fields": unknown},
        )


def _command_hint(arguments: Sequence[str]) -> str:
    tokens = [item for item in arguments if item and not item.startswith("-")][:2]
    return ".".join(tokens) if tokens else "unknown"


def _plain_data(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _plain_data(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _plain_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain_data(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "tolist"):
        return _plain_data(value.detach().cpu().tolist())
    if hasattr(value, "tolist"):
        return _plain_data(value.tolist())
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _plain_data(value.to_dict())
    return str(value)


def _emit(payload: Mapping[str, Any]) -> None:
    sys.stdout.write(yaml_io.dumps(_plain_data(payload), sort_keys=True))


def _error_payload(
    command: str,
    error: CLIError,
    *,
    exception_type: str | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "code": error.code,
        "message": str(error),
        "type": exception_type or type(error).__name__,
        "details": error.details,
    }
    return {
        "schema_version": CLI_SCHEMA_VERSION,
        "encoding": CLI_ENCODING,
        "success": False,
        "command": command,
        "error": item,
    }


def _translate_exception(exc: Exception) -> CLIError:
    if isinstance(exc, CLIError):
        return exc
    if isinstance(exc, FileNotFoundError):
        return CLIError("path_not_found", str(exc))
    if isinstance(exc, PermissionError):
        return CLIError("permission_denied", str(exc))
    if isinstance(exc, yaml_io.YamlError):
        return CLIError("invalid_yaml", str(exc))
    if isinstance(exc, ImportError):
        return CLIError("capability_unavailable", str(exc))
    if isinstance(exc, (TypeError, ValueError, KeyError)):
        return CLIError("invalid_input", str(exc))
    return CLIError("operation_failed", str(exc) or type(exc).__name__)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    command = _command_hint(arguments)
    try:
        args = build_parser().parse_args(arguments)
        command = str(args._command)
        # Third-party backends occasionally print progress.  Preserve stdout as
        # a strict YAML channel and route incidental diagnostics to stderr.
        with contextlib.redirect_stdout(sys.stderr):
            result = args._handler(args)
        _emit(
            {
                "schema_version": CLI_SCHEMA_VERSION,
                "encoding": CLI_ENCODING,
                "success": True,
                "command": command,
                "result": result,
            }
        )
        return 0
    except KeyboardInterrupt:
        error = CLIError("interrupted", "Operation interrupted by the user.", exit_code=130)
        _emit(_error_payload(command, error))
        return error.exit_code
    except Exception as exc:
        error = _translate_exception(exc)
        _emit(_error_payload(command, error, exception_type=type(exc).__name__))
        return error.exit_code


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["CLI_SCHEMA_VERSION", "CLIError", "build_parser", "main"]
