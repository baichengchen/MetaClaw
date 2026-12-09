"""COMSOL-to-MetaClaw dataset generation and orchestration primitives.

The package intentionally contains no analytical or mock solver fallback.  A
sample is committed only after a strict backend reports a verified solver run.
"""

from importlib import import_module

from .dataset import (
    DATASET_SCHEMA_VERSION,
    AppendReport,
    DatasetSample,
    DistillationDataset,
    IntegrityIssue,
    IntegrityReport,
    SimulationFailure,
    sample_fingerprint,
)
from .resources import (
    DiskResource,
    GPUResource,
    ResourceAssignment,
    ResourceInventory,
    ResourcePlanner,
    ResourcePlanningError,
)
from .comsol_runner import ComsolDatasetRunner, RunOutcome, SimulationCase
from .scheduler import (
    ActiveLearningQueue,
    BackgroundJobManager,
    DOEGenerator,
    DesignPoint,
    ParameterSpec,
    ScheduleReport,
    SimulationScheduler,
)

_LAZY_EXPORTS = {
    # Pipeline and model exports are deliberately lazy.  Importing a Python
    # submodule always executes this package initializer first, so eagerly
    # importing ``pipeline`` made dataset/resource/scheduler-only consumers
    # load PyTorch even though those layers do not use it.
    "DistillationTorchDataset": (".pipeline", "DistillationTorchDataset"),
    "FieldTarget": (".pipeline", "FieldTarget"),
    "JOULE_THERMAL_STRUCTURAL_CONFIG": (
        ".pipeline",
        "JOULE_THERMAL_STRUCTURAL_CONFIG",
    ),
    "MeshBatchConfig": (".pipeline", "MeshBatchConfig"),
    "ParameterFeature": (".pipeline", "ParameterFeature"),
    "ScalarQOI": (".pipeline", "ScalarQOI"),
    "collate_mesh_batches": (".pipeline", "collate_mesh_batches"),
    "normalization_statistics": (".pipeline", "normalization_statistics"),
    "sample_to_mesh_batch": (".pipeline", "sample_to_mesh_batch"),
    "SurrogateConfig": (".model", "SurrogateConfig"),
    "MeshMultiphysicsSurrogate": (".model", "MeshMultiphysicsSurrogate"),
    "EncodedMesh": (".model", "EncodedMesh"),
    "FieldFlowModel": (".flow", "FieldFlowModel"),
    "FieldFlowTrainer": (".flow", "FieldFlowTrainer"),
    "FlowMatchingConfig": (".flow", "FlowMatchingConfig"),
    "SinusoidalTimeEmbedding": (".flow", "SinusoidalTimeEmbedding"),
    "pretrain_field_flow": (".flow", "pretrain_field_flow"),
    "DataEfficiencyResult": (".experiment", "DataEfficiencyResult"),
    "SweepPoint": (".experiment", "SweepPoint"),
    "run_data_efficiency_experiment": (".experiment", "run_data_efficiency_experiment"),
    "evaluate_surrogate": (".experiment", "evaluate_surrogate"),
    "synthetic_config": (".experiment", "synthetic_config"),
    "generate_synthetic_mesh_batch": (".experiment", "generate_synthetic_mesh_batch"),
    "make_synthetic_pool": (".experiment", "make_synthetic_pool"),
    "field_smoothness_penalty_hook": (".penalties", "field_smoothness_penalty_hook"),
    "passivity_penalty_hook": (".penalties", "passivity_penalty_hook"),
    "physics_penalty_hooks": (".penalties", "physics_penalty_hooks"),
    "EnsemblePredictor": (".uncertainty", "EnsemblePredictor"),
    "ConformalCalibrator": (".uncertainty", "ConformalCalibrator"),
    "OODDetector": (".uncertainty", "OODDetector"),
    "OODResult": (".uncertainty", "OODResult"),
    "CheckpointManager": (".checkpoints", "CheckpointManager"),
    "ModelRegistry": (".checkpoints", "ModelRegistry"),
    "ResumeState": (".checkpoints", "ResumeState"),
    "TrainingConfig": (".train", "TrainingConfig"),
    "TrainingState": (".train", "TrainingState"),
    "SurrogateTrainer": (".train", "SurrogateTrainer"),
    "train_surrogate": (".train", "train_surrogate"),
    "build_dataloader": (".train", "build_dataloader"),
    "SurrogateEvaluator": (".evaluate", "SurrogateEvaluator"),
    "SurrogateInferenceEngine": (".evaluate", "SurrogateInferenceEngine"),
    "evaluate_model": (".evaluate", "evaluate_model"),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(name)
    value = getattr(import_module(target[0], __name__), target[1])
    globals()[name] = value
    return value

__all__ = [
    "DATASET_SCHEMA_VERSION",
    "AppendReport",
    "ActiveLearningQueue",
    "BackgroundJobManager",
    "CheckpointManager",
    "ComsolDatasetRunner",
    "ConformalCalibrator",
    "DatasetSample",
    "DistillationTorchDataset",
    "DOEGenerator",
    "DesignPoint",
    "DiskResource",
    "DistillationDataset",
    "DataEfficiencyResult",
    "EncodedMesh",
    "FieldFlowModel",
    "FieldFlowTrainer",
    "FlowMatchingConfig",
    "GPUResource",
    "SweepPoint",
    "evaluate_surrogate",
    "field_smoothness_penalty_hook",
    "generate_synthetic_mesh_batch",
    "make_synthetic_pool",
    "passivity_penalty_hook",
    "physics_penalty_hooks",
    "run_data_efficiency_experiment",
    "synthetic_config",
    "FieldTarget",
    "IntegrityIssue",
    "IntegrityReport",
    "EnsemblePredictor",
    "MeshMultiphysicsSurrogate",
    "MeshBatchConfig",
    "ModelRegistry",
    "OODDetector",
    "OODResult",
    "ParameterSpec",
    "ParameterFeature",
    "ResourceAssignment",
    "ResourceInventory",
    "ResourcePlanner",
    "ResourcePlanningError",
    "ResumeState",
    "RunOutcome",
    "ScheduleReport",
    "SimulationCase",
    "SimulationFailure",
    "SimulationScheduler",
    "SinusoidalTimeEmbedding",
    "ScalarQOI",
    "SurrogateConfig",
    "SurrogateEvaluator",
    "SurrogateInferenceEngine",
    "SurrogateTrainer",
    "TrainingConfig",
    "TrainingState",
    "build_dataloader",
    "JOULE_THERMAL_STRUCTURAL_CONFIG",
    "collate_mesh_batches",
    "evaluate_model",
    "pretrain_field_flow",
    "sample_fingerprint",
    "normalization_statistics",
    "sample_to_mesh_batch",
    "train_surrogate",
]
