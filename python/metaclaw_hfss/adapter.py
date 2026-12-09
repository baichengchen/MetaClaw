"""One object that ties the text engine, diagnostics, repair, creation and the managed engine together."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable, Mapping

from . import create as _create
from .aedt_doc import AedtDocument
from .diagnose import DiagnosticReport, diagnose_project
from .engine import (
    HfssEngineConfig, HfssLease, PreflightResult, acquire_hfss_lease, build_batch_command,
    parse_touchstone_export, preflight_aedt_environment,
)
from .repair import RepairPlan, RepairReceipt, apply_text_repairs, plan_repairs

__all__ = ["HfssAdapter"]


class HfssAdapter:
    """Text-first HFSS project adapter. Only :meth:`batch_command` and :meth:`lease` touch the engine layer."""

    def __init__(self, config: HfssEngineConfig | None = None):
        self.config = config or HfssEngineConfig()

    # ----- text layer
    @staticmethod
    def load(path: str | os.PathLike) -> AedtDocument:
        return AedtDocument.load(path)

    def inspect(self, path: str | os.PathLike) -> dict[str, Any]:
        return self.load(path).inspect()

    @staticmethod
    def diagnose(source: str | os.PathLike | AedtDocument, *,
                 stl_paths: Iterable[str | os.PathLike] | None = None) -> DiagnosticReport:
        return diagnose_project(source, stl_paths=stl_paths)

    @staticmethod
    def plan(source: str | os.PathLike | AedtDocument, *, default_freq_ghz: float | None = None) -> RepairPlan:
        doc = source if isinstance(source, AedtDocument) else AedtDocument.load(source)
        return plan_repairs(diagnose_project(doc), doc=doc, default_freq_ghz=default_freq_ghz)

    def repair(self, source: str | os.PathLike, output: str | os.PathLike, *,
               default_freq_ghz: float | None = None, overwrite: bool = False) -> RepairReceipt:
        """Repair a copy: the source is read, the repaired project is written to ``output``."""
        source, output = Path(source), Path(output)
        if source.resolve() == output.resolve():
            raise ValueError("repair writes a new file; output must differ from the source")
        doc = AedtDocument.load(source)
        receipt = apply_text_repairs(doc, default_freq_ghz=default_freq_ghz)
        doc.save(output, overwrite=overwrite)
        return receipt

    @staticmethod
    def create(kind: str, path: str | os.PathLike | None = None, *, overwrite: bool = False,
               scene: Mapping[str, Any] | None = None, **parameters: Any) -> AedtDocument:
        if kind == "scene":
            if scene is None:
                raise ValueError("kind 'scene' needs a scene mapping")
            return _create.create_from_scene_spec(scene, path, overwrite=overwrite)
        builders = {"patch": _create.create_patch_antenna_project, "cavity": _create.create_cavity_filter_project,
                    "unitcell": _create.create_unit_cell_project}
        if kind not in builders:
            raise ValueError(f"kind must be one of {sorted(builders) + ['scene']}")
        return builders[kind](path, overwrite=overwrite, **parameters)

    # ----- engine layer
    def preflight(self, **kwargs: Any) -> PreflightResult:
        return preflight_aedt_environment(self.config, **kwargs)

    def lease(self, owner: str, timeout_s: float = 0.0) -> HfssLease:
        return acquire_hfss_lease(self.config, owner=owner, timeout_s=timeout_s)

    def batch_command(self, project: str | os.PathLike, **kwargs: Any) -> list[str]:
        """Preflight, then build the batch argument list. Raises if preflight fails."""
        executable = self.preflight().require().executable
        return build_batch_command(self.config, project, executable=executable, **kwargs)

    @staticmethod
    def read_touchstone(path: str | os.PathLike, **kwargs: Any):
        return parse_touchstone_export(path, **kwargs)
