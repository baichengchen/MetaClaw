"""Geometry setup and saved readiness packages for the existing workspace.

The service deliberately cannot launch an unqualified solver. The independent
DiscoveryController runs only with explicitly injected qualified adapters.
"""
from __future__ import annotations

from dataclasses import asdict
import copy
from pathlib import Path
import uuid

from .defaults import DEFAULTS, demo_problem, defaults_document, resolve_run_config
from .catalog import RegisteredCatalog, planar_choices
from .geometry import (TRANSFORM, closed, compile_geometry, eligible_configurations, geometry_schema,
                       issue, number, physical_blockers, preview_svg, validate_request)
from .ollama import ModelIntervention
from .persistence import ArtifactStore, RevisionConflict, decode, timestamp


def stage_result(stage: str, status: str, blockers: list, *, inputs=None, outputs=None, summary=None) -> dict:
    return {"schema_version": "ado.stage-result.v1", "stage": stage, "status": status, "inputs": inputs or [],
            "outputs": outputs or [], "summary": summary or "Required setup or numerical evidence is missing.",
            "compliance": [], "blockers": blockers, "exit_reason": blockers[0]["code"] if blockers else status,
            "next_rule_id": "RESOLVE_EXPLICIT_BLOCKERS_V1" if blockers else "MANUAL_SETUP_REVIEW_V1",
            "active_seconds": 0.0, "scientific_status": "UNVERIFIED"}


def stage_artifacts(stage: dict) -> dict:
    summary = f"# {stage['stage']}\n\n{stage['summary']}\n\nStatus: {stage['status']}\n\nExit: {stage['exit_reason']}\n\nNext rule: {stage['next_rule_id']}\n"
    if stage["blockers"]:
        summary += "\n" + "\n".join(f"- {b['path']}: {b['reason']}" for b in stage["blockers"]) + "\n"
    return {"stage_result.yaml": stage, "summary.md": summary, "artifact_manifest.yaml": {"schema_version": "ado.artifact-manifest.v2", "files": ["stage_result.yaml", "summary.md"], "evidence_level": "STRUCTURAL_ONLY"}}


class AdoService:
    def __init__(self, root: str | Path, *, model_client=None, default_model=None, library=None, capabilities=None, catalog_provider=None):
        self.store = ArtifactStore(root)
        self.model_client = model_client
        self.default_model = default_model or (lambda: None)
        self.library = copy.deepcopy(library or [])
        self.capabilities = capabilities or (lambda: {"production_search_ready": False})
        self.catalog_provider = catalog_provider
        self.catalog = RegisteredCatalog(self.store)

    def _get(self, kind: str, entity_id: str) -> dict:
        value = self.store.get(entity_id)
        if value.get("entity_kind") != kind:
            raise KeyError(entity_id)
        return value

    def status(self) -> dict:
        capabilities = self.capabilities()
        return {"schema_version": "ado.status.v1", "available": True, "capabilities": capabilities,
                "blockers": self.readiness_blockers(),
                "defaults": {"duration_seconds": DEFAULTS.total_active_seconds, "candidates_per_review": DEFAULTS.logical_batch_size},
                "algorithm_defaults": defaults_document(), "problem": asdict(demo_problem(coordinate_transform=TRANSFORM)),
                "setups": [{k: s.get(k) for k in ("id", "revision", "status", "updated_at")} for s in self.store.list("setup")],
                "runs": [{k: s.get(k) for k in ("id", "revision", "status", "updated_at")} for s in self.store.list("run")]}

    def models(self) -> dict:
        result = {"models": [], "default_model": self.default_model()}
        try:
            if self.model_client is None:
                raise ModelIntervention("MODEL_UNAVAILABLE", "Local Ollama is not configured.")
            result["models"] = self.model_client.models()
        except (ModelIntervention, OSError) as error:
            result.update(error=str(error), code=getattr(error, "code", "MODEL_UNAVAILABLE"))
        return result

    def materials(self) -> dict:
        configurations, blockers = planar_choices(self.library)
        if self.catalog_provider is not None:
            try:
                registered = self.catalog_provider()
                configurations.extend(self.catalog.surface_choices(registered["contracts"], registered["source_endpoint"]))
            except (OSError, ValueError, TypeError, KeyError) as error:
                blockers.append(issue("CONFIGURATION_SOURCE_UNAVAILABLE", "configuration_library", str(error)))
        if not configurations:
            blockers.append(issue("SETUP_INCOMPLETE", "material_configuration_id", "No registered physical assembly is available. Connect a PNGF worker with a registered bank and refresh, or register a reviewed planar layer/feed library on this runtime."))
        return {"configurations": configurations, "blockers": blockers,
                "registration_guidance": "Use PNGF matrix setup to inspect the connected worker. A runtime administrator can also set METACLAW_ADO_CONFIGURATION_LIBRARY to a reviewed planar configuration YAML sequence. Registration and selection do not qualify ADO execution."}

    def _validate_setup(self, setup: dict) -> dict:
        setup = copy.deepcopy(setup)
        blockers, _ = physical_blockers(setup["request"], self.library)
        catalog = self.materials()
        selected = next((entry for entry in catalog["configurations"] if entry["id"] == setup["request"]["material_configuration_id"]), None)
        previous = setup.get("configuration_snapshot")
        changed_configuration = bool(selected and previous and selected["id"] == previous["id"]
            and (selected.get("physical_contract", selected.get("physical_configuration")) != previous.get("physical_contract", previous.get("physical_configuration"))))
        if selected is not None:
            if not changed_configuration:
                setup["configuration_snapshot"] = copy.deepcopy(selected)
            blockers = [b for b in blockers if b["path"] != "material_configuration_id"]
            blockers.extend(selected["execution_blockers"])
            if changed_configuration:
                blockers.append(issue("CONFIGURATION_CHANGED", "material_configuration_id", "The registered physical definition changed under this ID. The saved snapshot remains fixed. Create a new setup or select a separately registered configuration version to adopt new physics."))
            for field in ("feed_configuration_id", "reference_plane"):
                if setup["request"][field] != selected[field] and not any(b["path"] == field for b in blockers):
                    blockers.append(issue("SETUP_INCOMPLETE", field, "The selected registered configuration requires its exact fixed feed and reference plane."))
        elif setup["request"]["material_configuration_id"]:
            if (setup.get("configuration_snapshot") or {}).get("id") != setup["request"]["material_configuration_id"]:
                setup["configuration_snapshot"] = None
            blockers = [b for b in blockers if b["path"] != "material_configuration_id"]
            blockers.append(issue("CONFIGURATION_UNAVAILABLE", "material_configuration_id", "The saved physical configuration is not registered on the current connection. Its previous snapshot is retained; reconnect that worker or explicitly select another configuration."))
        else:
            setup["configuration_snapshot"] = None
        if setup["geometry"] is None:
            blockers.append(issue("SETUP_INCOMPLETE", "geometry", "Generate or supply a supported structured geometry draft."))
            setup.update(parameters=[], preview_svg=None, compiled=None)
        elif changed_configuration:
            setup.update(parameters=[], preview_svg=None, compiled=None)
        else:
            try:
                compiled = compile_geometry(setup["geometry"], setup["request"], self.library)
                blockers = compiled["blockers"] + [b for b in blockers if b not in compiled["blockers"]]
                setup.update(compiled=compiled, parameters=setup["geometry"]["parameters"], preview_svg=preview_svg(compiled))
            except (ValueError, TypeError, KeyError, SyntaxError, ZeroDivisionError) as error:
                code = "EXTENSION_APPROVAL_REQUIRED" if str(error).startswith("EXTENSION_APPROVAL_REQUIRED") else "GEOMETRY_INVALID"
                blockers.append(issue(code, "geometry", str(error)))
                setup.update(compiled=None, parameters=[], preview_svg=None)
        setup["blockers"] = blockers
        setup["status"] = "SETUP_INCOMPLETE" if blockers else "GEOMETRY_READY_AWAITING_REVIEW"
        setup["stage_result"] = stage_result("GEOMETRY_SETUP", setup["status"], blockers,
            inputs=["request.yaml"], outputs=["geometry.yaml", "parameters.yaml", "preview.svg"] if setup["compiled"] else ["request.yaml"],
            summary="Geometry-only construction and continuous constraints were inspected. No EM solve, bank preparation, discretization qualification or fabrication certification was performed.")
        return setup

    def _save_setup(self, setup: dict, revision, operation: str) -> dict:
        artifacts = stage_artifacts(setup["stage_result"])
        artifacts.update({"request.yaml": setup["request"], "setup_result.yaml": {k: v for k, v in setup.items() if k != "preview_svg"}})
        if setup["geometry"] is not None:
            artifacts["geometry.yaml"] = setup["geometry"]
            artifacts["parameters.yaml"] = setup["parameters"]
        if setup["preview_svg"]:
            artifacts["preview.svg"] = setup["preview_svg"]
        setup["artifact_paths"] = sorted(artifacts)
        return self.store.save("setup", setup, revision, operation, artifacts)

    def create_setup(self, request: dict) -> dict:
        request = validate_request(request)
        if not request["model"]:
            request["model"] = self.default_model()
        setup = {"id": "setup_" + uuid.uuid4().hex, "entity_kind": "setup", "schema_version": "ado.setup.v1", "created_at": timestamp(),
                 "request": request, "geometry": None, "approved_revision": None, "model_receipts": [], "generation_count": 0}
        return self._save_setup(self._validate_setup(setup), None, "CREATE_SETUP")

    @staticmethod
    def _revision(value: dict, body: dict):
        if type(body.get("revision")) is not int or body["revision"] != value["revision"]:
            raise RevisionConflict("This ADO document changed. Reload before applying the edit.")

    def setup_action(self, entity_id: str, action: str, body: dict) -> dict:
        closed(body, {"revision"}, {"request", "geometry"} if action == "update" else set(), "setup action")
        setup = self._get("setup", entity_id)
        self._revision(setup, body)
        revision = setup["revision"]
        if action == "update":
            if "request" in body:
                setup["request"] = validate_request(body["request"])
            if "geometry" in body:
                if body["geometry"] is not None and not isinstance(body["geometry"], dict):
                    raise ValueError("geometry must be an object or null")
                setup["geometry"] = copy.deepcopy(body["geometry"])
            setup["approved_revision"] = None
            return self._save_setup(self._validate_setup(setup), revision, "UPDATE_SETUP")
        if action == "validate":
            setup["approved_revision"] = None
            return self._save_setup(self._validate_setup(setup), revision, "VALIDATE_SETUP")
        if action == "approve":
            setup = self._validate_setup(setup)
            if setup["blockers"]:
                raise ValueError("Setup has unresolved physical/geometry blockers and cannot be approved.")
            setup.update(approved_revision=revision + 1, status="GEOMETRY_APPROVED")
            setup["stage_result"] = stage_result("GEOMETRY_SETUP", "GEOMETRY_APPROVED", [], summary="User approved this exact geometry-only setup revision; numerical readiness remains a separate gate.")
            return self._save_setup(setup, revision, "APPROVE_SETUP")
        if action == "launch":
            return self._launch(setup)
        if action != "propose":
            raise KeyError(action)
        blockers, config = physical_blockers(setup["request"], self.library)
        checked = self._validate_setup(setup)
        if blockers or any(b["code"] in {"CONFIGURATION_CHANGED", "CONFIGURATION_UNAVAILABLE"} for b in checked["blockers"]):
            return self._save_setup(checked, revision, "PROPOSAL_BLOCKED_INPUTS")
        setup.update(status="SETUP_GENERATING", approved_revision=None, generation_count=setup["generation_count"] + 1)
        setup["stage_result"] = stage_result("GEOMETRY_SETUP", "SETUP_GENERATING", [], summary="One bounded local-model geometry proposal is in progress; no solver is running.")
        setup = self._save_setup(setup, revision, "PROPOSAL_STARTED")
        revision = setup["revision"]
        try:
            if self.model_client is None:
                raise ModelIntervention("MODEL_UNAVAILABLE", "Local Ollama is not configured.")
            geometry, receipt = self.model_client.propose(role="geometry", model=setup["request"]["model"],
                evidence={"request": setup["request"], "approved_configuration": config, "supported_operations": ["rectangle"],
                          "fixed_structures_are_supplied_by_registry": True, "targets": asdict(demo_problem(coordinate_transform=TRANSFORM))},
                schema=geometry_schema(), decision_index=setup["generation_count"] - 1)
            setup["model_receipts"].append(receipt)
            setup["geometry"] = geometry
            setup = self._validate_setup(setup)
        except (ModelIntervention, OSError, ValueError, TypeError) as error:
            failure = issue(getattr(error, "code", "MODEL_OUTPUT_INVALID"), "model", str(error))
            setup["blockers"] = [failure]
            setup["status"] = "SETUP_MODEL_INTERVENTION"
            setup["model_receipts"].append({"status": "REJECTED", "failure": failure, "automatic_retries": 0})
            setup["stage_result"] = stage_result("GEOMETRY_SETUP", setup["status"], setup["blockers"], summary="The model proposal failed. The saved draft is retained; retry requires an explicit user action.")
        return self._save_setup(setup, revision, "PROPOSAL_FINISHED")

    def readiness_blockers(self) -> list:
        # These are actual current integration boundaries, not client-editable
        # booleans that can promote a synthetic/native fixture to qualification.
        return [issue("BLOCKED_CAPABILITY", "solver.metrics", "The existing PNGF path has no qualified full-protocol total realized-gain and radiation-efficiency adapter for this demonstration."),
                issue("BLOCKED_CAPABILITY", "geometry.compiler", "General generated rectangle geometry has not been bound and qualified against an approved PNGF Yee-edge bank."),
                issue("RESOURCE_AUTHORIZATION_REQUIRED", "deployment", "A trusted worker configuration, exact compatible full-protocol bank and independent preparation resource authorization are required.")]

    def _launch(self, setup: dict) -> dict:
        blockers = list(setup["blockers"])
        if not setup["request"]["automatic_handoff_authorized"] and setup["approved_revision"] != setup["revision"]:
            blockers.append(issue("SETUP_REVIEW_REQUIRED", "setup.approved_revision", "Manual review of this exact setup revision is required before simulation handoff."))
        blockers.extend(self.readiness_blockers())
        request = setup["request"]
        config = resolve_run_config({"total_active_seconds": request["duration_seconds"], "logical_batch_size": request["candidates_per_review"], "population_size": request.get("population_size"), "model": request["model"]}, {"population_size": 48, "elite_count": 2})
        stage = stage_result("READINESS", "BLOCKED_CAPABILITY", blockers, inputs=[f"{setup['id']}@{setup['revision']}"],
            summary="Simulation handoff was recorded and checked. Required geometry, metric and resource qualifications are absent. The timed search has not started; no solver or preparation job was dispatched.")
        run = {"id": "run_" + uuid.uuid4().hex, "entity_kind": "run", "schema_version": "ado.run.v1", "created_at": timestamp(),
               "setup_id": setup["id"], "setup_revision": setup["revision"], "setup": copy.deepcopy(setup), "resolved_config": asdict(config),
               "problem": asdict(demo_problem(coordinate_transform=request["coordinate_transform"])), "status": "BLOCKED_CAPABILITY", "stage": "READINESS",
               "total_active_seconds": config.total_active_seconds, "active_elapsed_seconds": 0.0, "remaining_seconds": config.total_active_seconds,
               "wall_elapsed_seconds": 0.0, "preparation_elapsed_seconds": 0.0, "paused": False, "protocol": "COARSE", "model": config.model,
               "candidates_per_review": config.logical_batch_size, "bank_id": None, "worker_status": "NOT_DISPATCHED", "blockers": blockers,
               "stage_results": [stage], "decisions": [], "candidates": [], "verification": None, "timer_started": False, "user_events": []}
        artifacts = stage_artifacts(stage)
        artifacts.update({"request.yaml": request, "resolved_config.yaml": asdict(config), "capability_report.yaml": self.capabilities(),
                          "final_report.md": "# ADO readiness blocked\n\nNo antenna was evaluated. The setup remains exportable. Resolve the exact readiness blockers before a new launch.\n",
                          "checkpoint.yaml": run})
        # Consume the setup mutation token before publishing the handoff. Even a
        # blocked launch cannot race an edit or duplicate the same UI action.
        current_revision = setup["revision"]
        handoff = copy.deepcopy(setup)
        handoff["last_handoff_run_id"] = run["id"]
        if handoff["approved_revision"] == current_revision:
            handoff["approved_revision"] = current_revision + 1
        self._save_setup(handoff, current_revision, "SIMULATION_HANDOFF")
        return self.store.save("run", run, None, "HANDOFF_BLOCKED", artifacts)

    def run_action(self, entity_id: str, action: str, body: dict) -> dict:
        closed(body, {"revision"}, {"duration_seconds"} if action == "duration" else set(), "run action")
        run = self._get("run", entity_id)
        self._revision(run, body)
        revision = run["revision"]
        if run["status"] == "CANCELLED":
            raise ValueError("Cancelled runs are immutable; create a new handoff.")
        if action == "duration":
            duration = number(body.get("duration_seconds"), "duration_seconds", 600, 86400)
            run["user_events"].append({"actor": "user", "operation": "TOTAL_DURATION_EDIT", "old": run["total_active_seconds"], "new": duration, "at": timestamp(), "reason": "Explicit UI total-allowance edit"})
            run["total_active_seconds"] = duration
            run["remaining_seconds"] = max(0, duration - run["active_elapsed_seconds"])
        elif action == "cancel":
            run.update(status="CANCELLED", paused=False, stage="FINALIZE")
            run["stage_results"].append(stage_result("FINALIZE", "CANCELLED", [], summary="User cancelled this blocked handoff. No solver job existed; the setup and readiness receipts remain available."))
        elif action in {"pause", "resume", "retry"}:
            # Do not create a running animation or a timer for a blocked job.
            run["blockers"] = self.readiness_blockers()
            run["user_events"].append({"actor": "user", "operation": action.upper(), "at": timestamp(), "outcome": "BLOCKED_CAPABILITY"})
        else:
            raise KeyError(action)
        return self.store.save("run", run, revision, action.upper(), {"checkpoint.yaml": run, **stage_artifacts(run["stage_results"][-1])})

    def dispatch(self, parts: list[str], method: str, body: dict | None = None):
        if method == "GET":
            if parts == ["status"]:
                return self.status()
            if parts == ["models"]:
                return self.models()
            if parts == ["materials"]:
                return self.materials()
            kind = "setup" if parts[0] == "setups" else "run"
            value = self._get(kind, parts[1])
            if len(parts) == 2:
                return value
            if parts[2] == "export":
                return self.store.package(parts[1])
            if parts[2] == "replay":
                return self.store.replay(parts[1])
        if method == "POST":
            if parts == ["setups"]:
                return self.create_setup(body)
            if parts[0] == "setups":
                return self.setup_action(parts[1], parts[2], body)
            if parts[0] == "runs":
                return self.run_action(parts[1], parts[2], body)
        raise KeyError("Unknown ADO route")


def allowed_path(parts: list[str], method: str) -> bool:
    if not parts or len(parts) > 3:
        return False
    if len(parts) == 1:
        return method == "GET" and parts[0] in {"status", "models", "materials"} or method == "POST" and parts == ["setups"]
    if parts[0] not in {"setups", "runs"}:
        return False
    try:
        ArtifactStore.identifier(parts[1])
    except ValueError:
        return False
    if method == "GET":
        return len(parts) == 2 or parts[2] in {"export", "replay"}
    return method == "POST" and len(parts) == 3 and parts[2] in ({"update", "validate", "propose", "approve", "launch"} if parts[0] == "setups" else {"duration", "pause", "resume", "retry", "cancel"})
