from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPOSITORY_ROOT / "scripts" / "hfss_catalog_aedt_plan.py"
SCHEMA_PATH = REPOSITORY_ROOT / "scripts" / "hfss-catalog-aedt-plan.schema.yaml"

MODULE_SPEC = importlib.util.spec_from_file_location("hfss_catalog_aedt_plan", SCRIPT_PATH)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
planner = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(planner)


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _hash(value: str | bytes) -> str:
    data = value.encode("utf-8") if isinstance(value, str) else value
    return hashlib.sha256(data).hexdigest()


def _self_hash(record: dict[str, object], field: str) -> dict[str, object]:
    output = copy.deepcopy(record)
    output[field] = _hash(_canonical(output))
    return output


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(_canonical(record) + b"\n" for record in records))


def _seal_manifest(root: Path, fields: dict[str, object]) -> dict[str, object]:
    inventory: list[dict[str, object]] = []
    for path in sorted(item for item in root.rglob("*") if item.is_file() and item.name != "manifest.json"):
        data = path.read_bytes()
        inventory.append({
            "relative_path": path.relative_to(root).as_posix(),
            "byte_count": len(data),
            "sha256": _hash(data),
        })
    manifest = {
        **fields,
        "files": inventory,
        "content_tree_sha256": _hash(_canonical(inventory)),
    }
    manifest = _self_hash(manifest, "manifest_semantic_sha256")
    _write_json(root / "manifest.json", manifest)
    return manifest


def _reseal(root: Path) -> dict[str, object]:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    manifest.pop("files")
    manifest.pop("content_tree_sha256")
    manifest.pop("manifest_semantic_sha256")
    return _seal_manifest(root, manifest)


def _claims() -> dict[str, bool]:
    return {"runtime_evidence": False}


def _empty_roster(schema: str, field: str) -> dict[str, object]:
    return _self_hash({"schema": schema, "entries": [], "counts": {"entries": 0}}, field)


def _queue_fixture(tmp_path: Path) -> tuple[Path, Path]:
    construction_root = tmp_path / "construction-v3"
    simulation_root = tmp_path / "simulation-v4"
    construction_root.mkdir()
    simulation_root.mkdir()
    construction_queue_id = _hash("construction-queue")
    simulation_queue_id = _hash("simulation-queue")
    runtime_hold = "fixture_runtime_admission_not_granted"
    stage_names = [
        "runtime_admission",
        "disposable_inode_distinct_stage",
        "native_construction_or_nonmutating_open",
        "authenticated_native_readback",
        "receipt_seal",
    ]
    candidate_route_ids = [_hash(f"route-{index}") for index in range(4)]

    receipt_contract = _self_hash(
        {"schema": "fixture.receipt", "claims_at_publication": _claims()}, "contract_sha256"
    )
    issuance_contract = _self_hash(
        {
            "schema": planner.ISSUANCE_CONTRACT_SCHEMA,
            "issued_receipts_at_publication": 0,
            "promotion_claims_at_publication": 0,
            "separate_trusted_receipt_allowlist_membership_required": True,
            "standalone_self_hashed_receipt_accepted": False,
            "acceptance": copy.deepcopy(planner.ISSUANCE_ACCEPTANCE),
        },
        "contract_sha256",
    )
    future_gate = _self_hash(
        {
            "schema": "fixture.gate",
            "claims_at_publication": _claims(),
            "admitted": False,
            "this_queue_can_admit_simulation": False,
        },
        "contract_sha256",
    )
    _write_json(construction_root / "receipt-contract.json", receipt_contract)
    _write_json(construction_root / "receipt-issuance-contract.json", issuance_contract)
    _write_json(construction_root / "future-simulation-gate.json", future_gate)
    _write_json(construction_root / "issued-receipt-roster.json", _empty_roster("fixture.receipts", "roster_semantic_sha256"))
    _write_json(construction_root / "trusted-receipt-allowlist.json", _empty_roster("fixture.trust", "allowlist_semantic_sha256"))
    _write_json(construction_root / "run-receipt.schema.json", {"schema": "fixture.run-receipt"})
    run_receipt_hash = _hash((construction_root / "run-receipt.schema.json").read_bytes())

    jobs: list[dict[str, object]] = []
    routes: list[dict[str, object]] = []
    promotions: list[dict[str, object]] = []
    stages: list[dict[str, object]] = []
    for queue_ordinal, (candidate_ordinal, source_lane, operation) in enumerate(
        ((0, "translation", "native_construction"), (1, "native_existing", "nonmutating_native_open"))
    ):
        route_id = candidate_route_ids[candidate_ordinal]
        job_id = _hash(f"job-{candidate_ordinal}")
        stage_ids = [_hash(f"stage-{candidate_ordinal}-{ordinal}") for ordinal in range(len(stage_names))]
        job = _self_hash(
            {
                "attempt_count": 0,
                "claims": _claims(),
                "execution_admitted": False,
                "future_initial_route": queue_ordinal == 0,
                "held_stage_ids": stage_ids,
                "hold_reason": runtime_hold,
                "job_id": job_id,
                "lease_count": 0,
                "operation": operation,
                "predecessor_job_id": None,
                "predecessor_job_record_sha256": None,
                "predecessor_queue_id": _hash("predecessor"),
                "queue_id": construction_queue_id,
                "route_id": route_id,
                "schema": "metaclaw.hfss-construction-readback-job/3.0",
                "source_lane": source_lane,
                "state": "held",
            },
            "record_sha256",
        )
        jobs.append(job)
        for stage_ordinal, stage_name in enumerate(stage_names):
            stage_operation = operation if stage_name == "native_construction_or_nonmutating_open" else stage_name
            stages.append(_self_hash(
                {
                    "attempt_count": 0,
                    "claims": _claims(),
                    "depends_on_stage_id": stage_ids[stage_ordinal - 1] if stage_ordinal else None,
                    "execution_admitted": False,
                    "hold_reason": runtime_hold,
                    "job_id": job_id,
                    "lease_count": 0,
                    "operation": stage_operation,
                    "predecessor_queue_id": _hash("predecessor"),
                    "predecessor_stage_id": None,
                    "predecessor_stage_record_sha256": None,
                    "queue_id": construction_queue_id,
                    "route_id": route_id,
                    "schema": "metaclaw.hfss-construction-readback-held-stage/3.0",
                    "stage_id": stage_ids[stage_ordinal],
                    "stage_name": stage_name,
                    "stage_ordinal": stage_ordinal,
                    "state": "held",
                },
                "record_sha256",
            ))
        route = _self_hash(
            {
                "authoritative_source_baseline": {},
                "claims": _claims(),
                "execution_admitted": False,
                "execution_input_binding": {},
                "future_initial_route": queue_ordinal == 0,
                "future_simulation_gate_sha256": future_gate["contract_sha256"],
                "held_stage_ids": stage_ids,
                "hold_reason": runtime_hold,
                "job_id": job_id,
                "operation": operation,
                "original_source_binding": {},
                "planner_global_ordinal": candidate_ordinal,
                "planner_record_sha256": _hash(f"planner-{candidate_ordinal}"),
                "predecessor_queue_id": _hash("predecessor"),
                "predecessor_route_record_sha256": None,
                "queue_id": construction_queue_id,
                "queue_ordinal": queue_ordinal,
                "receipt_contract_sha256": receipt_contract["contract_sha256"],
                "receipt_issuance_contract_sha256": issuance_contract["contract_sha256"],
                "route_id": route_id,
                "run_receipt_schema_sha256": run_receipt_hash,
                "schema": "metaclaw.hfss-construction-readback-route/3.0",
                "source_lane": source_lane,
                "state": "held",
                "wave_id": "W00",
            },
            "record_sha256",
        )
        routes.append(route)
        promotions.append(_self_hash(
            {
                "claims": _claims(),
                "held_stage_ids": stage_ids,
                "issuance_contract_sha256": issuance_contract["contract_sha256"],
                "issued_receipt_present": False,
                "job_id": job_id,
                "operation": operation,
                "promotable_at_publication": False,
                "queue_id": construction_queue_id,
                "receipt_contract_sha256": receipt_contract["contract_sha256"],
                "route_id": route_id,
                "route_record_sha256": route["record_sha256"],
                "run_receipt_schema_sha256": run_receipt_hash,
                "schema": "metaclaw.hfss-construction-readback-promotion-source/3.0",
                "simulation_v3_accepts_this_queue_at_publication": False,
                "source_authority_manifest_sha256": _hash("source-authority"),
                "source_lane": source_lane,
                "source_record_sha256": _hash(f"source-{candidate_ordinal}"),
                "standalone_receipt_accepted": False,
                "trusted_allowlist_membership_required": True,
            },
            "record_sha256",
        ))

    exclusion = _self_hash(
        {
            "claims": _claims(),
            "corrupt_candidate_source_equivalence_asserted": False,
            "exclusion_lane": "forward_version_held",
            "hold_reason": "fixture_native_format_not_statically_inspectable",
            "job_created": False,
            "native_workspace_route_record_sha256": _hash("native-workspace-route"),
            "open_job_created": False,
            "planner_global_ordinal": 2,
            "planner_wave_id": "W01",
            "predecessor_excluded_record_sha256": None,
            "predecessor_queue_id": _hash("predecessor"),
            "project_sha256": _hash("native-project"),
            "queue_id": construction_queue_id,
            "readback_job_created": False,
            "route_id": candidate_route_ids[2],
            "schema": "metaclaw.hfss-construction-readback-excluded-native/3.0",
            "stage_ids": [],
            "staging_job_created": False,
            "workspace_binding": {},
        },
        "record_sha256",
    )
    _write_jsonl(construction_root / "jobs.jsonl", jobs)
    _write_jsonl(construction_root / "held-stages.jsonl", stages)
    _write_jsonl(construction_root / "actionable-routes.jsonl", routes)
    _write_jsonl(construction_root / "promotion-source-roster.jsonl", promotions)
    _write_jsonl(construction_root / "excluded-native.jsonl", [exclusion])
    construction_counts = {
        "actionable_routes": 2,
        "aedt_materialized": 0,
        "attempts": 0,
        "authenticated_native_readbacks": 0,
        "execution_admissions": 0,
        "field_bundles_validated": 0,
        "future_initial_routes": 1,
        "held_stages": 10,
        "issued_receipts": 0,
        "jobs": 2,
        "leases": 0,
        "native_actionable": 1,
        "native_companion_held": 0,
        "native_corrupt_human_held": 0,
        "native_excluded": 1,
        "native_forward_version_held": 1,
        "promotable_receipts": 0,
        "ready_to_simulate": 0,
        "solver_verified": 0,
        "translation_actionable": 1,
        "trusted_receipt_authorities": 0,
    }
    construction_summary = _self_hash(
        {
            "schema": "metaclaw.hfss-construction-readback-queue-summary/3.0",
            "queue_id": construction_queue_id,
            "claims": _claims(),
            "counts": construction_counts,
            "runtime_hold_reason": runtime_hold,
        },
        "summary_semantic_sha256",
    )
    _write_json(construction_root / "summary.json", construction_summary)
    construction_manifest = _seal_manifest(
        construction_root,
        {
            "schema": "metaclaw.hfss-construction-readback-queue-manifest/3.0",
            "queue_id": construction_queue_id,
            "claims": _claims(),
            "counts": construction_counts,
            "stage_names": stage_names,
            "receipt_contract_sha256": receipt_contract["contract_sha256"],
            "receipt_issuance_contract_sha256": issuance_contract["contract_sha256"],
            "future_simulation_gate_sha256": future_gate["contract_sha256"],
            "run_receipt_schema_sha256": run_receipt_hash,
            "published": True,
            "immutable": True,
            "create_once": True,
            "local_candidate_only": False,
            "mutable_queue_state_present": False,
        },
    )

    candidates: list[dict[str, object]] = []
    for ordinal, lane in enumerate(("translation", "native_aedt", "native_aedt", "legacy_hfss")):
        candidates.append(_self_hash(
            {
                "candidate_state": "awaiting_independent_promotion_receipt",
                "claims": _claims(),
                "global_ordinal": ordinal,
                "goal_subset": ordinal == 0,
                "group": "fixture",
                "lane": lane,
                "package_id": _hash(f"package-{ordinal}") if lane == "translation" else None,
                "planner_record_sha256": _hash(f"planner-{ordinal}"),
                "replacement_package_id": None,
                "route_id": candidate_route_ids[ordinal],
                "route_replacement_required": False,
                "schema": "metaclaw.hfss-simulation-candidate/1.0",
                "simulation_admitted": False,
                "simulation_job_seeded": False,
                "solve_eligible_at_seed": False,
                "source_identity": _hash(f"identity-{ordinal}"),
                "wave_id": "W00",
            },
            "candidate_record_sha256",
        ))
    bindings: list[dict[str, object]] = []
    for ordinal in (0, 1):
        job, route, promotion = jobs[ordinal], routes[ordinal], promotions[ordinal]
        bindings.append(_self_hash(
            {
                "candidate_global_ordinal": ordinal,
                "candidate_lane": candidates[ordinal]["lane"],
                "candidate_record_sha256": candidates[ordinal]["candidate_record_sha256"],
                "candidate_route_id": candidates[ordinal]["route_id"],
                "claims": _claims(),
                "construction_authority_manifest_semantic_sha256": construction_manifest["manifest_semantic_sha256"],
                "construction_authority_manifest_sha256": _hash((construction_root / "manifest.json").read_bytes()),
                "construction_job_id": job["job_id"],
                "construction_job_record_sha256": job["record_sha256"],
                "construction_promotion_source_record_sha256": promotion["record_sha256"],
                "construction_queue_id": construction_queue_id,
                "construction_receipt_contract_sha256": receipt_contract["contract_sha256"],
                "construction_route_record_sha256": route["record_sha256"],
                "construction_run_receipt_schema_sha256": run_receipt_hash,
                "issued_receipt_present": False,
                "promotable_at_publication": False,
                "schema": "metaclaw.hfss-simulation-construction-source-binding/4.0",
                "simulation_admitted": False,
                "simulation_job_created": False,
                "simulation_queue_id": simulation_queue_id,
                "simulation_stage_created": False,
                "trusted_receipt_authority_present": False,
            },
            "binding_record_sha256",
        ))
    nonactionable = [
        _self_hash(
            {
                "candidate_global_ordinal": ordinal,
                "candidate_lane": candidates[ordinal]["lane"],
                "candidate_record_sha256": candidates[ordinal]["candidate_record_sha256"],
                "candidate_route_id": candidates[ordinal]["route_id"],
                "claims": _claims(),
                "construction_excluded_record_sha256": exclusion["record_sha256"] if ordinal == 2 else None,
                "reason": (
                    "published_construction_v3_native_exclusion"
                    if ordinal == 2
                    else "legacy_hfss_requires_separate_authenticated_conversion_and_readback_authority"
                ),
                "schema": "metaclaw.hfss-simulation-nonactionable-candidate/4.0",
                "simulation_admitted": False,
                "simulation_job_created": False,
                "simulation_queue_id": simulation_queue_id,
                "simulation_stage_ids": [],
            },
            "record_sha256",
        )
        for ordinal in (2, 3)
    ]
    _write_jsonl(simulation_root / "candidates.jsonl", candidates)
    _write_jsonl(simulation_root / "construction-promotion-sources.jsonl", bindings)
    _write_jsonl(simulation_root / "nonactionable-candidates.jsonl", nonactionable)
    _write_json(simulation_root / "issued-construction-readback-receipts.json", _empty_roster("fixture.issued", "roster_semantic_sha256"))
    _write_json(simulation_root / "trusted-construction-receipt-authorities.json", _empty_roster("fixture.trusted", "roster_semantic_sha256"))
    for name in ("simulation-admissions.jsonl", "simulation-jobs.jsonl", "simulation-stages.jsonl"):
        (simulation_root / name).write_bytes(b"")
    simulation_counts = {
        "all_candidates": 4,
        "construction_sources": 2,
        "held_native_candidates": 1,
        "issued_construction_success_receipts": 0,
        "legacy_candidates": 1,
        "legacy_nonactionable_candidates": 1,
        "native_candidates": 2,
        "native_construction_sources": 1,
        "nonactionable_candidates": 2,
        "promotable_construction_receipts": 0,
        "simulation_admissions": 0,
        "simulation_jobs": 0,
        "simulation_stages": 0,
        "translation_candidates": 1,
        "translation_construction_sources": 1,
        "trusted_construction_receipt_authorities": 0,
    }
    simulation_summary = _self_hash(
        {
            "schema": "metaclaw.hfss-separate-simulation-queue-summary/4.0",
            "queue_id": simulation_queue_id,
            "construction_queue_id": construction_queue_id,
            "claims": _claims(),
            "counts": simulation_counts,
        },
        "summary_semantic_sha256",
    )
    _write_json(simulation_root / "summary.json", simulation_summary)
    _seal_manifest(
        simulation_root,
        {
            "schema": "metaclaw.hfss-separate-simulation-queue-manifest/4.0",
            "queue_id": simulation_queue_id,
            "claims": _claims(),
            "counts": simulation_counts,
            "published_construction_v3": {
                "manifest_sha256": _hash((construction_root / "manifest.json").read_bytes()),
                "manifest_semantic_sha256": construction_manifest["manifest_semantic_sha256"],
                "content_tree_sha256": construction_manifest["content_tree_sha256"],
                "queue_id": construction_queue_id,
                "issued_receipts": 0,
                "trusted_receipt_authorities": 0,
            },
            "published": True,
            "immutable": True,
            "create_once": True,
            "local_candidate_only": False,
            "mutable_queue_state_present": False,
        },
    )
    return simulation_root, construction_root


def test_committed_snapshot_and_plan_cover_every_catalog_candidate() -> None:
    snapshot = planner.yaml_io.read_yaml(REPOSITORY_ROOT / planner.DEFAULT_EXTERNAL_SNAPSHOT)
    planner.validate_external_snapshot(snapshot)
    plan = planner.build_plan(REPOSITORY_ROOT)

    assert snapshot["summary"]["candidate_count"] == 2217
    assert snapshot["summary"]["lane_counts"] == {
        "legacy_hfss": 180,
        "native_aedt": 584,
        "translation": 1453,
    }
    assert snapshot["summary"]["construction_job_count"] == 1957
    assert snapshot["summary"]["construction_issued_receipt_count"] == 0
    assert plan["external_queue_catalog"]["summary"] == snapshot["summary"]
    assert "C:\\" not in json.dumps(snapshot)


def test_closed_schema_roots_match_both_generated_artifacts() -> None:
    schema = planner.yaml_io.read_yaml(SCHEMA_PATH)
    snapshot = planner.yaml_io.read_yaml(REPOSITORY_ROOT / planner.DEFAULT_EXTERNAL_SNAPSHOT)
    plan = planner.yaml_io.read_yaml(REPOSITORY_ROOT / planner.DEFAULT_OUTPUT)

    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["$defs"]["externalSnapshot"]["additionalProperties"] is False
    assert schema["$defs"]["plan"]["additionalProperties"] is False
    assert set(schema["$defs"]["externalSnapshot"]["required"]) == set(snapshot)
    assert set(schema["$defs"]["plan"]["required"]) == set(plan)


def test_generic_queue_audit_classifies_all_four_routes(tmp_path: Path) -> None:
    simulation_root, construction_root = _queue_fixture(tmp_path)

    snapshot = planner.audit_external_queues(simulation_root, construction_root)
    planner.validate_external_snapshot(snapshot)

    assert snapshot["summary"]["lane_counts"] == {
        "legacy_hfss": 1,
        "native_aedt": 2,
        "translation": 1,
    }
    assert snapshot["summary"]["route_counts"] == {
        "held_native_no_safe_automation": 1,
        "legacy_hfss_conversion_authority_required": 1,
        "published_native_nonmutating_open_job": 1,
        "published_translation_construction_job": 1,
    }


def test_queue_audit_rejects_manifest_bound_byte_drift(tmp_path: Path) -> None:
    simulation_root, construction_root = _queue_fixture(tmp_path)
    with (simulation_root / "candidates.jsonl").open("ab") as stream:
        stream.write(b" ")

    with pytest.raises(planner.HfssCatalogPlanError, match="inventory binding mismatch"):
        planner.audit_external_queues(simulation_root, construction_root)


def test_queue_audit_rejects_record_self_hash_drift_even_after_reseal(tmp_path: Path) -> None:
    simulation_root, construction_root = _queue_fixture(tmp_path)
    path = simulation_root / "candidates.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    records[0]["candidate_state"] = "awaiting_construction_readback_source_receipt"
    _write_jsonl(path, records)
    _reseal(simulation_root)

    with pytest.raises(planner.HfssCatalogPlanError, match="semantic record SHA-256 mismatch"):
        planner.audit_external_queues(simulation_root, construction_root)


def test_queue_audit_rejects_unknown_construction_job_join(tmp_path: Path) -> None:
    simulation_root, construction_root = _queue_fixture(tmp_path)
    path = simulation_root / "construction-promotion-sources.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    records[0]["construction_job_id"] = _hash("unknown-job")
    records[0].pop("binding_record_sha256")
    records[0] = _self_hash(records[0], "binding_record_sha256")
    _write_jsonl(path, records)
    _reseal(simulation_root)

    with pytest.raises(planner.HfssCatalogPlanError, match="referenced construction record is absent"):
        planner.audit_external_queues(simulation_root, construction_root)


@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        ("schema", "issuance contract schema mismatch"),
        ("issued_receipts", "issuance contract publication counts"),
        ("promotion_claims", "issuance contract publication counts"),
        ("trusted_allowlist", "issuance contract trust/standalone policy"),
        ("standalone_self_hash", "issuance contract trust/standalone policy"),
        ("required_acceptance", "issuance contract acceptance policy"),
        ("standalone_acceptance", "issuance contract acceptance policy"),
        ("extra_acceptance", "issuance contract acceptance policy"),
    ],
)
def test_queue_audit_rejects_resealed_issuance_contract_drift(
    tmp_path: Path, mutation: str, expected: str
) -> None:
    simulation_root, construction_root = _queue_fixture(tmp_path)
    path = construction_root / "receipt-issuance-contract.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document.pop("contract_sha256")
    if mutation == "schema":
        document["schema"] = "fixture.unsupported-issuance"
    elif mutation == "issued_receipts":
        document["issued_receipts_at_publication"] = 1
    elif mutation == "promotion_claims":
        document["promotion_claims_at_publication"] = 1
    elif mutation == "trusted_allowlist":
        document["separate_trusted_receipt_allowlist_membership_required"] = False
    elif mutation == "standalone_self_hash":
        document["standalone_self_hashed_receipt_accepted"] = True
    elif mutation == "required_acceptance":
        document["acceptance"]["signed_sp05_plus_runtime_identity_required"] = False
    elif mutation == "standalone_acceptance":
        document["acceptance"]["standalone_or_unlisted_receipt_accepted"] = True
    else:
        document["acceptance"]["unreviewed_acceptance_flag"] = True
    _write_json(path, _self_hash(document, "contract_sha256"))
    _reseal(construction_root)

    with pytest.raises(planner.HfssCatalogPlanError, match=expected):
        planner.audit_external_queues(simulation_root, construction_root)


@pytest.mark.parametrize(
    "field",
    [
        "receipt_contract_sha256",
        "receipt_issuance_contract_sha256",
        "future_simulation_gate_sha256",
        "run_receipt_schema_sha256",
    ],
)
def test_queue_audit_rejects_resealed_route_contract_hash_drift(
    tmp_path: Path, field: str
) -> None:
    simulation_root, construction_root = _queue_fixture(tmp_path)
    path = construction_root / "actionable-routes.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    records[0].pop("record_sha256")
    records[0][field] = _hash(f"tampered-route-{field}")
    records[0] = _self_hash(records[0], "record_sha256")
    _write_jsonl(path, records)
    _reseal(construction_root)

    with pytest.raises(planner.HfssCatalogPlanError, match="route contract hash binding mismatch"):
        planner.audit_external_queues(simulation_root, construction_root)


@pytest.mark.parametrize(
    "field",
    ["issuance_contract_sha256", "receipt_contract_sha256", "run_receipt_schema_sha256"],
)
def test_queue_audit_rejects_resealed_promotion_contract_hash_drift(
    tmp_path: Path, field: str
) -> None:
    simulation_root, construction_root = _queue_fixture(tmp_path)
    path = construction_root / "promotion-source-roster.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    records[0].pop("record_sha256")
    records[0][field] = _hash(f"tampered-promotion-{field}")
    records[0] = _self_hash(records[0], "record_sha256")
    _write_jsonl(path, records)
    _reseal(construction_root)

    with pytest.raises(planner.HfssCatalogPlanError, match="promotion contract hash binding mismatch"):
        planner.audit_external_queues(simulation_root, construction_root)


def test_snapshot_validation_rejects_semantically_rehashed_route_mismatch() -> None:
    snapshot = planner.yaml_io.read_yaml(REPOSITORY_ROOT / planner.DEFAULT_EXTERNAL_SNAPSHOT)
    snapshot["candidates"][0]["route_id"] = "held_native_no_safe_automation"
    body = {key: value for key, value in snapshot.items() if key != "snapshot_sha256"}
    snapshot["snapshot_sha256"] = _hash(planner._canonical_yaml(body))

    with pytest.raises(planner.HfssCatalogPlanError, match="lane/state/route mismatch"):
        planner.validate_external_snapshot(snapshot)


def test_explicit_v1_import_preserves_evidence_and_declares_v2_yaml_binding(tmp_path: Path) -> None:
    original = (REPOSITORY_ROOT / "scripts/hfss-catalog-external-queue-snapshot.json").read_bytes()
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_bytes(original)
    legacy = json.loads(original)
    with pytest.raises(planner.HfssCatalogPlanError, match="unsupported schema"):
        planner.validate_external_snapshot(legacy)
    output = planner.import_legacy_snapshot(tmp_path, Path("legacy.json"), Path("current.yaml"))
    converted = planner.yaml_io.read_yaml(output)
    assert legacy_path.read_bytes() == original
    assert converted["schema"] == planner.EXTERNAL_SNAPSHOT_SCHEMA
    assert converted["binding_encoding"] == planner.OWNED_BINDING_ENCODING
    for key in ("source_authorities", "routes", "candidates", "summary", "claim_boundaries"):
        assert converted[key] == legacy[key]
    assert not output.read_text(encoding="utf-8").lstrip().startswith("{")
    with pytest.raises(planner.HfssCatalogPlanError, match="already exists"):
        planner.import_legacy_snapshot(tmp_path, Path("legacy.json"), Path("current.yaml"))


def test_owned_writer_rejects_json_extension_and_yaml_reader_rejects_duplicates(tmp_path: Path) -> None:
    with pytest.raises(planner.HfssCatalogPlanError, match="must use .yaml"):
        planner._write_repository_payload(tmp_path, Path("future.json"), b"kind: plan\n")
    assert not (tmp_path / "future.json").exists()
    (tmp_path / "duplicate.yaml").write_text("kind: first\nkind: second\n", encoding="utf-8")
    with pytest.raises(planner.HfssCatalogPlanError, match="invalid YAML"):
        planner._read_yaml(tmp_path, "duplicate.yaml")
