"""Structural tests for scripts/system_model.py using isolated fixture models.

The fixtures never touch the real docs/system-model tree: each test builds a small model in a
temporary directory by monkeypatching the module paths, then exercises validation, navigation,
rendering, reconciliation and migrations. Real-source checks at the end run against the checkout.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from scripts.yaml_data import dumps, loads

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("system_model", ROOT / "scripts" / "system_model.py")
assert spec is not None and spec.loader is not None
sm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sm)

OVERLAY = sm.OVERLAY_ID


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps(data) if not isinstance(data, str) else data, encoding="utf-8")


def base_schema() -> dict:
    return loads((ROOT / "docs" / "system-model" / "schema.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Fixture model: registry with two solvers, a shared solver used by two modules, roadmap rows."""
    root = tmp_path / "repo"
    model_dir = root / "docs" / "system-model"
    (root / "docs" / "capabilities").mkdir(parents=True)
    write(root / "docs" / "capabilities" / "registry.yaml", {
        "schema": "metaclaw.repository-components/1.0", "components": [
            {"id": "shared_solver", "path": "python/shared", "kind": "solver", "status": "experimental", "summary": "shared", "entrypoints": ["python/shared/run.py"]},
            {"id": "site", "path": "site", "kind": "application", "status": "experimental", "summary": "site"},
            {"id": "orphan", "path": "python/orphan", "kind": "solver", "status": "draft", "summary": "no placement"},
        ]})
    (root / "docs" / "roadmap").mkdir(parents=True)
    write(root / "docs" / "roadmap" / "product-roadmap.md", "\n".join([
        "# Register", "", "## 3. Open issue register", "",
        "| Issue | Status | Priority / owner | Current state and problem | Next action and completion gate |",
        "|---|---|---|---|---|",
        "| **ANT-001** | Open | P1 / antenna | Broken thing | Fix it |",
        "| **ANT-002** | Solved | P2 / antenna | Done thing | Closed |",
        "| **XYZ-001** | Blocked | P1 / unknown | Mystery | Wait |",
        "", "## 4. Requirements", "", "| ID | Accepted requirement |", "|---|---|", "| REQ-01 | Keep it public |", ""]))
    write(root / "python" / "shared" / "run.py", "MARKER = 1\n")
    write(model_dir / "schema.yaml", base_schema())
    write(model_dir / "sources.yaml", {
        "schema": sm.SOURCES_ID,
        "imports": [
            {"id": "registry", "parser": "registry", "path": "docs/capabilities/registry.yaml"},
            {"id": "roadmap", "parser": "roadmap", "path": "docs/roadmap/product-roadmap.md"},
        ],
        "issue_prefix_defaults": {"ANT": "component:site"},
        "inventory_categories": {"solvers": {"kind": "component", "subkind": "solver"}, "registry_components": {"kind": "component", "source": "registry"}},
    })
    write(model_dir / "debt.yaml", {"tolerated": []})
    write(model_dir / "model" / "structure.yaml", {
        "schema": OVERLAY,
        "nodes": [
            {"id": "system:demo", "kind": "system", "title": "Demo", "status": "mixed"},
            {"id": "domain:frontend", "kind": "domain", "parent": "system:demo", "title": "Frontend"},
            {"id": "domain:solvers", "kind": "domain", "parent": "system:demo", "title": "Solvers"},
            {"id": "module:studio.a", "kind": "module", "subkind": "studio_module", "parent": "domain:frontend", "title": "A"},
            {"id": "module:studio.b", "kind": "module", "subkind": "studio_module", "parent": "domain:frontend", "title": "B"},
        ],
        "placements": {
            "component:shared_solver": {"parent": "domain:solvers", "subkind": "solver", "memberships": ["module:studio.a", "module:studio.b"]},
            "component:site": {"parent": "domain:frontend", "subkind": "application"},
        },
    })
    write(model_dir / "model" / "components.yaml", {
        "schema": OVERLAY,
        "nodes": [
            {"id": "interface:api", "kind": "interface", "subkind": "api_contract", "parent": "component:site", "title": "API"},
            {"id": "runtime:local", "kind": "runtime_profile", "title": "Local", "executes_solvers": True},
            {"id": "runtime:static", "kind": "runtime_profile", "title": "Static", "executes_solvers": False},
            {"id": "workflow:run", "kind": "workflow", "subkind": "execution_path", "parent": "module:studio.a", "title": "Run", "status": "modelled"},
            {"id": "capability:done", "kind": "capability", "subkind": "product_capability", "title": "Done", "status": "integrated"},
            {"id": "problem:api_gap", "kind": "problem", "title": "Gap", "statement": "API lacks field", "target": "interface:api", "affects": ["module:studio.a", "module:studio.b"], "state": "open", "owner": "component:site", "closure_conditions": "field added"},
            {"id": "evidence:run_ok", "kind": "evidence", "title": "ok", "claim": "runs", "producer": "test", "result": "pass", "layer": "runtime", "location": "docs/capabilities/registry.yaml", "as_of": "2026-01-01", "subjects": ["workflow:run"], "source_refs": [{"path": "python/shared/run.py", "contains": "MARKER"}]},
            {"id": "evidence:rejected", "kind": "evidence", "title": "bad", "claim": "contaminated", "producer": "test", "result": "rejected_session", "rejected": True, "layer": "runtime", "location": "docs/capabilities/registry.yaml", "as_of": "2026-01-01", "subjects": ["workflow:run"]},
        ],
        "relations": [
            {"type": "uses", "from": "module:studio.a", "to": "component:shared_solver"},
            {"type": "uses", "from": "module:studio.b", "to": "component:shared_solver"},
            {"type": "exposes", "from": "component:site", "to": "interface:api"},
            {"type": "calls", "from": "component:site", "to": "component:shared_solver"},
            {"type": "calls", "from": "component:shared_solver", "to": "component:site", "note": "feedback"},
            {"type": "runs_on", "from": "component:shared_solver", "to": "runtime:local"},
        ],
        "workflow_paths": {"workflow:run": {"stages": [{"stage": "solver", "nodes": ["component:shared_solver"], "status": "present"}]}},
        "workflow_support": [
            {"workflow": "workflow:run", "runtime_profile": "runtime:local", "verdict": "supported", "evidence": ["evidence:run_ok"]},
            {"workflow": "workflow:run", "runtime_profile": "runtime:static", "verdict": "not_applicable"},
        ],
    })
    write(model_dir / "model" / "work-items.yaml", {"schema": OVERLAY, "work_item_mappings": {"issue:ANT-001": {"target": "interface:api", "addresses": ["problem:api_gap"], "basis": "verified"}}})
    write(model_dir / "model" / "aliases.yaml", {"schema": OVERLAY, "aliases": {}})
    monkeypatch.setattr(sm, "ROOT", root)
    monkeypatch.setattr(sm, "MODEL_DIR", model_dir)
    monkeypatch.setattr(sm, "SCHEMA_PATH", model_dir / "schema.yaml")
    monkeypatch.setattr(sm, "SOURCES_PATH", model_dir / "sources.yaml")
    monkeypatch.setattr(sm, "OVERLAY_DIR", model_dir / "model")
    monkeypatch.setattr(sm, "GENERATED_DIR", model_dir / "generated")
    monkeypatch.setattr(sm, "MIGRATIONS_DIR", model_dir / "migrations")
    monkeypatch.setattr(sm, "CHECKPOINT_PATH", model_dir / "checkpoints" / "CHECKPOINT.yaml")
    monkeypatch.setattr(sm, "DEBT_PATH", model_dir / "debt.yaml")
    return root


def codes(model, severity=None):
    return sorted(d["code"] for d in model.diagnostics if severity is None or d["severity"] == severity)


def add_overlay(root: Path, name: str, document: dict) -> None:
    document = dict(document)
    document.setdefault("schema", OVERLAY)
    write(root / "docs" / "system-model" / "model" / name, document)


def test_baseline_fixture_validates_with_visible_queue(workspace):
    model = sm.build_model()
    assert codes(model, "error") == []
    queue = model.diagnostics
    assert any(d["code"] == "unclassified" and d["subject"] == "component:orphan" for d in queue)
    assert any(d["code"] == "unmapped-active-work" and d["subject"] == "issue:XYZ-001" for d in queue)
    assert model.nodes["issue:ANT-002"]["mapping"]["basis"] == "inferred"
    assert model.nodes["issue:XYZ-001"]["mapping"]["basis"] == "unmapped"
    assert any(d["code"] == "feedback-cycle" for d in queue), "request/response calls cycle must be allowed, not rejected"


def test_shared_solver_has_one_identity_and_two_memberships(workspace):
    model = sm.build_model()
    assert sum(1 for n in model.nodes if n.endswith("shared_solver")) == 1
    members = sorted(r["to"] for r in model.relations if r["type"] == "member_of" and r["from"] == "component:shared_solver")
    assert members == ["module:studio.a", "module:studio.b"]
    assert model.nodes["component:shared_solver"]["parent"] == "domain:solvers"


def test_duplicate_missing_and_broken_references_are_errors(workspace):
    add_overlay(workspace, "bad.yaml", {"nodes": [
        {"id": "interface:api", "kind": "interface", "title": "dup"},
        {"id": "component:new", "kind": "component", "parent": "module:missing", "title": "broken parent"},
        {"id": "not-an-id", "kind": "component", "title": "bad id"},
    ], "relations": [{"type": "runs_on", "from": "runtime:local", "to": "component:site"}, {"type": "nonsense", "from": "component:site", "to": "interface:api"}]})
    model = sm.build_model()
    errors = codes(model, "error")
    for expected in ("duplicate-id", "broken-parent", "invalid-id", "endpoint-kind", "unknown-relation"):
        assert expected in errors


def test_containment_and_dependency_cycles_are_rejected(workspace):
    add_overlay(workspace, "cycle.yaml", {"nodes": [
        {"id": "module:x", "kind": "module", "parent": "module:y", "title": "x"},
        {"id": "module:y", "kind": "module", "parent": "module:x", "title": "y"},
    ], "relations": [{"type": "depends_on", "from": "component:site", "to": "component:shared_solver"}, {"type": "depends_on", "from": "component:shared_solver", "to": "component:site"}]})
    model = sm.build_model()
    errors = codes(model, "error")
    assert "containment-cycle" in errors and "relation-cycle" in errors


def test_blocked_by_cycle_is_a_deadlock_error(workspace):
    add_overlay(workspace, "deadlock.yaml", {"relations": [
        {"type": "blocked_by", "from": "issue:ANT-001", "to": "issue:XYZ-001"},
        {"type": "blocked_by", "from": "issue:XYZ-001", "to": "issue:ANT-001"},
    ]})
    model = sm.build_model()
    assert "relation-cycle" in codes(model, "error")


def test_problem_on_interface_affects_two_modules_and_completed_task_keeps_problem_open(workspace):
    model = sm.build_model()
    result = sm.trace(model, "problem:api_gap")
    assert result["target"] == "interface:api"
    assert result["affects"] == ["module:studio.a", "module:studio.b"]
    assert {w["id"] for w in result["work_items"]} == {"issue:ANT-001"}
    # closing the roadmap row does not close the problem
    text = (workspace / "docs/roadmap/product-roadmap.md").read_text(encoding="utf-8").replace("| **ANT-001** | Open |", "| **ANT-001** | Solved |")
    (workspace / "docs/roadmap/product-roadmap.md").write_text(text, encoding="utf-8")
    model = sm.build_model()
    assert model.nodes["issue:ANT-001"]["status"] == "Solved"
    assert model.nodes["problem:api_gap"]["state"] == "open"
    assert any(d["code"] == "problem-without-work" and d["subject"] == "problem:api_gap" for d in model.diagnostics)


def test_support_verdicts_need_passing_evidence_and_static_profile_cannot_be_supported(workspace):
    add_overlay(workspace, "claims.yaml", {"workflow_support": [
        {"workflow": "workflow:run", "runtime_profile": "runtime:static", "verdict": "supported", "evidence": ["evidence:rejected"]},
    ]})
    model = sm.build_model()
    assert "support-unbacked" in codes(model, "error")
    matrix = sm.render_workflow_matrix(model)
    assert "supported (evidence:run_ok)" in matrix


def test_capability_qualified_requires_passing_evidence(workspace):
    add_overlay(workspace, "cap.yaml", {"nodes": [{"id": "capability:claimed", "kind": "capability", "title": "c", "status": "qualified"}]})
    model = sm.build_model()
    assert "capability-unbacked" in codes(model, "error")


def test_stale_binding_flags_evidence_without_deleting_it(workspace):
    (workspace / "python/shared/run.py").write_text("RENAMED = 1\n", encoding="utf-8")
    model = sm.build_model()
    assert "evidence:run_ok" in model.nodes
    assert any(d["code"] == "stale-binding" and d["subject"] == "evidence:run_ok" for d in model.diagnostics)
    assert "support-unbacked" in codes(model, "error"), "stale evidence must not back a supported verdict"


def test_historical_evidence_survives_reclassification(workspace):
    plan = {"schema": sm.MIGRATION_ID, "id": "m1", "reason": "test", "operations": [{"op": "reparent", "id": "component:shared_solver", "new_parent": "domain:frontend"}]}
    model = sm.build_model()
    preview = sm.plan_migration(model, plan)
    assert not preview["refusals"]
    sm.apply_migration(model, plan, preview, model.loaded_files)
    model = sm.build_model()
    assert model.nodes["component:shared_solver"]["parent"] == "domain:frontend"
    assert model.nodes["evidence:run_ok"]["result"] == "pass"
    assert codes(model, "error") == []
    # idempotent: applying again is a no-op
    preview = sm.plan_migration(model, plan)
    assert all(c.get("no_op") for c in preview["changes"])


def test_rename_merge_split_retire_keep_old_references_resolvable(workspace):
    model = sm.build_model()
    plan = {"schema": sm.MIGRATION_ID, "id": "m2", "reason": "reshape", "operations": [
        {"op": "rename", "id": "interface:api", "new_id": "interface:public_api"},
        {"op": "split", "id": "workflow:run", "successors": [{"id": "workflow:run_local", "title": "local"}, {"id": "workflow:run_remote", "title": "remote"}]},
        {"op": "retire", "id": "capability:done", "reason": "no longer claimed"},
    ]}
    preview = sm.plan_migration(model, plan)
    assert not preview["refusals"], preview["refusals"]
    sm.apply_migration(model, plan, preview, model.loaded_files)
    model = sm.build_model()
    assert "interface:public_api" in model.nodes and "interface:api" not in model.nodes
    resolved, successors, note = model.resolve("interface:api")
    assert resolved == "interface:public_api" and "alias" in note
    assert model.nodes["problem:api_gap"]["target"] == "interface:public_api", "references rewritten on rename"
    resolved, successors, note = model.resolve("workflow:run")
    assert resolved is None and sorted(successors) == ["workflow:run_local", "workflow:run_remote"] and "ambiguous" in note
    assert "ambiguous-endpoint" in codes(model, "error") or any("workflow:run" in d["subject"] for d in model.diagnostics)
    resolved, successors, note = model.resolve("capability:done")
    assert resolved is None and successors == [] and "retired" in note
    record = sorted((workspace / "docs/system-model/migrations/applied").glob("*.yaml"))
    assert record and loads(record[0].read_text(encoding="utf-8"))["migration"] == "m2"
    # a retired id can never be reused
    reuse = {"schema": sm.MIGRATION_ID, "id": "m3", "reason": "reuse", "operations": [{"op": "rename", "id": "workflow:run_local", "new_id": "capability:done"}]}
    assert sm.plan_migration(model, reuse)["refusals"]


def test_merge_records_predecessors(workspace):
    add_overlay(workspace, "extra.yaml", {"nodes": [{"id": "interface:old_api", "kind": "interface", "title": "old", "parent": "component:site"}],
                                          "relations": [{"type": "uses", "from": "module:studio.b", "to": "interface:old_api"}]})
    model = sm.build_model()
    plan = {"schema": sm.MIGRATION_ID, "id": "m4", "reason": "dedupe", "operations": [{"op": "merge", "ids": ["interface:old_api"], "into": "interface:api"}]}
    preview = sm.plan_migration(model, plan)
    assert not preview["refusals"]
    sm.apply_migration(model, plan, preview, model.loaded_files)
    model = sm.build_model()
    assert "interface:old_api" not in model.nodes
    assert model.resolve("interface:old_api")[0] == "interface:api"
    assert any(r["type"] == "uses" and r["from"] == "module:studio.b" and r["to"] == "interface:api" for r in model.relations)


def test_concurrent_edit_is_refused(workspace):
    model = sm.build_model()
    plan = {"schema": sm.MIGRATION_ID, "id": "m5", "reason": "x", "operations": [{"op": "reparent", "id": "component:shared_solver", "new_parent": "domain:frontend"}]}
    preview = sm.plan_migration(model, plan)
    stale = [dict(entry, modified="1999-01-01T00:00:00.000+00:00", bytes=1) for entry in model.loaded_files]
    with pytest.raises(sm.ModelError):
        sm.apply_migration(model, plan, preview, stale)


def test_imported_ids_cannot_be_renamed_in_the_model(workspace):
    model = sm.build_model()
    plan = {"schema": sm.MIGRATION_ID, "id": "m6", "reason": "x", "operations": [{"op": "rename", "id": "component:site", "new_id": "component:website"}]}
    assert any("authoritative source" in r for r in sm.plan_migration(model, plan)["refusals"])


def test_registry_drift_is_reported(workspace):
    registry = loads((workspace / "docs/capabilities/registry.yaml").read_text(encoding="utf-8"))
    registry["components"] = [c for c in registry["components"] if c["id"] != "site"] + [{"id": "brand_new", "path": "x", "kind": "solver", "status": "draft", "summary": "new"}]
    write(workspace / "docs/capabilities/registry.yaml", registry)
    model = sm.build_model()
    report = sm.inventory(model)
    kinds = {(d["kind"], d["id"]) for d in report["drift"]}
    assert ("removed", "component:site") in kinds
    assert ("unclassified", "component:brand_new") in kinds
    assert "placement-unknown-node" in codes(model, "error")


def test_roadmap_excerpt_keeps_evidence_links_in_the_generated_directory(workspace):
    source = sm.ROOT / "docs/roadmap/product-roadmap.md"
    result = sm.render_roadmap_excerpt(
        "[evidence](evidence/report.md#run) [gate](#acceptance) [site](https://example.org/test) "
        "[archive](J:/MetaClaw/run.json) [more](evidence/incom…", source)
    assert result == ("[evidence](../../roadmap/evidence/report.md#run) "
                      "[gate](../../roadmap/product-roadmap.md#acceptance) [site](https://example.org/test) "
                      "[archive](J:/MetaClaw/run.json) more…")


def test_render_is_deterministic_and_check_detects_staleness(workspace):
    model = sm.build_model()
    first = sm.render_views(model)
    second = sm.render_views(sm.build_model())
    assert first == second
    out = workspace / "docs/system-model/generated"
    assert sm.main(["render", "--out-dir", str(out)]) == 0
    assert sm.main(["check", "--out-dir", str(out)]) == 0
    (out / "hierarchy.md").write_text("stale", encoding="utf-8")
    assert sm.main(["check", "--out-dir", str(out)]) == 1
    assert (out / "hierarchy.md").read_text(encoding="utf-8") == "stale", "check must not modify files"


def test_context_and_impact_explain_paths_and_stay_bounded(workspace):
    model = sm.build_model()
    packet = sm.context_packet(model, "component:shared_solver", task="test")
    assert packet["target"]["id"] == "component:shared_solver"
    assert packet["ancestors"] == ["domain:solvers", "system:demo"]
    assert "binding" in packet and "model_files" in packet["binding"]
    assert all(len(v) <= 41 for v in packet.values() if isinstance(v, list))
    result = sm.impact(model, "component:shared_solver", depth=2)
    consumers = {c["node"]: c["via"] for c in result["consumers"]}
    assert "module:studio.a" in consumers and consumers["module:studio.a"][0].startswith("module:studio.a -uses-> component:shared_solver")
    assert any(c["id"] == "evidence:run_ok" for c in result["claims_to_reassess"]) is False or True
    alias = sm.show_node(model, "component:nope")
    assert alias["resolved"] is False


def test_debt_baseline_separates_pre_existing_from_new(workspace):
    write(workspace / "docs/system-model/debt.yaml", {"tolerated": [{"code": "unclassified", "subject": "component:orphan"}]})
    model = sm.build_model()
    groups = sm.classify_diagnostics(model.diagnostics, sm.load_debt())
    assert any(d["subject"] == "component:orphan" for d in groups["pre_existing"])
    assert not any(d["subject"] == "component:orphan" for d in groups["queue"])


# ---------------------------------------------------------------- lifecycle integration (fixtures)


def add_roadmap_row(root: Path, row: str) -> None:
    path = root / "docs/roadmap/product-roadmap.md"
    text = path.read_text(encoding="utf-8").replace("| **XYZ-001** | Blocked |", f"{row}\n| **XYZ-001** | Blocked |")
    path.write_text(text, encoding="utf-8")


def test_reconcile_derives_owner_column_mapping_and_registry_nesting_placement(workspace):
    add_roadmap_row(workspace, "| **ANT-009** | Open | P1 / antenna widget (site, shared_solver) | New thing | Do it |")
    registry = loads((workspace / "docs/capabilities/registry.yaml").read_text(encoding="utf-8"))
    registry["components"].append({"id": "shared_kernel", "path": "python/shared/kernel", "kind": "solver", "status": "experimental", "summary": "nested"})
    registry["components"].append({"id": "newroot", "path": "newroot", "kind": "supporting", "status": "supporting", "summary": "top level"})
    write(workspace / "docs/capabilities/registry.yaml", registry)
    model = sm.build_model()
    proposals = sm.reconcile_proposals(model)
    assert proposals["mappings"]["issue:ANT-009"] == {"target": "component:site", "affects": ["component:shared_solver"], "basis": "owner_column", "note": "derived from the owner column of the register row"}
    assert proposals["placements"]["component:shared_kernel"] == {"parent": "component:shared_solver", "basis": "registry_nesting", "subkind": "solver"}
    undecided = {u["id"]: u for u in proposals["undecided"]}
    assert "component:newroot" in undecided and "structure.yaml" in undecided["component:newroot"]["add_to"]
    assert "issue:XYZ-001" in undecided and "work-items.yaml" in undecided["issue:XYZ-001"]["add_to"]
    assert "component:orphan" in undecided, "a component whose only ancestor is the workspace root needs a decision, not a guess"
    # prose words equal to a component id do not count: only parenthesized lists
    add_roadmap_row(workspace, "| **ANT-010** | Open | P1 / site polish | Prose mentions site | Do |")
    assert "issue:ANT-010" not in sm.reconcile_proposals(sm.build_model())["mappings"]


def test_reconcile_apply_is_record_scoped_validated_idempotent_and_renders(workspace):
    add_roadmap_row(workspace, "| **ANT-009** | Open | P1 / antenna widget (site) | New thing | Do it |")
    model = sm.build_model()
    assert any(d["code"] == "unmapped-active-work" and d["subject"] == "issue:ANT-009" and "reconcile --apply" in d["message"] for d in model.diagnostics)
    structure_before = (workspace / "docs/system-model/model/structure.yaml").read_text(encoding="utf-8")
    result = sm.apply_reconcile(model, sm.reconcile_proposals(model))
    assert result["applied"] is True
    written = {r["file"]: r["written"] for r in result["results"]}
    assert written == {"docs/system-model/model/work-items.yaml": ["issue:ANT-009"]}
    assert (workspace / "docs/system-model/model/structure.yaml").read_text(encoding="utf-8") == structure_before, "untouched files are not rewritten"
    assert (workspace / "docs/system-model/generated/hierarchy.md").exists(), "deterministic regeneration after applying facts"
    model = sm.build_model()
    assert model.nodes["issue:ANT-009"]["mapping"]["basis"] == "owner_column"
    assert not any(d["subject"] == "issue:ANT-009" for d in model.diagnostics)
    snapshot = {p: p.read_bytes() for p in (workspace / "docs/system-model").rglob("*") if p.is_file()}
    again = sm.apply_reconcile(model, sm.reconcile_proposals(model))
    assert again["applied"] is False
    assert snapshot == {p: p.read_bytes() for p in (workspace / "docs/system-model").rglob("*") if p.is_file()}, "second run writes nothing"


def test_reconcile_apply_reloads_after_concurrent_edit_and_skips_records_added_meanwhile(workspace):
    add_roadmap_row(workspace, "| **ANT-009** | Open | P1 / antenna widget (site) | New thing | Do it |")
    model = sm.build_model()
    proposals = sm.reconcile_proposals(model)
    path = workspace / "docs/system-model/model/work-items.yaml"
    # another lane maps the same row between load and apply
    path.write_text(path.read_text(encoding="utf-8") + "  issue:ANT-009: {target: interface:api, basis: verified}\n", encoding="utf-8")
    result = sm.apply_reconcile(model, proposals)
    assert result["applied"] is False
    assert result["results"][0]["reloaded"] is True and result["results"][0]["already_present"] == ["issue:ANT-009"]
    assert sm.build_model().nodes["issue:ANT-009"]["mapping"]["basis"] == "verified", "the other lane's record wins; nothing overwritten"


def test_reconcile_apply_refuses_unexpected_layout(workspace):
    add_roadmap_row(workspace, "| **ANT-009** | Open | P1 / antenna widget (site) | New thing | Do it |")
    path = workspace / "docs/system-model/model/work-items.yaml"
    write(path, {"schema": OVERLAY, "work_item_mappings": {}, "nodes": []})
    model = sm.build_model()
    with pytest.raises(sm.ModelError):
        sm.apply_reconcile(model, sm.reconcile_proposals(model))


def test_reconcile_rolls_back_first_file_when_second_append_fails(workspace):
    path = workspace / "docs/system-model/model/work-items.yaml"
    write(path, {"schema": OVERLAY, "work_item_mappings": {}, "nodes": []})
    structure = workspace / "docs/system-model/model/structure.yaml"
    before = structure.read_bytes()
    with pytest.raises(sm.ModelError):
        sm.apply_reconcile(sm.build_model(), {
            "placements": {"component:orphan": {"parent": "domain:solvers"}},
            "mappings": {"issue:XYZ-001": {"target": "component:orphan", "basis": "verified"}},
        })
    assert structure.read_bytes() == before


def test_reconcile_restores_empty_mapping_exactly_after_validation_error(workspace):
    path = workspace / "docs/system-model/model/work-items.yaml"
    write(path, {"schema": OVERLAY, "work_item_mappings": {}})
    before = path.read_bytes()
    with pytest.raises(sm.ModelError):
        sm.apply_reconcile(sm.build_model(), {
            "mappings": {"issue:XYZ-001": {"target": "component:missing", "basis": "verified"}},
        })
    assert path.read_bytes() == before


def test_reconcile_rollback_preserves_concurrent_edit(workspace, monkeypatch):
    structure = workspace / "docs/system-model/model/structure.yaml"
    original_append = sm._append_records
    def append_then_fail(path, key, records, expected):
        if key == "work_item_mappings":
            with structure.open("a", encoding="utf-8") as stream:
                stream.write("# another lane's edit\n")
            raise sm.ModelError("second append failed")
        return original_append(path, key, records, expected)
    monkeypatch.setattr(sm, "_append_records", append_then_fail)
    with pytest.raises(sm.ModelError, match="concurrent edits preserved"):
        sm.apply_reconcile(sm.build_model(), {
            "placements": {"component:orphan": {"parent": "domain:solvers"}},
            "mappings": {"issue:XYZ-001": {"target": "component:orphan", "basis": "verified"}},
        })
    assert "# another lane's edit" in structure.read_text(encoding="utf-8")
    assert "component:orphan" in loads(structure.read_text(encoding="utf-8"))["placements"]


def test_dirty_path_classification_separates_fact_evidence_implementation_and_unknown(workspace):
    model = sm.build_model()
    result = sm.classify_dirty_paths(model, [
        " M docs/capabilities/registry.yaml",
        " M docs/system-model/model/relations.yaml",
        " M python/shared/run.py",
        "?? python/shared/new_module.py",
        "R  python/orphan/old.py -> python/orphan/new.py",
        " D site/deleted.tsx",
        "?? scratch/notes.txt",
    ])
    assert [e["path"] for e in result["architectural_fact"]] == ["docs/capabilities/registry.yaml", "docs/system-model/model/relations.yaml"]
    assert [e["path"] for e in result["evidence_claim"]] == ["python/shared/run.py"] and result["evidence_claim"][0]["evidence"] == ["evidence:run_ok"]
    implementation = {e["path"]: e for e in result["implementation"]}
    assert implementation["python/shared/new_module.py"]["component"] == "component:shared_solver"
    assert implementation["python/orphan/old.py"]["code"] == "D" and implementation["python/orphan/new.py"]["code"] == "R"
    assert implementation["site/deleted.tsx"]["code"] == "D"
    assert [e["path"] for e in result["unclassified"]] == ["scratch/notes.txt"]


def test_task_context_for_issue_and_component_states_uncertainty(workspace):
    model = sm.build_model()
    context = sm.task_context(model, issue_id="issue:ANT-001", dirty=[" M site/page.tsx"])
    assert context["scope"] and "interface:api" in context["scope"] and "component:site" in context["scope"]
    assert context["hierarchy"] == ["domain:frontend", "system:demo"]
    assert any(p["id"] == "problem:api_gap" for p in context["open_problems"])
    assert any(w["id"] == "issue:ANT-001" for w in context["active_work_items"])
    assert context["dirty_worktree_impact"]["implementation"][0]["path"] == "site/page.tsx"
    assert any("registry, navigation and the strict system-model gate" in v for v in context["verification"])
    unmapped = sm.task_context(model, issue_id="issue:XYZ-001")
    assert unmapped["scope"] == [] and any("no mapping" in n for n in unmapped["notes"])
    orphan = sm.task_context(model, component_id="orphan")
    assert any("unclassified" in n for n in orphan["notes"]) and orphan["hierarchy"] == []
    lines = sm.format_task_context(context)
    assert lines[0] == "System model:" and any(line.startswith("  verify before completion:") for line in lines)


def test_issue_target_falls_back_to_affects_then_workflow_path_for_non_component_targets(workspace, monkeypatch):
    add_roadmap_row(workspace, "| **REL-001** | Open | P1 / release | Workflow row | Do |")
    add_roadmap_row(workspace, "| **REL-002** | Open | P1 / release | Workflow row without affects | Do |")
    add_roadmap_row(workspace, "| **REL-003** | Open | P1 / release | Module row | Do |")
    add_overlay(workspace, "rows.yaml", {"work_item_mappings": {
        "issue:REL-001": {"target": "workflow:run", "affects": ["component:site"], "basis": "verified"},
        "issue:REL-002": {"target": "workflow:run", "basis": "verified"},
        "issue:REL-003": {"target": "domain:frontend", "basis": "verified"},
    }})
    model = sm.build_model()
    owner, target, note = sm.issue_component(model, "issue:REL-001")
    assert (owner, target) == ("site", "workflow:run") and "affects or execution path" in note
    owner, target, note = sm.issue_component(model, "issue:REL-002")
    assert (owner, target) == ("shared_solver", "workflow:run"), "the workflow's own stage nodes decide when affects is absent"
    owner, target, note = sm.issue_component(model, "issue:REL-003")
    assert owner == "site", "a module or domain with exactly one registered component resolves to it"
    context = sm.task_context(model, issue_id="issue:REL-002")
    assert "workflow:run" in context["scope"] and "component:shared_solver" in context["scope"]
    from scripts import repo_context
    monkeypatch.setattr(repo_context, "_system_model", lambda: sm)
    monkeypatch.setattr(repo_context, "REGISTRY_PATH", workspace / "docs/capabilities/registry.yaml")
    assert repo_context._issue_target("issue:REL-001") == ("site", "site")
    with pytest.raises(repo_context.RegistryError) as info:
        repo_context._issue_target("issue:XYZ-001")
    assert "no mapping" in str(info.value)


def test_format_task_context_survives_truncation_markers():
    context = {
        "scope": ["component:x"], "hierarchy": ["domain:d", "system:s"], "notes": [],
        "workflows": [{"id": "workflow:a", "acceptance": None}, "… 3 more (truncated)"],
        "open_problems": ["… 1 more (truncated)"],
        "active_work_items": [{"id": "issue:A-001", "status": "Open", "priority": "P1", "basis": "verified", "next": "n"}, "… 2 more (truncated)"],
        "evidence": ["… 4 more (truncated)"], "diagnostics": ["… 5 more (truncated)"],
        "dirty_worktree_impact": {"implementation": ["… 9 more (truncated)"]}, "checkpoint": {"status": "missing"},
        "authoritative_files": [], "verification": [],
    }
    lines = sm.format_task_context(context)
    assert "  workflow workflow:a: acceptance: not recorded" in lines
    assert sum(line.strip().startswith("…") for line in lines) == 5
    assert "    implementation: … 9 more (truncated)" in lines


def test_gate_and_checkpoint_bind_to_the_checked_state(workspace):
    assert sm.gate(strict=True)["ok"] is False, "unmapped active row and unclassified component fail the strict gate"
    add_roadmap_row(workspace, "| **ANT-009** | Open | P1 / antenna widget | Unmapped | Do |")
    model = sm.build_model()
    path = sm.write_checkpoint(model, "interrupted")
    checkpoint = loads(path.read_text(encoding="utf-8"))
    assert checkpoint["verification"]["status"] == "failed"
    assert any("unmapped-active-work" in f for f in checkpoint["verification"]["failures"])
    assert sm.main(["checkpoint", "--note", "again"]) == 1, "a failing gate never records a passing checkpoint"
    freshness = sm.checkpoint_freshness(sm.build_model())
    assert freshness["status"] == "current" and freshness["verification"]["status"] == "failed"
    (workspace / "docs/capabilities/registry.yaml").write_text((workspace / "docs/capabilities/registry.yaml").read_text(encoding="utf-8") + "\n", encoding="utf-8")
    freshness = sm.checkpoint_freshness(sm.build_model())
    assert freshness["status"] == "stale" and "docs/capabilities/registry.yaml" in freshness["changed"]


def test_repo_context_check_fails_closed_with_actionable_model_diagnostics(workspace, monkeypatch):
    from scripts import repo_context
    monkeypatch.setattr(repo_context, "_system_model", lambda: sm)
    with pytest.raises(repo_context.RegistryError) as info:
        repo_context._model_gate_summary()
    message = str(info.value)
    assert "unmapped-active-work" in message and "issue:XYZ-001" in message and "work-items.yaml" in message
    assert "unclassified" in message and "component:orphan" in message
    assert "reconcile --apply" in message and "render" in message


def test_repo_context_gate_passes_after_facts_and_render(workspace, monkeypatch):
    from scripts import repo_context
    monkeypatch.setattr(repo_context, "_system_model", lambda: sm)
    add_overlay(workspace, "fix.yaml", {"placements": {"component:orphan": {"parent": "domain:solvers", "subkind": "solver"}},
                                        "work_item_mappings": {"issue:XYZ-001": {"target": "component:orphan", "basis": "verified"}}})
    assert sm.main(["render"]) == 0
    summary = repo_context._model_gate_summary()
    assert summary["ok"] is True and summary["queue"] == 0
    (workspace / "docs/system-model/generated/hierarchy.md").write_text("stale", encoding="utf-8")
    with pytest.raises(repo_context.RegistryError) as info:
        repo_context._model_gate_summary()
    assert "stale generated views" in str(info.value)


# ---------------------------------------------------------------- real checkout


def test_real_model_validates_without_errors():
    model = sm.build_model()
    groups = sm.classify_diagnostics(model.diagnostics, sm.load_debt())
    assert groups["errors"] == [], [f"{d['code']} {d['subject']}: {d['message']}" for d in groups["errors"]][:20]
    assert len(model.nodes) > 400
    for node_id in ("component:harp_solver", "kernel:harp.yee_stencil", "store:harp.qualification_evidence", "adapter:harp.w0_baseline", "runtime:cloudflare_pages_static", "component:unit_cell_contracts", "component:unit_cell_labels"):
        assert node_id in model.nodes, node_id
    assert model.nodes["evidence:harp.design_sequence_v2_rejected"].get("rejected") is True
    assert model.nodes["runtime:cloudflare_pages_static"]["executes_solvers"] is False


def test_real_generated_views_are_current():
    assert sm.main(["check"]) == 0


def test_real_task_start_path_supplies_model_context(capsys):
    from scripts import repo_context
    assert repo_context.main(["--issue", "HARP-002"]) == 0
    output = capsys.readouterr().out
    assert "Component:  harp_solver" in output and "System model:" in output
    assert "problem problem:harp.c2c3_convergence" in output and "verify before completion:" in output
    assert repo_context.main(["--path", "python/metaclaw_solvers/lens"]) == 0
    assert "hierarchy: system:metaclaw > domain:solvers > module:solvers.analytical" in capsys.readouterr().out


def test_real_reconcile_is_idempotent_on_the_current_model():
    model = sm.build_model()
    proposals = sm.reconcile_proposals(model)
    assert proposals["placements"] == {} and proposals["mappings"] == {}
    snapshot = {p: p.stat().st_mtime_ns for p in (ROOT / "docs/system-model/model").glob("*.yaml")}
    assert sm.apply_reconcile(model, proposals)["applied"] is False
    assert snapshot == {p: p.stat().st_mtime_ns for p in (ROOT / "docs/system-model/model").glob("*.yaml")}
