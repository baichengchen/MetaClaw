"""Retain generated native evidence and plan disjoint construction continuations.

All roots and manifests are explicit. This module copies files and builds plans;
it never launches Desktop, checks out a license, solves, or edits another corpus.
"""
from __future__ import annotations

from collections import Counter
import copy
from pathlib import Path
import shutil

from . import data_protocol
from .batch_worker import atomic_yaml, contained, no_reparse, read_data, sha, retained_path
from .parallel import FileLock
from .preparation import stage_files


def load_specs(root, expected_sha256, *, original_readonly=False):
    """Prefer current YAML; original cohorts may only be inspected or retained."""
    root = no_reparse(root).resolve(strict=True)
    current_path = root / "generation-manifest.yaml"
    path = contained(root, current_path.name if current_path.exists() else "generation-manifest.json")
    if sha(path) != expected_sha256:
        raise ValueError("Generated specification manifest binding changed")
    manifest = read_data(path)
    current = path.suffix == '.yaml'
    if current:
        if manifest.get("schema") != "metaclaw.generated-em-dataset/2" or manifest.get("encoding") != data_protocol.ENCODING:
            raise ValueError("Current generated cohort schema/encoding differs")
    elif (not original_readonly or manifest.get("schema") != "metaclaw.generated-em-dataset/1"
          or "encoding" in manifest):
        raise ValueError("Original generated cohort is read-only; current schema required for continuation")
    rows = manifest.get("cases", [])
    if len(rows) != manifest.get("case_count") or len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("Generated identity roster is not unique and complete")
    if current and any(row.get('identity_encoding') != data_protocol.ENCODING or not row['input']['path'].endswith('.yaml') for row in rows):
        raise ValueError("Current generated source identity/format differs")
    keys = ['static_preflight', 'material_catalog', 'generator_source']
    keys += ['mesh_policy_source', 'protocol_source'] if current else []
    for entry in (manifest[key] for key in keys):
        if sha(contained(root, entry["path"])) != entry["sha256"]:
            raise ValueError("Generated cohort provenance/preflight binding changed")
    preflight = read_data(contained(root, manifest['static_preflight']['path']))
    if current:
        catalog = read_data(contained(root, manifest['material_catalog']['path']))
        if (preflight.get('schema') != 'metaclaw.generated-em-static-preflight/2'
                or preflight.get('encoding') != data_protocol.ENCODING
                or catalog.get('schema') != 'metaclaw.generated-em-material-catalog/2'
                or catalog.get('encoding') != data_protocol.ENCODING or 'payload' not in catalog):
            raise ValueError('Current generated provenance format differs')
    if preflight.get("passed") is not True:
        raise ValueError("Generated cohort static preflight did not pass")
    return root, manifest


def family_approval(row, *, allow_pending_floquet_flag=False):
    """Accept only full RF checks or the exact explicitly allowed flag gap."""
    source, rf = row.get("source_native_audit", {}), row.get("rf_audit", {})
    if row.get("native_status") != "built_saved_reopened" or source.get("passed") is not True or source.get("issues") or source.get("coverage_limits"):
        return {"approved": False, "classification": "source_native_review_required"}
    if rf.get("passed") is True and not rf.get("issues") and not rf.get("coverage_gaps"):
        return {"approved": True, "classification": "source_and_rf_preserved", "training_admitted": False}
    gaps = rf.get("coverage_gaps", [])
    expected = [name + ": source renormalize=false is passed to PyAEDT, but no saved boolean or per-mode RenormImp proves persistence; independent native verification remains required."
                for name in ("Floquet_top", "Floquet_bottom")]
    if (allow_pending_floquet_flag and row.get("family") in {"ceramic_post", "ceramic_dimer", "printed_split_ring", "printed_cut_wire"}
            and not rf.get("issues") and sorted(gaps) == sorted(expected)):
        return {"approved": True, "classification": "constructed_with_pending_rf_flag", "training_admitted": False,
                "construction_only_exception": "Explicitly authorized continuation for this sole per-mode renormalize=false observation gap",
                "coverage_gaps": copy.deepcopy(gaps)}
    return {"approved": False, "classification": "rf_review_required", "coverage_gaps": copy.deepcopy(gaps), "issues": rf.get("issues", [])}


def completed_reviews(run_root, audit_path, *, expected_manifest_sha256, expected_audit_sha256):
    """Bind independent reviews to finalized job reports and unchanged inputs."""
    root = no_reparse(run_root).resolve(strict=True)
    audit_path = no_reparse(audit_path).resolve(strict=True)
    if sha(audit_path) != expected_audit_sha256:
        raise ValueError("Independent audit binding changed")
    audit = read_data(audit_path)
    manifest_path = contained(root, "runtime/"+retained_path(root/"runtime/input-manifest.yaml").name)
    if sha(manifest_path) != expected_manifest_sha256 or audit.get("manifest_sha256") != expected_manifest_sha256:
        raise ValueError("Independent audit is not bound to this runtime")
    native_path = contained(root, ""+retained_path(root/"native-report.yaml").name)
    native = read_data(native_path)
    if native.get("phase") != "finished" or native.get("release") is not True or native.get("input_sha256") != expected_manifest_sha256:
        raise ValueError("Native batch must be finalized and released before retention/continuation")
    if sha(native_path) != audit.get("native_report_sha256"):
        raise ValueError("Independent audit does not bind final native report")
    manifest = read_data(manifest_path)
    if 'encoding' in manifest and manifest.get('encoding') != data_protocol.ENCODING:
        raise ValueError('Unknown generated review encoding')
    if manifest.get('encoding') == data_protocol.ENCODING:
        if (manifest.get('schema') != 'metaclaw.hfss_bound_input_manifest/3.0'
                or audit.get('schema') != 'metaclaw.generated-native-independent-audit/2'
                or audit.get('encoding') not in {data_protocol.ENCODING, 'metaclaw.aedt-workflow-yaml/2'}
                or native.get('schema') != 'metaclaw.construction-pyaedt-save-reopen/3.0'
                or native.get('encoding') != data_protocol.ENCODING):
            raise ValueError('Current generated review protocol differs')
        for row in audit.get('rows', []):
            for key, schema in [('source_native_audit', 'metaclaw.source-native-construction-audit/2'),
                                ('rf_audit', 'metaclaw.source-saved-rf-audit/2')]:
                report = row.get(key, {})
                if report.get('schema') != schema or report.get('encoding') != 'metaclaw.aedt-workflow-yaml/2':
                    raise ValueError('Current generated review cannot inherit original auditor authority')
    rows = _bound_completed_rows(root, audit, manifest, native)
    return {"root": root, "manifest": manifest, "manifest_sha256": expected_manifest_sha256,
            "native": native, "native_report_sha256": audit["native_report_sha256"],
            "audit_path": audit_path, "audit_sha256": expected_audit_sha256, "rows": rows}


def _bound_completed_rows(root, audit, manifest, native):
    """Private byte binding shared by distinct, explicit lifecycle gates."""
    jobs_path = retained_path(root/"runtime/jobs.yaml")
    if sha(jobs_path) != manifest["files"][jobs_path.name]:
        raise ValueError("Native planned-job roster changed")
    job_rows = read_data(jobs_path)
    jobs = {j["source_identity"]: j for j in job_rows}
    if len(jobs) != len(job_rows) or len({r["source_identity"] for r in native["jobs"]}) != len(native["jobs"]):
        raise ValueError("Duplicate native or planned identity")
    entries = {r["source_identity"]: r for r in native["jobs"] if r.get("status") == "built_saved_reopened"}
    rows = {}
    for row in audit.get("rows", []):
        if row.get("native_status") != "built_saved_reopened": continue
        identity = row["source_identity"]
        if identity in rows or identity not in entries or identity not in jobs:
            raise ValueError("Duplicate or uncompleted independent audit identity")
        entry = entries[identity]
        report = contained(root, entry["report_path"])
        binding = row.get("job_report_binding", {})
        if sha(report) != entry["report_sha256"] or binding != {"report_path": entry["report_path"], "report_sha256": entry["report_sha256"]}:
            raise ValueError("Independent per-job report binding changed")
        item, job = read_data(report), jobs[identity]
        if manifest.get('encoding') == data_protocol.ENCODING:
            for current_item in (item, entry):
                if (current_item.get('schema') != 'metaclaw.construction-native-item/3'
                        or current_item.get('encoding') != data_protocol.ENCODING):
                    raise ValueError('Current per-job native review format differs')
        source = contained(root / "runtime", job["input"])
        output = contained(root, item["output"])
        if (item.get("source_identity") != identity or item.get("status") != "built_saved_reopened"
                or item["output"] != job["output"] or entry["output"] != job["output"]
                or item["input_sha256"] != row["input_sha256"] or entry["input_sha256"] != row["input_sha256"]
                or sha(source) != job["sha256"] or job["sha256"] != row["input_sha256"]
                or manifest["files"][job["input"]] != job["sha256"] or sha(output) != row["output_sha256"]
                or item["output_sha256"] != row["output_sha256"] or entry["output_sha256"] != row["output_sha256"]
                or not item.get("saved_project_closed") or not item.get("fresh_native_open_returned_project")):
            raise ValueError("Independent source/native save/reopen binding changed")
        rows[identity] = {"review": row, "job": job, "item": item}
    if set(rows) != set(entries):
        raise ValueError("Independent audit omits a completed native identity")
    return rows


def _refresh_review_bundle(bundle):
    fresh = completed_reviews(bundle["root"], bundle["audit_path"],
        expected_manifest_sha256=bundle["manifest_sha256"], expected_audit_sha256=bundle["audit_sha256"])
    if fresh != bundle:
        raise ValueError("Supplied review bundle differs from its bound independent evidence")
    return fresh


def plan_continuation(spec_root, spec_manifest_sha256, review_bundle, *, allow_pending_floquet_flag=False):
    """Exclude completed representatives, retaining family approval evidence."""
    review_bundle = _refresh_review_bundle(review_bundle)
    root, specs = load_specs(spec_root, spec_manifest_sha256)
    if review_bundle['manifest'].get('encoding') != data_protocol.ENCODING:
        raise ValueError('Original representative review is read-only; current bound execution required')
    identities = {c["case_id"]: c for c in specs["cases"]}
    approved = {}
    for identity, record in review_bundle["rows"].items():
        if identity not in identities or identities[identity]["input"]["sha256"] != record["review"]["input_sha256"]:
            raise ValueError("Representative is not bound to this generated specification")
        family = identities[identity]["family"]
        if family != record["review"]["family"] or family in approved:
            raise ValueError("Representative family mapping is ambiguous")
        approved[family] = {"representative_case_id": identity, **family_approval(record["review"], allow_pending_floquet_flag=allow_pending_floquet_flag)}
    pending, held = [], []
    for case in specs["cases"]:
        if case["case_id"] in review_bundle["rows"]: continue
        item = {**copy.deepcopy(case), "family_approval": copy.deepcopy(approved.get(case["family"], {"approved": False, "classification": "representative_missing"}))}
        (pending if item["family_approval"]["approved"] else held).append(item)
    return {"schema": "metaclaw.generated-continuation-plan/2", "encoding": data_protocol.ENCODING,
            "spec_root": str(root), "spec_manifest_sha256": spec_manifest_sha256,
            "representative_run_root": str(review_bundle["root"]), "representative_manifest_sha256": review_bundle["manifest_sha256"],
            "audit_path": str(review_bundle["audit_path"]), "audit_sha256": review_bundle["audit_sha256"],
            "allow_pending_floquet_flag": bool(allow_pending_floquet_flag),
            "family_approvals": approved, "completed_representative_count": len(review_bundle["rows"]),
            "pending_count": len(pending), "held_count": len(held), "pending": pending, "held": held,
            "native_launched": False, "training_admitted": False}


def stage_continuation(plan, run_roots):
    """Create input-only workpacks; caller separately seals reviewed runtime code."""
    if (plan.get("schema") != "metaclaw.generated-continuation-plan/2"
            or plan.get('encoding') != data_protocol.ENCODING or not plan.get("pending")):
        raise ValueError("An explicit nonempty approved continuation plan is required")
    bundle = completed_reviews(plan["representative_run_root"], plan["audit_path"],
        expected_manifest_sha256=plan["representative_manifest_sha256"], expected_audit_sha256=plan["audit_sha256"])
    fresh = plan_continuation(plan["spec_root"], plan["spec_manifest_sha256"], bundle,
        allow_pending_floquet_flag=plan.get("allow_pending_floquet_flag") is True)
    if fresh != plan:
        raise ValueError("Continuation plan differs from current bound representative evidence")
    source, specs = load_specs(plan["spec_root"], plan["spec_manifest_sha256"])
    known = {c["case_id"]: c for c in specs["cases"]}
    rows = plan["pending"]
    if len(rows) != plan["pending_count"] or len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("Continuation identity roster differs")
    roots = [no_reparse(Path(value)).absolute() for value in run_roots]
    if not roots or len(roots) > len(rows): raise ValueError("Bounded nonempty workpack roots required")
    for index, root in enumerate(roots):
        if not Path(run_roots[index]).is_absolute() or root.exists() or root == source or root.is_relative_to(source) or source.is_relative_to(root):
            raise ValueError("Continuation roots must be new absolute paths separate from sources")
        if any(root == other or root.is_relative_to(other) or other.is_relative_to(root) for other in roots[:index]):
            raise ValueError("Continuation roots overlap")
    for row in rows:
        if row["case_id"] not in known or row["input"] != known[row["case_id"]]["input"] or not row["family_approval"].get("approved"):
            raise ValueError("Unbound or unapproved continuation case")
    result = {"schema": "metaclaw.generated-continuation-staging/2", "encoding": data_protocol.ENCODING,
              "job_count": len(rows), "batches": [], "native_launched": False}
    for root, group in zip(roots, (rows[i::len(roots)] for i in range(len(roots)))):
        bindings, jobs = [], []
        for index, row in enumerate(group, 1):
            entry = row["input"]; origin = contained(source, entry["path"])
            relative = f"inputs/{index:04d}/simir_input{origin.suffix}"
            bindings.append({"source_path": str(origin), "relative_path": relative, "sha256": entry["sha256"], "size": entry["size"]})
            jobs.append({"source_identity": row["case_id"], "pilot_id": row["family"], "input": relative, "sha256": entry["sha256"],
                         "output": f"outputs/{index:04d}/model.aedt", "original_source_path": str(origin), "original_source_sha256": entry["sha256"],
                         "family_split_group": row["family_split_group"], "family_approval": row["family_approval"]})
        staged = stage_files(bindings, source_root=source, staging_root=root / "runtime")
        atomic_yaml(root / "staging-receipt.yaml", staged)
        atomic_yaml(root / "runtime/jobs.yaml", jobs)
        result["batches"].append({"run_root": str(root), "jobs": len(jobs), "source_identities": [j["source_identity"] for j in jobs],
            "files": staged["file_count"], "bytes": staged["bytes"], "staging_seconds": staged["elapsed_seconds"],
            "jobs_sha256": sha(root / "runtime/jobs.yaml"), "staging_receipt_sha256": sha(root / "staging-receipt.yaml")})
    return result


def _copy_verified(source, destination, *, expected_sha256=None):
    source = no_reparse(source).resolve(strict=True)
    no_reparse(destination)
    expected = expected_sha256 or sha(source)
    if sha(source) != expected:
        raise ValueError("Generated evidence source differs from its expected hash")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha(destination) != expected: raise FileExistsError("Retained generated evidence differs")
    else:
        with source.open("rb") as incoming, destination.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
        if sha(destination) != expected or sha(source) != expected:
            raise ValueError("Generated native evidence changed while copying")
    return {"sha256": expected, "size": destination.stat().st_size}


def _tree_files(root):
    """Check directories before descent; never follow a junction or symlink."""
    # Keep the caller's drive spelling for relative paths: resolving a mapped
    # Windows drive can produce UNC paths for the same physical directory.
    pending = [no_reparse(root).absolute()]
    while pending:
        directory = pending.pop()
        for path in sorted(directory.iterdir()):
            no_reparse(path)
            if path.is_dir(): pending.append(path)
            elif path.is_file(): yield path
            else: raise ValueError("Unsupported native companion filesystem entry")


def retain_native(spec_root, spec_manifest_sha256, review_bundle, destination_root, *, allow_pending_floquet_flag=False):
    """Copy closed native outputs with companions and an independent cohort index."""
    review_bundle = _refresh_review_bundle(review_bundle)
    return _retain_bound_native(spec_root, spec_manifest_sha256, review_bundle, destination_root,
                                allow_pending_floquet_flag=allow_pending_floquet_flag)


def select_completed_reviews(review_bundle, source_identities, *, selection_reason):
    """Select completed artifacts while retaining and rechecking the full audit.

    Selection is explicit publication scope, not a rewritten native execution.
    Validation-only input/run flags and original native reports remain unchanged.
    """
    full = _refresh_review_bundle(review_bundle)
    if (not isinstance(source_identities, (list, tuple)) or not source_identities
            or any(not isinstance(identity, str) for identity in source_identities)
            or len(set(source_identities)) != len(source_identities)
            or not set(source_identities) <= set(full["rows"])
            or not isinstance(selection_reason, str) or not selection_reason.strip()):
        raise ValueError("Explicit unique completed identities and a retention reason are required")
    selected = sorted(source_identities)
    return {**copy.deepcopy(full), "rows": {identity: copy.deepcopy(full["rows"][identity]) for identity in selected},
            "full_review_bundle": full, "selected_completion_scope": {"source_identities": selected,
                "selection_reason": selection_reason, "full_audit_sha256": full["audit_sha256"],
                "full_manifest_sha256": full["manifest_sha256"], "original_native_report_modified": False}}


def _recheck_selected_completion_bundle(bundle):
    scope = bundle["selected_completion_scope"]
    fresh = select_completed_reviews(bundle["full_review_bundle"], scope["source_identities"],
                                     selection_reason=scope["selection_reason"])
    if fresh != bundle:
        raise ValueError("Selected-completion bundle changed from its full bound evidence")
    return fresh


def retain_selected_native(spec_root, spec_manifest_sha256, selected_bundle, destination_root, *, allow_pending_floquet_flag=False):
    """Retain only explicitly selected completed artifacts with their real origin."""
    fresh = _recheck_selected_completion_bundle(selected_bundle)
    return _retain_bound_native(spec_root, spec_manifest_sha256, fresh, destination_root,
                                allow_pending_floquet_flag=allow_pending_floquet_flag)


def _retain_bound_native(spec_root, spec_manifest_sha256, review_bundle, destination_root, *, allow_pending_floquet_flag=False):
    """Private copier; caller must freshly pass its explicit lifecycle gate."""
    source, specs = load_specs(spec_root, spec_manifest_sha256, original_readonly=True)
    destination = Path(destination_root)
    if not destination.is_absolute() or destination.resolve() != source.parent / "02-native-aedt":
        raise ValueError("Native generated evidence must be adjacent 02-native-aedt under the same cohort")
    no_reparse(destination); destination.mkdir(parents=True, exist_ok=True)
    lock = FileLock(destination / ".native-index.lock").acquire()
    try:
        index_path = destination / "native-index.yaml"
        cases = {row["case_id"]: row for row in specs["cases"]}
        previous_path = retained_path(index_path)
        previous = read_data(previous_path) if previous_path.exists() else {
            "schema": "metaclaw.generated-native-index/2", "encoding": data_protocol.ENCODING, "spec_manifest_sha256": spec_manifest_sha256,
            "case_count": 0, "cases": []}
        prior_rows = previous.get("cases")
        if (previous.get("schema") not in {"metaclaw.generated-native-index/1", "metaclaw.generated-native-index/2"}
                or (previous.get("schema") == "metaclaw.generated-native-index/2" and previous.get("encoding") != data_protocol.ENCODING)
                or previous.get("spec_manifest_sha256") != spec_manifest_sha256 or not isinstance(prior_rows, list)
                or previous.get("case_count") != len(prior_rows)):
            raise ValueError("Existing generated native index schema, cohort binding, or count differs")
        by_id = {}
        for row in prior_rows:
            if (not isinstance(row, dict) or row.get("case_id") not in cases or row["case_id"] in by_id
                    or row.get("family") != cases[row["case_id"]]["family"]
                    or row.get("source_input_sha256") != cases[row["case_id"]]["input"]["sha256"]
                    or not isinstance(row.get("output_sha256"), str) or len(row["output_sha256"]) != 64
                    or not isinstance(row.get("files"), list) or not row["files"]
                    or row.get("verification", {}).get("classification") not in {
                        "source_and_rf_preserved", "constructed_with_pending_rf_flag"}
                    or row.get("training_admitted") is not False or row.get("solve_performed") is not False):
                raise ValueError("Existing generated native index has duplicate or malformed case rows")
            primary = contained(destination, row.get("native_primary"))
            if primary.suffix.lower() != ".aedt":
                raise ValueError("Existing generated native primary is not an AEDT file")
            by_id[row["case_id"]] = row
        run = review_bundle["root"]
        evidence_root = destination / "_evidence" / run.name
        evidence = []
        manifest_member = "runtime/"+retained_path(run/"runtime/input-manifest.yaml").name
        roster = [manifest_member, *["runtime/" + name for name in review_bundle["manifest"]["files"]]]
        roster += [name for name in ("native-report.yaml", "supervisor-report.yaml", "license.yaml", "lease.yaml", "stage-report.yaml", "completion.yaml", "native-report.json", "supervisor-report.json", "license.json", "lease.json", "stage-report.json", "completion.jsonl", "batch.log", "worker.stdout.log", "worker.stderr.log") if (run / name).is_file()]
        for relative in roster:
            expected = (review_bundle["manifest_sha256"] if relative == manifest_member else
                review_bundle["manifest"]["files"][relative.removeprefix("runtime/")] if relative.startswith("runtime/") else
                review_bundle["native_report_sha256"] if relative in {"native-report.yaml", "native-report.json"} else
                review_bundle.get("retention_file_bindings", {}).get(relative))
            receipt = _copy_verified(contained(run, relative), evidence_root / relative, expected_sha256=expected)
            evidence.append({"path": (evidence_root / relative).relative_to(destination).as_posix(), **receipt})
        audit_receipt = _copy_verified(review_bundle["audit_path"], evidence_root / ("independent-audit"+Path(review_bundle["audit_path"]).suffix),
            expected_sha256=review_bundle["audit_sha256"])
        evidence.append({"path": (evidence_root / ("independent-audit"+Path(review_bundle["audit_path"]).suffix)).relative_to(destination).as_posix(), **audit_receipt})
        lifecycle = review_bundle.get("failed_prefix_lifecycle")
        if lifecycle is not None:
            closure_receipt = _copy_verified(review_bundle["closure_path"], evidence_root / ("failed-prefix-closure"+Path(review_bundle["closure_path"]).suffix),
                                             expected_sha256=review_bundle["closure_sha256"])
            evidence.append({"path": (evidence_root / ("failed-prefix-closure"+Path(review_bundle["closure_path"]).suffix)).relative_to(destination).as_posix(), **closure_receipt})
            for extra in review_bundle["closure_external_evidence"]:
                extra_receipt = _copy_verified(extra["source_path"], evidence_root / extra["retained_name"],
                                               expected_sha256=extra["sha256"])
                evidence.append({"path": (evidence_root / extra["retained_name"]).relative_to(destination).as_posix(), **extra_receipt})
        for identity, record in review_bundle["rows"].items():
            if (identity not in cases or cases[identity]["input"]["sha256"] != record["review"]["input_sha256"]
                    or cases[identity]["family"] != record["review"]["family"]):
                raise ValueError("Native retained case is outside this specification cohort")
            approval = family_approval(record["review"], allow_pending_floquet_flag=allow_pending_floquet_flag)
            if not approval["approved"]: continue
            selection = None
            if "selected_completion_scope" in review_bundle:
                selection = {**copy.deepcopy(review_bundle["selected_completion_scope"]),
                    "original_manifest_validation_only": review_bundle["manifest"].get("validation_only", False),
                    "original_job_validation_only": record["job"].get("validation_only", False),
                    "original_validation_purpose": record["job"].get("validation_purpose"),
                    "original_validation_origin_run": record["job"].get("validation_origin_run"),
                    "original_validation_origin_manifest_sha256": record["job"].get("validation_origin_manifest_sha256")}
            if identity in by_id:
                if (by_id[identity]["output_sha256"] != record["item"]["output_sha256"]
                        or sha(contained(destination, by_id[identity]["native_primary"])) != record["item"]["output_sha256"]):
                    raise ValueError("Existing retained case has a different native output; explicit revision needed")
                if by_id[identity]["verification"] != approval:
                    raise ValueError("Existing retained case verification differs from current bound audit")
                if by_id[identity].get("failed_prefix_lifecycle") != lifecycle:
                    raise ValueError("Existing retained case lifecycle differs from current bound closure")
                if by_id[identity].get("selected_completion_provenance") != selection:
                    raise ValueError("Existing retained selection provenance differs")
            output = contained(run, record["item"]["output"])
            target = destination / cases[identity]["family"] / identity[:20] / "payload"
            sources = list(_tree_files(output.parent))
            expected_files = {row["path"]: row for row in by_id[identity]["files"]} if identity in by_id else None
            if expected_files is not None:
                fresh_roster = {(target / path.relative_to(output.parent)).relative_to(destination).as_posix() for path in sources}
                actual_roster = {path.relative_to(destination).as_posix() for path in _tree_files(target)}
                if (len(expected_files) != len(by_id[identity]["files"]) or set(expected_files) != fresh_roster
                        or actual_roster != fresh_roster):
                    raise ValueError("Existing retained companion roster differs")
            files = []
            for path in sources:
                relative = path.relative_to(output.parent)
                retained_relative = (target / relative).relative_to(destination).as_posix()
                expected = (record["item"]["output_sha256"] if path == output else
                    record["review"]["job_report_binding"]["report_sha256"] if path.name in {"job-report.yaml", "job-report.json"} and path.parent == output.parent else
                    review_bundle.get("retention_file_bindings", {}).get(path.relative_to(run).as_posix()))
                if expected_files is not None:
                    if expected is not None and expected_files[retained_relative]["sha256"] != expected:
                        raise ValueError("Existing retained file no longer matches audited native evidence")
                    expected = expected_files[retained_relative]["sha256"]
                receipt = _copy_verified(path, target / relative, expected_sha256=expected)
                files.append({"path": retained_relative, **receipt})
            if expected_files is not None:
                if files != by_id[identity]["files"]:
                    raise ValueError("Existing retained companion hashes or sizes differ")
                continue
            by_id[identity] = {"case_id": identity, "family": cases[identity]["family"], "category": cases[identity]["category"],
                "source_input": str(source / cases[identity]["input"]["path"]), "source_input_sha256": record["review"]["input_sha256"],
                "native_primary": (target / output.name).relative_to(destination).as_posix(), "output_sha256": record["item"]["output_sha256"],
                "native_run": run.name, "evidence_root": evidence_root.relative_to(destination).as_posix(), "files": files,
                "verification": approval, "solve_performed": False, "training_admitted": False,
                "native_plus_independent_seconds": record["review"].get("native_plus_all_independent_audit_seconds",
                    record["review"].get("native_plus_independent_seconds"))}
            if lifecycle is not None:
                by_id[identity]["failed_prefix_lifecycle"] = copy.deepcopy(lifecycle)
            if selection is not None:
                by_id[identity]["selected_completion_provenance"] = selection
        if lifecycle is not None:
            from .generated_recovery import _recheck_failed_prefix_bundle
            _recheck_failed_prefix_bundle(review_bundle)
        if "selected_completion_scope" in review_bundle:
            _recheck_selected_completion_bundle(review_bundle)
        current = {"schema": "metaclaw.generated-native-index/2", "encoding": data_protocol.ENCODING, "spec_manifest_sha256": spec_manifest_sha256,
            "case_count": len(by_id), "cases": sorted(by_id.values(), key=lambda row: row["case_id"]),
            "classification_counts": dict(Counter(row["verification"]["classification"] for row in by_id.values())),
            "original_corpus_indexes_modified": False, "training_admitted": False}
        if previous_path.exists():
            _copy_verified(previous_path, destination / "_history" / (sha(previous_path) + ".native-index"+previous_path.suffix))
        atomic_yaml(evidence_root / "retained-files.yaml", {"files": evidence, "native_run": run.name})
        atomic_yaml(index_path, current)
        return current
    finally:
        lock.release()
