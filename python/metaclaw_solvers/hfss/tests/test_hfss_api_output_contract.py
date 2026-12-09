"""Closed versioned expected-output contracts through the real result admission.

Frozen sources come from the existing canonical builders; each sealed run is
consumed by design_campaign.result_from_run exactly as a managed host does.
Primary payloads mirror the existing exporters' shapes with synthetic values.
No HFSS, license or native process; a designation is identity and source
binding, never physical or scientific qualification.
"""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
from metaclaw_core import yaml_io

from metaclaw_solvers.hfss import client, selection
from metaclaw_solvers.hfss.errors import ErrorCode, HfssApiError

RUN_ID = "design-" + "5" * 32
OTHER_RUN = "design-" + "6" * 32
CREATED = "2026-09-08T00:00:00Z"
CSV = b'"Freq [GHz]","dB(S(1,1)) []"\n77,-8\n'
FLOQUET = ["P1:1", "P1:2"]
HZ = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}


def unit_cell():
    from simulation.simir.design_builders import build_hollow_cube_unit_cell
    return build_hollow_cube_unit_cell(dict(frequency_ghz=77, edge_lambda=.5, void_lambda=.25, pitch_lambda=.6,
                                            material_name="PLA", eps_r=2.55, loss_tangent=.01, sweep_points=9),
                                       created_at=CREATED)["simir"]


def planar_filter():
    from simulation.filterlib import canonical_hfss, realization, synthesis
    from simulation.filterlib.spec import FilterSpec
    spec = FilterSpec(f0_hz=2.44e9, bw_hz=200e6, order=4, return_loss_db=20, tx_zeros=[-1.8, 1.8],
                      substrate=dict(realization.DEFAULT_SUBSTRATE))
    matrix = synthesis.rotate_to_folded(synthesis.transversal_matrix(
        synthesis.generalized_chebyshev(spec.order, spec.return_loss_db, spec.tx_zeros)))
    geometry = realization.design_open_loop_filter(spec, matrix)
    geometry.pop("design_log"); geometry.pop("couplings")
    return canonical_hfss.build_filter_simir(geometry, conductor_model="ideal_pec_sheet", sweep_points=9,
                                             created_at=CREATED)["simir"]


def rfic_standard():
    from metaclaw_solvers.rfic_inverse.tests.test_hfss60_native import request
    return request()


def rfic_modal(*, coherent=True):
    from metaclaw_solvers.rfic_inverse import hfss60_modal_native as modal
    issued = datetime.now(timezone.utc)
    controls = modal.minimal_controls(issued) if coherent else modal.controls_for_slot("A", issued)
    return modal.build_request("A", created_at=issued.isoformat(), controls=controls,
                               resource_policy=modal.resource_binding())


def rfic_current():
    from metaclaw_solvers.rfic_inverse.tests.test_hfss60_current import native_request
    return native_request()


def rfic_composite():
    from metaclaw_solvers.rfic_inverse.tests.test_hfss60_composite import native_request
    return native_request()


def rfic_array():
    from metaclaw_solvers.rfic_array_em.tests.test_native import request
    return request((0, 1))


def touchstone(frequencies_hz, names, *, ports=None, rows=True):
    """Touchstone 1.x as HFSS 2024.2 exports it: MA rows, port roster, Gamma/impedance rows."""
    ports = len(names) if ports is None else ports
    lines = ["! Touchstone file exported from HFSS 2024.2.0", "# GHz S MA R 376.617421", "! Terminal data exported"]
    lines += [f"! Port[{index}] = {name}" for index, name in enumerate(names, 1)]
    data = {1: "0.981 127.9", 2: "0.981 127.9 6.06E-06 -143.7 6.06E-06 -143.7 0.981 127.9"}[ports]
    for frequency in frequencies_hz:
        lines.append(f"{frequency / 1e9!r} {data}")
        if rows:
            lines += ["! Gamma " + " ".join(["0 1452.86"] * ports), "! Port Impedance " + " ".join(["376.617 0"] * ports)]
    return ("\n".join(lines) + "\n").encode()


class Sealed:
    """One run root as canonical dispatch leaves it, admitted by result_from_run."""

    def __init__(self, tmp_path, monkeypatch, simir):
        from metaclaw_hfss.runtime import design_campaign
        self.campaign, self.simir = design_campaign, simir
        self.root = tmp_path.resolve() / "run"
        self.exports = self.root / "exports"
        for name in ("evidence", "runtime/hfss", "exports"):
            (self.root / name).mkdir(parents=True)
        (self.root / "runtime/hfss/simir_input.yaml").write_bytes(b"{}")
        monkeypatch.setattr(design_campaign, "verify_bound_runtime", lambda *args, **kwargs: {"files": {
            "hfss/simir_input.yaml": {"sha256": hashlib.sha256(b"{}").hexdigest()}}})

    def export(self, relative, value):
        path = self.exports / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(value if isinstance(value, bytes) else yaml_io.dumps(value).encode())
        data = path.read_bytes()
        return {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}

    def report(self, exported, *, designate=True, **extra):
        """The sealed native report: exported roster plus dispatch's own contract designation."""
        value = {"run_id": RUN_ID, "success": True, "stage": "native_sweep_complete",
                 "operational_completion_observed": True, "solver_execution_verified": True,
                 "convergence_verified": True, "exported_files": list(exported)}
        if designate:
            contract = selection.expected_output_contract(self.simir)
            value["production_exports"] = [selection.designate(contract, exported, export_dir=self.exports,
                                                               run_id=RUN_ID)]
        value.update(extra)
        return value

    def result(self, report, *, source=None):
        from metaclaw_hfss.runtime import contained_runner as host
        manifest = {"schema": "metaclaw.hfss-canonical-design-output/2", "run_id": RUN_ID,
                    "exports": report.get("exported_files", []), "success": report.get("success")}
        identities = {}
        for name, value in (("hfss-run-report.yaml", report), ("hfss-output-manifest.yaml", manifest)):
            path = self.root / "evidence" / name
            path.write_bytes(yaml_io.dumps(value).encode())
            data = path.read_bytes()
            identities[name] = host._TerminalArtifactIdentity(path.relative_to(self.root).as_posix(),
                                                              hashlib.sha256(data).hexdigest(), len(data))
        executed = SimpleNamespace(accepted=True, process_release_verified=True, terminal_artifacts_verified=True,
                                   run_report_identity=identities["hfss-run-report.yaml"],
                                   output_manifest_identity=identities["hfss-output-manifest.yaml"],
                                   to_mapping=lambda: {"testOnly": True})
        p = SimpleNamespace(root=self.root, runtime=self.root / "runtime", run_id=RUN_ID,
                            simir=self.simir if source is None else source,
                            package=SimpleNamespace(manifest_sha256="a" * 64))
        return self.campaign.result_from_run(p, executed)


def refused(call, code, message):
    with pytest.raises(HfssApiError) as caught:
        call()
    assert caught.value.code == code and message in caught.value.message, caught.value.message


def network_run(tmp_path, monkeypatch, simir, names, *, auxiliary_first=True, shift=0., body=None, **options):
    """A completed network run: historical copy, magnitude CSV and the primary full network."""
    run = Sealed(tmp_path, monkeypatch, simir)
    contract = selection.expected_output_contract(simir)
    frequencies = [value + shift for value in contract.binding["frequencies_hz"]]
    historical = run.export("historical/" + contract.relative_path, touchstone(contract.binding["frequencies_hz"], FLOQUET))
    csv = run.export("Design_S11.csv", CSV)
    primary = run.export(contract.relative_path, touchstone(frequencies, names, **options) if body is None else body)
    exported = [historical, csv, primary] if auxiliary_first else [primary, csv, historical]
    return run, contract, primary, exported


@pytest.mark.parametrize("auxiliary_first", [True, False], ids=["auxiliary_first", "primary_first"])
def test_unit_cell_designates_its_full_floquet_network_never_an_auxiliary_copy(tmp_path, monkeypatch, auxiliary_first):
    simir = unit_cell()
    run, contract, primary, exported = network_run(tmp_path, monkeypatch, simir, FLOQUET,
                                                    auxiliary_first=auxiliary_first)
    assert contract.relative_path == "study_design_full_network_0.s2p"
    result = run.result(run.report(exported, s11_source_binding={"native_source_order": FLOQUET}))
    receipt = result["production_exports"]
    assert result["success"] is True and result["antenna_rf"] is None and result["scientific_validation_verified"] is False
    assert receipt["required_roles"] == ["production_full_network"]
    assert receipt["selected"] == {"production_full_network": primary}
    assert receipt["output_contract"]["variant"] == "hollow_cube_unit_cell_full_network"
    designation = receipt["designations"]["production_full_network"]
    assert designation["schema"] == selection.DESIGNATION_SCHEMA and designation["scientific_qualified"] is False
    assert designation["output_contract"] == selection.OUTPUT_CONTRACT_SCHEMA and designation["path"] == primary["path"]
    binding = designation["binding"]
    assert binding["source_kind"] == "two_modes_of_one_floquet_port" and binding["port_count"] == 2
    assert binding["port_names"] == binding["native_source_order"] == FLOQUET
    sweep = next(item for item in simir["studies"][0]["sweeps"] if item["name"] == contract.binding["sweep"])
    assert len(binding["frequencies_hz"]) == sweep["points"] == 9
    assert binding["frequencies_hz"][0] == pytest.approx(sweep["start"]["value"] * HZ[sweep["start"]["unit"]])
    assert binding["frequencies_hz"][-1] == pytest.approx(sweep["stop"]["value"] * HZ[sweep["stop"]["unit"]])
    # Auxiliary copies, including the magnitude CSV, remain integrity-verified evidence only.
    assert {"exports/Design_S11.csv", "exports/historical/" + contract.relative_path} <= set(result["artifact_evidence"])


def test_filter_designates_its_two_lumped_port_network(tmp_path, monkeypatch):
    run, contract, primary, exported = network_run(tmp_path, monkeypatch, planar_filter(), ["P1:1", "P2:1"])
    # The native registry may name single-mode lumped ports without the mode suffix.
    result = run.result(run.report(exported, s11_source_binding={"native_source_order": ["P1", "P2"]}))
    receipt = result["production_exports"]
    assert receipt["output_contract"]["variant"] == "planar_filter_full_network"
    assert receipt["selected"] == {"production_full_network": primary}
    binding = receipt["designations"]["production_full_network"]["binding"]
    assert binding["source_kind"] == "two_lumped_ports" and binding["port_names"] == ["P1:1", "P2:1"]
    assert binding["native_source_order"] == ["P1", "P2"] and binding["reference_plane"] == "native_port_unrenormalized"
    assert binding["frequencies_hz"] == contract.binding["frequencies_hz"]


@pytest.mark.parametrize("change, code, message", [
    (dict(body=CSV), ErrorCode.PROTOCOL_MISMATCH, "malformed"),
    (dict(names=["P1:1", "P2:1"]), ErrorCode.OWNERSHIP_MISMATCH, "port/mode roster"),
    (dict(names=["P1:1"]), ErrorCode.PROTOCOL_MISMATCH, "matrix or mode count"),
    (dict(names=[], ports=2), ErrorCode.OWNERSHIP_MISMATCH, "port/mode roster"),
    (dict(shift=1e6), ErrorCode.OWNERSHIP_MISMATCH, "frequency roster"),
    (dict(rows=False), ErrorCode.PROTOCOL_MISMATCH, "impedance and propagation"),
    (dict(observed=["P1:1", "P2:1"]), ErrorCode.OWNERSHIP_MISMATCH, "native source order"),
], ids=["magnitude_csv", "floquet_modes_as_two_lumped_ports", "one_port", "no_port_roster", "changed_frequencies",
        "no_gamma_impedance_rows", "changed_native_ports"])
def test_full_network_must_be_the_frozen_sources_complex_network(tmp_path, monkeypatch, change, code, message):
    change = dict(change)
    names, observed = change.pop("names", FLOQUET), change.pop("observed", FLOQUET)
    run, _, _, exported = network_run(tmp_path, monkeypatch, unit_cell(), names, **change)
    report = run.report(exported, s11_source_binding={"native_source_order": observed})
    refused(lambda: run.result(report), code, message)


@pytest.mark.parametrize("case, code, message", [
    ("missing", ErrorCode.NATIVE_FAILURE, "missing its designated full complex network"),
    ("not_exported", ErrorCode.NATIVE_FAILURE, "did not export its designated"),
    ("duplicate_declaration", ErrorCode.OWNERSHIP_MISMATCH, "duplicate designated"),
    ("duplicate_export", ErrorCode.OWNERSHIP_MISMATCH, "duplicate designated"),
    ("auxiliary_path", ErrorCode.OWNERSHIP_MISMATCH, "outside this run's production output scope"),
    ("foreign_run", ErrorCode.OWNERSHIP_MISMATCH, "names another run"),
    ("foreign_variant", ErrorCode.OWNERSHIP_MISMATCH, "another output contract or source variant"),
    ("older_contract", ErrorCode.OWNERSHIP_MISMATCH, "another output contract or source variant"),
    ("foreign_family_role", ErrorCode.OWNERSHIP_MISMATCH, "not owned by design family"),
])
def test_missing_duplicate_or_foreign_designations_fail_closed(tmp_path, monkeypatch, case, code, message):
    run, _, primary, exported = network_run(tmp_path, monkeypatch, unit_cell(), FLOQUET)
    report = run.report(exported, s11_source_binding={"native_source_order": FLOQUET})
    declaration = report["production_exports"][0]
    if case == "missing":
        del report["production_exports"]
    elif case == "not_exported":
        report["exported_files"] = [item for item in exported if item != primary]
    elif case == "duplicate_declaration":
        report["production_exports"].append(deepcopy(declaration))
    elif case == "duplicate_export":
        report["exported_files"] = exported + [primary]
    elif case == "auxiliary_path":
        declaration["file"] = exported[0]  # the integrity-verified historical copy
    elif case == "foreign_run":
        declaration["binding"]["run_id"] = OTHER_RUN
    elif case == "foreign_variant":
        declaration["binding"]["variant"] = "planar_filter_full_network"
    elif case == "older_contract":
        declaration["binding"]["output_contract"] = "metaclaw.hfss.output-contract/0"
    else:
        declaration.update(role="production_array_basis", type="array_vector_basis")
    refused(lambda: run.result(report), code, message)


def test_historical_reports_without_a_frozen_contract_stay_undesignated(tmp_path, monkeypatch):
    run, _, _, exported = network_run(tmp_path, monkeypatch, unit_cell(), FLOQUET)
    historical = {"metadata": {"canonical_design": {"kind": "hollow_cube_unit_cell"}}}
    report = run.report(exported, designate=False, s11_source_binding={"native_source_order": FLOQUET})
    receipt = run.result(report, source=historical)["production_exports"]
    assert receipt["required_roles"] == [] and receipt["selected"] == {}
    assert "output_contract" not in receipt and "designations" not in receipt
    # A declared contract output is never selected without the run's own frozen source.
    declared = run.report(exported, s11_source_binding={"native_source_order": FLOQUET})
    plan = selection.plan_production_exports(declared, family="hollow_cube_unit_cell", run_id=RUN_ID,
                                             run_root=run.root, manifest={"run_id": RUN_ID, "exports": exported})
    assert plan.designated == {} and plan.status == {"production_full_network": "source_contract_unavailable"}
    # Contract roles never become family-wide requirements.
    for family in selection.FAMILIES:
        assert not set(selection.required_roles(family)) & set(selection.CONTRACT_ROLES)


def standard_output(run):
    simir = run.simir
    source, rfic60 = simir["metadata"]["canonical_design"]["request"], simir["metadata"]["rfic60"]
    files = [run.export("rfic60/" + name, name.encode()) for name in ("controls.yaml", "multiport.npz", "complex-fields.npz")]
    return files, {"schema": "metaclaw.rfic60-hfss-native-exports/1", "candidate_id": source["scene"]["candidate_id"],
                   "geometry_revision": source["scene"]["revision"], "purpose": source["execution"]["purpose"],
                   "source_basis_id": rfic60["source_basis_id"], "solution": "synthetic : sweep",
                   "frequencies_hz": [item["value"] for item in simir["studies"][0]["sweeps"][0]["frequencies"]],
                   "port_manifest": rfic60["port_manifest"], "files": [item["path"] for item in files],
                   "scientific_validation_verified": False, "lifecycle_completion_pending": True}


def modal_output(run):
    coherent = "field_protocol" in run.simir["metadata"]["canonical_design"]["request"]["execution"]
    files = [run.export("calibration/" + name, name.encode())
             for name in ("quadrature.pts", "modal-basis.npz", "native-network.s4p")]
    record = {"schema": "metaclaw.hfss-modal-calibration-exports/" + ("3" if coherent else "2"), "design": "A",
              "npz": files[1]["path"], "touchstone": files[2]["path"], "renormalization_or_deembedding_applied": False,
              "independent_calibration_verified": False, "scientific_validation_verified": False,
              "simultaneous_source_field_coherence_tested": False}
    if coherent:
        record.update(coherent_source={"id": "coherent_L1_R1_90deg"}, actual_simultaneous_source_exported=True,
                      network_extraction_completed_before_postprocessing=True)
    return files, record


def current_output(run, *, composite=False):
    from metaclaw_solvers.rfic_inverse.contact_fixture60 import fixture_scene
    directory = "rfic60-current-composite/" if composite else "rfic60-current/"
    names = ("solved-composite-vector.yaml", "composite-current.npz") if composite else (
        "restored-sources.yaml", "current-basis.npz")
    files = [run.export(directory + name, name.encode()) for name in names]
    return files, {"schema": "metaclaw.hfss-floating-current-" + ("composite-" if composite else "") + "exports/1",
                   "candidate_id": fixture_scene()["study_id"],
                   "source_basis_id": run.simir["metadata"]["rfic60"]["source_basis_id"], "frequency_hz": 60e9,
                   "raw_native_fields_retained": True, "current_normalization_qualified": False,
                   "scientific_validation_verified": False, "files": [item["path"] for item in files]}


def array_output(run):
    plan = run.simir["metadata"]["rfic_array"]["export_plan"]
    context = {**{key: plan[key] for key in ("design_binding", "simir_id", "port_ids", "frequency_hz", "setup_sweep",
                                             "phase_origin_m")},
               "aedt_version": "2024.2", "solution_type": "Modal", "run_id": RUN_ID}
    network = {**{key: plan[key] for key in ("design_binding", "port_ids", "frequency_hz", "reference_plane_ids")},
               "reference_impedance_ohm": [50.] * len(plan["port_ids"]), "s": {"real": [[0.]], "imag": [[0.]]},
               "run_id": RUN_ID, "native_context": context}
    return [], {"schema": "metahz.rfdesign-native-array-fields/v1", "network": network,
                "columns": [{"source_id": port} for port in plan["port_ids"]], "field_bundle": {"analysis_id": RUN_ID},
                "scientific_qualified": False}


VARIANTS = {
    "array": (rfic_array, array_output, "rfic_array_vector_basis", "production_array_basis", 0),
    "standard": (rfic_standard, standard_output, "rfic60_standard_basis", "production_rfic_basis", 3),
    "modal_coherent": (rfic_modal, modal_output, "rfic60_modal_calibration", "production_rfic_basis", 2),
    "modal_two_admission": (lambda: rfic_modal(coherent=False), modal_output, "rfic60_modal_calibration",
                            "production_rfic_basis", 2),
    "current": (rfic_current, current_output, "rfic60_current_basis", "production_rfic_basis", 2),
    "composite": (rfic_composite, lambda run: current_output(run, composite=True), "rfic60_current_composite",
                  "production_rfic_response", 2),
}


def rfic_run(tmp_path, monkeypatch, name, mutate=None):
    """The variant's referenced files, then its primary record, exported as its exporter writes them.

    ``mutate(record, run)`` may edit the record and return extra exported records.
    """
    build, output = VARIANTS[name][:2]
    simir = build()
    run = Sealed(tmp_path, monkeypatch, simir)
    contract = selection.expected_output_contract(simir)
    files, record = output(run)
    extra = (mutate(record, run) if mutate else None) or []
    primary = run.export(contract.relative_path, record)
    return run, contract, primary, files + extra + [primary], files


@pytest.mark.parametrize("name", list(VARIANTS))
def test_rfic_variants_designate_their_record_and_owned_referenced_files(tmp_path, monkeypatch, name):
    run, contract, primary, exported, files = rfic_run(tmp_path, monkeypatch, name)
    _, _, variant, role, referenced = VARIANTS[name]
    assert (contract.variant, contract.role, contract.schema) == (variant, role, selection.OUTPUT_CONTRACT_SCHEMA)
    result = run.result(run.report(exported))
    receipt = result["production_exports"]
    assert result["success"] is True and result["antenna_rf"] is None
    assert receipt["required_roles"] == [role] and receipt["selected"] == {role: primary}
    designation = receipt["designations"][role]
    assert (designation["variant"], designation["path"], designation["scientific_qualified"]) == (
        variant, primary["path"], False)
    names = designation["binding"].get("referenced_files", [])
    owned = {Path(item["path"]).relative_to(run.exports).as_posix() for item in files}
    assert len(names) == referenced and set(names) <= owned


def as_two_admission_record(record, run):
    for key in ("coherent_source", "actual_simultaneous_source_exported", "network_extraction_completed_before_postprocessing"):
        record.pop(key)
    record["schema"] = "metaclaw.hfss-modal-calibration-exports/2"


def as_coherent_record(record, run):
    record.update(schema="metaclaw.hfss-modal-calibration-exports/3", coherent_source={"id": "coherent_L1_R1_90deg"},
                  actual_simultaneous_source_exported=True)


@pytest.mark.parametrize("name, mutate, code, message", [
    ("standard", lambda r, run: r.update(candidate_id="another_candidate"), ErrorCode.OWNERSHIP_MISMATCH, "candidate_id"),
    ("standard", lambda r, run: r.update(purpose="production"), ErrorCode.OWNERSHIP_MISMATCH, "purpose"),
    ("standard", lambda r, run: r.update(port_manifest={"foreign": True}), ErrorCode.OWNERSHIP_MISMATCH, "port_manifest"),
    ("standard", lambda r, run: r.update(frequencies_hz=r["frequencies_hz"][:-1]), ErrorCode.OWNERSHIP_MISMATCH,
     "frequencies_hz"),
    ("standard", lambda r, run: r.update(scientific_validation_verified=True), ErrorCode.PROTOCOL_MISMATCH,
     "unvalidated"),
    ("current", lambda r, run: r.update(frequency_hz=61e9), ErrorCode.OWNERSHIP_MISMATCH, "frequency_hz"),
    ("current", lambda r, run: r.update(candidate_id="another_fixture"), ErrorCode.OWNERSHIP_MISMATCH, "candidate_id"),
    ("composite", lambda r, run: r.update(source_basis_id="another-basis"), ErrorCode.OWNERSHIP_MISMATCH,
     "source_basis_id"),
    ("composite", lambda r, run: r.update(schema="metaclaw.hfss-floating-current-exports/1"),
     ErrorCode.PROTOCOL_MISMATCH, "payload schema differs"),
    ("modal_coherent", lambda r, run: r.update(design="B"), ErrorCode.OWNERSHIP_MISMATCH, "another frozen design"),
    ("modal_coherent", lambda r, run: r.update(numerical_profile="zero_order"), ErrorCode.OWNERSHIP_MISMATCH,
     "numerical profile"),
    ("modal_coherent", as_two_admission_record, ErrorCode.PROTOCOL_MISMATCH, "payload schema differs"),
    ("modal_two_admission", as_coherent_record, ErrorCode.PROTOCOL_MISMATCH, "payload schema differs"),
    ("modal_two_admission", lambda r, run: r.update(actual_simultaneous_source_exported=True),
     ErrorCode.OWNERSHIP_MISMATCH, "coherent source"),
    ("array", lambda r, run: r["network"].update(run_id=OTHER_RUN), ErrorCode.OWNERSHIP_MISMATCH, "another native run"),
    ("array", lambda r, run: r["network"]["native_context"].update(run_id=OTHER_RUN), ErrorCode.OWNERSHIP_MISMATCH,
     "another native run"),
    ("array", lambda r, run: r["network"].update(port_ids=list(reversed(r["network"]["port_ids"]))),
     ErrorCode.OWNERSHIP_MISMATCH, "port_ids"),
    ("array", lambda r, run: r["network"].update(reference_plane_ids=["foreign_plane"]), ErrorCode.OWNERSHIP_MISMATCH,
     "reference_plane_ids"),
    ("array", lambda r, run: r.update(columns=r["columns"][:1]), ErrorCode.PROTOCOL_MISMATCH, "one column per"),
])
def test_rfic_primary_record_must_match_its_frozen_source(tmp_path, monkeypatch, name, mutate, code, message):
    run, _, _, exported, _ = rfic_run(tmp_path, monkeypatch, name, mutate)
    report = run.report(exported)
    refused(lambda: run.result(report), code, message)


def unexported(record, run):
    stray = run.exports / "rfic60" / "unlisted.npz"
    stray.write_bytes(b"unlisted")
    record["files"].append(str(stray))


def other_variant_directory(record, run):
    foreign = run.export("calibration/foreign.npz", b"foreign")
    record["files"].append(foreign["path"])
    return [foreign]


@pytest.mark.parametrize("mutate, code, message", [
    (unexported, ErrorCode.OWNERSHIP_MISMATCH, "did not export"),
    (other_variant_directory, ErrorCode.OWNERSHIP_MISMATCH, "outside its source variant directory"),
    (lambda r, run: r.update(files=[]), ErrorCode.PROTOCOL_MISMATCH, "reference its retained files"),
], ids=["unexported", "other_variant_directory", "no_files"])
def test_rfic_referenced_arrays_must_be_this_runs_own_variant_files(tmp_path, monkeypatch, mutate, code, message):
    run, _, _, exported, _ = rfic_run(tmp_path, monkeypatch, "standard", mutate)
    report = run.report(exported)
    refused(lambda: run.result(report), code, message)


def test_diagnostic_variants_have_no_production_role(tmp_path, monkeypatch):
    standard, modal, current = rfic_standard(), rfic_modal(), rfic_current()
    conditional = deepcopy(standard)
    conditional["metadata"]["rfic60_conditional"] = {"member": "synthetic-not-routing"}
    retained = deepcopy(modal)
    retained["metadata"]["canonical_design"]["request"]["execution"]["retained_export"] = {
        "action": "reopen_existing_solution_only", "diagnostic": "modal06_h_curl_v1"}
    representation = deepcopy(current)
    representation["metadata"]["canonical_design"]["request"]["execution"]["retained_export"] = {
        "action": "reopen_existing_solution_only", "diagnostic": selection.RFIC_CURRENT_RETAINED_DIAGNOSTIC}
    for variant, simir in (("rfic60_conditional_undesignated", conditional),
                           ("rfic60_modal_retained_diagnostic", retained),
                           ("rfic60_current_representation_diagnostic", representation)):
        contract = selection.expected_output_contract(simir)
        assert (contract.variant, contract.role, contract.relative_path) == (variant, None, None)
        refused(lambda: selection.designate(contract, [], export_dir=tmp_path, run_id=RUN_ID),
                ErrorCode.INVALID_INPUT, "diagnostic source variant")
    # A diagnostic run requires no production output and cannot carry one.
    run = Sealed(tmp_path, monkeypatch, retained)
    readback = run.export("calibration/readback.yaml", {"schema": "metaclaw.hfss-modal-calibration-exports/3"})
    report = run.report([readback], designate=False)
    assert run.result(report)["production_exports"]["required_roles"] == []
    report["production_exports"] = [selection.contract_declaration(selection.expected_output_contract(modal), readback,
                                                                   run_id=RUN_ID)]
    refused(lambda: run.result(report), ErrorCode.OWNERSHIP_MISMATCH, "diagnostic source variant cannot carry")
    # A typed diagnostic extraction requires nothing even under a production contract.
    extraction = {"run_id": RUN_ID, "success": True, "exported_files": [],
                  selection.DIAGNOSTIC_REPORT_KEY: {"subtype": "retained_auxiliary_terminals"}}
    plan = selection.plan_production_exports(extraction, family="hollow_cube_unit_cell", run_id=RUN_ID,
                                             run_root=tmp_path, contract=selection.expected_output_contract(unit_cell()))
    assert plan.required == () and plan.designated == {}


def test_non_diagnostic_retained_rfic_exports_keep_their_variant():
    standard, current = rfic_standard(), rfic_current()
    for simir in (standard, current):
        simir["metadata"]["canonical_design"]["request"]["execution"]["retained_export"] = {
            "action": "reopen_existing_solution_only", "source_run_root": "D:/synthetic/prior"}
    assert selection.expected_output_contract(standard).variant == "rfic60_standard_basis"
    assert selection.expected_output_contract(current).variant == "rfic60_current_basis"


def two_touchstone_outputs(simir):
    outputs = simir["studies"][0]["outputs"]
    outputs.append(deepcopy(next(item for item in outputs if item.get("format") == "touchstone")))


@pytest.mark.parametrize("build, change, code", [
    (rfic_standard, lambda s: s["metadata"]["rfic60"].update(physics_profile="unreviewed_profile_v9"),
     ErrorCode.UNSUPPORTED),
    (rfic_current, lambda s: s["metadata"]["rfic60"].update(excitation_mode="unreviewed_mode"), ErrorCode.UNSUPPORTED),
    (rfic_standard, lambda s: s["studies"][0]["sweeps"].append(deepcopy(s["studies"][0]["sweeps"][0])),
     ErrorCode.UNSUPPORTED),
    (unit_cell, two_touchstone_outputs, ErrorCode.UNSUPPORTED),
    (rfic_array, lambda s: s["metadata"]["rfic_array"]["export_plan"].pop("reference_plane_ids"), ErrorCode.UNSUPPORTED),
    (unit_cell, lambda s: s["metadata"]["canonical_design"].update(kind="metasurface_panel"), ErrorCode.INVALID_INPUT),
], ids=["unknown_rfic_profile", "unknown_current_mode", "two_rfic_sweeps", "two_touchstone_outputs",
        "array_without_reference_planes", "unknown_family"])
def test_unknown_or_ambiguous_variants_have_no_contract(build, change, code):
    simir = build()
    change(simir)
    with pytest.raises(HfssApiError) as caught:
        selection.expected_output_contract(simir)
    assert caught.value.code == code


def test_plan_reports_the_advisory_output_contract_beside_legacy_roles():
    """Plan-time advisory only: admission still re-resolves the contract from the frozen source."""
    filter_plan = client.plan(planar_filter(), rebuild=False)
    assert filter_plan["required_production_roles"] == []  # legacy family-wide roles stay antenna-only
    assert filter_plan["output_contract_status"] == "declared" and filter_plan["output_contract_detail"] is None
    contract = filter_plan["output_contract"]
    assert contract == selection.expected_output_contract(planar_filter()).to_mapping()
    assert (contract["role"], contract["variant"]) == ("production_full_network", "planar_filter_full_network")
    assert filter_plan["expected_production_roles"] == ["production_full_network"]
    cell = client.plan(unit_cell(), rebuild=False)
    assert cell["output_contract"]["variant"] == "hollow_cube_unit_cell_full_network"
    assert cell["expected_production_roles"] == ["production_full_network"]
    # Antenna keeps its family role and has no source-selected contract.
    antenna = {"metadata": {"canonical_design": {"kind": "antenna_scene", "request_sha256": "0" * 64,
                                                 "request": {"hfss_numerics": {}}}},
               "studies": [{"id": "s", "frequency": {"value": 60, "unit": "GHz"}, "outputs": ["S11"]}]}
    antenna_plan = client.plan(antenna, rebuild=False)
    assert antenna_plan["output_contract"] is None and antenna_plan["output_contract_status"] == "none"
    assert antenna_plan["required_production_roles"] == ["production_complex_rf"]
    assert antenna_plan["expected_production_roles"] == ["production_complex_rf"]
    # A diagnostic variant declares a role-less contract and never gains a production requirement.
    diagnostic = unit_cell()
    diagnostic["metadata"]["canonical_design"].update(kind="rfic60", request={})
    diagnostic["metadata"]["rfic60_conditional"] = {"member": "synthetic-not-routing"}
    diagnostic_plan = client.plan(diagnostic, rebuild=False)
    assert diagnostic_plan["family"] == "rfic60" and diagnostic_plan["output_contract_status"] == "declared"
    assert diagnostic_plan["output_contract"]["variant"] == "rfic60_conditional_undesignated"
    assert diagnostic_plan["output_contract"]["role"] is None and diagnostic_plan["expected_production_roles"] == []
    # An unsupported shape keeps the plan exactly as permissive as before: advisory unavailable, roles unknown.
    ambiguous = unit_cell()
    two_touchstone_outputs(ambiguous)
    ambiguous_plan = client.plan(ambiguous, rebuild=False)
    assert ambiguous_plan["output_contract"] is None and ambiguous_plan["output_contract_status"] == "unavailable"
    assert "Touchstone" in ambiguous_plan["output_contract_detail"]
    assert ambiguous_plan["expected_production_roles"] is None and ambiguous_plan["required_production_roles"] == []
    # Invalid input is never masked as an advisory gap.
    refused(lambda: client.output_contract_advisory({"metadata": {"canonical_design": {"kind": "metasurface_panel"}}}),
            ErrorCode.INVALID_INPUT, "canonical design binding")
    # Protocol clients tolerate the additive keys: the plan still classifies and travels as a reply payload.
    assert client.classify_reuse(filter_plan, filter_plan)["reuse_class"] == "identical_request_new_run"
    session = client.HfssSession(executor=lambda *args, **kwargs: pytest.fail("managed host reached"))
    reply = session.plan(planar_filter(), rebuild=False)
    assert reply.succeeded and reply.payload["output_contract"] == contract


def test_variant_markers_and_reader_bound_are_the_owning_modules_values():
    from metaclaw_solvers.rfic_inverse import hfss60_current, hfss60_modal_calibration, hfss60_modal_native
    from metaclaw_hfss.unit_cell_labels import touchstone as reader
    from simulation.adapters.hfss_construction import canonical_design, modal_calibration_ports
    assert selection.RFIC_MODAL_PROFILE == hfss60_modal_calibration.PROFILE
    assert (selection.RFIC_CURRENT_PROFILE, selection.RFIC_CURRENT_COMPOSITE) == (
        hfss60_current.PROFILE, hfss60_current.COMPOSITE)
    assert hfss60_current.representation_plan()["profile"] == selection.RFIC_CURRENT_RETAINED_DIAGNOSTIC
    controls = hfss60_modal_native.minimal_controls(datetime.now(timezone.utc))
    assert controls["field_protocol"] == selection.RFIC_MODAL_COHERENT_PROTOCOL
    assert modal_calibration_ports.network_first({"metadata": {"canonical_design": {"request": {"execution": controls}}}})
    assert selection.TOUCHSTONE_MAX_BYTES == reader.MAX_BYTES
    # The producer designates through the shared contract, after the exported roster is final.
    source = inspect.getsource(canonical_design.dispatch)
    assert "production_selection.expected_output_contract(simir)" in source
    assert "production_selection.designate(" in source
