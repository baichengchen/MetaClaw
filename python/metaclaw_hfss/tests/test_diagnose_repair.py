import struct
import time

import pytest

from metaclaw_hfss import (
    AedtDocument, apply_text_repairs, create_cavity_filter_project, create_patch_antenna_project,
    create_unit_cell_project, diagnose_project, plan_repairs,
)
from metaclaw_hfss.aedt_doc import Block
from metaclaw_hfss.diagnose import load_mesh_preflight

from .conftest import CANONICAL, PATCH_LITERAL, RFIC_SETTINGS, UNIT_CELL, real

ENGINE_ONLY = {"MISSING_DESIGN", "MISSING_GEOMETRY", "MISSING_EXCITATION", "MISSING_RADIATION_BOUNDARY",
               "NO_OPEN_BOUNDARY", "KERNEL_GEOMETRY", "LEGACY_HFSS_PROJECT", "ENCRYPTED_PROJECT", "DUPLICATE_DESIGN"}


def patch():
    return create_patch_antenna_project()


def drop(doc, *path):
    """Remove the block at ``path`` below the single design (or below the project for a leading '/')."""
    root = doc.project if path[0] == "/" else doc.design()
    path = [p for p in path if p != "/"]
    parent = root.find(*path[:-1]) if len(path) > 1 else root
    target = parent.child(path[-1])
    assert target is not None, path
    parent.children.remove(target)


def one(report, code):
    found = [i for i in report.issues if i.code == code]
    assert len(found) == 1, (code, report.codes())
    return found[0]


def write(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    return path


# ----- file-level classes

def test_healthy_projects_have_no_errors():
    for doc in (patch(), create_cavity_filter_project(), create_unit_cell_project()):
        report = diagnose_project(doc)
        assert report.ok and report.codes() == ["NOT_NATIVE_SAVED"]


def test_native_saved_real_projects_have_no_errors_or_warnings():
    for relative in (UNIT_CELL, CANONICAL):
        report = diagnose_project(real(relative))
        assert report.ok and not report.warnings and report.path.endswith(".aedt")
        assert report.summary["aedt_version"] == "2024.2"
    assert diagnose_project(real(UNIT_CELL)).issues == []


def test_missing_empty_and_corrupt_files(tmp_path):
    assert diagnose_project(tmp_path / "absent.aedt").codes() == ["FILE_MISSING"]
    assert diagnose_project(write(tmp_path, "empty.aedt", b"")).codes() == ["EMPTY_PROJECT"]
    assert diagnose_project(write(tmp_path, "blank.aedt", b" \r\n\t\n")).codes() == ["EMPTY_PROJECT"]
    text = patch().to_text()
    truncated = diagnose_project(write(tmp_path, "cut.aedt", text[: len(text) // 2]))
    assert truncated.codes() == ["CORRUPT_PROJECT"] and truncated.issues[0].data["line"] > 1
    assert diagnose_project(write(tmp_path, "binary.aedt", b"$begin 'AnsoftProject'\n\x00\x00\n")).codes() == ["CORRUPT_PROJECT"]
    assert diagnose_project(write(tmp_path, "other.aedt", "$begin 'Something'\n$end 'Something'\n")).codes() == ["CORRUPT_PROJECT"]
    for report in (truncated, diagnose_project(tmp_path / "absent.aedt")):
        assert not report.ok and all(not i.text_repairable for i in report.issues)
    assert diagnose_project(AedtDocument.parse("")).codes() == ["EMPTY_PROJECT"]


def test_legacy_hfss_file_needs_conversion(tmp_path):
    report = diagnose_project(write(tmp_path, "old.hfss", patch().to_text()))
    issue = one(report, "LEGACY_HFSS_PROJECT")
    assert issue.severity == "error" and issue.requires_aedt_engine and not issue.text_repairable
    assert "2025 R2" in issue.message


def test_lock_file_is_reported(tmp_path):
    path = write(tmp_path, "open.aedt", patch().to_text())
    write(tmp_path, "open.aedt.lock", b"")
    assert one(diagnose_project(path), "PROJECT_LOCKED").severity == "warning"


# ----- design-level classes

def test_missing_design():
    doc = patch()
    drop(doc, "/", "HFSSModel")
    issue = one(diagnose_project(doc), "MISSING_DESIGN")
    assert issue.severity == "error" and issue.requires_aedt_engine and not issue.text_repairable


def test_missing_radiation_boundary_needs_the_engine():
    doc = patch()
    drop(doc, "BoundarySetup", "Boundaries", "Radiation")
    issue = one(diagnose_project(doc), "MISSING_RADIATION_BOUNDARY")
    assert issue.severity == "error" and issue.requires_aedt_engine and not issue.text_repairable
    assert issue.data["airboxes"] == ["AirBox"]


def test_open_structure_without_an_air_region_is_a_warning():
    doc = patch()
    drop(doc, "BoundarySetup", "Boundaries", "Radiation")
    doc = AedtDocument.parse(doc.to_text().replace("'AirBox'", "'Enclosure'"))
    report = diagnose_project(doc)
    assert one(report, "NO_OPEN_BOUNDARY").severity == "warning" and report.ok


def test_closed_guided_and_periodic_models_need_no_radiation_boundary():
    for doc in (create_cavity_filter_project(), create_unit_cell_project()):
        codes = diagnose_project(doc).codes()
        assert "MISSING_RADIATION_BOUNDARY" not in codes and "NO_OPEN_BOUNDARY" not in codes


def test_missing_excitation():
    doc = patch()
    drop(doc, "BoundarySetup", "Boundaries", "Port1")
    issue = one(diagnose_project(doc), "MISSING_EXCITATION")
    assert issue.severity == "error" and issue.requires_aedt_engine and not issue.text_repairable


def test_missing_geometry():
    doc = patch()
    drop(doc, "ModelSetup", "GeometryCore", "GeometryOperations", "ToplevelParts")
    assert one(diagnose_project(doc), "MISSING_GEOMETRY").requires_aedt_engine
    assert one(diagnose_project(real(RFIC_SETTINGS)), "MISSING_GEOMETRY").severity == "error"


def test_undefined_standard_material_is_text_repairable():
    doc = patch()
    drop(doc, "/", "Definitions", "Materials", "FR4_epoxy")
    issue = one(diagnose_project(doc), "UNDEFINED_MATERIAL")
    assert issue.severity == "error" and issue.text_repairable and not issue.requires_aedt_engine
    assert issue.target == "FR4_epoxy" and issue.data["objects"] == ["Substrate"]


def test_undefined_unknown_material_needs_caller_data():
    doc = AedtDocument.parse(patch().to_text().replace('"FR4_epoxy"', '"Unobtainium"'))
    issue = one(diagnose_project(doc), "UNDEFINED_MATERIAL")
    assert issue.target == "Unobtainium" and not issue.text_repairable and not issue.requires_aedt_engine
    plan = plan_repairs(diagnose_project(doc), doc=doc)
    assert plan.actions == [] and [i.code for i in plan.requires_input] == ["UNDEFINED_MATERIAL"]


def test_non_model_objects_do_not_need_a_material_definition():
    doc = AedtDocument.parse(patch().to_text().replace('"FR4_epoxy"', '"Unobtainium"'))
    doc.set_object_model_flag(None, "Substrate", False)
    assert "UNDEFINED_MATERIAL" not in diagnose_project(doc).codes()


def test_missing_setup_and_missing_sweep():
    doc = patch()
    drop(doc, "AnalysisSetup", "SolveSetups", "Setup1", "Sweeps", "Sweep1")
    issue = one(diagnose_project(doc), "MISSING_SWEEP")
    assert issue.severity == "warning" and issue.text_repairable and issue.data == {"setup": "Setup1", "frequency_ghz": 2.45}
    drop(doc, "AnalysisSetup", "SolveSetups", "Setup1")
    issue = one(diagnose_project(doc), "MISSING_SETUP")
    assert issue.severity == "error" and issue.text_repairable and not issue.requires_aedt_engine
    drop(doc, "AnalysisSetup")
    assert one(diagnose_project(doc), "MISSING_SETUP").text_repairable


def test_missing_setup_in_an_eigenmode_design_needs_the_engine():
    doc = patch()
    drop(doc, "AnalysisSetup")
    doc = AedtDocument.parse(doc.to_text().replace("SolutionType='HFSS Modal Network'", "SolutionType='Eigenmode'"))
    issue = one(diagnose_project(doc), "MISSING_SETUP")
    assert issue.requires_aedt_engine and not issue.text_repairable
    assert "MISSING_EXCITATION" not in diagnose_project(doc).codes()


@pytest.mark.parametrize("start, stop, reason", [
    ("3GHz", "2GHz", "reversed"), ("2GHz", "2GHz", "zero_or_negative"), ("0GHz", "3GHz", "zero_or_negative"),
    ("-1GHz", "3GHz", "zero_or_negative"), ("2", "3", "unparsable"), ("2GHz", "1e999GHz", "unparsable"),
])
def test_invalid_sweep_ranges(start, stop, reason):
    text = patch().to_text().replace("RangeStart='1.96GHz'", f"RangeStart='{start}'").replace(
        "RangeEnd='2.94GHz'", f"RangeEnd='{stop}'")
    issue = one(diagnose_project(AedtDocument.parse(text)), "INVALID_SWEEP_RANGE")
    assert issue.severity == "error" and issue.target == "Setup1:Sweep1" and issue.data["reason"] == reason


def test_invalid_sweep_sampling_and_setup_frequency():
    text = patch().to_text()
    report = diagnose_project(AedtDocument.parse(text.replace("RangeCount=201", "RangeCount=0")))
    assert one(report, "INVALID_SWEEP_RANGE").data["reason"] == "bad_sampling"
    report = diagnose_project(AedtDocument.parse(text.replace("Frequency='2.45GHz'", "Frequency='0GHz'")))
    issue = one(report, "INVALID_SETUP_FREQUENCY")
    assert issue.severity == "error" and not issue.text_repairable and not issue.requires_aedt_engine
    step = AedtDocument.load(real(UNIT_CELL))
    assert diagnose_project(AedtDocument.parse(step.to_text().replace("RangeStep='1GHz'", "RangeStep='0GHz'"))).codes() == [
        "INVALID_SWEEP_RANGE"]


def test_sweep_range_given_by_variables_is_not_guessed():
    text = patch().to_text().replace("RangeStart='1.96GHz'", "RangeStart='f_lo'")
    report = diagnose_project(AedtDocument.parse(text))
    assert report.ok and one(report, "SWEEP_RANGE_NOT_LITERAL").severity == "info"
    resolved = AedtDocument.parse(text.replace("RangeStart='f_lo'", "RangeStart='f0'"))
    assert "SWEEP_RANGE_NOT_LITERAL" not in diagnose_project(resolved).codes()


def test_variable_problems():
    doc = patch()
    doc.add_variable(None, "a", "1mm")
    doc.add_variable(None, "b", "1mm")
    doc.add_variable(None, "c", "1mm")
    doc.add_variable(None, "d", "1mm")
    text = doc.to_text()
    text = text.replace("'a', 'UD', '', '1mm'", "'a', 'UD', '', '40 mm'").replace(
        "'b', 'UD', '', '1mm'", "'b', 'UD', '', ''").replace(
        "'c', 'UD', '', '1mm'", "'c', 'UD', '', '(sub_h*2'").replace(
        "'d', 'UD', '', '1mm'", "'d', 'UD', '', 'ghost*2 + sin(pi/4)*sub_h + 3e-3mm + $proj'")
    report = diagnose_project(AedtDocument.parse(text))
    fmt = one(report, "VARIABLE_FORMAT")
    assert fmt.target == "a" and fmt.text_repairable and fmt.data == {"value": "40mm"} and fmt.severity == "warning"
    assert one(report, "VARIABLE_EMPTY").target == "b" and one(report, "VARIABLE_UNBALANCED").target == "c"
    undefined = one(report, "UNDEFINED_VARIABLE_REFERENCE")
    assert undefined.target == "d" and undefined.data["missing"] == ["$proj", "ghost"]
    assert diagnose_project(real(PATCH_LITERAL)).codes().count("UNDEFINED_VARIABLE_REFERENCE") == 0


def test_unknown_solution_type_and_duplicate_design():
    doc = patch()
    text = doc.to_text().replace("SolutionType='HFSS Modal Network'", "SolutionType='Mystery'")
    assert one(diagnose_project(AedtDocument.parse(text)), "UNKNOWN_SOLUTION_TYPE").severity == "warning"
    design = doc.design().to_text()
    doubled = doc.to_text().replace(design, design + design)
    assert one(diagnose_project(AedtDocument.parse(doubled)), "DUPLICATE_DESIGN").severity == "error"


def test_kernel_built_geometry_is_classified_engine_only():
    text = patch().to_text().replace("OperationType='Cylinder'", "OperationType='Box'")
    imported = AedtDocument.parse(text.replace("OperationType='Box'", "OperationType='Import'", 1))
    issue = one(diagnose_project(imported), "KERNEL_GEOMETRY")
    assert issue.severity == "info" and issue.requires_aedt_engine and not issue.text_repairable
    assert issue.data["objects"] == ["Substrate"]
    real_issue = one(diagnose_project(real(CANONICAL)), "KERNEL_GEOMETRY")
    assert real_issue.requires_aedt_engine and real_issue.data["objects"]


def test_encrypted_project_is_engine_only():
    doc = AedtDocument.parse(patch().to_text() + "$begin 'ProjectPreview'\n\tIsEncrypted=true\n$end 'ProjectPreview'\n")
    assert one(diagnose_project(doc), "ENCRYPTED_PROJECT").requires_aedt_engine


def test_report_serializes():
    doc = patch()
    drop(doc, "AnalysisSetup")
    payload = diagnose_project(doc).to_dict()
    assert payload["ok"] is False and payload["counts"] == {"error": 1, "warning": 0, "info": 1}
    assert payload["issues"][-1]["code"] == "MISSING_SETUP" and payload["summary"]["designs"] == ["PatchAntenna"]


# ----- STL facet budget

def ascii_stl(triangles):
    facet = "facet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\n"
    return "solid part\n" + facet * triangles + "endsolid part\n"


def binary_stl(triangles):
    return b"\0" * 80 + struct.pack("<I", triangles) + b"\0" * (50 * triangles)


def test_stl_budget_guard(tmp_path):
    budget = load_mesh_preflight().BREP_FACE_BUDGET
    assert budget == 20_000
    small = write(tmp_path, "small.stl", ascii_stl(12))
    edge = write(tmp_path, "edge.stl", binary_stl(budget))
    big = write(tmp_path, "big.stl", binary_stl(budget + 1))
    big_ascii = write(tmp_path, "big_ascii.stl", ascii_stl(budget + 1))
    junk = write(tmp_path, "junk.stl", "this is not an stl\n")
    empty = write(tmp_path, "none.stl", ascii_stl(0))
    start = time.perf_counter()
    report = diagnose_project(patch(), stl_paths=[small, edge, big, big_ascii, junk, empty, tmp_path / "gone.stl"])
    elapsed = time.perf_counter() - start
    by_target = {i.target: i for i in report.issues if i.code.startswith("STL_")}
    assert by_target[str(small)].code == "STL_WITHIN_BUDGET" and by_target[str(small)].data["triangles"] == 12
    assert by_target[str(edge)].code == "STL_WITHIN_BUDGET" and by_target[str(edge)].data["triangles"] == budget
    for path in (big, big_ascii):
        issue = by_target[str(path)]
        assert issue.code == "STL_BUDGET_EXCEEDED" and issue.severity == "error"
        assert not issue.text_repairable and not issue.requires_aedt_engine and "20000" in issue.message
    for path in (junk, empty, tmp_path / "gone.stl"):
        assert by_target[str(path)].code == "STL_INVALID" and by_target[str(path)].severity == "error"
    assert not report.ok and len(report.errors) == 5
    assert elapsed < 5.0


def test_oversized_binary_stl_is_refused_in_milliseconds(tmp_path):
    big = write(tmp_path, "huge.stl", binary_stl(400_000))            # 20 MB, refused from its header
    start = time.perf_counter()
    report = diagnose_project(patch(), stl_paths=[big])
    assert time.perf_counter() - start < 0.5
    assert one(report, "STL_BUDGET_EXCEEDED").data == {"budget": 20_000}


def test_stl_is_checked_even_when_the_project_is_unusable(tmp_path):
    report = diagnose_project(tmp_path / "absent.aedt", stl_paths=[write(tmp_path, "big.stl", binary_stl(20_001))])
    assert report.codes() == ["STL_BUDGET_EXCEEDED", "FILE_MISSING"]


# ----- repair

def broken():
    """Patch project with four text-repairable faults and two engine-only faults."""
    doc = patch()
    drop(doc, "/", "Definitions", "Materials", "FR4_epoxy")
    drop(doc, "AnalysisSetup", "SolveSetups", "Setup1")
    drop(doc, "BoundarySetup", "Boundaries", "Radiation")
    drop(doc, "BoundarySetup", "Boundaries", "Port1")
    return AedtDocument.parse(doc.to_text().replace("'sub_h', 'UD', '', '1.6mm'", "'sub_h', 'UD', '', ' 1.6 mm'"))


def test_plan_is_pure_and_separates_text_from_engine_work():
    doc = broken()
    before = doc.to_text()
    report = diagnose_project(doc)
    plan = plan_repairs(report, doc=doc)
    assert doc.to_text() == before
    assert [(a.kind, a.code) for a in plan.actions] == [
        ("add_material", "UNDEFINED_MATERIAL"), ("set_variable", "VARIABLE_FORMAT"),
        ("upsert_setup", "MISSING_SETUP"), ("upsert_sweep", "MISSING_SETUP")]
    assert {i.code for i in plan.requires_aedt_engine} == {"MISSING_EXCITATION", "MISSING_RADIATION_BOUNDARY"}
    assert plan.requires_input == []
    assert "design variable 'f0'" in plan.actions[2].description
    assert plan.to_dict()["actions"][0]["params"]["properties"]["permittivity"] == 4.4


def test_engine_only_issues_never_become_text_actions():
    cases = [broken(), AedtDocument.load(real(RFIC_SETTINGS)), AedtDocument.load(real(PATCH_LITERAL))]
    for doc in cases:
        report = diagnose_project(doc)
        plan = plan_repairs(report, doc=doc, default_freq_ghz=5.0)
        assert not {a.code for a in plan.actions} & ENGINE_ONLY
        for issue in report.issues:
            if issue.code in ENGINE_ONLY:
                assert issue.requires_aedt_engine and not issue.text_repairable
            assert not (issue.text_repairable and issue.requires_aedt_engine)


def test_apply_text_repairs_fixes_what_text_can_and_reports_the_rest():
    doc = broken()
    receipt = apply_text_repairs(doc)
    assert receipt.changed and receipt.failed == [] and receipt.evidence_level == "structural"
    assert [a["kind"] for a in receipt.applied] == ["add_material", "set_variable", "upsert_setup", "upsert_sweep"]
    assert (receipt.errors_before, receipt.errors_after) == (4, 2)
    assert {i["code"] for i in receipt.requires_aedt_engine} == {"MISSING_EXCITATION", "MISSING_RADIATION_BOUNDARY"}
    assert receipt.requires_input == []
    assert receipt.completed_at[10] == "T" and receipt.completed_at[-6] in "+-" and "." in receipt.completed_at
    after = diagnose_project(doc)
    assert set(after.codes("error")) == {"MISSING_EXCITATION", "MISSING_RADIATION_BOUNDARY"}
    assert {m["name"]: m for m in doc.materials()}["FR4_epoxy"]["dielectric_loss_tangent"] == "0.02"
    assert {v["name"]: v["value"] for v in doc.variables()}["sub_h"] == "1.6mm"
    (setup,) = doc.setups()
    assert (setup["name"], setup["frequency_ghz"], setup["max_passes"], setup["max_delta_s"]) == ("Setup1", 2.45, 10, 0.02)
    (sweep,) = setup["sweeps"]
    assert (sweep["type"], sweep["start_ghz"], sweep["stop_ghz"], sweep["count"]) == ("Interpolating", 1.225, 3.675, 201)
    assert AedtDocument.parse(doc.to_text()).to_text() == doc.to_text()
    assert receipt.to_dict()["changed"] is True


def test_repairs_are_deterministic_and_idempotent():
    first, second = broken(), broken()
    apply_text_repairs(first)
    apply_text_repairs(second)
    assert first.to_text() == second.to_text()
    text = first.to_text()
    again = apply_text_repairs(first)
    assert not again.changed and first.to_text() == text and again.errors_before == again.errors_after == 2


def test_missing_setup_without_a_known_frequency_needs_input():
    doc = patch()
    drop(doc, "AnalysisSetup", "SolveSetups", "Setup1")
    doc = AedtDocument.parse(doc.to_text().replace("\t\t\t\tVariableProp('f0', 'UD', '', '2.45GHz')\n", ""))
    before = doc.to_text()
    receipt = apply_text_repairs(doc)
    assert not receipt.changed and doc.to_text() == before
    assert [i["code"] for i in receipt.requires_input] == ["MISSING_SETUP"] and receipt.errors_after == 1
    receipt = apply_text_repairs(doc, default_freq_ghz=5.8)
    assert [a["kind"] for a in receipt.applied] == ["upsert_setup", "upsert_sweep"] and receipt.errors_after == 0
    assert "from caller" in receipt.applied[0]["description"]
    assert doc.setups()[0]["frequency_ghz"] == 5.8 and doc.setups()[0]["sweeps"][0]["stop_ghz"] == pytest.approx(8.7)


def test_missing_sweep_is_added_around_the_setup_frequency():
    doc = AedtDocument.load(real(UNIT_CELL))
    drop(doc, "AnalysisSetup", "SolveSetups", "Setup1", "Sweeps", "Sweep1")
    receipt = apply_text_repairs(doc)
    assert [a["code"] for a in receipt.applied] == ["MISSING_SWEEP"]
    sweep = doc.setups()[0]["sweeps"][0]
    assert (sweep["name"], sweep["start_ghz"], sweep["stop_ghz"], sweep["type"]) == ("Sweep1", 2.5, 7.5, "Interpolating")
    assert diagnose_project(doc).issues == []


def test_reversed_and_unusable_sweeps_are_repaired_and_keep_their_type():
    text = patch().to_text().replace("Type='Interpolating'", "Type='Discrete'")
    reversed_doc = AedtDocument.parse(text)
    sweep_block = reversed_doc.design().find("AnalysisSetup", "SolveSetups", "Setup1", "Sweeps", "Sweep1")
    sweep_block.set("RangeStart", "'2.94GHz'")
    sweep_block.set("RangeEnd", "'1.96GHz'")
    assert one(diagnose_project(reversed_doc), "INVALID_SWEEP_RANGE").data["reason"] == "reversed"
    receipt = apply_text_repairs(reversed_doc)
    sweep = reversed_doc.setups()[0]["sweeps"][0]
    assert (sweep["start_ghz"], sweep["stop_ghz"], sweep["type"]) == (1.96, 2.94, "Discrete")
    assert receipt.errors_after == 0 and "reorder" in receipt.applied[0]["description"]

    zero = AedtDocument.parse(text.replace("RangeEnd='2.94GHz'", "RangeEnd='1.96GHz'"))
    receipt = apply_text_repairs(zero)
    sweep = zero.setups()[0]["sweeps"][0]
    assert (sweep["start_ghz"], sweep["stop_ghz"], sweep["type"]) == (1.225, 3.675, "Discrete")
    assert receipt.errors_after == 0 and "default span" in receipt.applied[0]["description"]


def test_real_fixture_without_materials_or_setup_is_repaired_as_far_as_text_allows():
    doc = AedtDocument.load(real(PATCH_LITERAL))
    receipt = apply_text_repairs(doc, default_freq_ghz=2.4)
    assert [a["params"]["name"] for a in receipt.applied if a["kind"] == "add_material"] == [
        "FR4_epoxy", "copper", "pec", "vacuum"]
    # The design declares no solution type, so creating a setup is left to the engine.
    assert receipt.failed == [] and len(receipt.applied) == 4
    assert [i["code"] for i in receipt.requires_aedt_engine if i["severity"] == "error"] == ["MISSING_SETUP"]
    assert diagnose_project(doc).codes("error") == ["MISSING_SETUP"]
    assert AedtDocument.parse(doc.to_text()).to_text() == doc.to_text()


def test_apply_requires_a_document():
    with pytest.raises(TypeError):
        apply_text_repairs("project.aedt")


def test_block_build_matches_parsed_form():
    block = Block.build("A", ["x=1", ("B", ["y='z'"])], indent="\t", eol="\r\n")
    assert block.to_text() == "\t$begin 'A'\r\n\t\tx=1\r\n\t\t$begin 'B'\r\n\t\t\ty='z'\r\n\t\t$end 'B'\r\n\t$end 'A'\r\n"
