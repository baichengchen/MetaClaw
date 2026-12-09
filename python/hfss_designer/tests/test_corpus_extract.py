from __future__ import annotations

import json
from pathlib import Path

import pytest

from hfss_designer.corpus_extract import ExtractionRefused, Inventory, extract_cards


def project(*, name="Patch", parameter="10.8mm", material="copper", extra="", second="") -> bytes:
    return f"""$begin 'AnsoftProject'
 VariableProp('$board_w', 'UD', '', '20mm')
 $begin 'Definitions'
  $begin 'Materials'
   $begin 'copper'
    conductivity='58000000'
   $end 'copper'
   $begin 'Ceramic'
    permittivity='9.5'
    dielectric_loss_tangent='0.001'
    $begin 'permeability'
     property_type='AnisoProperty'
     component1='1'
     component2='2'
     component3='3'
    $end 'permeability'
   $end 'Ceramic'
  $end 'Materials'
 $end 'Definitions'
 $begin 'HFSSModel'
  Name='{name}'
  SolutionType='DrivenModal'
  $begin 'ModelSetup'
   $begin 'Properties'
    VariableProp('feed_pos', 'UD', '', '{parameter}')
    VariableProp('width', 'UD', '', '$board_w/2')
   $end 'Properties'
   $begin 'GeometryCore'
    Units='mm'
    $begin 'GeometryOperations'
     $begin 'CoordinateSystems'
      $begin 'RelativeCS'
       Name='FeedCS'
       ReferenceCoordSystemID=1
       OriginX='feed_pos'
      $end 'RelativeCS'
     $end 'CoordinateSystems'
     $begin 'ToplevelParts'
      $begin 'GeometryPart'
       $begin 'Attributes'
        Name='feed'
        MaterialValue='"{material}"'
        PartCoordinateSystem=1
        SolveInside=false
       $end 'Attributes'
       $begin 'Operations'
        $begin 'Operation'
         OperationType='Cylinder'
         ID=11
         ReferenceCoordSystemID=1
         $begin 'CylinderParameters'
          XCenter='feed_pos'
          Radius='1mm'
          Height='width'
         $end 'CylinderParameters'
        $end 'Operation'
        $begin 'Operation'
         OperationType='Subtract'
         BlankOperation=11
         ToolOperations(12)
        $end 'Operation'
       $end 'Operations'
      $end 'GeometryPart'
     $end 'ToplevelParts'
    $end 'GeometryOperations'
   $end 'GeometryCore'
  $end 'ModelSetup'
  $begin 'AnalysisSetup'
   $begin 'SolveSetups'
    $begin 'Setup1'
     SetupType='HfssDriven'
     Frequency='2.4GHz'
     $begin 'Sweeps'
      $begin 'WiFi'
       RangeStart='2.4GHz'
       RangeEnd='2.5GHz'
      $end 'WiFi'
     $end 'Sweeps'
    $end 'Setup1'
   $end 'SolveSetups'
  $end 'AnalysisSetup'
  $begin 'BoundarySetup'
   $begin 'Boundaries'
    $begin 'P1'
     BoundType='Wave Port'
     Faces(17)
     Impedance='50ohm'
    $end 'P1'
   $end 'Boundaries'
  $end 'BoundarySetup'
  {extra}
 $end 'HFSSModel'
 {second}
$end 'AnsoftProject'
""".encode()


def test_exact_scopes_literal_expressions_materials_and_construction_history():
    payload = project()
    card, = extract_cards(payload)
    assert card["design_name"] == "Patch"
    assert [(x["name"], x["scope"]) for x in card["parameters"]] == [
        ("$board_w", "project"), ("feed_pos", "design"), ("width", "design")]
    assert card["parameters"][1]["literal"] == {"value": 10.8, "unit": "mm"}
    assert card["parameters"][2]["expression"] == "$board_w/2"
    assert card["parameters"][2]["literal"] is None
    copper, ceramic = card["materials"]
    assert copper["properties"] == [{"name": "conductivity", "expression": "58000000"}]
    assert all(p["name"] != "permittivity" for p in copper["properties"])
    assert ceramic["laws"][0]["kind"] == "permeability"
    assert ceramic["laws"][0]["declarations"][0]["expression"] == "AnisoProperty"
    feed, = card["geometry"]
    assert feed["material_expression"] == '"copper"'
    assert feed["final_body_verified"] is False
    assert [o["operation_type"] for o in feed["operations"]] == ["Cylinder", "Subtract"]
    assert feed["operations"][0]["parameters"][0]["expression"] == "feed_pos"
    assert feed["operations"][1]["references"][-1] == {"name": "ToolOperations", "expression": "12"}
    span = feed["provenance"]
    assert payload[span["byte_start"]:span["byte_end"]].lstrip().startswith(b"$begin 'GeometryPart'")
    assert payload.splitlines()[span["line_start"] - 1].strip() == b"$begin 'GeometryPart'"
    assert card["setups"][0]["solved_verified"] is False
    assert card["boundaries"][0]["boundary_type"] == "Wave Port"
    assert card["coverage"]["expressions_evaluated"] is False


@pytest.mark.parametrize("inserted", [
    b"$begin 'z'\r" * 65 + b"$end 'z'\r" * 65 + b"\n",
    b"\r" * 2000 + b"\n",
    b"$begin 'z'\r\r\n$end 'z'\n",
    b"$begin_cdata$\nignored\rhidden\n$end_cdata$\n",
])
def test_prescan_refuses_carriage_returns_that_create_unchecked_shared_scanner_lines(inserted):
    payload = project().replace(b"$begin 'HFSSModel'\n", b"$begin 'HFSSModel'\n" + inserted)
    with pytest.raises(ExtractionRefused, match="carriage returns"):
        extract_cards(payload)


def test_normal_crlf_preserves_facts_and_exact_original_source_spans():
    original = project()
    windows = original.replace(b"\n", b"\r\n")
    plain_card, = extract_cards(original)
    windows_card, = extract_cards(windows)

    def without_provenance(value):
        if isinstance(value, dict):
            return {k: without_provenance(v) for k, v in value.items() if k != "provenance"}
        if isinstance(value, list):
            return [without_provenance(v) for v in value]
        return value

    assert without_provenance(plain_card) == without_provenance(windows_card)
    for group in ("parameters", "geometry", "materials", "setups", "boundaries"):
        for item in windows_card[group]:
            span = item["provenance"]
            exact = windows[span["byte_start"]:span["byte_end"]]
            assert exact.lstrip().startswith(b"$begin ")
            assert span["line_start"] == windows[:span["byte_start"]].count(b"\n") + 1


@pytest.mark.parametrize("separator", ["\u0085", "\u2028", "\u2029"])
def test_unicode_separators_never_create_phantom_direct_declarations(separator):
    serialized = "58000000" + separator + "permittivity=''999''"
    payload = project().replace(b"conductivity='58000000'",
                                ("conductivity='" + serialized + "'").encode())
    inventory = Inventory(payload)
    copper = next(node for node in inventory.nodes if node.name == "copper")
    lines = inventory.direct_lines(copper)
    assert len([line for line in lines if "conductivity=" in line]) == 1
    assert not any(line.lstrip().startswith("permittivity=") for line in lines)
    if separator == "\u0085":
        # NEL now reaches the existing fact control-character refusal instead
        # of disappearing as an invented serialized line boundary.
        with pytest.raises(ExtractionRefused, match="control characters"):
            extract_cards(payload)
    else:
        card, = extract_cards(payload)
        material = next(item for item in card["materials"] if item["name"] == "copper")
        assert material["properties"] == [{
            "name": "conductivity", "expression": serialized.replace("''", "'"),
        }]
        span = material["provenance"]
        assert ("conductivity='" + serialized + "'").encode() in payload[span["byte_start"]:span["byte_end"]]


def test_complete_utf8_tree_excludes_opaque_binary_attachment_without_parsing_it():
    prefix = project()
    suffix = (b"$begin 'AllReferencedFilesForProject'\n\x00\xff\x17opaque"
              + b"x" * 70_000 + b"\n$begin 'HFSSModel'\nName='Forged'\n"
              + b"$end 'wrong'\n")
    baseline, = extract_cards(prefix)
    card, = extract_cards(prefix + suffix)
    assert card["coverage"]["source_attachment_bytes_excluded"] == len(suffix)
    assert any("attachment bytes were excluded" in x for x in card["coverage"]["warnings"])
    assert {k: v for k, v in card.items() if k != "coverage"} == {
        k: v for k, v in baseline.items() if k != "coverage"}
    assert card["provenance"]["byte_end"] <= len(prefix)
    assert b"Forged" not in json.dumps(card).encode()


@pytest.mark.parametrize("payload", [
    project().replace(b"Name='Patch'", b"Name='\xff'"),
    project().replace(b"Name='Patch'", b"Name='\x00'"),
    b"\xff\n" + project(),
    project().replace(b"$end 'AnsoftProject'", b"$end 'wrong'\n\xff"),
    project().replace(b"$end 'AnsoftProject'", b"\xff"),
    project(extra="$begin_cdata$\n$end 'AnsoftProject'\n$end_cdata$").replace(
        b"$end 'HFSSModel'", b"\xff\n$end 'HFSSModel'"),
])
def test_binary_never_uses_unproven_or_cdata_project_end_as_attachment_boundary(payload):
    with pytest.raises(ExtractionRefused):
        extract_cards(payload)


def test_variable_metadata_retains_fourth_argument_and_uninterpreted_scalar_calls():
    suffix = "oa(i=false, Min='feed_pos - 2mm', Max='a,b)''quoted', Level='1'), sa(i=false, int=false, Min=''), ta(i=true, Step='0.01mm')"
    raw = project().replace(b"'10.8mm')", ("'10.8mm', " + suffix + ")").encode())
    card, = extract_cards(raw)
    variable, = [p for p in card["parameters"] if p["name"] == "feed_pos"]
    assert variable["expression"] == "10.8mm"
    assert variable["literal"] == {"value": 10.8, "unit": "mm"}
    assert variable["metadata_expression"] == suffix
    assert variable["metadata_interpreted"] is False
    span = variable["provenance"]
    assert suffix.encode() in raw[span["byte_start"]:span["byte_end"]]


@pytest.mark.parametrize("suffix", [
    "oa(i=run())", "unknown(i=false)", "oa(i=false), oa(i=true)",
    "oa(i=false, I=true)", "oa(i=false) trailing", "oa(i=false),",
    "oa(i='unterminated)", "oa(i=false", "oa(i=false))",
    "oa(i=false, inner=sa(i=true))", "oa(i=false\x00)", "oa(i=1+2)",
    "oa(i=false), sa(i=false), ta(i=false), extra(i=false)",
])
def test_variable_metadata_refuses_ambiguous_nested_control_or_trailing_syntax(suffix):
    raw = project().replace(b"'10.8mm')", ("'10.8mm', " + suffix + ")").encode())
    with pytest.raises(ExtractionRefused):
        extract_cards(raw)


def test_variable_metadata_and_opaque_attachment_keep_source_and_fact_bounds():
    from hfss_designer.corpus_extract import MAX_SOURCE_BYTES
    with pytest.raises(ExtractionRefused):
        extract_cards(project() + b"\x00" * MAX_SOURCE_BYTES)
    with pytest.raises(ExtractionRefused):
        extract_cards(project().replace(b"'10.8mm')", ("'10.8mm', oa(i='" + "x" * 4096 + "'))").encode()))
    with pytest.raises(ExtractionRefused):
        extract_cards(project().replace(b"'10.8mm')", b"'10.8mm', oa(" + b", ".join(
            f"v{i}=false".encode() for i in range(65)) + b"))"))


def test_multiple_designs_do_not_leak_nested_names_or_variables():
    extra = """$begin 'GeometryPart'
 Name='NotDesign'
 $end 'GeometryPart'"""
    second = """$begin 'HFSSModel'
 Name='Horn'
 SolutionType='DrivenTerminal'
 $begin 'ModelSetup'
  $begin 'Properties'
   VariableProp('horn_width', 'UD', '', '44mm')
  $end 'Properties'
 $end 'ModelSetup'
$end 'HFSSModel'"""
    cards = extract_cards(project(extra=extra, second=second))
    assert [c["design_name"] for c in cards] == ["Patch", "Horn"]
    assert [p["name"] for p in cards[1]["parameters"]] == ["$board_w", "horn_width"]
    assert cards[1]["geometry"] == []
    assert "GeometryPart" in cards[0]["coverage"]["unparsed_blocks"]


def test_prompt_injection_expression_is_plain_text_not_executed():
    payload = project(parameter="__import__(\"os\").system(\"echo forbidden\")")
    card, = extract_cards(payload)
    value = card["parameters"][1]
    assert value["literal"] is None
    assert "__import__" in value["expression"]
    assert "untrusted reference data" in " ".join(card["coverage"]["warnings"])


def test_source_annotations_keep_material_history_flags_and_face_limits_explicit():
    payload = project().replace(b"SolveInside=false", b"SolveInside=false\n Flags='NonModel#'")
    card, = extract_cards(payload)
    part, = card["geometry"]
    assert card["scanner_revision"] == "hfss-static-8"
    assert part["material_source"] == "project_definition"
    assert part["flags"] == "NonModel#" and part["non_model"] is True
    assert part["history_dependent"] and part["declared_operation_count"] == 2
    assert card["boundaries"][0]["location_resolution"] == "face_or_edge_ids_unresolved"
    assert card["setups"][0]["frequency_semantics"] == "adaptive_setup_declaration_not_operating_band"
    assert card["setups"][0]["sweep_semantics"] == "raw_sweep_declarations_not_verified_band"
    unknown, = extract_cards(project(material="library_only"))
    assert unknown["geometry"][0]["material_source"] == "referenced_definition_unavailable"
    assert unknown["geometry"][0]["non_model"] is None
    expression, = extract_cards(project().replace(b"""MaterialValue='"copper"'""", b"MaterialValue='$metal'"))
    assert expression["geometry"][0]["material_source"] == "expression_unresolved"
    eigen, = extract_cards(project().replace(b"DrivenModal", b"Eigenmode"))
    assert eigen["setups"][0]["frequency_semantics"] == "eigenmode_frequency_declarations_not_operating_band"


@pytest.mark.parametrize("declaration", [None, "", '""'])
def test_empty_bulk_and_surface_materials_are_unassigned(declaration):
    payload = project()
    original = b"""MaterialValue='"copper"'"""
    replacement = (b"" if declaration is None else
                   f"MaterialValue='{declaration}'\n SurfaceMaterialValue='{declaration}'".encode())
    payload = payload.replace(original, replacement)
    card, = extract_cards(payload)
    part, = card["geometry"]
    assert part["material_expression"] == declaration
    assert part["surface_material_expression"] == declaration
    assert part["material_source"] == part["surface_material_source"] == "unassigned"


@pytest.mark.parametrize(("declaration", "classification"), [
    ('"copper"', "project_definition"),
    ('"external_surface"', "referenced_definition_unavailable"),
    ("$surface_material", "expression_unresolved"),
])
def test_surface_material_classification_preserves_expression(declaration, classification):
    payload = project().replace(b"SolveInside=false", f"SurfaceMaterialValue='{declaration}'\n SolveInside=false".encode())
    part = extract_cards(payload)[0]["geometry"][0]
    assert part["surface_material_expression"] == declaration
    assert part["surface_material_source"] == classification


@pytest.mark.parametrize(("field", "contents", "resolution"), [
    ("Objects", "1: 'patch'", "declared_objects_unverified"),
    ("ObjectList", "2: 'inner', 'shoulder'", "declared_objects_unverified"),
    ("Faces", "1: 17", "face_or_edge_ids_unresolved"),
    ("Edges", "2: 4, 9", "face_or_edge_ids_unresolved"),
])
def test_boundary_bracket_declarations_remain_raw_unverified_facts(field, contents, resolution):
    raw = f"{field}[{contents}]".encode()
    payload = project().replace(b"Faces(17)", raw)
    boundary = extract_cards(payload)[0]["boundaries"][0]
    assert boundary["location_resolution"] == resolution
    assert {"name": field, "expression": contents, "syntax": "raw_bracket_declaration"} in boundary["properties"]
    assert boundary["assignments_native_verified"] is False
    span = boundary["provenance"]
    assert raw in payload[span["byte_start"]:span["byte_end"]]


def test_cdata_cannot_forge_fields_or_design():
    extra = """$begin_cdata$
 Name='Second fake name'
 $begin 'HFSSModel'
 Name='Fake'
 $end 'HFSSModel'
 $end_cdata$"""
    cards = extract_cards(project(extra=extra))
    assert len(cards) == 1
    assert cards[0]["design_name"] == "Patch"


@pytest.mark.parametrize("payload", [
    b"", b"\x00binary", b"\xff",
    b"$begin 'AnsoftProject'\n$begin 'HFSSModel'\n$end 'AnsoftProject'\n",
    b"$begin 'AnsoftProject'\n$begin 'NexximCircuit'\n$end 'NexximCircuit'\n$end 'AnsoftProject'",
    b"$begin 'AnsoftProject'\n$begin 'Desktop'\n$begin 'HFSSModel'\nName='Fake'\nSolutionType='DrivenModal'\n$end 'HFSSModel'\n$end 'Desktop'\n$end 'AnsoftProject'",
])
def test_malformed_binary_and_non_hfss_are_refused(payload):
    with pytest.raises(ExtractionRefused):
        extract_cards(payload)


def test_depth_is_bounded_before_shared_scanner():
    payload = b"$begin 'AnsoftProject'\n" + b"$begin 'x'\n" * 65
    with pytest.raises(ExtractionRefused, match="structure bound"):
        extract_cards(payload)


def test_line_count_and_line_length_bounded():
    with pytest.raises(ExtractionRefused, match="line bound"):
        extract_cards(b"\n" * 200_001)
    with pytest.raises(ExtractionRefused, match="line length"):
        extract_cards(b"a" * 65_537)


def test_casefold_design_and_material_collisions_refuse():
    second = """$begin 'HFSSModel'
 Name='patch'
 SolutionType='DrivenModal'
$end 'HFSSModel'"""
    with pytest.raises(ExtractionRefused, match="collide"):
        extract_cards(project(second=second))
    payload = project().replace(b"$begin 'Ceramic'", b"$begin 'Copper'").replace(b"$end 'Ceramic'", b"$end 'Copper'")
    with pytest.raises(ExtractionRefused, match="collide"):
        extract_cards(payload)


def test_unknown_material_does_not_get_library_defaults():
    card, = extract_cards(project(material="unknown_substrate"))
    assert card["geometry"][0]["material_expression"] == '"unknown_substrate"'
    assert "unknown_substrate" not in [m["name"] for m in card["materials"]]
    assert "Absent material properties remain unknown" in " ".join(card["coverage"]["warnings"])


def test_trailing_attachment_cannot_supply_design_facts():
    payload = project() + b"""$begin 'AllReferencedFilesForProject'
$begin 'HFSSModel'
Name='Fake'
SolutionType='DrivenModal'
$end 'HFSSModel'
$end 'AllReferencedFilesForProject'
"""
    cards = extract_cards(payload)
    assert len(cards) == 1
    assert cards[0]["coverage"]["source_attachment_bytes_excluded"] > 0


def test_real_official_project_families_read_only():
    root = Path("C:/Program Files/AnsysEM/v242/Win64/Examples/HFSS/Antennas")
    if not root.is_dir():
        pytest.skip("Official AEDT examples are not installed on this host")
    for filename, count, expected in [
        ("tune_coax_fed_patch.aedt", 1, "inner"),
        ("DielectricResonator_Antenna.aedt", 1, "DielectricResonator"),
        ("5G_SIW_Aperture_Antenna.aedt", 3, None),
    ]:
        path = root / filename
        before = path.read_bytes()
        cards = extract_cards(before)
        assert len(cards) == count
        if expected:
            assert expected in {part["name"] for c in cards for part in c["geometry"]}
        assert all(c["materials"] and c["geometry"] and not c["coverage"]["native_verified"] for c in cards)
        for card in cards:
            operations_path = "ModelSetup/GeometryCore/GeometryOperations"
            traversed = {
                "ModelSetup", operations_path, "AnalysisSetup", "AnalysisSetup/SolveSetups",
                "BoundarySetup", "BoundarySetup/Boundaries",
                *(f"{operations_path}/{name}" for name in (
                    "ToplevelParts", "OperandParts", "CoordinateSystems", "OperandCSs")),
                *(f"{operations_path}/{group}/GeometryPart{suffix}" for group in (
                    "ToplevelParts", "OperandParts") for suffix in ("", "/Operations")),
                *(f"AnalysisSetup/SolveSetups/{setup['name']}/Sweeps" for setup in card["setups"]),
            }
            assert not traversed.intersection(card["coverage"]["unparsed_blocks"])
            # An identically named Operations block in unsupported user-defined
            # geometry must remain unparsed rather than being admitted by name.
            if "3Dcomp" in card["design_name"]:
                assert any(path.endswith("UserDefinedModel/Operations")
                           for path in card["coverage"]["unparsed_blocks"])
            coverage = card["coverage"]
            assert coverage["unparsed_declaration_count"] >= len(coverage["unparsed_declarations"])
            for declaration in coverage["unparsed_declarations"]:
                origin = declaration["provenance"]
                assert card["provenance"]["byte_start"] <= origin["byte_start"] < origin["byte_end"]
                block_bytes = before[origin["byte_start"]:origin["byte_end"]]
                if declaration["syntax"] != "unrecognized":
                    assert declaration["name"].encode() in block_bytes
            span = card["provenance"]
            design_bytes = before[span["byte_start"]:span["byte_end"]]
            assert f"Name='{card['design_name']}'".encode() in design_bytes
            for part in card["geometry"]:
                origin = part["provenance"]
                assert span["byte_start"] < origin["byte_start"] < origin["byte_end"] < span["byte_end"]
                part_bytes = before[origin["byte_start"]:origin["byte_end"]]
                assert f"Name='{part['name']}'".encode() in part_bytes
                if part["material_expression"] is not None:
                    assert f"MaterialValue='{part['material_expression']}'".encode() in part_bytes
        assert path.read_bytes() == before
        assert len(json.dumps(cards).encode()) < 4 * 1024 * 1024


def test_supported_containers_are_accounted_without_suppressing_unknown_declarations():
    payload = project().replace(
        b"$begin 'GeometryOperations'",
        b"$begin 'GeometryOperations'\n FutureContainerOption='preserve_me'\n"
        b"$begin 'UnsupportedGroup'\n Unknown='still_unknown'\n$end 'UnsupportedGroup'",
    ).replace(b"Name='feed'", b"Name='feed'\n FutureAttribute='not_a_known_material'")
    card, = extract_cards(payload)
    coverage = card["coverage"]
    assert coverage["unparsed_blocks"] == ["ModelSetup/GeometryCore/GeometryOperations/UnsupportedGroup"]
    assert coverage["unparsed_block_count"] == 1
    assert coverage["unparsed_declaration_count"] == 2
    assert [item["name"] for item in coverage["unparsed_declarations"]] == [
        "FutureContainerOption", "FutureAttribute",
    ]
    assert coverage["unparsed_declarations_omitted"] == 0
    for item in coverage["unparsed_declarations"]:
        span = item["provenance"]
        assert item["name"].encode() in payload[span["byte_start"]:span["byte_end"]]


def test_supported_empty_containers_do_not_hide_unknown_children_or_claim_full_interpretation():
    clean, = extract_cards(project())
    assert clean["coverage"]["unparsed_blocks"] == []
    assert clean["coverage"]["unparsed_declaration_count"] == 0
    extra = "\n".join(f" Future{i}='uninterpreted'" for i in range(7))
    payload = project().replace(b"$begin 'Operations'", ("$begin 'Operations'\n" + extra).encode())
    card, = extract_cards(payload)
    coverage = card["coverage"]
    assert coverage["unparsed_blocks"] == []
    assert coverage["unparsed_declaration_count"] == 7
    assert len(coverage["unparsed_declarations"]) == 4
    assert coverage["unparsed_declarations_omitted"] == 3
    assert coverage["native_verified"] is False
    assert "uninterpreted direct declarations" in " ".join(coverage["warnings"])
