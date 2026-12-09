"""test_paper_extractor_metadata.py — tests for cross-physics metadata in paper extractor examples."""
import sys
import os
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from paper_extractor import (
    EXAMPLE_RFLENS_OUTPUT,
    EXAMPLE_MILLIMIRROR_OUTPUT,
    EXAMPLE_FOUNDATION_OUTPUT,
    EXAMPLE_OPTICS_OUTPUT,
    EXAMPLE_ACOUSTICS_OUTPUT,
    _attach_extraction_provenance,
    _portable_paper_source,
    extract_to_skill_json,
)
from canonical_validator import validate_canonical


def test_rflens_output_validates():
    errors = validate_canonical(EXAMPLE_RFLENS_OUTPUT)
    assert errors == [], f"RFlens example failed: {errors}"


def test_rflens_has_cross_physics_blocks():
    assert "application_context" in EXAMPLE_RFLENS_OUTPUT, "Missing application_context"
    assert "modality" in EXAMPLE_RFLENS_OUTPUT, "Missing modality"
    assert "fabrication" in EXAMPLE_RFLENS_OUTPUT, "Missing fabrication"
    assert "measurement" in EXAMPLE_RFLENS_OUTPUT, "Missing measurement"
    assert "deployment" in EXAMPLE_RFLENS_OUTPUT, "Missing deployment"


def test_millimirror_output_validates():
    errors = validate_canonical(EXAMPLE_MILLIMIRROR_OUTPUT)
    assert errors == [], f"MilliMirror example failed: {errors}"


def test_foundation_output_validates():
    errors = validate_canonical(EXAMPLE_FOUNDATION_OUTPUT)
    assert errors == [], f"Foundation model example failed: {errors}"


def test_foundation_has_model_stack():
    assert "model_stack" in EXAMPLE_FOUNDATION_OUTPUT, "Missing model_stack in foundation example"
    ms = EXAMPLE_FOUNDATION_OUTPUT["model_stack"]
    assert "family" in ms or "deployment_target" in ms, "model_stack missing family/deployment_target"


def test_optics_output_validates():
    errors = validate_canonical(EXAMPLE_OPTICS_OUTPUT)
    assert errors == [], f"Optics example failed: {errors}"


def test_acoustics_output_validates():
    errors = validate_canonical(EXAMPLE_ACOUSTICS_OUTPUT)
    assert errors == [], f"Acoustics example failed: {errors}"


def test_all_examples_have_required_fields():
    examples = [
        ("millimirror", EXAMPLE_MILLIMIRROR_OUTPUT),
        ("rflens", EXAMPLE_RFLENS_OUTPUT),
        ("foundation", EXAMPLE_FOUNDATION_OUTPUT),
        ("optics", EXAMPLE_OPTICS_OUTPUT),
        ("acoustics", EXAMPLE_ACOUSTICS_OUTPUT),
    ]
    for name, ex in examples:
        assert ex.get("schema_version") == "1.0.0", f"{name}: missing/invalid schema_version"
        assert "physics_domain" in ex, f"{name}: missing physics_domain"
        assert "unit_cell" in ex, f"{name}: missing unit_cell"
        assert "layers" in ex, f"{name}: missing layers"
        assert "frequency" in ex, f"{name}: missing frequency"
        assert "outputs" in ex, f"{name}: missing outputs"


def test_provenance_uses_runtime_model_value():
    enriched = _attach_extraction_provenance({}, extraction_model="qwen3:8b")
    assert enriched["provenance"]["extraction_model"] == "qwen3:8b"


def test_portable_paper_source_prefers_relative_archive_path():
    source = _portable_paper_source("mobilePapers/MobiCom/2025/rfmagus.pdf")
    assert source == "mobilePapers/MobiCom/2025/rfmagus.pdf"


def test_extract_to_skill_json_wraps_metadata_without_llm():
    import paper_extractor as pe

    original = pe.extract_and_validate
    try:
        pe.extract_and_validate = lambda _text: (
            {
                "physics_domain": "rf",
                "pattern": "patch",
                "frequency": {"center_ghz": 60.0},
                "application_context": {"task_type": "health_sensing"},
                "modality": {"primary": "mmwave"},
                "fabrication": {"fabricated": True},
                "measurement": {"measured": True},
                "provenance": {"title": "Wearable RF Twin"},
            },
            [],
        )
        wrapped = extract_to_skill_json("dummy text", is_text=True)
    finally:
        pe.extract_and_validate = original

    assert wrapped["name"] == "Wearable RF Twin"
    assert wrapped["description"] == "RF | patch | health_sensing | 60.0 GHz"
    assert wrapped["tags"] == ["rf", "patch", "mmwave", "health_sensing", "fabricated", "measured"]


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {fn.__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
