"""Smoke tests for the expanded scene preset catalog."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from scene_agent import describe_to_scene_ir, detect_preset


def test_detect_preset_keyword_expansions():
    assert detect_preset("wearable glucose monitoring scene") == "health_sensing"
    assert detect_preset("nlos around corner imaging setup") == "nlos_imaging"
    assert detect_preset("indoor localization with anchors") == "indoor_positioning"
    assert detect_preset("outdoor rural sensing deployment") == "outdoor_rural"
    assert detect_preset("dual ris relay office scene") == "ris_relay"


def test_describe_to_scene_ir_uses_new_presets_without_llm():
    ops, errors = describe_to_scene_ir("wearable glucose monitoring scene at 77 GHz")
    assert errors == []
    assert any(op.get("op") == "ris" for op in ops)
    freq_ops = [op for op in ops if op.get("op") == "frequency"]
    assert freq_ops and freq_ops[0].get("center_ghz") == 77.0


if __name__ == "__main__":
    tests = [value for key, value in sorted(globals().items()) if key.startswith("test_")]
    passed = failed = 0
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
            passed += 1
        except Exception as exc:
            print(f"  FAIL  {test.__name__}: {exc}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
