import math
import pytest
from metaclaw_core.canonical_yaml import canonical_data_yaml, canonical_data_sha256


def test_integral_float_matches_integer_but_signed_zero_stays_distinct():
    assert canonical_data_yaml(3.0, "fixture") == canonical_data_yaml(3, "fixture")
    assert canonical_data_yaml(2**60, "fixture") == canonical_data_yaml(float(2**60), "fixture")
    assert canonical_data_sha256(-0.0, "fixture") != canonical_data_sha256(0, "fixture")
    assert canonical_data_sha256(3, "fixture") != canonical_data_sha256("3", "fixture")


@pytest.mark.parametrize("value", [math.nan, math.inf, 2**53 + 1, 10**400, "\ud800", {1: "non-string"}, {"__proto__": 3}])
def test_rejects_unsafe_or_nonrepresentable_input(value):
    with pytest.raises(ValueError):
        canonical_data_yaml(value, "fixture")


def test_mapping_order_domain_and_container_limits():
    assert canonical_data_yaml({"😀": 3, "\ue000": 2}, "fixture") == canonical_data_yaml({"\ue000": 2, "😀": 3}, "fixture")
    assert canonical_data_sha256({}, "fixture") != canonical_data_sha256({}, "other")
    with pytest.raises(ValueError):
        canonical_data_yaml([None] * 16384, "fixture")
    cyclic = []
    cyclic.append(cyclic)
    with pytest.raises(ValueError):
        canonical_data_yaml(cyclic, "fixture")
