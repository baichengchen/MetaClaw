"""Touchstone fixtures and impedance changes checked against direct physics."""
import numpy as np
import pytest

from metaclaw_board import nport


def test_renormalize_open_short_and_mismatched_ideal_through():
    f = np.array([1e8, 1e9])
    through = np.repeat(np.array([[[0, 1], [1, 0]]], complex), len(f), axis=0)
    result = nport.renormalize(through, 50, [25, 100])
    expected = np.array([[.6, .8], [.8, -.6]])
    np.testing.assert_allclose(result, np.repeat(expected[None], 2, axis=0), atol=2e-16)
    np.testing.assert_allclose(nport.renormalize(result, [25, 100], 50), through, atol=2e-16)
    for gamma in [-1, 1]:
        np.testing.assert_allclose(nport.renormalize(np.array([[gamma]], complex), 50, 75), gamma)


def test_one_port_impedance_independent_reference_formula():
    z = np.array([17 + 31j, 100 - 10j])
    source = ((z - 50) / (z + 50))[:, None, None]
    expected = ((z - 80) / (z + 80))[:, None, None]
    np.testing.assert_allclose(nport.renormalize(source, 50, 80), expected, atol=2e-16)


@pytest.mark.parametrize("reference", [0, -1, float("inf"), 50j, [50, 75]])
def test_invalid_one_port_references_refused(reference):
    with pytest.raises(ValueError):
        nport.renormalize(np.zeros((1, 1)), 50, reference)


def test_touchstone2_asymmetric_nport_precise_roundtrip(tmp_path):
    f = np.array([123456789.12345678, 987654321.9876543])
    for n in [1, 2, 3, 9]:
        s = np.arange(len(f) * n * n).reshape(len(f), n, n) / 101 + 1j / 7
        z = np.arange(n) + 50
        path = nport.write_touchstone(tmp_path / "network", f, s, z)
        read_f, read_s, read_z = nport.read_touchstone(path)
        np.testing.assert_array_equal(read_f, f)
        np.testing.assert_array_equal(read_s, s)
        np.testing.assert_array_equal(np.broadcast_to(read_z, (n,)), z)
        assert "[Version] 2.0" in path.read_text()


def test_independent_two_port_order_fixtures_and_v1_import(tmp_path):
    for version in [1, 2]:
        for order in ["21_12", "12_21"] if version == 2 else ["21_12"]:
            path = tmp_path / "data.s2p"
            header = "# GHz S RI R 75\n"
            if version == 2:
                header = ("[Version] 2.0\n" + header + "[Number of Ports] 2\n[Number of Frequencies] 1\n"
                          f"[Two-Port Data Order] {order}\n[Network Data]\n")
            # S11=1+2j, S12=3+4j, S21=5+6j, S22=7+8j, deliberately asymmetric.
            values = "1 2 5 6 3 4 7 8" if order == "21_12" else "1 2 3 4 5 6 7 8"
            path.write_text(header + "2 " + values + "\n" + ("[End]\n" if version == 2 else ""))
            f, s, z = nport.read_touchstone(path)
            np.testing.assert_array_equal(s[0], [[1+2j, 3+4j], [5+6j, 7+8j]])
            assert f[0] == 2e9 and z == 75


def test_triangle_reference_continuation_and_noise_not_s(tmp_path):
    path = tmp_path / "data.ts"
    path.write_text("[Version] 2.0\n# MHz S RI R 50\n[Number of Ports] 3\n"
                    "[Number of Frequencies] 1\n[Reference] 40\n50 60\n[Matrix Format] Lower\n"
                    "[Network Data]\n100 1 0 2 0 3 0 4 0 5 0 6 0\n"
                    "[Noise Data]\n100 5 6 7 8\n[End]\n")
    f, s, z = nport.read_touchstone(path)
    np.testing.assert_array_equal(s[0], [[1, 2, 4], [2, 3, 5], [4, 5, 6]])
    np.testing.assert_array_equal(z, [40, 50, 60])
    assert f[0] == 1e8


def test_mixed_mode_preserves_declared_basis(tmp_path):
    s = np.zeros((1, 4, 4), complex)
    path = nport.write_touchstone(tmp_path / "modes", [1e9], s, [100, 25, 100, 25],
                                  mixed_mode_order=["D1,2", "C1,2", "D3,4", "C3,4"])
    with pytest.raises(ValueError, match="return_metadata"):
        nport.read_touchstone(path)
    f, matrix, z, metadata = nport.read_touchstone(path, return_metadata=True)
    assert metadata["mixed_mode_order"] == ["D1,2", "C1,2", "D3,4", "C3,4"]
    np.testing.assert_array_equal(matrix, s)


@pytest.mark.parametrize("text", ["# Hz S RI R 50\n1 0", "# Hz S RI R 50\n1 nan 0",
                                   "# Hz S RI R 50\n2 0 0\n1 0 0", "# Hz Y RI R 50\n1 0 0"])
def test_bad_touchstone_is_not_truncated_or_guessed(tmp_path, text):
    path = tmp_path / "bad.s1p"
    path.write_text(text)
    with pytest.raises(ValueError):
        nport.read_touchstone(path)
