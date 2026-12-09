import json

import numpy as np
import pytest

from metaclaw_solvers.flexible_antenna.surface import solve_surface
from metaclaw_solvers.flexible_antenna.surface_io import load_surface_solution
from metaclaw_solvers.flexible_antenna.surface_validation import save_solution


@pytest.fixture(scope="module")
def retained_surface(tmp_path_factory):
    folder = tmp_path_factory.mktemp("actual-surface-receipt")
    points = np.array([[.019, .009, .013], [-.031, .008, -.018]])
    solution = solve_surface(0, points, max_step_m=.02, quadrature_order=2)
    save_solution(solution, folder, "actual")
    return folder/"actual.json", solution


def test_reconstruction_reuses_real_currents_and_preserves_separate_timing(retained_surface):
    receipt, original = retained_surface
    recovered = load_surface_solution(receipt, original.points_m)
    np.testing.assert_array_equal(recovered.coefficients_c_a, original.coefficients_c_a)
    np.testing.assert_allclose(recovered.E_v_per_m, original.E_v_per_m, rtol=1e-13)
    np.testing.assert_allclose(recovered.H_a_per_m, original.H_a_per_m, rtol=1e-13)
    provenance = recovered.diagnostics["retained_electromagnetic_solve"]
    assert provenance["original_linear_solve_s"] == original.diagnostics["linear_solve_s"]
    assert recovered.diagnostics["retained_current_field_reconstruction"]["fresh_electromagnetic_solve"] is False


def test_retained_port_binding_rejects_inconsistent_result(retained_surface):
    receipt, _ = retained_surface
    data = json.loads(receipt.read_text())
    data["s11"][0] += .1
    bad = receipt.with_name("inconsistent.json")
    bad.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="port is inconsistent"):
        load_surface_solution(bad)
