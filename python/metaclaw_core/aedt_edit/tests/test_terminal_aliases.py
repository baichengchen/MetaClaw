import pytest
from metaclaw_core.aedt_edit.static_inventory import inventory_text_aedt


@pytest.mark.parametrize('solution', ['DrivenTerminal', 'Terminal', 'Driven Terminal', 'Terminal Network', 'HFSS Terminal Network', 'HFSS Hybrid Terminal Network'])
def test_native_terminal_aliases_preserve_driven_setup_identity(tmp_path, solution):
    path = tmp_path/'native.aedt'
    path.write_text("$begin 'AnsoftProject'\n$begin 'HFSSModel'\nName='Model'\nSolutionType='" + solution + "'\n"
                    "$begin 'SolveSetups'\n$begin 'Setup1'\nSetupType='HfssDriven'\nIsEnabled=true\nFrequency='2.4GHz'\n"
                    "$end 'Setup1'\n$end 'SolveSetups'\n$end 'HFSSModel'\n$end 'AnsoftProject'\n")
    setup = inventory_text_aedt(path.resolve()).designs[0].setups[0]
    assert setup.native_solver_lane_id == 'hfss_driven_terminal'
    assert setup.queue_status == 'candidate_ready'


@pytest.mark.parametrize('solution', [
    'unrecognized terminal network physics',
    'HFSS Hybrid Terminal Network Extra',
    'Almost HFSS Hybrid Terminal Network',
])
def test_unknown_terminal_like_solution_does_not_infer_solver(solution):
    from metaclaw_core.aedt_edit.static_inventory import _lane
    assert _lane(solution, 'HfssDriven') is None
    assert _lane('DrivenTerminal', 'UnknownSetup') is None
    assert _lane('HFSS Hybrid Terminal Network', 'UnknownSetup') is None
