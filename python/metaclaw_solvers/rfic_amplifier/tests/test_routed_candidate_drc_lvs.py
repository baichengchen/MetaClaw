"""WEB-008 regressions for the routed candidate and its grounded substrate.

The pure-geometry tests always run. The generator, the official IHP DRC deck
and the official LVS comparison run only when their native inputs are present:
METACLAW_IHP_PDK_ROOT (the ihp-sg13g2 directory of IHP-Open-PDK), the KLayout
Python module (pya) and METACLAW_KLAYOUT (a Ruby-capable klayout executable).
"""
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from metaclaw_solvers.rfic_amplifier.layout import ASSETS
from metaclaw_solvers.rfic_amplifier.assets import generate_routed_candidate as gen

gdstk = pytest.importorskip('gdstk')


def test_snap_and_grid_predicates_use_the_5nm_pdk_grid():
    assert gen.GRID_UM == 0.005
    assert gen.snap_um(-22.2925) in (-22.29, -22.295)
    assert gen.on_grid(gen.snap_um(-22.2925))
    assert not gen.on_grid(-22.2925)
    assert gen.on_grid(-19.29) and not gen.on_grid(-19.293)


def test_flush_inductor_rails_keep_the_pcell_lead_gap_above_tm2b():
    # Actual LQ1 lead pins (absolute x): LA -140.05..-138.05, LB -135.95..-133.95.
    la = gen.flush_lead_route_center(-140.05, -138.05, gen.RAIL_WIDTH_UM, -1)
    lb = gen.flush_lead_route_center(-135.95, -133.95, gen.RAIL_WIDTH_UM, 1)
    gap = (lb - gen.RAIL_WIDTH_UM / 2) - (la + gen.RAIL_WIDTH_UM / 2)
    assert gap == pytest.approx(2.1)
    assert gap >= gen.TM2_MIN_SPACE_UM
    # The previous centred rails left 1.1 um, below TM2.b.
    centred = (-134.95 - 1.5) - (-139.05 + 1.5)
    assert centred == pytest.approx(1.1) and centred < gen.TM2_MIN_SPACE_UM
    with pytest.raises(ValueError):
        gen.flush_lead_route_center(0, 1, 3, 0)


def _core_triangles():
    lib = gdstk.read_gds(ASSETS / 'gds/50_ghz_mpa_core.gds')
    core = next(c for c in lib.cells if c.name == '50_ghz_mpa_core')
    return [p for p in core.polygons if p.layer == 134 and len(p.points) == 3]


def test_the_three_source_core_chamfers_become_exact_45_degree_subsets():
    fixed = [(p, gen.normalize_chamfer(p.points)) for p in _core_triangles()]
    changed = [(p, f) for p, f in fixed if f is not None]
    assert len(changed) == 3
    for polygon, points in changed:
        before = gen.manufacturing_audit([polygon])['non_45_edges']
        assert before == {'134:0': 1}
        after = gdstk.Polygon(points, layer=134)
        assert gen.manufacturing_audit([after]) == {'offgrid_vertices': {}, 'non_45_edges': {}}
        # Subset of the original copper: no new area outside the source shape.
        outside = gdstk.boolean(after, polygon, 'not', precision=1e-4)
        assert sum(p.area() for p in outside) < 1e-6
        assert after.area() <= polygon.area() + 1e-9
        assert polygon.area() - after.area() < 0.4


def test_normalize_chamfer_leaves_exact_and_rejects_large_mismatch():
    assert gen.normalize_chamfer([(0, 0), (1, 0), (0, 1)]) is None
    assert gen.normalize_chamfer([(0, 0), (1, 0), (1, 1), (0, 1)]) is None
    with pytest.raises(ValueError):
        gen.normalize_chamfer([(0, 0), (2, 0), (0, 1)])


def test_repository_candidate_is_on_the_manufacturing_grid_with_45_degree_edges():
    lib = gdstk.read_gds(ASSETS / 'gds/routed-amplifier-candidate.gds')
    top = next(c for c in lib.cells if c.name == 'rfic_routed_candidate')
    assert gen.manufacturing_audit(top.get_polygons()) == {'offgrid_vertices': {}, 'non_45_edges': {}}
    assert {('RF_IN', 134, 25), ('VBIAS', 134, 25), ('COLLECTOR', 134, 25), ('GND', 30, 25)} <= {
        (label.text, label.layer, label.texttype) for label in top.labels
    }


def test_reference_schematic_names_the_five_devices_and_four_ports():
    text = gen.reference_netlist()
    lines = [x.split() for x in text.splitlines() if x and not x.startswith('*')]
    assert lines[0][:2] == ['.SUBCKT', 'rfic_routed_candidate']
    assert lines[0][2:] == ['RF_IN', 'VBIAS', 'COLLECTOR', 'GND']
    devices = {x[0]: x for x in lines[1:-1]}
    assert set(devices) == {'Q1', 'R1', 'C13', 'CQ1', 'L1'}
    assert devices['Q1'][1:6] == ['COLLECTOR', 'BASE', 'GND', 'GND', 'npn13G2']
    assert devices['R1'][3] == devices['L1'][3] == 'GND'
    assert devices['CQ1'][1:3] == ['MATCH', 'RF_IN'] and devices['L1'][1:3] == ['MATCH', 'VBIAS']
    assert 'd=35.87u' in devices['L1'] and 'w=2u' in devices['L1']
    from metaclaw_solvers.rfic_amplifier.circuit import compile_circuit
    circuit = compile_circuit({'parameters': {'collector_supply_V': 1.5, 'base_bias_supply_V': 1.1},
                               'analysis': {'frequency_Hz': 50e9}}).splitlines()
    assert {'VE EMITTER 0 0', 'VS SUBSTRATE 0 0',
            'Xnpn13G3 COLLECTOR BASE EMITTER SUBSTRATE npn13G2 Nx=10'} <= set(circuit)


def _native_inputs():
    root = os.environ.get('METACLAW_IHP_PDK_ROOT')
    if not root or not Path(root).is_dir():
        pytest.skip('METACLAW_IHP_PDK_ROOT is not set')
    pytest.importorskip('pya')
    pytest.importorskip('cni')
    return Path(root)


@pytest.fixture(scope='module')
def generated(tmp_path_factory):
    root = _native_inputs()
    out = tmp_path_factory.mktemp('routed')
    layout = gen.build(root / 'libs.tech/klayout/python/sg13g2_pycell_lib', out)
    return root, out, layout


def test_generated_candidate_is_on_grid_45_degree_and_connected(generated):
    _, out, layout = generated
    lib = gdstk.read_gds(out / 'routed-amplifier-candidate.gds')
    top = next(c for c in lib.cells if c.name == 'rfic_routed_candidate')
    assert gen.manufacturing_audit(top.get_polygons()) == {'offgrid_vertices': {}, 'non_45_edges': {}}
    assert layout['variant']['inductor_lead_rail_gap_um'] == pytest.approx(2.1)
    assert len(layout['variant']['normalized_core_chamfers']) == 3
    labels = {(l.text, l.layer, l.texttype) for l in top.labels}
    assert {('RF_IN', 134, 25), ('VBIAS', 134, 25), ('COLLECTOR', 134, 25), ('GND', 30, 25)} <= labels
    from metaclaw_solvers.rfic_amplifier.assets.check_candidate_contacts import verify
    receipt = verify(persist=False, source_gds=out / 'routed-amplifier-candidate.gds',
                     layout_path=out / 'routed-candidate-layout.yaml')
    assert receipt['passed'] and not receipt['disconnected_nets']
    assert not receipt['unexpected_external_net_shorts']
    assert receipt['substrate_tap_metal1_to_ground'] is True
    tap = layout['variant']['substrate_tap']
    assert tap['net_id'] == 'GND' and tap['contact_count'] == 4
    assert tap['layer_path'] == ['Activ+pSD', 'Cont', 'Metal1', 'Via1', 'Metal2', 'Via2', 'Metal3']
    # Repository assets are untouched by a scratch build.
    assert not (out / 'docs').exists()


def _klayout():
    exe = os.environ.get('METACLAW_KLAYOUT')
    if not exe or not Path(exe).is_file():
        pytest.skip('METACLAW_KLAYOUT is not set')
    return exe


def _ground_lvs(exe, tech, gds, out):
    log = out / 'lvs.log'
    subprocess.run([exe, '-b', '-r', str(tech / 'lvs/sg13g2.lvs'), '-rd', f'input={gds}',
                    '-rd', 'topcell=rfic_routed_candidate', '-rd', f'report={out / "routed.lvsdb"}',
                    '-rd', f'log={log}', '-rd', 'run_mode=deep', '-rd', 'top_lvl_pins=true',
                    '-rd', f'schematic={gen.LVS_REFERENCE}', '-rd', f'target_netlist={out / "extracted.cir"}'],
                   check=False, capture_output=True, timeout=1800)
    text = log.read_text(errors='replace')
    assert 'strict port mode' in text
    transistor = [line.split() for line in (out / 'extracted.cir').read_text().splitlines()
                  if line.startswith('Q') and 'npn13G2' in line]
    assert len(transistor) == 1
    return text, transistor[0][3:5]


def test_official_drc_and_lvs_are_clean(generated):
    root, out, _ = generated
    exe = _klayout()
    tech = root / 'libs.tech/klayout/tech'
    gds = out / 'routed-amplifier-candidate.gds'
    report = out / 'routed.lyrdb'
    subprocess.run([exe, '-b', '-r', str(tech / 'drc/ihp-sg13g2.drc'), '-rd', f'input={gds}',
                    '-rd', 'topcell=rfic_routed_candidate', '-rd', f'report={report}',
                    '-rd', f'log={out / "drc.log"}', '-rd', 'run_mode=deep', '-rd', 'threads=8'],
                   check=True, capture_output=True, timeout=1800)
    log = (out / 'drc.log').read_text(errors='replace')
    assert log.count('Executing rule') == 562
    assert not list(ET.parse(report).getroot().iter('item'))
    text, terminals = _ground_lvs(exe, tech, gds, out)
    assert 'Congratulations! Netlists match.' in text
    assert terminals == ['GND', 'GND']


def test_cut_tap_via2_leaves_substrate_floating_and_fails_grounded_lvs(generated):
    root, out, _ = generated
    exe = _klayout()
    negative = out / 'via2-cut'
    negative.mkdir()
    library = gdstk.read_gds(out / 'routed-amplifier-candidate.gds')
    top = next(cell for cell in library.cells if cell.name == 'rfic_routed_candidate')
    tap_stack, = [ref.cell for ref in top.references if ref.cell_name == 'contact_Metal1_to_Metal3']
    via2 = [p for p in tap_stack.polygons if (p.layer, p.datatype) == (29, 0)]
    assert len(via2) == 4
    tap_stack.remove(*via2)
    gds = negative / 'cut.gds'
    library.write_gds(gds)
    text, (emitter, substrate) = _ground_lvs(exe, root / 'libs.tech/klayout/tech', gds, negative)
    assert "Netlists don't match" in text and 'Congratulations! Netlists match.' not in text
    assert emitter == 'GND' and substrate != 'GND'
