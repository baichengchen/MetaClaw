"""Exact new circuit version and actual local CMIM source boundaries; no solve."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import amplifier_output_block as subject
from metaclaw_solvers.rfic_array.tests.test_amplifier_two_stage import source

REPO=Path(__file__).resolve().parents[4]
PDK=REPO/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'


def synthetic_part():
    return dict(id='XS2_C12',model='cap_cmim',connections={'PLUS':'S2_COLLECTOR','MINUS':'RF_OUT'},model_parameters={'w':8.1e-6,'l':8.1e-6})


def test_only_output_leaf_changes_and_old20db_source_remains_byte_equivalent():
    old=subject.single.topology(source('baseline'),'baseline');before=deepcopy(old)
    new=subject.topology(old,synthetic_part())
    assert old==before and new['version']!=old['version'] and len(new['leaves'])==21
    a={r['id']:r for r in old['leaves']};b={r['id']:r for r in new['leaves']}
    assert set(a)-set(b)=={'CS2_C12'} and set(b)-set(a)=={'XS2_C12'}
    assert all(a[k]==b[k] for k in set(a)&set(b))
    assert b['XS2_C12']['terminals']==['S2_COLLECTOR','RF_OUT']
    tail=b['XS2_C12']['card'].split()[3:]
    assert tail[0]=='cap_cmim' and {k:float(v) for k,v in (t.split('=') for t in tail[1:])}==synthetic_part()['model_parameters']
    assert sum(r['ownership']=='unextracted_circuit_fixture' for r in new['leaves'])==12  # includes the two physical-candidate LQ cards
    text=subject.band.deck(new)
    assert '\nCS2_C12 ' not in text and text.count('\nXS2_C12 ')==1
    assert text.count('\nac lin 1 ')==10 and text.count('\nop\n')==1
    assert 'LS1_L8 S1_VCC S1_COLLECTOR ' in text and 'LS2_L8 S2_VCC S2_COLLECTOR ' in text


@pytest.mark.parametrize('defect',['boundary','value','ownership','roster','model','dimension'])
def test_no_fixture_relabel_or_extra_topology_change(defect):
    old=subject.single.topology(source('baseline'),'baseline');part=synthetic_part();leaf=next(r for r in old['leaves'] if r['id']=='CS2_C12')
    if defect=='boundary':leaf['terminals'][0]='S1_COLLECTOR'
    elif defect=='value':leaf['source_tail']=['1e-12']
    elif defect=='ownership':leaf['ownership']='external_fixture'
    elif defect=='roster':old['leaves'].pop()
    elif defect=='model':part['model']='ideal_capacitor'
    elif defect=='dimension':part['model_parameters']['w']=True
    with pytest.raises(ValueError):subject.topology(old,part)


@pytest.mark.parametrize('value',[True,0.,-1.,float('nan'),float('inf'),1e-6,1e-16])
def test_actual_process_capacitance_bound_rejects_historical_fixture(value):
    with pytest.raises(ValueError):subject.recipe(PDK,value)


def test_actual_c13_source_recipe_and_finite_generated_pins():
    import pya
    part=subject.recipe(PDK)
    assert part['requested_f']==100e-15 and part['model_parameters']==pytest.approx({'w':8.1e-6,'l':8.1e-6},abs=1e-20)
    assert part['limits']['cmim_maxC']==pytest.approx(8e-12) and part['limits']['cmim_minLW']==pytest.approx(1.14e-6)
    layout,cell,physical=subject._generated(PDK,part)
    assert physical['placement'] is None and physical['parent_fit_verified'] is False
    assert {p['terminal']:p['circuit_binding']['net'] for p in physical['terminals']}==part['connections']
    for pin in physical['terminals']:
        metal=pya.Region(cell.begin_shapes_rec(layout.layer(pin['gds_layer'],0)))
        polygon=subject.process_terminals._contact(layout,cell,pin['polygon_um'],pin['gds_layer'])
        assert not metal.is_empty() and polygon is None


@pytest.fixture(scope='module')
def actual_prepared(tmp_path_factory):
    task=Path((REPO/'tmp/rfic-codesign08/current-root.txt').read_text().strip())
    baseline=task/'pa-two-stage-band-comparison-01/baseline/source_diagnostic/request.yaml'
    original=yaml_io.read_yaml(baseline)
    capsule=Path(next(s['original'] for s in original['snapshots'] if s['path']=='source/capsule.yaml')).parent
    model_file=Path(next(s['original'] for s in original['snapshots'] if s['path']=='models/cornerCAP.lib'))
    out=tmp_path_factory.mktemp('actual_output_block')/'prepared'
    subject.prepare(capsule,out,pdk_source=PDK,artifact_id='output_cmim_fixture',model_root=model_file.parent.parent,executable=original['command'][0])
    return out


def test_actual_prepare_and_reopen_dimension_identical_circuit_and_pcell(actual_prepared):
    request=subject.validate_prepared(actual_prepared)
    assert request['version']==subject.VERSION and request['temperature_c']==25.
    assert request['continuous_band_verified'] is False and request['parent_fit_verified'] is False
    assert len(request['remaining_fixture_leaf_ids'])==12
    assert request['model_ownership']['series_resistance_ohm']==.055
    assert request['model_ownership']['plate_parasitics']=='external_extraction_required'


@pytest.mark.parametrize('defect',['deck','geometry','terminal','request','snapshot'])
def test_actual_preparation_mutations_fail_closed(actual_prepared,defect):
    import pya
    # Tests exercise the original rooted preparation in place, restoring bytes.
    # This avoids inventing an admission for a moved native request.
    path={'deck':'circuit.cir','geometry':'output-block.gds','terminal':'output-block.yaml','request':'request.yaml','snapshot':'pcell-source/sg13g2_tech.json'}[defect]
    target=actual_prepared/path;original=target.read_bytes()
    try:
        if defect=='deck':target.write_text(target.read_text().replace('XS2_C12 S2_COLLECTOR','XS2_C12 S1_COLLECTOR'))
        elif defect=='geometry':
            layout=pya.Layout();layout.read(str(target));layout.cell(subject.CELL).shapes(layout.layer(67,0)).insert(pya.Box(-999,-999,-998,-998));layout.write(str(target))
        elif defect in ('terminal','request'):
            value=yaml_io.read_yaml(target)
            if defect=='terminal':value['terminals'][0]['circuit_binding']['net']='invented'
            else:value['output_block']['requested_f']=1e-6
            yaml_io.write_yaml(target,value,overwrite=True)
        else:target.write_bytes(original+b' ')
        with pytest.raises(ValueError):subject.validate_prepared(actual_prepared)
    finally:target.write_bytes(original)
