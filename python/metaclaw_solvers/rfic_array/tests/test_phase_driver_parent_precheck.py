"""Rejection-only parent geometry precheck; no extractor or native replay.

These tests expect the separately reviewed _reject_changed_parent_geometry
patch. They never import the expensive parent integration test module.
"""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import phase_driver_parent as subject


def _write_json(path,value):path.write_text(json.dumps(value),encoding='utf-8')


@pytest.fixture
def tiny_parent(tmp_path):
    pya=pytest.importorskip('pya')
    root=tmp_path/'parent';root.mkdir()
    phase_root=tmp_path/'phase';phase_root.mkdir()
    driver_root=tmp_path/'driver';driver_root.mkdir()
    prep=tmp_path/'driver-preparation';prep.mkdir()
    project={'test_project':'unchanged'}
    binding={'project_id':'test_project','design_id':'test_design','architecture':'monolithic_on_die','design_revision_id':'rev8'}
    sources=[]
    for cid,directory,filename,top_name,dbu,translation in [
        ('pc_ch_00',phase_root,'phase.gds','PHASE_SOURCE',.005,[10.,20.]),
        ('control_driver_ch_00',driver_root,'driver.gds',subject.driver.TOP,.001,[7.,11.])]:
        source=pya.Layout();source.dbu=dbu;top=source.create_cell(top_name);child=source.create_cell('SAME_PRIMITIVE_NAME')
        # Independent .005/.001 sources, each with a real hole and label.
        metal=pya.Region(pya.Box(0,0,2000,2000))-pya.Region(pya.Box(400,400,800,800))
        child.shapes(source.layer(8,0)).insert(metal)
        child.shapes(source.layer(8,2)).insert(pya.Text(cid,pya.Trans(100,200)))
        top.insert(pya.CellInstArray(child.cell_index(),pya.Trans()))
        path=directory/filename;source.write(str(path))
        sources.append((cid,path,top_name,translation))
    parent=pya.Layout();parent.dbu=.001;top=parent.create_cell(subject.TOP);owned=[];occurrences=[]
    for cid,path,top_name,translation in sources:
        source=pya.Layout();source.read(str(path));owned.append(source)
        conversion=subject.parent.regrid_layout_exact(source,.001)
        child=parent.create_cell(cid);child.copy_tree(source.cell(top_name))
        xy=[int(v*1000) for v in translation]
        top.insert(pya.CellInstArray(child.cell_index(),pya.Trans(*xy)))
        occurrences.append({'component_id':cid,'source_gds':str(path),'source_top_cell':top_name,
            'translation_um':translation,'translation_dbu':xy,'dbu_conversion':conversion,
            'source_ports':[],'parent_ports':[]})
    parent.write(str(root/'parent.gds'))
    phase_evidence={'readback':str(tmp_path/'phase-readback'),'main_core_result':str(tmp_path/'phase-main_core.yaml')}
    driver_evidence={'preparation':str(prep),'main_core_result':str(tmp_path/'driver-main_core.yaml'),
        'request_binding':{'request_id':'actual_fixture_request'}}
    record={'schema':subject.SCHEMA,'generator_version':subject.VERSION,'artifact_id':'tiny_parent',
        'source_binding':binding,'top_cell':subject.TOP,'dbu_um':.001,'occurrences':occurrences,
        'source_phase_root':str(phase_root),'source_driver_root':str(driver_root),
        'phase_evidence':phase_evidence,'driver_evidence':driver_evidence,
        'added_routes':[],'added_labels':[],'obligations':deepcopy(subject.OBLIGATIONS),
        'native_expectations':deepcopy(subject.NATIVE_EXPECTATIONS),'expected_native_device_count':56,
        'parent_adopted':False,'live_project_modified':False,'physical_qualified':False,'rf_qualified':False,
        'private_placement':{'phase_unchanged':True,'driver_origin_in_phase_um':[-3.,-9.],
            'driver_bounds_in_phase_um':[-3.,-9.,-1.,-7.],
            'phase_reservation_local_um':[-10.,-10.,20.,20.],
            'complete_masks_collision_checked':True,'screen_clearance_um':.6}}
    yaml_io.write_yaml(root/'phase-driver-parent.yaml',record)
    for target in (root/'project.json',driver_root/'source-project.json'):_write_json(target,project)
    _write_json(prep/'preparation.json',{'driver_root':str(driver_root),'pdk_source':str(tmp_path/'pdk')})
    _write_json(driver_root/'scene.json',{'bounds_um':[0.,0.,2.,2.]})
    phase_text='* Generated tiny source\n.subckt pc_ch_00 RF_IN RF_OUT SEL SEL_N GND SUBSTRATE\n.ends\n'
    driver_text=f'.subckt {subject.driver.TOP} SEL SEL_N VDD VSS OUT_SEL OUT_SEL_N\n.ends\n'
    (driver_root/'driver.cir').write_text(driver_text)
    (root/'intended-parent.cir').write_text(subject.wrapper(phase_text,driver_text))
    row={'gds':phase_root/'phase.gds','project':project,
        'entry':{'translation_um':[10.,20.],'reserved_bounds_um':[0.,10.,30.,40.]},
        'master':{'scene':{'source':{'top_cell':'PHASE_SOURCE'},'bounds_um':[0.,0.,10.,10.]},'manifest':{'ports':[]}}}
    return {'root':root,'record':record,'row':row,'phase_text':phase_text,'driver_root':driver_root,
        'driver_record':{'component_id':'control_driver_ch_00','source_site_um':[1.,1.]},
        'driver_observation':{'request_binding':driver_evidence['request_binding'],'source_binding':binding},
        'pdk':tmp_path/'pdk'}


def _add_pixel(root):
    import pya
    kl=pya.Layout();kl.read(str(root/'parent.gds'))
    kl.cell(subject.TOP).shapes(kl.layer(8,0)).insert(pya.Box(0,0,1,1))
    kl.write(str(root/'parent.gds'))


def test_exact_mixed_dbu_sources_holes_and_text_pass_rejection_only_check(tiny_parent):
    assert subject._reject_changed_parent_geometry(tiny_parent['root'],tiny_parent['record']) is None


@pytest.mark.parametrize('change',['added_pixel','removed_pixel','new_hole','text','parent_dbu','conversion','off_grid'])
def test_full_masks_holes_text_and_exact_conversion_rejected(tiny_parent,change):
    import pya
    root=tiny_parent['root'];record=deepcopy(tiny_parent['record'])
    if change=='added_pixel':_add_pixel(root)
    elif change in ('removed_pixel','new_hole','text','parent_dbu'):
        kl=pya.Layout();kl.read(str(root/'parent.gds'));top=kl.cell(subject.TOP)
        if change in ('removed_pixel','new_hole'):
            top.flatten(-1,True);layer=kl.layer(8,0)
            region=pya.Region(top.shapes(layer))
            removed=pya.Box(10000,20000,10001,20001) if change=='removed_pixel' else pya.Box(11000,21000,11500,21500)
            changed=region-pya.Region(removed)
            top.shapes(layer).clear();top.shapes(layer).insert(changed)
        if change=='text':top.shapes(kl.layer(8,2)).insert(pya.Text('unexpected',pya.Trans()))
        if change=='parent_dbu':kl.dbu=.002
        kl.write(str(root/'parent.gds'))
    elif change=='conversion':record['occurrences'][0]['dbu_conversion']['integer_coordinate_factor']=6
    elif change=='off_grid':record['occurrences'][0]['translation_um'][0]+=.0005
    with pytest.raises(ValueError):subject._reject_changed_parent_geometry(root,record)


class AdmissionReached(RuntimeError):pass


def test_valid_geometry_still_reaches_actual_admission(tiny_parent,monkeypatch):
    calls=[];real=subject._reject_changed_parent_geometry
    def early(root,record):calls.append('geometry');return real(root,record)
    def admit(*args):calls.append('phase');raise AdmissionReached('No provenance admission was supplied')
    monkeypatch.setattr(subject,'_reject_changed_parent_geometry',early)
    monkeypatch.setattr(subject,'_admit_phase',admit)
    monkeypatch.setattr(subject,'_admit_driver',lambda *args:pytest.fail('Driver cannot precede phase admission'))
    with pytest.raises(AdmissionReached):subject.verify(tiny_parent['root'],pdk_source=tiny_parent['pdk'])
    assert calls==['geometry','phase']


def test_corrupt_geometry_never_reaches_native_admission(tiny_parent,monkeypatch):
    _add_pixel(tiny_parent['root'])
    def forbidden(*args,**kwargs):pytest.fail('Native admission reached for corrupt geometry')
    monkeypatch.setattr(subject,'_admit_phase',forbidden);monkeypatch.setattr(subject,'_admit_driver',forbidden)
    with pytest.raises(ValueError,match='polygons'):subject.verify(tiny_parent['root'],pdk_source=tiny_parent['pdk'])


def test_after_admission_mask_check_remains_independent(tiny_parent,monkeypatch):
    f=tiny_parent;calls=[];real=subject._reject_changed_parent_geometry
    def early(root,record):calls.append('geometry');return real(root,record)
    def phase(*args):calls.append('phase');return deepcopy(f['row']),deepcopy(f['record']['phase_evidence'])
    def driver(*args):
        calls.append('driver');_add_pixel(f['root']);return deepcopy(f['driver_observation'])
    monkeypatch.setattr(subject,'_reject_changed_parent_geometry',early)
    monkeypatch.setattr(subject,'_admit_phase',phase);monkeypatch.setattr(subject,'_admit_driver',driver)
    monkeypatch.setattr(subject.driver,'_verified_candidate_record',lambda *args,**kwargs:deepcopy(f['driver_record']))
    monkeypatch.setattr(subject.process_repair,'gate_metal2_rules',lambda *args:{'wide_clearance_um':.6})
    monkeypatch.setattr(subject,'_phase_circuit',lambda *args:f['phase_text'])
    # Actual Layout reading, masks, holes, texts, translations, conversions and
    # parent._equal are untouched. Only native/source admission is synthetic.
    with pytest.raises(ValueError,match='polygons'):subject.verify(f['root'],pdk_source=f['pdk'])
    assert calls==['geometry','phase','driver']


def test_actual301_retained_one_pixel_negative_stops_before_replay(monkeypatch):
    pya=pytest.importorskip('pya');repo=Path(__file__).resolve().parents[4]
    root=repo/'tmp/rfic-codesign08/pytest-parent-actual-301/test_actual_admitted_phase_and0/parent'
    if not (root/'parent.gds').is_file() or not (root/'phase-driver-parent.yaml').is_file():
        pytest.skip('Retained actual301 parent is unavailable')
    record=subject._yaml(root/'phase-driver-parent.yaml')
    assert record['artifact_id']=='private_parent_test'
    kl=pya.Layout();kl.read(str(root/'parent.gds'));top=kl.cell(subject.TOP)
    if top is None:pytest.skip('Actual301 parent top unavailable')
    pixel=pya.Region(pya.Box(0,0,1,1));direct=pya.Region(top.shapes(kl.layer(8,0)))
    if not (pixel-direct).is_empty():pytest.skip('Actual301 deliberate one-pixel mutation is not yet retained')
    paths=[root/'parent.gds',root/'phase-driver-parent.yaml',*[Path(o['source_gds']) for o in record['occurrences']]]
    original={path:path.read_bytes() for path in paths}
    def forbidden(*args,**kwargs):pytest.fail('Actual301 negative reached native replay')
    monkeypatch.setattr(subject,'_admit_phase',forbidden);monkeypatch.setattr(subject,'_admit_driver',forbidden)
    pdk=repo/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
    with pytest.raises(ValueError,match='polygons'):subject.verify(root,pdk_source=pdk)
    assert all(path.read_bytes()==value for path,value in original.items())
