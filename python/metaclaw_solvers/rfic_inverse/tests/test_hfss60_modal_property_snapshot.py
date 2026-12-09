"""Actual pinned PyAEDT property classes; no Desktop/native method is called."""
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
import json
import os
import traceback
import numpy as np
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_inverse import hfss60_modal_native as native,hfss60_modal_calibration as model
from simulation.adapters.hfss_construction import modal_calibration_ports as ports


def bound(name,props):
    from ansys.aedt.core.modules.boundary.common import BoundaryObject
    app=SimpleNamespace(odesign=object(),design_type='HFSS',get_oo_name=lambda *args:[])
    return BoundaryObject(app,name,props,boundarytype='Wave Port',auto_update=True)


def test_actual_pinned_boundary_deepcopy_fails_before_data_snapshot_passes():
    from ansys.aedt.core import __version__
    from ansys.aedt.core.modules.boundary.common import BoundaryProps
    assert __version__=='1.0.1'
    expected=model.expected_wave_properties('L');obj=bound('L',expected)
    assert isinstance(obj.props['Modes'],BoundaryProps)
    # The fully connected native object failed at _name; this no-session actual
    # class reaches auto_update first. Both are partially rebuilt owner state,
    # not a failure of the plain boundary data or a rejected native boundary.
    with pytest.raises(AttributeError,match=r"BoundaryObject.*(?:auto_update|_name)") as raised:deepcopy(dict(obj.props))
    native_error=json.loads((Path(__file__).parent/'fixtures/modal02-boundary-property-failure.json').read_text())
    assert native_error['error']=={'type':'AttributeError',
        'phase':'closed_two_mode_calibration','message':"'BoundaryObject' object has no attribute '_name'"}
    if os.environ.get('MODAL_BOUNDARY_PACKET'):
        out=Path(os.environ['MODAL_BOUNDARY_PACKET']);out.mkdir(parents=True,exist_ok=True)
        (out/'old-deepcopy-failure.txt').write_text(''.join(traceback.format_exception(raised.type,raised.value,raised.tb)))
    actual=ports.property_snapshot(obj.props)
    assert actual==expected and list(actual)==list(expected) and type(actual['Modes']) is dict
    actual['Modes']['Mode1']['IntLine']['Start'][0]='changed'
    assert obj.props['Modes']['Mode1']['IntLine']['Start'][0]=='-3.0mm'


@pytest.mark.parametrize('bad',[float('nan'),float('inf'),object(),np.int64(1),np.bool_(True),np.array([1]),(1,2),{1:'bad'}])
def test_snapshot_refuses_unsupported_or_nonfinite_data(bad):
    with pytest.raises(ValueError):ports.property_snapshot({'nested':[bad]})


def test_snapshot_refuses_cycles_but_preserves_repeated_values_order_and_scalar_types():
    cycle={};cycle['self']=cycle
    with pytest.raises(ValueError,match='Cyclic'):ports.property_snapshot(cycle)
    shared={'two':2,'one':1};source={'a':shared,'b':shared,'scalars':[None,False,True,1,1.,'1']}
    target=ports.property_snapshot(source)
    assert target==source and list(target['a'])==['two','one'] and target['a'] is not target['b']
    assert [type(v) for v in target['scalars']]==[type(v) for v in source['scalars']]


@pytest.mark.parametrize('design',['A','B'])
def test_actual_property_classes_through_closed_construction_and_fresh_reopen(design,tmp_path):
    created=datetime(2026,9,26,tzinfo=timezone.utc)
    request=native.build_request(design,created_at=created.isoformat(),controls=native.controls_for_slot(design,created),
        resource_policy=native.resource_binding())
    scene=model.fixture(design);state=model.source_assignments(scene,0);objects={};boundaries=[];calls=[]
    def wave(**args):
        assert args==model.wave_port_arguments(args['name']);calls.append(args['name'])
        b=bound(args['name'],model.expected_wave_properties(args['name']));boundaries.append(b);return b
    def lumped(**args):
        assert args==model.lumped_port_arguments();calls.append('P');line=args['integration_line']
        props={'Objects':['lumped_P'],'DoDeembed':False,'RenormalizeAllTerminals':False,
            'Modes':{'Mode1':{'ModeNum':1,'UseIntLine':True,'IntLine':{'Start':[str(v)+'mm' for v in line[0]],
            'End':[str(v)+'mm' for v in line[1]]},'AlignmentGroup':0,'CharImp':'Zpi'}},
            'ShowReporterFilter':False,'ReporterFilter':[True],'Impedance':str(model.R)+'ohm'}
        b=bound('P',props);boundaries.append(b);return b
    def edit(assignment,**kwargs):
        assert kwargs==dict(include_port_post_processing=False,max_available_power=None,use_incident_voltage=False)
        state.clear();state.update(assignment);return True
    roster=scene['source_order'];raw=[v for n in roster for v in [n,'Lumped Port' if n=='P:1' else 'Wave Port']]
    for i,n in enumerate(['L','R']+(['P'] if design=='B' else [])):
        objects['lumped_P' if n=='P' else 'wave_'+n]=SimpleNamespace(id=i+1,faces=[SimpleNamespace(id=i+11)])
    app=SimpleNamespace(solution_type='Modal',wave_port=wave,lumped_port=lumped,edit_sources=edit,boundaries=boundaries,modeler=objects,
        oboundary=SimpleNamespace(GetExcitations=lambda:raw,GetBoundaryAssignment=lambda n:[['L','R','P'].index(n)+11]),
        osolution=SimpleNamespace(GetAllSources=lambda:[n.split(':')[0] for n in roster],GetAllSourceModes=lambda:[n.split(':')[1] for n in roster],
            GetAllSourceMagnitudes=lambda:[state[n][0] for n in roster],GetAllSourcePhases=lambda:[state[n][1] for n in roster],GetIncludePortPostProcessing=lambda:False))
    from metaclaw_solvers.rfic_inverse.tests.modal_source_fixture import attach
    attach(app,scene,tmp_path,lambda:state)
    record=ports.apply(app,request,{'output_path':Path(app.project_file)})
    assert calls==['L','R']+(['P'] if design=='B' else [])
    assert native.read_ports(app,request)['verified'] is True
    assert all(type(r['returned_properties']['Modes']) is dict for r in record['ports'])
    # Fail closed on an invalid native line; do not ignore the boundary.
    boundaries[0].props['Modes']['Mode2']['IntLine']._setitem_without_update('Start',['-3mm','1.5mm','0mm'])
    with pytest.raises(ValueError,match='mode lines'):native.read_ports(app,request)
