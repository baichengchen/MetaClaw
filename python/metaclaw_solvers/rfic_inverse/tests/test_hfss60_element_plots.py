"""Manufactured v242-format controls; no installed vendor fixture or native run."""
from pathlib import Path
from types import SimpleNamespace,ModuleType
import sys
import pytest
from metaclaw_solvers.rfic_inverse import hfss60_modal_native as modal


def plot_bytes(x='-0.25'):
    values=', '.join(str(v) for v in range(18))
    return ("# Ansys ElectronicsDesktop 2024.2.0\n"
        "# Field plot export file (*.aedtplt), version 1.0\nNumber of drawing: 1\n"
        "$begin Drawing_1\nIsUniformMesh=true\nHasCurvElem=false\n"
        "BoundingBox(-0.25,0,0,-0.25,3,0.1)\nElements(4,2,2,3,3,3,3,1,2,3,2,3,3,3,3,2,4,3)\n"
        f"Nodes({x},0,0,{x},3,0,{x},0,0.1,{x},3,0.1)\n"
        f"ElemSolution(0,17,9,{values})\nElemSolutionMinMaxLocation(0,0,0,0,0,0)\n"
        "ElemSolutionMinMaxIndices(1,1,2,3)\n$end Drawing_1\n").encode('ascii')


def test_element_local_duplicate_nodes_are_preserved():
    parsed=modal._plot_parse_bytes(plot_bytes());modal._plot_bind_plane(parsed,-.25)
    samples=modal._plot_samples(parsed)
    assert len(samples)==6 and samples[1]==(3.,4.,5.) and samples[3]==(9.,10.,11.)
    # These two different traces belong to the same geometrical node2.
    assert parsed['drawings'][0]['elements'][0][-1][1]==parsed['drawings'][0]['elements'][1][-1][0]


@pytest.mark.parametrize('x',['0','-0.2500000298023224','-0.2499999850988388'])
def test_fixed_plane_refuses_short_wrong_plane_and_float32_like_shift(x):
    with pytest.raises(ValueError):modal._plot_bind_plane(modal._plot_parse_bytes(plot_bytes(x)),-.25)


def test_create_smoothshade_and_saved_shadingtype_are_distinct(monkeypatch):
    row=modal._plot_plan()[0];instruction=modal._plot_instruction(row)
    settings=next(v for v in instruction if type(v) is list and v[0]=='NAME:PlotOnSurfaceSettings')
    assert settings[settings.index('SmoothShade:=')+1] is False and 'ShadingType:=' not in settings
    saved={'PlotName':row['plot_name'],'PlotOnSurfaceSettings':{'Refinement':0,'SmoothingLevel':0,'ShadingType':0,'IsoValType':'Tone'},
        'EnableGaussianSmoothing':False,'PlotFolder':'MC_M06_ELEMENT_LOCAL','FieldPlotGeometry':[1,128,2,1,845],
        'IntrinsicVar':r"Freq=\'6e+10Hz\' Phase=\'0deg\'",'SolutionId':7}
    vendor=ModuleType('source_control_vendor_parser')
    vendor.load_keyword_in_aedt_file=lambda path,key,**kw:({'FieldsPlotManagerID':{'PlotDefinition_1':saved}}
        if key=='FieldsPlotManagerID' else {'SolutionManager':{'SimSetup':{'Name':'modal60A','Solution':{'Name':'Modal60','ID':7}}}})
    monkeypatch.setitem(sys.modules,'ansys.aedt.core.internal.load_aedt_file',vendor)
    bridge=object.__new__(modal._PlotNativeBridge);bridge._saved=lambda:(Path('unused-test.aedt'),None)
    bridge.hfss=SimpleNamespace(design_name='test');bridge.ports=SimpleNamespace(property_snapshot=lambda v:v)
    bridge.fields=SimpleNamespace(GetFieldPlotQuantityName=lambda name:row['quantity'])
    bridge.editor=SimpleNamespace(GetModelUnits=lambda:'mm');bridge.write=lambda *a:None;bridge.readback_count=0
    assert bridge._read_plot(row)['saved_plot']==saved
    saved['PlotOnSurfaceSettings']['ShadingType']=1
    with pytest.raises(ValueError):bridge._read_plot(row)
