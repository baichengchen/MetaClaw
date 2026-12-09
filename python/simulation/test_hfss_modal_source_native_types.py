from types import SimpleNamespace
import pytest
from simulation import test_hfss_adapter as fixtures


@pytest.mark.parametrize('raw',[True,1])
def test_native_integer_postprocessing_and_reordered_sources(raw,tmp_path):
    fixture=fixtures.HfssAdapterTest(); fixture.tmp_root=tmp_path
    helper=fixture._rendered_script_namespace()
    simir=fixture.two_port_dielectric_waveguide_fixture()
    solution=SimpleNamespace(GetAllSources=lambda:['wave_port_2','wave_port_1'],
        GetAllActiveSources=lambda:['wave_port_1'],GetAllSourceModes=lambda:['1','1'],
        GetAllSourceMagnitudes=lambda:['0W','1W'],GetAllSourcePhases=lambda:['0deg','0deg'],
        GetIncludePortPostProcessing=lambda:raw)
    hfss=SimpleNamespace(osolution=solution,excitation_names=['wave_port_1:1','wave_port_2:1'],edit_sources=lambda *a,**k:True)
    rows=[{'excitation_id':name,'boundary_name':name} for name in ('wave_port_1','wave_port_2')]
    result=helper['apply_and_verify_modal_source_state'](hfss,simir,rows)
    assert result['accepted'] and result['native']['include_port_post_processing'] is True
    assert result['sources'][0]['native_source']=='wave_port_1'
    assert result['sources'][0]['native_magnitude']=='1W'


@pytest.mark.parametrize('raw',['True',1.0,2])
def test_truthy_native_postprocessing_is_not_evidence(raw,tmp_path):
    fixture=fixtures.HfssAdapterTest(); fixture.tmp_root=tmp_path; helper=fixture._rendered_script_namespace()
    solution=SimpleNamespace(GetAllSources=lambda:['wave_port_1','wave_port_2'],
        GetAllActiveSources=lambda:['wave_port_1'],GetAllSourceModes=lambda:['1','1'],
        GetAllSourceMagnitudes=lambda:['1W','0W'],GetAllSourcePhases=lambda:['0deg','0deg'],
        GetIncludePortPostProcessing=lambda:raw)
    hfss=SimpleNamespace(osolution=solution,excitation_names=['wave_port_1:1','wave_port_2:1'],edit_sources=lambda *a,**k:True)
    rows=[{'excitation_id':name,'boundary_name':name} for name in ('wave_port_1','wave_port_2')]
    with pytest.raises(RuntimeError,match='documented integer'):
        helper['apply_and_verify_modal_source_state'](hfss,fixture.two_port_dielectric_waveguide_fixture(),rows)
