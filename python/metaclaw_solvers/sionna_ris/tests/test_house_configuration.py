"""Configured geometry is independent of the immutable retained house source."""
import copy
from metaclaw_core.yaml_io import read_yaml
import json
import math

import pytest

from metaclaw_solvers.sionna_ris import house_scene
from metaclaw_solvers.sionna_ris.house_configuration import effective_definition
from metaclaw_solvers.sionna_ris.house_worker import select_house_focus
from metaclaw_solvers.sionna_ris.scene import request_contract


def test_implicit_house_request_preserves_retained_definition_and_60ghz_scales_aperture(tmp_path):
    source=house_scene.load_source();original=copy.deepcopy(source)
    implicit=effective_definition({'scenePreset':'house_reference'},source)
    assert implicit==source and implicit is not source
    request={'scenePreset':'house_reference','frequencyHz':60e9,'maxCandidates':1}
    configured=effective_definition(request,source)
    assert configured['frequencyHz']==60e9
    assert configured['ris']['sizeM']==pytest.approx([.07994465546666667]*2)
    assert source==original and house_scene.load_source()==original
    assert 'at 60 GHz' in configured['assumptions'][4]
    model=house_scene.description(request)
    assert model['frequencyHz']==60e9 and model['ris']['apertureM']==configured['ris']['sizeM'][0]
    house_scene.write_scene(tmp_path,request)
    assert read_yaml(tmp_path/'effective-house.yaml')==configured
    assert (tmp_path/'house-source.yaml').read_bytes()==house_scene.SOURCE_PATH.read_bytes()


@pytest.mark.parametrize('yaw',[0,90,35,-125,360])
def test_arbitrary_upright_orientation_is_bound_to_one_custom_site(yaw):
    request={'scenePreset':'house_reference','frequencyHz':60e9,'risPlacement':{'positionM':[10,3,1.2],'yawDeg':yaw}}
    source=effective_definition(request)
    assert source['ris']['normal']==pytest.approx([math.cos(math.radians(yaw)),math.sin(math.radians(yaw)),0])
    assert source['ris']['positionM']==[10,3,1.2]
    assert source['candidateSites']==[{'id':'custom-ris','positionM':[10,3,1.2],
                                      'normal':source['ris']['normal'],'orientationRad':[math.radians(yaw),0,0]}]
    assert source['geometricPaths']['metasurface']['pointsM'][1]==[10,3,1.2]


@pytest.mark.parametrize('placement,reason',[
    ({'positionM':[8.5,.12,.01],'yawDeg':90},'outside the house bounds'),
    ({'positionM':[8.1,4,1.2],'yawDeg':90},'intersects solid geometry'),
    ({'positionM':[12.5,4.6,1.2],'yawDeg':90},'coincide with the router'),
])
def test_invalid_physical_placement_fails_before_native_execution(placement,reason):
    with pytest.raises(ValueError,match=reason):effective_definition({'scenePreset':'house_reference','frequencyHz':60e9,'risPlacement':placement})


def test_rotation_through_wall_is_detected_even_if_panel_corners_clear():
    # At 5.8 GHz the 0.827 m wide diagonal rectangle intersects bathroom-east.
    with pytest.raises(ValueError,match='intersects solid geometry'):
        effective_definition({'scenePreset':'house_reference','risPlacement':{'positionM':[8.2,4,1.2],'yawDeg':45}})


def test_valid_geometry_with_wrong_direction_is_a_skipped_solve_candidate():
    request=request_contract({'scenePreset':'house_reference','frequencyHz':60e9,'risPlacement':{'positionM':[8.5,.12,1.2],'yawDeg':-90}})
    source=effective_definition(request)
    model=house_scene.description(request,source)
    focus,reason=select_house_focus(source,model,model['mountSites'][0])
    assert focus is None and reason=='angle_ineligible'


@pytest.mark.parametrize('data',[
    {'frequencyHz':1e9},{'frequencyHz':True},{'frequencyHz':float('nan')},
    {'risPlacement':{'positionM':[1,2,float('inf')],'yawDeg':90}},
    {'risPlacement':{'positionM':[1,2,1],'yawDeg':361}},
    {'risPlacement':{'positionM':[1,2,1],'yawDeg':90,'host':'other'}},
])
def test_house_configuration_request_bounds(data):
    with pytest.raises(ValueError):request_contract({'scenePreset':'house_reference',**data})


def test_other_scene_presets_do_not_accept_house_configuration():
    with pytest.raises(ValueError,match='only for house_reference'):
        request_contract({'scenePreset':'partition_shadow','frequencyHz':60e9})
