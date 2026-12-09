import math
from pathlib import Path
import pytest
from metaclaw_solvers.sionna_ris.scene import (
    angle_deg, description, mount_sites, receiver_grid, request_contract, select_focus, write_scene,
)


def test_exact_requested_room_receiver_count_and_small_physical_aperture(tmp_path):
    request=request_contract({'gridStepM':.5,'maxCandidates':12});model=description(request)
    assert len(model['receiversM'])==165
    assert model['roomSizeM']==[6,8,3] and model['frequencyHz']==60e9
    assert model['ris']['apertureM']==pytest.approx(.019986163866666666)
    assert model['table']['topBoundsM']==[[1,5],[3,5],[.7,.75]]
    xml=write_scene(tmp_path,request)
    assert xml.is_file() and len(list(tmp_path.glob('*.obj')))==12
    assert len(model['shadowReceiverIndices'])==45
    assert model['objectiveReceiverIndices']==model['shadowReceiverIndices']
    assert 'mat-itu_wood' in xml.read_text()
    assert 'HFSS' not in xml.read_text()


def test_open_room_remains_a_distinct_unblocked_control(tmp_path):
    request=request_contract({'scenePreset':'open_room','gridStepM':.5})
    model=description(request);write_scene(tmp_path,request)
    assert model['privacyPartitionBoundsM'] is None
    assert model['shadowReceiverIndices']==[] and len(model['objectiveReceiverIndices'])==165
    assert not (tmp_path/'privacy_partition.obj').exists()


def test_angles_are_physical_directions_not_euler_clamps():
    assert angle_deg([0,0,0],[1,0,0],[1,1,0])==pytest.approx(45)
    assert angle_deg([0,0,0],[1,0,0],[-1,0,0])==180
    receivers=[[.1,7,1],[5,2,1],[5,4,1]]
    site=mount_sites()[0]
    focus=select_focus(site,receivers,[1e-15,1e-8,1e-7])
    assert focus['focusReceiverIndex']==1  # weaker first sample lies outside45°
    assert focus['incidenceAngleDeg']<=45 and focus['outgoingFocusAngleDeg']<=45
    assert select_focus({**site,'normal':[-1,0,0]},receivers,[1,2,3]) is None


@pytest.mark.parametrize('bad',[{'gridStepM':0},{'gridStepM':True},{'maxCandidates':13},{'maxCandidates':1.5},{'path':'anything'},[]])
def test_request_cannot_change_physics_or_supply_paths(bad):
    with pytest.raises(ValueError):request_contract(bad)


def test_all_wall_sites_are_inside_room_with_unit_inward_normals():
    sites=mount_sites();assert len(sites)==12
    for site in sites:
        assert math.isclose(sum(v*v for v in site['normal']),1)
        assert 0<site['positionM'][0]<6 and 0<site['positionM'][1]<8 and site['positionM'][2]==1.6
        assert angle_deg(site['positionM'],site['normal'],[3,4,1.6])<90
