"""Solver-free checks of native tensor binding, honest zero power and house routing."""
from types import SimpleNamespace
import hashlib
from metaclaw_solvers.sionna_ris.records import document

import numpy as np
import pytest

from metaclaw_solvers.sionna_ris.house_worker import (
    difference_db, native_path_arrays, power_summary, result_rank, target_path_evidence,
    global_phase_alignment, split_native_channels, verify_native_phase_rotation,
    bind_explicit_materials,
)
from metaclaw_solvers.sionna_ris.scene import request_contract
from metaclaw_solvers.sionna_ris import worker


class Tensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def numpy(self):
        return self.value


def native_like_paths():
    # Four geometry slots: unavailable, LoS, two specular interactions, one RIS.
    vertices = np.zeros((2, 1, 1, 4, 3))
    vertices[:, 0, 0, 2] = [[2, 1, 1], [3, 2, 1]]
    vertices[0, 0, 0, 3] = [4, 1, 1]
    objects = np.full((2, 1, 1, 4), -1)
    objects[:, 0, 0, 2] = [6, 7]
    objects[0, 0, 0, 3] = 8
    return SimpleNamespace(
        types=Tensor([[-1, 0, 1, 4]]), vertices=Tensor(vertices), objects=Tensor(objects),
        targets_sources_mask=Tensor([[[False, True, True, True]]]),
        sources=Tensor([[0, 0, 1]]), targets=Tensor([[5, 5, 1]]),
    )


def test_native_geometry_cir_selection_keeps_real_vertices_and_coefficients():
    paths = native_like_paths()
    coefficients = np.asarray([[0, 1 + 2j, 3 + 4j]])
    arrays = native_path_arrays(paths, coefficients)
    assert arrays['cirPathIndices'].tolist() == [1, 2, 3]
    result = target_path_evidence(arrays, coefficients, np.array([[-1, 1e-8, 2e-8]]), 0)
    assert result['totalValidPathCount'] == 2
    assert result['pathCountsByType'] == {'los': 0, 'specular': 1, 'diffraction': 0, 'scattering': 0, 'ris': 1}
    ris, reflected = result['paths']
    assert ris['type'] == 'ris' and ris['nativePathIndex'] == 3
    assert ris['pointsM'] == [[0, 0, 1], [4, 1, 1], [5, 5, 1]]
    assert ris['coefficientComplex'] == [3, 4] and ris['pathGainLinear'] == 25
    assert reflected['bounceCount'] == reflected['specularReflectionCount'] == 2
    assert reflected['pointsM'][1:-1] == [[2, 1, 1], [3, 2, 1]]
    assert reflected['objectIndices'] == [6, 7]


def test_native_geometry_and_cir_dimension_mismatch_is_rejected():
    with pytest.raises(RuntimeError, match='bound'):
        native_path_arrays(native_like_paths(), np.zeros((1, 4)))


def test_nonzero_coefficients_cannot_use_invalid_geometry_or_delay():
    paths = native_like_paths()
    coefficients = np.asarray([[0, 1 + 2j, 0]])
    arrays = native_path_arrays(paths, coefficients)
    arrays['pathMask'][0, 0, 2] = False
    with pytest.raises(RuntimeError, match='no valid native geometry'):
        target_path_evidence(arrays, coefficients, np.array([[-1, 1e-8, -1]]), 0)
    arrays['pathMask'][0, 0, 2] = True
    with pytest.raises(RuntimeError, match='absolute delay'):
        target_path_evidence(arrays, coefficients, np.array([[-1, -1, -1]]), 0)


def test_no_path_zone_samples_remain_null_and_do_not_improve_the_average():
    summary = power_summary([-40, None, -80], [0, 1, 2])
    assert summary['meanReceivedPowerDbm'] is None
    assert summary['weakDecileMeanDbm'] is None
    assert summary['meanReachablePowerDbm'] == -60
    assert summary['noPathSampleCount'] == 1 and summary['reachableSampleCount'] == 2
    assert power_summary([-40, None, -80], [0, 2])['weakDecileMeanDbm'] == -80
    assert difference_db(None, -50) is None
    assert difference_db(-70, -75) == -5
    assert max([{'objectiveDbm': None}, {'objectiveDbm': -110}], key=result_rank)['objectiveDbm'] == -110


def test_house_request_stays_bounded_and_legacy_entrypoint_dispatches(monkeypatch, tmp_path):
    request = request_contract({'scenePreset': 'house_reference', 'gridStepM': 1, 'maxCandidates': 1})
    from metaclaw_solvers.sionna_ris import house_worker
    monkeypatch.setattr(house_worker, 'run', lambda output, data: (output, data))
    assert worker.run(tmp_path, request) == (tmp_path, request)
    with pytest.raises(ValueError):
        request_contract({**request, 'frequencyHz': 1e9})


def test_service_advertises_only_validated_unchanged_house_geometry(monkeypatch, tmp_path):
    from metaclaw_solvers.sionna_ris import house_scene, service
    from metaclaw_solvers.sionna_ris.scene import VERSIONS
    raw = house_scene.SOURCE_PATH.read_bytes()
    local_source = tmp_path / 'house.json'
    local_source.write_bytes(raw)
    monkeypatch.setattr(house_scene, 'SOURCE_PATH', local_source)
    monkeypatch.setattr(service.importlib.metadata, 'version', lambda name: VERSIONS[name])
    identity = {'versions': VERSIONS, 'variant': 'llvm_ad_rgb', 'device': 'CPU'}
    monkeypatch.setattr(service.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=document(identity), stderr=''))
    native = service.Service(tmp_path / 'jobs')
    status = native.status()
    assert status['ready'] and 'house_reference' in status['supportedScenePresets']
    assert status['houseGeometrySha256'] == hashlib.sha256(raw).hexdigest()
    assert status['houseUnavailableReason'] is None
    assert status['houseConfiguration']=={'schema':'metaclaw.house-configuration/1','frequencyHz':[5800000000,60000000000],'movableRis':True,
                                        'phaseDesigns':['closed_form_focus_v1'],'angleLimitDeg':[45,60]}
    local_source.write_bytes(raw + b'\n')
    status = native.status()
    assert status['ready'] and 'house_reference' not in status['supportedScenePresets']
    assert status['houseGeometrySha256'] is None
    assert 'changed after service initialization' in status['houseUnavailableReason']
    with pytest.raises(RuntimeError, match='changed after service initialization'):
        native.start({'scenePreset': 'house_reference', 'maxCandidates': 1})


def test_service_does_not_advertise_invalid_house_geometry(monkeypatch, tmp_path):
    from metaclaw_solvers.sionna_ris import house_scene, service
    source = tmp_path / 'invalid-house.json'
    source.write_text('{"schema":"other"}', encoding='utf-8')
    monkeypatch.setattr(house_scene, 'SOURCE_PATH', source)
    native = service.Service(tmp_path / 'jobs')
    status = native.status()
    assert 'house_reference' not in status['supportedScenePresets']
    assert status['houseGeometrySha256'] is None
    assert 'invalid' in status['houseUnavailableReason']


def test_phase_request_is_explicit_and_keeps_legacy_configuration():
    legacy = request_contract({'scenePreset':'house_reference','maxCandidates':1})
    assert 'phaseDesign' not in legacy and 'angleLimitDeg' not in legacy
    new = request_contract({**legacy,'phaseDesign':'closed_form_focus_v1','angleLimitDeg':60})
    assert new['phaseDesign']=='closed_form_focus_v1' and new['angleLimitDeg']==60
    for bad in [True, 61, 59.9, '60', None, float('nan')]:
        with pytest.raises(ValueError, match='angleLimitDeg'):
            request_contract({**legacy,'angleLimitDeg':bad})
    for bad in ['', 'learned', None, {}, True]:
        with pytest.raises(ValueError, match='phaseDesign'):
            request_contract({**legacy,'phaseDesign':bad})
    with pytest.raises(ValueError, match='only for house_reference'):
        request_contract({'scenePreset':'partition_shadow','phaseDesign':'closed_form_focus_v1'})


@pytest.mark.parametrize('b,g', [(1+2j,3-4j),(-1+0j,1j),(1e-14j,2e-14), (0j,2-3j),(2+0j,0j),(0j,0j)])
def test_closed_form_global_phase_reaches_triangle_inequality_bound(b,g):
    alignment=global_phase_alignment(b,g)
    delta=alignment['globalOffsetRad']
    assert -np.pi<=delta<np.pi
    result=complex(*alignment['predictedTargetChannel'])
    assert abs(result)==pytest.approx(abs(b)+abs(g),rel=1e-12,abs=1e-28)
    assert result==pytest.approx(b+np.exp(1j*delta)*g,rel=1e-12,abs=1e-28)
    if b==0 or g==0:
        assert delta==0 and alignment['degenerateReason'] is not None
    else:
        assert alignment['degenerateReason'] is None


def phase_rotation_fixture():
    # Software-only native-shaped tensors; not evidence of a solver execution.
    arrays=native_path_arrays(native_like_paths(),np.array([[1e-5+2e-5j,2e-5j,3e-5-4e-5j]]))
    arrays['coefficients']=np.array([[1e-5+2e-5j,2e-5j,3e-5-4e-5j]])
    arrays['delaysSeconds']=np.array([[[[1e-8,2e-8,3e-8]]]])
    return arrays


def test_native_phase_rotation_splits_true_types_and_checks_all_coefficients():
    reference=phase_rotation_fixture()
    b,g=split_native_channels(reference,reference['coefficients'])
    assert b[0]==pytest.approx(1e-5+4e-5j) and g[0]==pytest.approx(3e-5-4e-5j)
    delta=global_phase_alignment(b[0],g[0])['globalOffsetRad']
    actual={key:value.copy() for key,value in reference.items()}
    actual['coefficients'][:,-1]*=np.exp(1j*delta)
    checked=verify_native_phase_rotation(reference,actual,delta)
    assert checked['verified'] and checked['maxCoefficientRotationError']<1e-18
    actual['coefficients'][0,0]*=1.02
    with pytest.raises(RuntimeError, match='phase rotation'):
        verify_native_phase_rotation(reference,actual,delta)


def test_native_phase_rotation_rejects_geometry_change_even_with_matching_channel():
    reference=phase_rotation_fixture()
    actual={key:value.copy() for key,value in reference.items()}
    actual['verticesM'][0,0,0,3,0]+=.001
    with pytest.raises(RuntimeError, match='path geometry'):
        verify_native_phase_rotation(reference,actual,0)


def test_native_phase_alignment_rejects_nonfinite_channels():
    with pytest.raises(RuntimeError, match='nonfinite'):
        global_phase_alignment(complex(float('nan'),0),1)


def test_city_request_uses_explicit_low_band_closed_form_contract():
    result=request_contract({'scenePreset':'city_reference'})
    assert result=={'scenePreset':'city_reference','gridStepM':20.,'maxCandidates':1,
                    'frequencyHz':900e6,'phaseDesign':'closed_form_focus_v1','angleLimitDeg':60}
    assert request_contract({'scenePreset':'city_reference','gridStepM':10})['gridStepM']==10
    for field,value in [('frequencyHz',60e9),('gridStepM',1),('angleLimitDeg',45)]:
        with pytest.raises(ValueError):request_contract({'scenePreset':'city_reference',field:value})


def test_explicit_city_materials_bind_real_radio_properties_not_visual_bsdf():
    definitions={'city_concrete':{'relativePermittivity':5.,'conductivitySPerM':.01}}
    class Material:
        def __init__(self,name,relative_permittivity,conductivity):
            self.name=name;self.relative_permittivity=Tensor(relative_permittivity)
            self.conductivity=Tensor(conductivity);self.is_placeholder=False;self.ids=set()
        @property
        def using_objects(self):return Tensor(sorted(self.ids))
    class Object:
        object_id=0
        def __init__(self,material):self._material=material;material.ids.add(self.object_id)
        @property
        def radio_material(self):return self._material
        @radio_material.setter
        def radio_material(self,material):
            self._material.ids.discard(self.object_id)
            self._material=material;material.ids.add(self.object_id)
    class Scene:
        def __init__(self):self.objects={};self.materials={}
        def get(self,name):return self.materials.get(name)
        def add(self,material):
            self.materials[material.name]=material
            # Model the upstream placeholder retaining an older object while
            # the registry now contains the newly added material instance.
            self.objects['building']=Object(Material(material.name,5.,.01))
    scene=Scene()
    bind_explicit_materials(scene,definitions,Material)
    assert scene.objects['building'].radio_material.conductivity.numpy()==.01
    with pytest.raises(ValueError,match='explicit radio-material'):
        bind_explicit_materials(scene,{},Material)
    with pytest.raises(ValueError,match='constants'):
        bind_explicit_materials(scene,{'bad':{'relativePermittivity':5.,'conductivitySPerM':-1}},Material)
    class WrongMaterial(Material):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self.relative_permittivity=Tensor(1.)
    with pytest.raises(RuntimeError,match='binding failed'):
        bind_explicit_materials(scene,definitions,WrongMaterial)


def test_city_service_capability_binds_exact_source_and_configuration(monkeypatch,tmp_path):
    from metaclaw_solvers.sionna_ris import city_scene,service
    from metaclaw_solvers.sionna_ris.scene import VERSIONS
    raw=city_scene.SOURCE_PATH.read_bytes()
    local_source=tmp_path/'city.json';local_source.write_bytes(raw)
    monkeypatch.setattr(city_scene,'SOURCE_PATH',local_source)
    monkeypatch.setattr(service.importlib.metadata,'version',lambda name:VERSIONS[name])
    identity={'versions':VERSIONS,'variant':'llvm_ad_rgb','device':'CPU'}
    monkeypatch.setattr(service.subprocess,'run',lambda *args,**kwargs:SimpleNamespace(returncode=0,stdout=document(identity),stderr=''))
    native=service.Service(tmp_path/'jobs')
    status=native.status()
    assert 'city_reference' in status['supportedScenePresets']
    assert status['sceneGeometrySha256']['city_reference']==hashlib.sha256(raw).hexdigest()
    assert status['sceneConfigurations']['city_reference']=={
        'schema':'metaclaw.coverage-configuration/1','frequencyHz':[900000000],'gridStepM':[10,20],
        'movableRis':True,'phaseDesigns':['closed_form_focus_v1'],'angleLimitDeg':[60],
        'baselineModels':['native_specular_v1'],'maxReflectionDepth':[1,2,3]}
    local_source.write_bytes(raw+b'\n')
    status=native.status()
    assert 'city_reference' not in status['supportedScenePresets']
    assert 'city_reference' not in status['sceneGeometrySha256']
    assert 'changed' in status['sceneUnavailableReasons']['city_reference']
    with pytest.raises(RuntimeError,match='changed'):
        native.start({'scenePreset':'city_reference'})


def test_city_mesh_radio_materials_match_source_and_omit_ceiling(tmp_path):
    from metaclaw_solvers.sionna_ris import city_scene
    source=city_scene.load_source()
    boxes=city_scene.geometry_boxes(source)
    assert {box['material'] for box in boxes}==set(source['materials'])
    assert len(boxes)==17 and all(box['role']!='ceiling' for box in boxes)
    xml=city_scene.write_scene(tmp_path,request_contract({'scenePreset':'city_reference'}),source).read_text()
    assert 'mat-city_ground' in xml and 'itu_' not in xml


def test_sionna_status_advertises_native_baseline_only_and_refuses_penetration(monkeypatch,tmp_path):
    from metaclaw_solvers.sionna_ris import service
    from metaclaw_solvers.sionna_ris.scene import VERSIONS
    monkeypatch.setattr(service.importlib.metadata,'version',lambda name:VERSIONS[name])
    identity={'versions':VERSIONS,'variant':'llvm_ad_rgb','device':'CPU'}
    monkeypatch.setattr(service.subprocess,'run',lambda *args,**kwargs:SimpleNamespace(returncode=0,stdout=document(identity),stderr=''))
    native=service.Service(tmp_path/'jobs')
    status=native.status()
    for preset in ('house_reference','city_reference'):
        assert status['sceneConfigurations'][preset]['baselineModels']==['native_specular_v1']
        assert status['sceneConfigurations'][preset]['maxReflectionDepth']==[1,2,3]
    with pytest.raises(ValueError,match='WiTwin house adapter'):
        native.start({'scenePreset':'house_reference','maxCandidates':1,'baselineModel':'wall_penetration_v1'})
    assert native.active is None and not native.jobs


def test_house_worker_honors_requested_depth_and_refuses_penetration(monkeypatch,tmp_path):
    from metaclaw_solvers.sionna_ris import house_worker
    from metaclaw_solvers.sionna_ris.records import read as read_record
    class Stop(Exception):pass
    def stop():raise Stop('fixture: native work is forbidden')
    monkeypatch.setattr(house_worker,'native_identity',stop)
    request={'scenePreset':'house_reference','gridStepM':1,'maxCandidates':1,'frequencyHz':60e9,'phaseDesign':'closed_form_focus_v1','angleLimitDeg':60,'maxReflectionDepth':1}
    with pytest.raises(Stop):house_worker.run(tmp_path/'depth1',request)
    record=read_record(tmp_path/'depth1/input.yaml')
    assert record['scene']['solver']['maxReflectionDepth']==1 and record['scene']['houseDefinition']['solver']['maxReflectionDepth']==1
    assert record['request']['maxReflectionDepth']==1
    with pytest.raises(ValueError,match='native_specular_v1'):
        house_worker.run(tmp_path/'penetration',{**request,'maxReflectionDepth':2,'baselineModel':'wall_penetration_v1'})
    assert not (tmp_path/'penetration/input.yaml').exists()
