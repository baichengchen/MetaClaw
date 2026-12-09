"""No-launch routing-v2 HFSS boundary controls; no native evidence."""
from copy import deepcopy
from pathlib import Path

import pytest

from metaclaw_solvers.rfic_inverse import hfss60_conditional as lower
from metaclaw_solvers.rfic_inverse import hfss60_conditional_native as native
from metaclaw_solvers.rfic_inverse import hfss60_mesh_policy as mesh
from metaclaw_solvers.rfic_inverse.tests.test_hfss60_mesh_policy import fixture
from metaclaw_solvers.rfic_inverse.tests.test_hfss60_conditional_native import controls


def options():
    return dict(created_at='2026-09-29T13:40:00.000+00:00',frequencies_hz=[58e9,59e9,60e9,61e9,62e9],
        adaptive_frequency_hz=60e9,maximum_passes=12,local_max_length_um=.8,source_basis_id='routing_16plus1',
        partition_profile=lower.ROUTING_PARTITION_PROFILE,mesh_policy=mesh.ROUTING_POLICY_ID)


@pytest.mark.parametrize('member',['unknown','routing-distributed-access-transparent-halo0p5-depth1-v1'])
def test_unknown_or_old_routing_member_cannot_borrow_the_new_allowance(member,tmp_path):
    with pytest.raises(ValueError,match='Only exact S1 or routing-v2'):
        lower.build_conditional_hfss_request({},dict(member=member),pdk_root=tmp_path,**options())


@pytest.mark.parametrize('defect',['partition','mesh','missing_pdk','relative_pdk','missing_directory'])
def test_routing_requires_explicit_closed_policy_and_original_PDK(defect,tmp_path):
    args=options();pdk=tmp_path
    if defect=='partition':args['partition_profile']=None
    elif defect=='mesh':args['mesh_policy']=mesh.POLICY_ID
    elif defect=='missing_pdk':pdk=None
    elif defect=='relative_pdk':pdk=Path('relative-pdk')
    else:pdk=tmp_path/'absent'
    with pytest.raises(ValueError,match='Explicit'):
        lower.build_conditional_hfss_request({},dict(member=mesh.ROUTING_MEMBER),pdk_root=pdk,**args)


def test_canonical_PDK_reconstruction_precedes_partition_allowance(monkeypatch,tmp_path):
    seen=[]
    def admit(descriptor,scene,**kwargs):
        seen.append(kwargs['pdk_root']);raise ValueError('Changed canonical source refused')
    monkeypatch.setattr(lower,'compile_contact_contract',admit)
    monkeypatch.setattr(lower,'_conditional_geometry',lambda *a,**k:pytest.fail('Partition ran before canonical admission'))
    with pytest.raises(ValueError,match='Changed canonical'):
        lower.build_conditional_hfss_request({},dict(member=mesh.ROUTING_MEMBER),pdk_root=tmp_path,**options())
    assert seen==[str(tmp_path.resolve())]
    assert lower.MAX_FRAGMENTS==4096 and lower.ROUTING_MAX_FRAGMENTS==8192


def routing_fixture(tmp_path):
    value=fixture();meta=value['metadata']['rfic60_conditional']
    meta.update(member=mesh.ROUTING_MEMBER,source_candidate_id='routing_source',
        partition_profile=lower.ROUTING_PARTITION_PROFILE,maximum_finite_fragments=8192,
        original_pdk_root=str(tmp_path),original_source_incidence=['original'])
    binding=dict(scene={'candidate_id':'routing_source'},descriptor={'member':mesh.ROUTING_MEMBER,'source_incidence':['original']},pdk_root=str(tmp_path))
    return value,binding


def test_routing_mesh_reconstructs_source_preserves_geometry_and_records_actual_member(tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_inverse import routing_interface60
    value,binding=routing_fixture(tmp_path);before=deepcopy(value);calls=[]
    monkeypatch.setattr(routing_interface60,'validate_routing_interface',lambda d,s,**kw:calls.append((d,s,kw)))
    result=mesh.apply_region_policy(value,policy_id=mesh.ROUTING_POLICY_ID,routing_binding=binding)
    assert calls==[(binding['descriptor'],binding['scene'],{'pdk_root':str(tmp_path)})]
    receipt=result['metadata']['rfic60_conditional'].pop('numerical_mesh_policy')
    assert receipt['source_member']==mesh.ROUTING_MEMBER and receipt['policy_id']==mesh.ROUTING_POLICY_ID
    assert receipt['source_surface_operations']==16 and receipt['cap_surface_operations']==26
    result['studies'][0]['mesh']=before['studies'][0]['mesh']
    assert result==before and value==before


@pytest.mark.parametrize('defect',['missing_binding','wrong_source','wrong_incidence','wrong_member','wrong_PDK'])
def test_routing_mesh_cannot_rely_on_a_ready_label(tmp_path,monkeypatch,defect):
    from metaclaw_solvers.rfic_inverse import routing_interface60
    value,binding=routing_fixture(tmp_path)
    def validate(d,s,**kw):
        if defect=='wrong_PDK':raise ValueError('Pinned PDK rules differ')
    monkeypatch.setattr(routing_interface60,'validate_routing_interface',validate)
    if defect=='missing_binding':binding=None
    elif defect=='wrong_source':binding['scene']['candidate_id']='other'
    elif defect=='wrong_incidence':binding['descriptor']['source_incidence']=['other']
    elif defect=='wrong_member':binding['descriptor']['member']=mesh.MEMBER
    with pytest.raises(ValueError):mesh.derive_region_policy(value,policy_id=mesh.ROUTING_POLICY_ID,routing_binding=binding)


@pytest.mark.parametrize('routing,ceiling',[(False,4097),(True,8193)])
def test_separate_body_ceilings_do_not_change_original_default(tmp_path,monkeypatch,routing,ceiling):
    from metaclaw_solvers.rfic_inverse import routing_interface60
    value,binding=routing_fixture(tmp_path) if routing else (fixture(),None)
    monkeypatch.setattr(routing_interface60,'validate_routing_interface',lambda *a,**k:None)
    value['metadata']['rfic60']['finite_volume_material_policy']['objects']=[dict(node_id='body_'+str(i)) for i in range(ceiling+1)]
    with pytest.raises(ValueError,match='Bounded single-study body'):
        mesh.derive_region_policy(value,policy_id=mesh.ROUTING_POLICY_ID if routing else mesh.POLICY_ID,routing_binding=binding)


@pytest.mark.parametrize('defect',[None,'member','partition','ceiling','PDK','mesh','claimed_physical'])
def test_native_closed_routing_profile_and_unchanged_allocation(tmp_path,defect):
    value,_=routing_fixture(tmp_path);meta=value['metadata']['rfic60_conditional']
    meta['numerical_mesh_policy']=dict(policy_id=mesh.ROUTING_POLICY_ID,source_member=mesh.ROUTING_MEMBER)
    if defect=='member':meta['member']='unknown'
    elif defect=='partition':meta['partition_profile']='arbitrary'
    elif defect=='ceiling':meta['maximum_finite_fragments']=32768
    elif defect=='PDK':meta['original_pdk_root']='relative'
    elif defect=='mesh':meta['numerical_mesh_policy']['policy_id']=mesh.POLICY_ID
    elif defect=='claimed_physical':meta['physical_qualification']=True
    if defect is None:
        value_controls=controls();assert native.validate_controls(value_controls,value)==value_controls
    else:
        with pytest.raises(ValueError):native.validate_controls(controls(),value)


def test_host_captures_routing_compiler_and_required_original_assets():
    from metaclaw_hfss.runtime import design_host
    names=set(design_host._RFIC60_SOURCE_FILES)
    expected=('rfic_inverse/routing60.py','rfic_inverse/routing_interface60.py',
        'rfic_inverse/assets/seed-layout.yaml','rfic_amplifier/assets/SG13G2.xml')
    assert all('python/metaclaw_solvers/'+name in names for name in expected)
    assert native.ROUTING_MEMBER==mesh.ROUTING_MEMBER
    assert native.ROUTING_PARTITION_PROFILE==lower.ROUTING_PARTITION_PROFILE
    assert native.ROUTING_MESH_POLICY==mesh.ROUTING_POLICY_ID


def test_managed_routing_compiler_top_level_graph_is_captured():
    import ast
    from metaclaw_hfss.runtime import design_host
    root=Path(__file__).resolve().parents[4]
    captured=set(design_host._RFIC60_SOURCE_FILES)|set(design_host._ASSETS)
    pending=['metaclaw_solvers.rfic_inverse.'+name for name in ('routing60','routing_interface60')]
    visited=set()
    while pending:
        name=pending.pop()
        if name in visited:continue
        visited.add(name)
        path=root/'python'/Path(*name.split('.')).with_suffix('.py')
        if not path.is_file():path=root/'python'/Path(*name.split('.'))/'__init__.py'
        assert path.relative_to(root).as_posix() in captured
        for item in ast.parse(path.read_text(encoding='utf8')).body:
            if isinstance(item,ast.Import):
                pending.extend(a.name for a in item.names if a.name.startswith('metaclaw_solvers.'))
            elif isinstance(item,ast.ImportFrom):
                package=name.split('.')[:-item.level] if item.level else []
                target='.'.join(package+([item.module] if item.module else []))
                if item.module and target.startswith('metaclaw_solvers.'):pending.append(target)
                elif item.level and not item.module:pending.extend(target+'.'+a.name for a in item.names)


def _logical_transport_source():
    import json
    scene={'candidate_id':'canonical_routing_source','ordered':[3,1,2]}
    source=dict(scene=scene,lowering_options={'pdk_root':'D:/explicit'},execution={'operation':'cad_pilot'},
        resource_policy={'tasks':1},conditional_binding_json=json.dumps({'second':[1.,-0.0],'first':{'value':'ordered'}},separators=(',',':')))
    simir={'metadata':{'rfic60_conditional':{'member':mesh.ROUTING_MEMBER},'rfic60':{'canonical_scene':deepcopy(scene)}}}
    return simir,source


def test_lossless_transport_is_routing_only_and_never_mutates_serialized_request():
    simir,source=_logical_transport_source();before=deepcopy(source)
    compact=native.compact_source(simir,source)
    assert source==before and 'scene' not in compact and 'conditional_binding_json' not in compact
    assert compact['scene_reference']==native.ROUTING_SCENE_REFERENCE
    simir['metadata']['canonical_design']={'request':compact};saved=deepcopy(simir)
    restored=native.resolved_source(simir)
    assert restored==source and simir==saved
    restored['scene']['ordered'].append('caller mutation')
    restored['lowering_options']['pdk_root']='other'
    assert simir==saved
    simir['metadata']['rfic60_conditional']['member']=mesh.MEMBER
    assert native.compact_source(simir,source) is source


@pytest.mark.parametrize('defect',['unknown_reference','arbitrary_path','both_forms','old_plain','changed_scene'])
def test_routing_transport_cannot_select_arbitrary_or_duplicate_source(defect):
    simir,source=_logical_transport_source()
    if defect=='changed_scene':
        source['scene']['candidate_id']='other'
        with pytest.raises(ValueError,match='Original routing source'):native.compact_source(simir,source)
        return
    compact=native.compact_source(simir,source)
    if defect=='unknown_reference':compact['scene_reference']='future'
    elif defect=='arbitrary_path':compact['scene_reference']='D:/other.json'
    elif defect=='both_forms':compact['scene']=source['scene']
    else:compact=source
    simir['metadata']['canonical_design']={'request':compact}
    with pytest.raises(ValueError,match='Closed routing-only'):native.resolved_source(simir)


def _payload(raw):
    import base64,zlib
    return dict(schema=native.ROUTING_BINDING_ENCODING,decoded_bytes=len(raw),data=base64.b64encode(zlib.compress(raw,9)).decode('ascii'))


@pytest.mark.parametrize('defect',['schema','extra','bool_length','over_length','empty','invalid_base64','nonascii','truncated','trailing','concatenated','wrong_length','expansion','utf8','duplicate_key','nonfinite','whitespace','array'])
def test_routing_binding_refuses_invalid_or_unbounded_inert_payload(defect):
    import base64,zlib
    value=_payload(b'{"ordered":1}')
    if defect=='schema':value['schema']='unknown'
    elif defect=='extra':value['filename']='somewhere'
    elif defect=='bool_length':value['decoded_bytes']=True
    elif defect=='over_length':value['decoded_bytes']=native.MAX_BINDING_BYTES+1
    elif defect=='empty':value['data']=''
    elif defect=='invalid_base64':value['data']='!!!!'
    elif defect=='nonascii':value['data']='\u2603'
    elif defect in ('truncated','trailing','concatenated'):
        raw=base64.b64decode(value['data'])
        raw=raw[:-1] if defect=='truncated' else raw+(b'extra' if defect=='trailing' else zlib.compress(b'{}'))
        value['data']=base64.b64encode(raw).decode('ascii')
    elif defect=='wrong_length':value['decoded_bytes']+=1
    elif defect=='expansion':value=_payload(b'{"long":"'+b'x'*10000+b'"}');value['decoded_bytes']=2
    elif defect=='utf8':value=_payload(b'{"a":"\xff"}')
    elif defect=='duplicate_key':value=_payload(b'{"a":1,"a":2}')
    elif defect=='nonfinite':value=_payload(b'{"a":NaN}')
    elif defect=='whitespace':value=_payload(b'{ "a":1}')
    else:value=_payload(b'[1,2]')
    with pytest.raises(ValueError):native._decode_routing_binding(value)


def test_routing_binding_preserves_exact_order_and_repeated_values():
    original='{"z":{"same":[1.0,-0.0]},"a":{"same":[1.0,-0.0]}}'
    assert native._decode_routing_binding(_payload(original.encode()))==original


@pytest.mark.parametrize('defect',['canonical_scene','same_binding_alternate_stream'])
def test_full_host_reconstruction_compares_compact_simir_not_expanded_view(monkeypatch,defect):
    import base64,json,zlib
    from metaclaw_solvers.rfic_inverse import contract60,hfss60_native
    simir,source=_logical_transport_source()
    source['scene']['ports']=[];simir['metadata']['rfic60']['canonical_scene']=deepcopy(source['scene'])
    descriptor=dict(member=mesh.ROUTING_MEMBER,source_scene={'original':'fixed'},unique_caps={},ports=[])
    source['conditional_binding_json']=json.dumps({'conditional_interface':descriptor},separators=(',',':'))
    source['lowering_options'].update(partition_profile=lower.ROUTING_PARTITION_PROFILE,mesh_policy=mesh.ROUTING_POLICY_ID)
    simir['metadata']['rfic60_conditional'].update(cap_manifest=[],original_pdk_root=source['lowering_options']['pdk_root'])
    simir['metadata']['canonical_design']={'request':native.compact_source(simir,source)}
    original=deepcopy(simir)
    monkeypatch.setattr(contract60,'validate_scene',lambda value:None)
    monkeypatch.setattr(native,'validate_controls',lambda value,model:value)
    def rebuilt_request(scene,desc,**options):
        assert scene==descriptor['source_scene'] and desc==descriptor and options==source['lowering_options']
        return {'independently_reconstructed':True}
    monkeypatch.setattr(lower,'build_conditional_hfss_request',rebuilt_request)
    monkeypatch.setattr(hfss60_native,'build_native_request',lambda *a,**k:deepcopy(original))
    assert native.validate_input(simir)==source
    if defect=='canonical_scene':simir['metadata']['rfic60']['canonical_scene']['candidate_id']='changed'
    else:
        raw=source['conditional_binding_json'].encode()
        simir['metadata']['canonical_design']['request']['conditional_binding_zlib_base64']['data']=base64.b64encode(zlib.compress(raw,0)).decode('ascii')
        assert native.resolved_source(simir)==source
    with pytest.raises(ValueError,match='exact original reconstruction'):native.validate_input(simir)
