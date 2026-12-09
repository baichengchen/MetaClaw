"""Bounded call-local parent inspection lifetime and dependency discovery."""
from pathlib import Path
import json
from types import SimpleNamespace
import pytest
from metaclaw_solvers.rfic_array import phase_driver_parent as parent


@pytest.fixture
def captured(tmp_path,monkeypatch):
    source=tmp_path/'parent';native=tmp_path/'native'
    source.mkdir();native.mkdir()
    # Distinct consumed boundary classes, intentionally ordinary bounded bytes.
    files={}
    for name in ('phase17-gds','phase18-project','earlier-raw','earlier-db',
                 'earlier-receipt','earlier-import','positive-observation',
                 'driver-cell-view','driver-capability','model-source',
                 'profile-ancestor','rule-source','rule-result'):
        path=source/name;path.write_bytes(b'original');files[name]=path
    calls=[]
    def capture(actual_source,actual_native,pdk):
        assert actual_source==source and actual_native==native
        witness=parent._InspectionInputs();witness.tree(source);witness.tree(native)
        witness.current();calls.append('capture')
        return witness
    monkeypatch.setattr(parent,'_inspection_inputs',capture)
    return source,native,files,calls


def test_public_inspection_retains_witness_through_report(captured,monkeypatch):
    source,native,files,calls=captured
    def inspect(*args,**kwargs):
        calls.append('inspect');return {'observed':True,'physical_qualified':False}
    monkeypatch.setattr(parent,'_inspect_native_current',inspect)
    result=parent.inspect_native(native,source,pdk_source=source)
    assert calls==['capture','inspect']
    assert result=={'observed':True,'physical_qualified':False}


@pytest.mark.parametrize('boundary',('phase17-gds','phase18-project','earlier-raw',
    'earlier-db','earlier-receipt','earlier-import','positive-observation',
    'driver-cell-view','driver-capability','model-source','profile-ancestor',
    'rule-source','rule-result'))
def test_later_work_cannot_change_earlier_consumed_input(captured,monkeypatch,boundary):
    source,native,files,calls=captured
    def inspect(*args,**kwargs):
        files[boundary].write_bytes(b'changed!') # same byte count
        return {'observed':True}
    monkeypatch.setattr(parent,'_inspect_native_current',inspect)
    with pytest.raises(ValueError,match='inspection input changed'):
        parent.inspect_native(native,source,pdk_source=source)


def test_late_positive_reread_does_not_publish_mutated_record(captured,monkeypatch):
    source,native,files,calls=captured
    def inspect(*args,**kwargs):
        files['positive-observation'].write_bytes(b'changed!')
        return {'positive':files['positive-observation'].read_bytes()}
    monkeypatch.setattr(parent,'_inspect_native_current',inspect)
    with pytest.raises(ValueError,match='inspection input changed'):
        parent.inspect_native(native,source,pdk_source=source)


@pytest.mark.parametrize('mutation',('file-add','file-delete','file-rename','empty-directory'))
def test_complete_membership_is_fixed(captured,monkeypatch,mutation):
    source,native,files,calls=captured
    def inspect(*args,**kwargs):
        if mutation=='file-add':(source/'new').write_bytes(b'new')
        elif mutation=='file-delete':files['earlier-raw'].unlink()
        elif mutation=='file-rename':files['earlier-raw'].rename(source/'renamed')
        else:(source/'new-empty').mkdir()
        return {'observed':True}
    monkeypatch.setattr(parent,'_inspect_native_current',inspect)
    with pytest.raises((ValueError,FileNotFoundError)):
        parent.inspect_native(native,source,pdk_source=source)


def test_source_membership_is_checked_without_unused_duplicate_payload(tmp_path):
    root=tmp_path/'phase';root.mkdir()
    (root/'display.yaml').write_bytes(b'display')
    canonical=root/'process-geometry.json';canonical.write_bytes(b'{}')
    witness=parent._InspectionInputs();witness.tree(root,payloads=False);witness.add(canonical)
    assert witness.size==2
    (root/'new-display.yaml').write_bytes(b'new')
    with pytest.raises(ValueError,match='membership changed'):witness.current()


def test_deduplicated_bytes_and_currentness(tmp_path):
    path=tmp_path/'source';path.write_bytes(b'abcd')
    witness=parent._InspectionInputs();witness.MAX_BYTES=4
    witness.add(path);witness.add(path)
    assert witness.size==4 and len(witness.files)==1
    path.write_bytes(b'wxyz')
    with pytest.raises(ValueError,match='changed during capture'):witness.add(path)


@pytest.mark.parametrize('suffix,original,changed',[
    ('.json',b'{"value":1}',b'{"value":2}'),
    ('.yaml',b'value: 1\n',b'value: 2\n'),
])
def test_read_never_parses_uncaptured_bytes_between_capture_and_restore(tmp_path,monkeypatch,suffix,original,changed):
    """A transient source replacement must not enter a captured observation."""
    path=tmp_path/('source'+suffix);path.write_bytes(original)
    witness=parent._InspectionInputs()
    assert witness.read(path)=={'value':1}
    capture=witness.add
    def replace_after_capture(value):
        capture(value)
        path.write_bytes(changed)
    monkeypatch.setattr(witness,'add',replace_after_capture)
    try:
        observed=witness.read(path)
    finally:
        path.write_bytes(original)
    # A later byte comparison alone cannot detect the transient replacement.
    witness.current()
    assert observed=={'value':1},'Reader consumed a file state outside its captured witness'


@pytest.mark.parametrize('suffix',['.json','.yaml'])
def test_captured_read_returns_fresh_typed_records_with_original_parser_limits(tmp_path,monkeypatch,suffix):
    import math
    path=tmp_path/('source'+suffix)
    path.write_bytes(b'{"values":[true,1,1.0,-0.0]}')
    witness=parent._InspectionInputs()
    first=witness.read(path);first['values'][1]=99
    second=witness.read(path)
    assert [type(v) for v in second['values']]==[bool,int,float,float]
    assert second['values'][1]==1 and math.copysign(1.,second['values'][3])==-1.
    witness.current()
    monkeypatch.setattr(parent.parent,'LIMIT',8)
    with pytest.raises(ValueError):witness.read(path)


def test_captured_json_read_does_not_admit_yaml_syntax(tmp_path):
    path=tmp_path/'source.json';path.write_bytes(b'value: 1\n')
    with pytest.raises(json.JSONDecodeError):parent._InspectionInputs().read(path)
    yaml_path=tmp_path/'source.yaml';yaml_path.write_bytes(path.read_bytes())
    assert parent._InspectionInputs().read(yaml_path)=={'value':1}


@pytest.mark.parametrize('limit',('MAX_BYTES','MAX_FILE','MAX_FILES'))
def test_capture_limits_fail_closed(tmp_path,limit):
    path=tmp_path/'source';path.write_bytes(b'abcd')
    witness=parent._InspectionInputs();setattr(witness,limit,0)
    with pytest.raises(ValueError):witness.add(path)
    assert witness.size==0 and not witness.files


def test_failed_call_has_no_cached_acceptance(captured,monkeypatch):
    source,native,files,calls=captured
    def fail(*args,**kwargs):raise ValueError('original admission failed')
    monkeypatch.setattr(parent,'_inspect_native_current',fail)
    with pytest.raises(ValueError,match='original admission failed'):
        parent.inspect_native(native,source,pdk_source=source)
    monkeypatch.setattr(parent,'_inspect_native_current',lambda *a,**k:{'observed':True})
    assert parent.inspect_native(native,source,pdk_source=source)=={'observed':True}
    assert calls==['capture','capture']


@pytest.fixture
def dependency_graph(tmp_path,monkeypatch):
    """Real discovery graph; only semantic validation of toy profile is stubbed."""
    from metaclaw_solvers.rfic_array import extraction_profile
    from metaclaw_solvers.rfic_amplifier import layout as layout_io
    campaign=tmp_path/'campaign';campaign.mkdir();expected={}
    def put(path,value=b'source'):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(value if isinstance(value,bytes) else json.dumps(value).encode())
        return path
    profile_root=tmp_path/'profile';deck=tmp_path/'lvs-source'
    ancestor_root=tmp_path/'profile-ancestor'
    ancestor={'profile_root':str(ancestor_root),'source_root':str(deck)}
    put(ancestor_root/'captured.rb');expected['original-deck']=put(deck/'source.rb')
    profile={'profile_root':str(profile_root),'source_root':str(deck),
             'family_semantics_parent':{'record':'parent-profile.yaml'}}
    expected['profile-parent']=put(profile_root/'parent-profile.yaml',ancestor)
    put(profile_root/'profile.yaml',profile)
    checked=[]
    monkeypatch.setattr(extraction_profile,'validate_profile',lambda p:checked.append(p['profile_root']))
    def native(root):
        layout=put(root/'original.gds');intended=put(root/'original.cir')
        put(root/'request.yaml',{'inputs':{'layout':{'source_path':str(layout)},'intended':{'source_path':str(intended)}}})
        put(root/'extraction-plan.yaml',{'profile':profile})
        for name in ('execution.yaml','result.yaml','native/result.l2n','native/raw-extraction.json','native/deck/local.rb'):
            put(root/name)
        return root
    def phase(name):
        root=campaign/name
        put(root/'process-geometry.json',{'masters':{'m':{'gds_path':'master/cell.gds'}}})
        for name in ('geometry-projection.json','project.json'):put(root/name,{})
        put(root/'pc_ch_00.sp');gds=put(root/'master/cell.gds')
        put(root/'master/display-copy.yaml',b'unconsumed display')
        return root,gds
    def rules(name,layout):
        root=campaign/name;result=put(root/'process-rule-result.yaml',{})
        technology=put(tmp_path/(name+'-technology'));versions=put(tmp_path/(name+'-versions'))
        put(root/'process-rule-plan.yaml',{'profile':profile,'source_deck':str(deck),
            'source_layout':str(layout),'source_technology':str(technology),'source_versions':str(versions)})
        put(root/'native/result.lyrdb');return result
    baseline,gds=phase('phase-sel-stem-positive-17');expected['baseline-gds']=gds
    native(campaign/'native-phase-sel-stem-positive-17')
    expected['baseline-observation']=put(campaign/'phase-sel-stem-readback-17/positive-native-observation.json',{})
    names=['positive',*[f'missing-via1-{i}' for i in range(4)],*[f'edge-open-{i}' for i in range(3)],*[f'missing-via2-{i}' for i in range(4)]]
    cases=[];readback=campaign/'phase-sel-complement-readback-18c'
    for name in names:
        source,gds=phase('phase-sel-complement-'+name+'-18c')
        job=native(campaign/('native-phase-sel-complement-'+name+'-18c'))
        expected['case-'+name]=gds
        expected['native-'+name]=job/'native/result.l2n'
        expected['observation-'+name]=put(readback/(name+'-native-observation.json'),{})
        put(readback/(name+'-summary.yaml'),{})
        cases.append({'case':name,'source':str(source),'native':str(job)})
    expected['matrix']=put(campaign/'phase-sel-complement-cases-18c.yaml',{'cases':cases})
    put(readback/'summary.yaml',{})
    phase_root=Path(cases[0]['source'])
    phase_rule=rules('phase-rules',phase_root/'master/cell.gds');expected['phase-rule']=phase_rule
    prep=campaign/'driver-preparation';native(prep/'job')
    capabilities={}
    for name in ('positive','negative'):
        fixture=put(campaign/('fixture-'+name)/'fixture.json',{})
        expected['capability-'+name]=fixture
        job=native(campaign/('fixture-native-'+name))
        capabilities[name]={'fixture':str(fixture),'job':str(job)}
    pdk_root=tmp_path/'pdk';pdk=pdk_root/'libs.tech/klayout/python/sg13g2'
    expected['pcell']=put(pdk/'device.py')
    expected['model']=put(pdk.parents[2]/'ngspice/models/model.lib')
    view=put(pdk_root/'views/real.spice');expected['cell-view']=view
    driver_root=campaign/'driver-current';old_driver=campaign/'driver-original'
    expected['driver-original']=put(old_driver/'driver.json',{'source_files':{'spice':'views/real.spice'}})
    put(driver_root/'driver.json',{'source_files':{'spice':'views/real.spice'},'rail_repair':{'source_driver_root':str(old_driver)}})
    driver_gds=put(driver_root/'driver.gds');driver_rule=rules('driver-rules',driver_gds)
    expected['driver-rule']=driver_rule
    put(prep/'preparation.json',{'capability':capabilities,'pdk_source':str(pdk_root)})
    source=campaign/'parent19'
    put(source/'phase-driver-parent.yaml',{'source_phase_root':str(phase_root),
        'phase_evidence':{'readback':str(readback),'main_core_result':str(phase_rule)},
        'driver_evidence':{'preparation':str(prep),'main_core_result':str(driver_rule)},'source_driver_root':str(driver_root)})
    put(source/'parent.gds');native19=native(campaign/'native19')
    expected['actual19-db']=native19/'native/result.l2n'
    assets=tmp_path/'assets';expected['layer-map']=put(assets/'SG13G2.xml')
    monkeypatch.setattr(layout_io,'ASSETS',assets)
    return SimpleNamespace(source=source,native=native19,pdk=pdk,expected=expected,checked=checked,
        unused=phase_root/'master/display-copy.yaml',profile_root=profile_root,ancestor_root=ancestor_root)


def test_actual_dependency_discovery_closure(dependency_graph):
    g=dependency_graph
    witness=parent._inspection_inputs(g.source,g.native,g.pdk)
    assert set(p.resolve() for p in g.expected.values())<=set(witness.files)
    assert set(g.checked)=={str(g.profile_root),str(g.ancestor_root)}
    assert g.unused.resolve() not in witness.files
    assert witness.size==sum(len(b) for b in witness.files.values())
    witness.current()


@pytest.mark.parametrize('boundary',('baseline-gds','case-missing-via1-2','case-missing-via2-3',
    'cell-view','profile-parent','driver-original','layer-map'))
def test_discovery_refuses_missing_referenced_input(dependency_graph,boundary):
    g=dependency_graph;g.expected[boundary].unlink()
    with pytest.raises((ValueError,FileNotFoundError)):
        parent._inspection_inputs(g.source,g.native,g.pdk)


@pytest.mark.parametrize('boundary',('actual19-db','native-edge-open-1','observation-positive',
    'baseline-observation','capability-negative','model','pcell','phase-rule','driver-rule','original-deck'))
def test_discovered_closure_rejects_later_changes(dependency_graph,boundary):
    g=dependency_graph;witness=parent._inspection_inputs(g.source,g.native,g.pdk)
    path=g.expected[boundary];data=path.read_bytes()
    path.write_bytes(bytes([data[0]^1])+data[1:])
    with pytest.raises(ValueError):witness.current()


@pytest.mark.parametrize('location',('root','member','ancestor'))
def test_reparse_attribute_refused_before_payload_read(tmp_path,monkeypatch,location):
    root=tmp_path/'tree';root.mkdir();file=root/'value';file.write_bytes(b'private')
    marked={'root':root,'member':file,'ancestor':tmp_path}[location]
    original=Path.lstat
    def lstat(path,*args,**kwargs):
        result=original(path,*args,**kwargs)
        if path==marked:return SimpleNamespace(st_mode=result.st_mode,st_file_attributes=0x400)
        return result
    monkeypatch.setattr(Path,'lstat',lstat)
    monkeypatch.setattr(parent._InspectionInputs,'_bytes',lambda *a:pytest.fail('No payload may be read through a reparse point'))
    with pytest.raises(ValueError,match='symlink/reparse'):
        parent._InspectionInputs().tree(root)


def test_real_symlink_refused_if_platform_supports_it(tmp_path):
    target=tmp_path/'outside';target.mkdir();(target/'private').write_bytes(b'private')
    root=tmp_path/'tree';root.mkdir()
    try:(root/'alias').symlink_to(target,target_is_directory=True)
    except OSError:pytest.skip('Host cannot create symlinks in this test context')
    with pytest.raises(ValueError,match='symlink/reparse'):
        parent._InspectionInputs().tree(root)


def test_profile_cycle_refused_before_semantic_recursive_validation(dependency_graph):
    g=dependency_graph
    # The toy parent points back to the original root. No production records
    # are edited, and cycle detection must precede validate_profile recursion.
    top=json.loads((g.profile_root/'profile.yaml').read_text())
    ancestor=json.loads((g.profile_root/'parent-profile.yaml').read_text())
    ancestor['family_semantics_parent']={'record':'return.yaml'}
    (g.profile_root/'parent-profile.yaml').write_text(json.dumps(ancestor))
    (g.ancestor_root/'return.yaml').write_text(json.dumps(top))
    with pytest.raises(ValueError,match='Cyclic inspection profile ancestry'):
        parent._inspection_inputs(g.source,g.native,g.pdk)
    assert g.checked==[]


def test_conflicting_profile_same_root_is_not_silently_deduplicated(dependency_graph):
    g=dependency_graph
    witness=parent._inspection_inputs(g.source,g.native,g.pdk)
    altered=json.loads((g.profile_root/'profile.yaml').read_text())
    altered['extra']='different record, same captured path'
    with pytest.raises(ValueError,match='Conflicting profile'):
        witness.profile(altered)


@pytest.mark.parametrize('reference',('../outside','/absolute','C:/elsewhere','..\\outside'))
def test_relative_reference_rejected_before_target_access(tmp_path,reference):
    with pytest.raises(ValueError,match='contained and relative'):
        parent._InspectionInputs.reference(tmp_path,reference)


@pytest.mark.parametrize('limit',('MAX_TREES','MAX_TOTAL_MEMBERS'))
def test_directory_metadata_aggregate_is_bounded(tmp_path,limit):
    (tmp_path/'member').write_bytes(b'source')
    witness=parent._InspectionInputs();setattr(witness,limit,0)
    with pytest.raises(ValueError,match='aggregate bound'):
        witness.tree(tmp_path)
    assert witness.files=={} and witness.trees=={}


def test_complete_driver_ancestry_cycle_is_rejected(dependency_graph):
    g=dependency_graph
    old=g.expected['driver-original'];value=json.loads(old.read_text())
    value['rail_repair']={'source_driver_root':str(old.parent)}
    old.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='Cyclic driver source chain'):
        parent._inspection_inputs(g.source,g.native,g.pdk)
