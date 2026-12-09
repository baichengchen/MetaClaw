"""Closed min11 continuation setup edit and independent pre-engine proof.

The copied readers below retain the exact existing query/physics/setup gates.
Their only configured change is MinimumPasses=11 under this typed proof.
"""
from pathlib import Path
from copy import deepcopy
from dataclasses import dataclass
import json
import re
import shutil
import stat
from . import coax_lf_continuation as continuation,coax_lf_checkpoint as checkpoint
from . import coax_lf_checkpoint_run as query,coax_lf_expression as lf,quantities as q
from .coax_lf_checkpoint_run import (ObservationApp,ReadOnlyNative,strings,positive,
    validate_physical_nominal,observe_mesh,observe_mesh_v2,report,_profile,completed_pass_padding_context,write)
from .coax_lf_expression import source,_quantities,_codec
from .coax_saved_fields import _direct
from .coax_curvature import _scalars
from metaclaw_core.aedt_edit.document import AedtDocument

SETUP=checkpoint.SETUP
require=checkpoint.require
original_source=checkpoint.original_source
observe_mesh_assignments=checkpoint.observe_mesh_assignments


@dataclass(frozen=True)
class FloorProof:
    project_path: str
    run_id: str
    original_source: dict
    evidence: dict


def _setup_block(project):
    document=AedtDocument(Path(project).read_bytes())
    return document.block_bytes(('AnsoftProject','HFSSModel','AnalysisSetup','SolveSetups',SETUP))


def _floor(project):
    document=AedtDocument(Path(project).read_bytes())
    values=_scalars(document,('AnsoftProject','HFSSModel','AnalysisSetup','SolveSetups',SETUP))
    require(q.integer_equal(2,values.get('MinimumConvergedPasses'))
        and q.integer_equal(12,values.get('MaximumPasses')),
        'Original minimum-converged2/maximum12 controls changed')
    return values.get('MinimumPasses')


def _physical_source(simir):
    if checkpoint.selected(simir):return checkpoint.original_source(simir)
    if continuation.selected(simir):return continuation.original_source(simir)
    value=deepcopy(simir);value['metadata'].pop('canonical_design',None);return value


def validate_floor_proof(proof,simir,project):
    from .coax_lf_continuation_floor_cow import FloorProof as CowProof,validate as validate_cow
    if type(proof)is CowProof:return validate_cow(proof,simir,project)
    require(type(proof)is FloorProof and proof.project_path==str(Path(project).resolve())
        and type(proof.run_id)is str and proof.run_id
        and q.source_values_equal(proof.original_source,_physical_source(simir)),
        'Actual typed same-copy/source min11 edit proof required; cached props are not evidence')
    evidence=proof.evidence
    require(evidence.get('schema')=='metaclaw.coax-lf-owned-copy-min11-edit/1'
        and evidence.get('run_id')==proof.run_id and evidence.get('project_path')==proof.project_path
        and evidence.get('original_minimum_passes')==2 and evidence.get('continued_minimum_passes')==11
        and type(evidence.get('actual_EditSetup_calls'))is int and evidence['actual_EditSetup_calls']==1
        and evidence.get('native_EditSetup_return_type')=='NoneType'
        and evidence.get('native_Save_returned_true')is True
        and evidence.get('other_saved_setup_controls_unchanged')is True
        and q.integer_equal(11,_floor(project)),
        'Fresh uncached saved minimum11 plus the actual native edit/save proof required')
    return proof


def _plain(value,depth=0):
    from collections.abc import Mapping
    require(depth<=32,'Bounded native setup writer properties required')
    if isinstance(value,Mapping):
        require(len(value)<=1024 and all(type(k)is str for k in value),'Typed native setup property mapping required')
        return {k:_plain(v,depth+1)for k,v in value.items()}
    if type(value)in(list,tuple):
        require(len(value)<=4096,'Bounded native setup property list required')
        return [_plain(v,depth+1)for v in value]
    require(value is None or type(value)in(str,bool,int,float),'Unknown native setup writer object')
    if type(value)is float:require(q.finite_numeric(value),'Nonfinite native setup writer value')
    return value


def _tokens(raw):
    values=[]
    for text in raw.decode('utf-8-sig').splitlines():
        line=text.strip()
        if not line:continue
        prop=re.fullmatch(r'([A-Za-z][A-Za-z0-9_]*)\s*=\s*(.*)',line)
        values.append(('property',prop[1],prop[2])if prop else('structure',line))
    return values


def _literal(text):
    if text.startswith("'")and text.endswith("'"):return lf._codec().decode_quotes_once(text[1:-1])
    return text


def saved_setup_delta(before,after):
    a=_tokens(before);b=_tokens(after);require(len(a)==len(b),'Native edit changed setup structure/roster')
    dimensions={'Frequency':'frequency','RangeStart':'frequency','RangeEnd':'frequency','RangeStep':'frequency',
        'Delta':'dimensionless','MaxDeltaS':'dimensionless','MaxConvergenceDelta':'dimensionless',
        'MaxConvergeValue':'dimensionless','PortAccuracy':'dimensionless','PercentRefinement':'dimensionless',
        'Target':'dimensionless'}
    changed=0
    for left,right in zip(a,b):
        require(left[:2]==right[:2],'Native edit changed a setup property/reference/child identity')
        if left[0]=='structure':require(left==right,'Opaque native setup context changed');continue
        key=left[1];x=_literal(left[2]);y=_literal(right[2])
        if key=='MinimumPasses':
            require(q.integer_equal(2,x)and q.integer_equal(11,y),'Only the exact2ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢11 minimum is admitted');changed+=1
        elif key=='Intrinsics':lf.check_intrinsics(x);lf.check_intrinsics(y)
        elif key=='UseCacheFor':require(lf.validate_cache_modes(x)==lf.validate_cache_modes(y),'Cache Pass/Freq modes changed')
        elif key in dimensions:
            dimension=dimensions[key]
            require(q.quantities_equal(x,y,dimension=dimension,
                default_unit='Hz'if dimension=='frequency'else'',allow_unit_conversion=True),
                'Native setup quantity changed beyond the declared floor: '+key)
        else:require(left[2]==right[2],'Native setup reference, enum, identity or other value changed: '+key)
    require(changed==1,'Exactly one saved MinimumPasses edit required')
    return dict(original_minimum_passes=2,continued_minimum_passes=11,other_controls_unchanged=True,
        physical_literal_comparison='shared finite dimension/unit parser; configuration tolerance policy unchanged')


def _same_files(a,b):
    with Path(a).open('rb')as first,Path(b).open('rb')as second:
        while True:
            x=first.read(1024*1024);y=second.read(1024*1024)
            require(x==y,'Original current-mesh/cached-result bytes changed before engine')
            if not x:return


@dataclass(frozen=True)
class ResidentSynchronization:
    project_path: str
    owned_pid: int
    port: int
    native_identity: dict
    records: list


SYNC_MEMBERS=(
    'CanonicalDesign.aedtresults/.HFSSDesign1.asol.semaphore',
    'CanonicalDesign.aedtresults/.HFSSDesign1.asol_priv.semaphore',
)


def _sync_metadata(project,relative):
    from .coax_lf_checkpoint import checked_path
    require(relative in SYNC_MEMBERS,'Exact two native synchronization identities only')
    path=checked_path(Path(project).parent/relative)
    try:info=path.lstat()
    except FileNotFoundError:return dict(path=relative,present=False)
    facts=dict(mode=info.st_mode,size=info.st_size,links=info.st_nlink,
        device=info.st_dev,inode=info.st_ino,mtime_ns=info.st_mtime_ns,
        file_attributes=getattr(info,'st_file_attributes',0),
        reparse_tag=getattr(info,'st_reparse_tag',0))
    if not(stat.S_ISREG(info.st_mode)and info.st_nlink==1 and info.st_size==0
        and not path.is_symlink()and not facts['file_attributes']&0x400):
        error=ValueError('Owned native synchronization file must be fresh regular/single-link/nonreparse/zero-byte')
        error.synchronization_metadata=dict(path=relative,present=True,metadata=facts)
        raise error
    return dict(path=relative,present=True,metadata=facts)


def resident_synchronization(project,identity,*,owned_pid,port,output=None):
    project=Path(project).resolve(strict=True)
    raw=dict(schema='metaclaw.coax-lf-resident-synchronization/1',project_path=str(project),
        owned_pid=owned_pid,port=port,native_identity=deepcopy(identity),records=[],verified=False)
    try:
        require(type(owned_pid)is int and owned_pid>0 and type(port)is int and 0<port<65536
        and type(identity)is dict and identity.get('verified')is True
        and identity.get('native_getters_are_project_identity_authority')is True
        and identity.get('cached_wrapper_alone_admitted')is False
        and identity.get('expected_project')==str(project)
        and identity.get('actual_native_project_directory')==str(project.parent)
        and identity.get('actual_results_directory')==str(project.parent/'CanonicalDesign.aedtresults')
        and type(identity.get('actual_pid'))is int and identity['actual_pid']==owned_pid
        and type(identity.get('actual_port'))is int and identity['actual_port']==port,
            'Exact uncached resident owned project/PID/port proof required for synchronization metadata')
        for name in SYNC_MEMBERS:raw['records'].append(_sync_metadata(project,name))
        raw['verified']=True
        return ResidentSynchronization(str(project),owned_pid,port,deepcopy(identity),raw['records'])
    except BaseException as error:
        if getattr(error,'synchronization_metadata',None)is not None:raw['records'].append(error.synchronization_metadata)
        raw['failure']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        if output is not None:write(output,raw)


def synchronization_record(proof,project):
    require(type(proof)is ResidentSynchronization and proof.project_path==str(Path(project).resolve()),
        'Typed resident synchronization proof required; generic filename exception forbidden')
    expected=resident_synchronization(project,proof.native_identity,owned_pid=proof.owned_pid,port=proof.port)
    require(expected.records==proof.records,'Fresh native synchronization metadata changed during snapshot boundary')
    return dict(schema='metaclaw.coax-lf-resident-synchronization/1',project_path=proof.project_path,
        owned_pid=proof.owned_pid,port=proof.port,native_identity=proof.native_identity,records=proof.records,
        synchronization_bytes_not_durable_cache_payload=True,all_files_counted_by_storage_guard=True,
        closed_project_absence_required=True)


def require_synchronization_absent(project,*,output):
    """Filesystem-only post-CloseProject observation; never deletes a lock."""
    project=Path(project).resolve(strict=True)
    raw=dict(schema='metaclaw.coax-lf-closed-synchronization/1',project_path=str(project),
        exact_relative_paths=list(SYNC_MEMBERS),records=[],absent=False)
    try:
        for name in SYNC_MEMBERS:raw['records'].append(_sync_metadata(project,name))
        require(all(v['present']is False for v in raw['records']),
            'Owned native synchronization files must be absent after actual project/API close')
        raw['absent']=True;return raw
    except BaseException as error:
        if getattr(error,'synchronization_metadata',None)is not None:raw['records'].append(error.synchronization_metadata)
        raw['failure']=dict(type=type(error).__name__,message=str(error));raise
    finally:write(output,raw)


def _sync_roster(rows,sync):
    actual={v['path']for v in rows if v['path']in SYNC_MEMBERS}
    expected={v['path']for v in sync['records']if v['present']is True}
    require(actual==expected and all(v['bytes']==0 for v in rows if v['path']in SYNC_MEMBERS),
        'Exact fresh resident synchronization inventory differs from native-bound metadata')


def snapshot_results(project,folder,*,resident_proof):
    from .coax_lf_checkpoint import project_members_without_lock,checked_path
    project=Path(project).resolve();sync=synchronization_record(resident_proof,project)
    rows,_=project_members_without_lock(project.parent)
    _sync_roster(rows,sync)
    require(sum(v['bytes']for v in rows)<=256<<20,'Bounded pre-engine cached-result snapshot required')
    folder=Path(folder);folder.mkdir(exist_ok=False);selected=[]
    audit=dict(whole_unfiltered_before_roster=rows,resident_synchronization=sync,byte_snapshot_completed=False)
    write(folder.parent/'cached-results-before-roster.json',audit)
    for row in rows:
        if not row['path'].startswith('CanonicalDesign.aedtresults/')or row['path']=='CanonicalDesign.aedtresults/HFSSDesign1.asol':continue
        if row['path']in SYNC_MEMBERS:
            require(any(v['path']==row['path']and v['present']is True for v in sync['records']), 'Fresh resident synchronization row missing')
            continue
        source=checked_path(project.parent/row['path']);target=folder/row['path']
        require(source.stat().st_nlink==1,'Cached-result hardlink forbidden')
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target);_same_files(source,target)
        selected.append(row)
    audit.update(byte_snapshot_completed=True,durable_snapshot_rows=selected)
    write(folder.parent/'cached-results-snapshot-terminal.json',audit)
    return selected


def verify_snapshot(project,folder,rows,*,resident_proof):
    from .coax_lf_checkpoint import project_members_without_lock
    sync=synchronization_record(resident_proof,project)
    current,_=project_members_without_lock(Path(project).parent)
    _sync_roster(current,sync)
    selected=[v for v in current if v['path'].startswith('CanonicalDesign.aedtresults/')
        and v['path']!='CanonicalDesign.aedtresults/HFSSDesign1.asol'and v['path']not in SYNC_MEMBERS]
    actual={v['path']:v for v in selected};old={v['path']:v for v in rows}
    require(all(actual.get(name)==row for name,row in old.items()),
        'Native floor edit removed/renumbered original cached-result members')
    for row in selected:
        path=Path(project).parent/row['path']
        require(path.stat().st_nlink==1,'Cached result hardlink forbidden')
    for row in rows:_same_files(Path(project).parent/row['path'],Path(folder)/row['path'])
    return dict(verified=True,files=len(rows),bytes=sum(v['bytes']for v in rows),
        resident_synchronization=sync,whole_unfiltered_after_roster=current,
        complete_after_roster=selected,new_members=[row for row in selected if row['path']not in old],
        new_members_credited_as_fresh_solutions=False,
        comparison='direct1MiB-chunks; no data reimport/graft or cached accepted counters')


def apply_min11(hfss,simir,project,root,*,backend,run_id,owned_pid,port):
    """The sole write is official EditSetup; independent saved data proves its effect."""
    from .coax_lf_continuation_run import reopened_identity
    request=continuation.request(simir)
    require(request['action']==continuation.ACTION_V2
        and request['original_minimum_passes']==2 and request['continued_minimum_passes']==11,
        'Only the explicit version2 min11 continuation may edit an owned copy')
    root=Path(root);root.mkdir(exist_ok=False);project=Path(project).resolve()
    identity=reopened_identity(hfss,project,owned_pid=owned_pid,port=port,output=root/'before-native-project-identity.json')
    resident_before=resident_synchronization(project,identity,owned_pid=owned_pid,port=port,output=root/'resident-sync-before.json')
    require(q.integer_equal(2,_floor(project)),'Actual donor copy must begin with native minimum2')
    before=_setup_block(project);(root/'setup-before.native').write_bytes(before)
    snapshot=root/'cached-results-before';files=snapshot_results(project,snapshot,resident_proof=resident_before)
    setup=hfss.get_setup(SETUP);require(setup is not None and setup.name==SETUP,'Actual existing setup writer required')
    props=_plain(setup.props)
    require(q.integer_equal(2,props.get('MinimumPasses'))and q.integer_equal(2,props.get('MinimumConvergedPasses'))
        and q.integer_equal(12,props.get('MaximumPasses')),'Writer metadata must agree with the actual original setup')
    wanted=deepcopy(props);wanted['MinimumPasses']=11
    arguments=setup._setup_dict_to_arg(props=wanted)
    evidence=dict(schema='metaclaw.coax-lf-owned-copy-min11-edit/1',run_id=run_id,project_path=str(project),
        original_minimum_passes=2,continued_minimum_passes=11,actual_EditSetup_calls=0,
        write_arguments=arguments,cached_properties_used_only_to_build_writer=True,
        resident_synchronization_before=synchronization_record(resident_before,project),
        native_Save_returned_true=False,other_saved_setup_controls_unchanged=False,
        original_constructor_receipt_fabricated=False,physical_qualified=False)
    write(root/'edit-intent.json',evidence)
    errors=backend.solver_error_message_snapshot(hfss)
    try:
        evidence['actual_EditSetup_calls']=1
        returned=hfss.odesign.GetModule('AnalysisSetup').EditSetup(SETUP,arguments)
        evidence.update(native_EditSetup_return_type=type(returned).__name__,native_EditSetup_return_representation=repr(returned))
        require(returned is None,'Official native EditSetup void return required; failed/unknown return refused')
        evidence['native_Save_returned_true']=hfss.save_project()is True
        require(evidence['native_Save_returned_true'],'Owned copied project native Save failed')
        identity=reopened_identity(hfss,project,owned_pid=owned_pid,port=port,output=root/'after-native-project-identity.json')
        resident_after=resident_synchronization(project,identity,owned_pid=owned_pid,port=port,output=root/'resident-sync-after.json')
        after=_setup_block(project);(root/'setup-after.native').write_bytes(after)
        evidence['saved_setup_delta']=saved_setup_delta(before,after)
        require(q.integer_equal(11,_floor(project)),'Uncached saved native minimum11 required')
        evidence['cached_result_bytes']=verify_snapshot(project,snapshot,files,resident_proof=resident_after)
        require(not backend.solver_message_delta(errors,backend.solver_error_message_snapshot(hfss)),
            'Fresh native error after EditSetup/Save is fatal')
        evidence['other_saved_setup_controls_unchanged']=True
        proof=FloorProof(str(project),run_id,continuation.original_source(simir),evidence)
        validate_floor_proof(proof,simir,project);return proof
    except BaseException as error:
        evidence['failure']=dict(type=type(error).__name__,message=str(error));raise
    finally:write(root/'edit-terminal.json',evidence)


def preserve_preengine(before,after,proof):
    require(type(proof)is FloorProof and before['accepted']is True and after['accepted']is True,
        'Complete independent pre/post-edit observations required')
    a=before['blocks'];b=after['blocks']
    require(set(a)==set(b)and all(v['accepted']is True for v in a.values())and all(v['accepted']is True for v in b.values()),
        'Every original source/mesh/field/cache/matrix observation remains mandatory')
    left=a['raw-profile']['value']['observed'];right=b['raw-profile']['value']['observed']
    for key in ('completed_passes','incomplete_passes','matrix_rows','recovery_rows'):
        require(left[key]==right[key],'Native edit invalidated or renumbered the original prefix: '+key)
    require(left['completed_passes']==list(range(1,9)), 'Exactly original complete1..8 required before engine')
    for key in ('current-mesh','field-database'):
        require(a[key]['value']==b[key]['value'],'Current mesh/body/field identity changed before engine')
    require(a['cache-history']['value']['loss_w']==b['cache-history']['value']['loss_w'],
        'All8 original TrueSI cache values must be preserved exactly')
    for key in ('matrix-0','matrix-1'):
        require(set(a[key]['value'])==set(b[key]['value']),'Original matrix expression roster changed')
        for name in a[key]['value']:
            for component in ('real','imaginary'):
                require(a[key]['value'][name][component]==b[key]['value'][name][component],
                    'Original native matrix changed before engine')
    return dict(verified=True,completed_prefix=list(range(1,9)),incomplete9_retained_not_fresh=True,
        desired_native_minimum_passes=11,native_Analyze_called=False,physical_qualified=False)


def _verify_reopened_sweeps_floor11(hfss,simir,project,records,*,floor_proof,phase):
    validate_floor_proof(floor_proof,simir,project)
    study=simir['studies'][0];analysis=hfss.odesign.GetModule('AnalysisSetup')
    require(list(analysis.GetSetups())==[study['id']]
        and list(analysis.GetSweeps(study['id']))==[v['name']for v in study['sweeps']],
        'Actual reopened native setup/sweep roster differs')
    result=verify_saved_setup_records_floor11(simir,project,records,floor_proof=floor_proof)
    result['native_reopen_verified']=phase=='fresh_reopen_after_analyze'
    result['actual_readback_phase']=phase;result['uncached_analysis_setup_roster_verified']=True
    return result


def verify_saved_setup_records_floor11(simir, project_path, records, *, floor_proof):
    """LF-only native MultiFrequency proof; ordinary setup reader is unchanged."""
    validate_floor_proof(floor_proof,simir,project_path)
    source(simir)
    from . import setups
    from .canonical_design import file_record
    from metaclaw_core.aedt_edit.document import AedtDocument
    path=Path(project_path);raw=path.read_bytes();document=AedtDocument(raw)
    name=simir['studies'][0]['id'];nodes=setups._saved_setup_tree(raw)
    require(isinstance(records,list)and len(records)==1 and records[0].get('setup')==name
        and set(nodes)=={name},'One exact LF source/native setup required')
    record=records[0];actual=nodes[name]['properties']
    from . import coax_coupling
    normalized=coax_coupling.normalized_dual_sweeps(simir['studies'][0])
    expected_sweeps=[]
    for spec in normalized:
        expected_sweep={key:value for key,value in spec.items()if key!='valid'}
        expected_sweep['setup']=name
        if spec['sweep_type']=='Interpolating':
            expected_sweep.pop('unit')
            expected_sweep.update(closed_interpolation_policy=coax_coupling.DUAL_POLICY,
                native_range_encoding='adjacent_linear_step_endpoint_union',interpolation_tolerance_percent=.1,
                maximum_basis_solutions=16,output_points_are_direct_fullfield_solves=False)
        expected_sweeps.append(expected_sweep)
    observed_sweeps=record.get('frequency_sweeps')
    require(isinstance(observed_sweeps,list)and len(observed_sweeps)==len(expected_sweeps),
        'Complete source-bound LF sweep record roster required')
    q=_quantities()
    for observed,wanted in zip(observed_sweeps,expected_sweeps):
        require(isinstance(observed,dict)and set(observed)==set(wanted),'LF sweep source record fields differ')
        for key,value in wanted.items():
            if key=='frequencies_hz':
                matched=isinstance(observed[key],list)and len(observed[key])==len(value)and all(
                    q.quantities_equal(left,right,dimension='frequency',default_unit='Hz',allow_unit_conversion=True)
                    for left,right in zip(value,observed[key]))
            elif type(value)is bool:matched=observed[key]is value
            elif type(value)is int:matched=q.integer_equal(value,observed[key])
            elif type(value)is float:matched=q.quantities_equal(value,observed[key],dimension='dimensionless')
            else:matched=observed[key]==value
            require(matched,'LF sweep source record differs from admitted SimIR: '+key)
    expected={'Frequency':record['frequency_expression'],**record['setup_policy']['expected_props']}
    frozen=dict(Frequency='14.01GHz',MaxDeltaS=1e-5,MinimumPasses=11,MinimumConvergedPasses=2,
        MaximumPasses=12,PercentRefinement=20,BasisOrder=2,PortAccuracy=.25)
    require(set(expected)==set(frozen)and all(setups._property_matches(key,expected[key],value)
        for key,value in frozen.items()),'Original LF source S/basis/pass/port policy changed')
    require(actual.get('SolveType')=='MultiFrequency'and not {'Frequency','MaxDeltaS','MaxDeltaE'}.intersection(actual),
        'Closed native multi-frequency setup requires AdaptAt convergence, no conflicting direct metric')
    entries=_codec().adaptive_entries(document,('AnsoftProject','HFSSModel','AnalysisSetup','SolveSetups',name),quantities=_quantities())
    remaining={key:value for key,value in expected.items()if key not in {'Frequency','MaxDeltaS'}}
    require(all(setups._property_matches(key,actual.get(key),value)for key,value in remaining.items()),
        'Actual LF basis/pass/refinement/port properties differ')
    sweeps=setups._verify_saved_sweeps(record,nodes[name])
    return dict(schema='metaclaw.saved-hfss-LF-multifrequency-setup-properties/1',verified=True,
        path=str(path.resolve()),sha256=file_record(path)['sha256'],
        setups=[dict(setup=name,expected_props=expected,saved_props={key:actual.get(key)for key in remaining},
            saved_adaptive_entries=entries,direct_Frequency_MaxDeltaS_properties_fabricated=False,
            saved_convergence_properties=dict(MultipleAdaptiveFreqsSetup=entries),
            convergence_criterion_receipt=record['setup_policy'].get('convergence_criterion_receipt'),
            frequency_sweeps=sweeps,complete_source_sweep_binding_verified=True,verified=True)],
        evidence='Native repeatedAdaptAt plus all original otherprops and complete sweeps',
        native_reopen_verified=False,convergence_verified=False,source_modified=False)


def physics_floor11(hfss, simir, project, output, *, backend, floor_proof, phase):
    """Complete inherited physical controls, observed without creating records."""
    from . import coax_coupling as coax, coax_resume, coax_curvature, mesh_operations
    from . import quantities as q
    require(phase in {'saved_before_reopen','fresh_reopen_after_analyze'},'Explicit actual min11 readback phase required')
    validate_floor_proof(floor_proof,simir,project)
    original = original_source(simir)
    names = hfss.oeditor.GetMatchedObjectName('*')
    wanted = {'inner_conductor','outer_conductor','dielectric','port_in','port_out'}
    require(type(names) in (tuple,list) and len(names) == 5 and set(names) == wanted,
        'Exact uncached inherited object roster required')
    objects = {name:[name] for name in wanted}
    records = [dict(excitation_id=p,boundary_name=p,readback_verified=False) for p in ['P1','P2']]
    ports = coax.aperture_geometry(hfss,simir,objects,quantities=q,port_records=records,
        observing_existing_ports=True)
    boundaries = hfss.odesign.GetModule('BoundarySetup')
    require(list(boundaries.GetBoundaries()) == [] and list(boundaries.GetExcitations())
        == ['P1:1','Wave Port','P2:1','Wave Port'], 'Foreign boundary/source roster')
    sweeps = []
    for spec in coax.normalized_dual_sweeps(original['studies'][0]):
        row = {k:v for k,v in spec.items() if k != 'valid'}
        row['setup'] = SETUP
        if row['sweep_type'] == 'Interpolating':
            row.pop('unit')
            row.update(closed_interpolation_policy=coax.DUAL_POLICY,
                native_range_encoding='adjacent_linear_step_endpoint_union',interpolation_tolerance_percent=.1,
                maximum_basis_solutions=16,output_points_are_direct_fullfield_solves=False)
        sweeps.append(row)
    setup_records = [dict(setup=SETUP,frequency_expression='14.01GHz',setup_policy={'expected_props':dict(
        MaxDeltaS=1e-5,MinimumPasses=11,MinimumConvergedPasses=2,MaximumPasses=12,
        PercentRefinement=20,BasisOrder=2,PortAccuracy=.25)},frequency_sweeps=sweeps)]
    mesh_specs = backend.mesh_refinement_specs(original['studies'][0],original,original['units']['length'])
    mesh=[];assignments=[]
    for spec in mesh_specs:
        name=spec['target_node'];identifier=hfss.oeditor.GetObjectIDByName(name)
        require(q.integer_equal(int(identifier),identifier) and int(identifier)>0,'Native mesh object identity absent')
        assignments.append(dict(name=spec['name'],assignment_names=[name],expected_assignment_id_tokens=[str(identifier)]))
        mesh.append(dict(name=spec['name'],inside_selection=spec['inside_selection'],
            maximum_elements=spec['maximum_elements'],maximum_length=spec['maximum_length_expr'],
            maximum_length_parameterized=False))
    native_mesh={'operations':assignments}
    return dict(verified=True,ports=ports,
        geometry_materials=coax.material_and_geometry(hfss,original,objects,quantities=q,apply_surface=False),
        constitutive=coax_resume.observe_scalar_materials(hfss,original,backend),
        setup_sweeps=_verify_reopened_sweeps_floor11(hfss,original,project,setup_records,floor_proof=floor_proof,phase=phase),
        saved_mesh=mesh_operations.verify_saved_mesh(project,mesh,native_mesh),
        live_mesh=observe_mesh_assignments(hfss,native_mesh),
        curvature=coax_curvature.verify_saved(original,project,phase=phase))


def observe_floor11(hfss, simir, project, root, *, proof, backend, floor_proof, owner_run_id=None):
    validate_floor_proof(floor_proof,simir,project)
    version=checkpoint.observation_version(simir)
    require(version==3,'Min11 observation uses only the already qualified TrueSI codec')
    require(floor_proof.run_id==owner_run_id,'Actual min11 proof belongs to this exact new owner run')
    if version in(2,3):
        checkpoint.require(type(owner_run_id)is str and owner_run_id and owner_run_id!=checkpoint.ORIGINAL_RUN,
            'Actual new observation owner run ID required')
    """All raw blocks survive independent failures; no error-to-empty defaults."""
    root = Path(root); root.mkdir(parents=True, exist_ok=False)
    ledger = []; hfss = ObservationApp(hfss,ledger)
    result = dict(schema='metaclaw.coax-lf-min11-preAnalyze-observation/1',
        project_path=str(Path(project).resolve()), accepted=False, observation_only=True,
        continuation_authorized=False, physical_qualified=False, checkpoint_usable=False,
        ordinary_solve_success=False,convergence_verified=False,blocks={})
    if version in(2,3):result['run_id']=owner_run_id
    def block(name, operation):
        try:
            value = operation(); result['blocks'][name] = dict(accepted=True, value=value)
        except BaseException as error:
            result['blocks'][name] = dict(accepted=False, error_type=type(error).__name__, message=str(error))
            if not isinstance(error,Exception):
                write(root/(name+'.json'),result['blocks'][name])
                write(root/'native-calls-cancelled.json',ledger)
                write(root/'observation-cancelled.json',result)
                raise
        write(root / (name+'.json'), result['blocks'][name])
    def paths():
        native = ReadOnlyNative(hfss.oproject, ledger)
        path = Path(str(native.GetPath())).resolve()
        checkpoint.require(path == Path(project).resolve().parent
            and native.GetName() == 'CanonicalDesign'
            and Path(hfss.results_directory).resolve() == path/'CanonicalDesign.aedtresults'
            and path != Path(proof['original_project_path']).resolve().parent, 'Loaded copied native paths differ')
        return dict(project_directory=str(path), results_directory=str(hfss.results_directory))
    block('loaded-paths', paths)
    if not result['blocks']['loaded-paths']['accepted']:
        write(root/'native-calls.json',ledger)
        write(root/'observation.json', result)
        raise ValueError('Copied native path gate refused')
    block('physics', lambda: physics_floor11(hfss, simir, project, root/'physics',backend=backend,floor_proof=floor_proof,phase='saved_before_reopen'))
    block('source-definition', lambda: checkpoint.saved_source(simir, project, hfss, root))
    native = ReadOnlyNative(hfss.osolution, ledger)
    solution = checkpoint.SETUP+':LastAdaptive'
    def available():
        nominal=hfss.odesign.GetNominalVariation()
        if version==1:checkpoint.require(nominal=='','Physical nominal variation changed')
        else:nominal=validate_physical_nominal(hfss,nominal)
        names = strings(native.GetValidISolutionList(False))
        checkpoint.require(solution in [v.replace(' : ', ':') for v in names], 'LastAdaptive native solution absent')
        variations = strings(native.GetAvailableVariations(solution))
        solved = strings(native.ListVariations(solution))
        checkpoint.require('' in variations and '' in solved, 'Physical nominal solved variation absent')
        positive(native.HasFields(solution, '')); positive(native.HasMatrixData(solution, ''))
        return dict(solutions=names, available_variations=variations, solved_variations=solved,
            HasFields=1, HasMatrixData=1,nominal_variation_observation=nominal)
    block('native-solutions', available)
    expected = dict(total_tets=41821, body_tets={0:8601, 6:4158, 26:23829, 46:5233})
    def mesh():
        path = root/'native-mesh.ms'
        ReadOnlyNative(hfss.odesign, ledger).ExportMeshStats(checkpoint.SETUP, '', str(path), False)
        return observe_mesh(path, expected) if version==1 else observe_mesh_v2(path,project)
    block('current-mesh', mesh)
    block('field-database', lambda: checkpoint.field_database(project)if version==1
        else checkpoint.field_database(project,observation_version=version))
    for index, frequency in enumerate(['100MHz', '14.01GHz']):
        def matrix(frequency=frequency, index=index):
            folder = root/('matrix-'+str(index)); folder.mkdir()
            values = {}
            for expression in ['S(1,1)','S(1,2)','S(2,1)','S(2,2)']:
                raw, context = report(hfss, expression, 'Modal Solution Data', solution, folder,
                    frequency=frequency,observation_version=version)
                checkpoint.require(len(raw['real_values']) == 1 and raw['native_unit'] in ('', '1'),
                    'One dimensionless native S coefficient required')
                values[expression] = dict(real=raw['real_values'], imaginary=raw['imaginary_values'], context=context)
            return values
        block('matrix-'+str(index), matrix)
    if version in(2,3):
        block('raw-profile',lambda:_profile(hfss,project,root,partial=True,run_id=owner_run_id))
    def cache():
        folder = root/'cache'; folder.mkdir()
        solution = checkpoint.SETUP+' : AdaptivePass'
        if version in(2,3):
            source=result['blocks']['source-definition']
            checkpoint.require(source['accepted'],'Independent native cache/source definition required')
            if version==3:
                checkpoint.require(result['blocks']['physics']['accepted'],
                    'Verified source physics required before native SI power query')
            binding=source['value']['cache']
            offered=lf.cache_quantities(hfss,solution,'Expression Cache',binding,folder/'offered.json')
            expression=offered[0]
            def padding_context():
                native_profile=result['blocks']['raw-profile']
                checkpoint.require(native_profile['accepted'],'Independent actual native profile refused')
                return completed_pass_padding_context(native_profile['value']['observed'],
                    (root/'native-adaptive.conv').read_text(encoding='utf-8-sig'))
            raw,context=report(hfss,expression,'Modal Solution Data',solution,folder,
                frequency='100MHz',passes=True,observation_version=version,padding_context_provider=padding_context)
            checkpoint.require(all(v==0 for v in raw['imaginary_values']),'Real native cache values required')
            value=lf.explicit_loss(raw,context,si_storage_context=lf.SI_POWER_STORAGE if version==3 else None)
            value.update(source_cache=binding,native_expression=expression,convergence_qualified=False)
            if 'native_pass_padding'in raw:value['native_pass_padding']=raw['native_pass_padding']
            return value
        offered = lf.report_quantities(hfss, 'Expression Cache', solution, folder/'offered.json')
        checkpoint.require(offered.count(lf.EXPRESSION) == 1, 'Source-owned native cache unavailable')
        raw, context = report(hfss, lf.EXPRESSION, 'Expression Cache', solution, folder,
            frequency='100MHz', passes=True)
        checkpoint.require(len(raw['pass_values']) == 8
            and all(q.integer_equal(i+1,v) for i,v in enumerate(raw['pass_values']))
            and all(v == 0 for v in raw['imaginary_values']), 'Exact eight completed real cache rows required')
        powers = [q.parse_quantity(str(v)+raw['native_unit'], dimension='power') for v in raw['real_values']]
        checkpoint.require(all(v is not None and v[0]*v[3] > 0 and math.isfinite(v[0]*v[3]) for v in powers),
            'Explicit positive native cache W units required')
        return dict(loss_w=[v[0]*v[3] for v in powers], context=context, convergence_qualified=False)
    block('cache-history', cache)
    def common_scalar():
        folder=root/'resident-common';folder.mkdir()
        if version==3:
            checkpoint.require(result['blocks']['physics']['accepted']
                and result['blocks']['source-definition']['accepted'],
                'Verified native source expression and physics required before SI power query')
        raw,context=report(hfss,lf.EXPRESSION,'Fields',solution,folder,frequency='100MHz',
            observation_version=3 if version==3 else 1)
        checkpoint.require(len(raw['real_values'])==1 and raw['imaginary_values']==[0],
            'One real native common loss required')
        if version in(2,3):
            value=lf.explicit_loss(raw,context,si_storage_context=lf.SI_POWER_STORAGE if version==3 else None)
            value['PP_setters_called']=False
            return value
        value=q.parse_quantity(str(raw['real_values'][0])+raw['native_unit'],dimension='power')
        checkpoint.require(value is not None and value[0]*value[3]>0 and math.isfinite(value[0]*value[3]),
            'Positive explicitly unit-bound common W scalar required')
        return dict(loss_w=value[0]*value[3],context=context,PP_setters_called=False)
    block('resident-common',common_scalar)
    if version==1:block('raw-profile',lambda:_profile(hfss,project,root))
    write(root/'native-calls.json', ledger)
    result['accepted'] = all(v['accepted'] for v in result['blocks'].values())
    if version in(2,3):
        result['query_contract_complete']=result['accepted']
        result['unqualified_observations']=[k for k,v in result['blocks'].items()
            if v.get('accepted') and (v['value'].get('physical_unit_qualified')is False
                or k=='raw-profile')]
    result['minimum_passes_control']=floor_proof.evidence
    write(root/'observation.json', result)
    return result
