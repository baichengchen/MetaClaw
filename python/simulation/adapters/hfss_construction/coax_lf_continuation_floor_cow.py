"""Versioned owned-copy MinimumPasses leaf change before native OpenProject."""
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
from . import coax_lf_continuation as c,coax_lf_continuation_floor as old,quantities as q

require=c.require
write=old.write

@dataclass(frozen=True)
class FloorProof:
    project_path:str
    run_id:str
    original_source:dict
    evidence:dict


def prepare(simir,project,root,*,run_id,lineage):
    """Only a copied, not-yet-open project may change; every other byte stays."""
    from .coax_lf_checkpoint import checked_path,project_members_without_lock
    request=c.request(simir)
    require(request['action']==c.ACTION_V3,'Explicit COW action required')
    project=checked_path(project).resolve(strict=True);root=Path(root)
    donor=Path(request['source_run_root']).resolve(strict=True)/'project/CanonicalDesign.aedt'
    require(project!=donor and not project.is_relative_to(Path(request['source_run_root']).resolve())
        and type(lineage)is dict and lineage.get('schema')=='metaclaw.coax-lf-current-mesh-copy-lineage/1'
        and lineage.get('verified')is True and lineage.get('project_path')==str(project)
        and lineage.get('original_project_path')==str(donor)
        and lineage.get('query_run_id')==c.QUERY_RUN and lineage.get('original_native_run_id')==c.ORIGINAL_RUN
        and lineage.get('copied_without_ASOL_substitution')is True
        and lineage.get('protected_donor_byte_comparison',{}).get('verified')is True
        and lineage['protected_donor_byte_comparison'].get('members')==177
        and lineage.get('donor_protection',{}).get('active')is True
        and lineage['donor_protection'].get('write_delete_denied')is True
        and lineage['donor_protection'].get('original_root')==request['source_run_root'],
        'Actual protected same-copy lineage required before ANY COW mutation; donor/foreign paths forbidden')
    rows,locks=project_members_without_lock(project.parent)
    require(not locks and rows==lineage.get('copied_members'),'Actual closed copied roster differs from lineage')
    old._same_files(project,donor)
    root.mkdir(exist_ok=False)
    public=checked_path(project.parent/'CanonicalDesign.aedtresults/HFSSDesign1.asol')
    public_raw=public.read_bytes()
    require(0<len(public_raw)<=1024*1024,'Complete bounded public ASOL required before COW')
    (root/'public-ASOL-before.native').open('xb').write(public_raw)
    raw=project.read_bytes();require(0<len(raw)<=8*1024**2,'Bounded owned project required')
    require(project.name=='CanonicalDesign.aedt'and q.integer_equal(2,old._floor(project)),
        'Original donor minimum2 required')
    block=old._setup_block(project)
    matches=list(re.finditer(rb'(?m)^([\t ]*MinimumPasses=)2([\r]?$)',block))
    require(len(matches)==1 and raw.count(block)==1,'One exact native min2 leaf in one setup required')
    match=matches[0];changed=block[:match.start()]+match[1]+b'11'+match[2]+block[match.end():]
    expected=raw.replace(block,changed,1)
    require(len(expected)==len(raw)+1 and old.saved_setup_delta(block,changed)['other_controls_unchanged']is True,
        'Only the declared min2 to11 leaf may change')
    require(not locks and not any(v['path']in old.SYNC_MEMBERS for v in rows),
        'Closed owned copy before native Open required')
    selected=[];folder=root/'durable-before-open'
    for row in rows:
        if row['path'].startswith('CanonicalDesign.aedtresults/')and row['path']!='CanonicalDesign.aedtresults/HFSSDesign1.asol':
            source=checked_path(project.parent/row['path']);target=folder/row['path']
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target);old._same_files(source,target)
            selected.append(row)
    write(root/'cow-intent.json',dict(run_id=run_id,project_path=str(project.resolve()),
        schema='metaclaw.coax-lf-preopen-minimum-leaf/1',original_minimum_passes=2,continued_minimum_passes=11,
        native_EditSetup_calls=0,native_Open_attempted=False,all_original_cache_rows=selected))
    (root/'original-project.aedt').open('xb').write(raw)
    project.write_bytes(expected)
    require(project.read_bytes()==expected and old._setup_block(project)==changed,'Exact COW publication differs')
    return dict(root=str(root.resolve()),run_id=run_id,project_path=str(project.resolve()),
        before_setup=block.decode('utf-8-sig'),durable_rows=selected,
        selected_byte_exclusions=list(old.SYNC_MEMBERS)+['CanonicalDesign.aedtresults/HFSSDesign1.asol'],
        public_ASOL_separate_exact_comparison_required=True,
        copied_project_cow_delta_only=True,native_EditSetup_calls=0)


def validate(proof,simir,project):
    require(type(proof)is FloorProof and proof.project_path==str(Path(project).resolve())
        and q.source_values_equal(proof.original_source,old._physical_source(simir)),
        'Exact typed COW source/project proof required')
    e=proof.evidence
    require(e.get('schema')=='metaclaw.coax-lf-native-saved-preopen-floor/1'
        and e.get('run_id')==proof.run_id and e.get('project_path')==proof.project_path
        and e.get('actual_EditSetup_calls')==0 and type(e.get('actual_EditSetup_calls'))is int
        and e.get('copied_project_cow_delta_only')is True
        and e.get('native_Save_returned_true')is True
        and e.get('other_saved_setup_controls_unchanged')is True
        and e.get('durable_prefix_and_mesh',{}).get('verified')is True
        and e.get('public_ASOL_prefix',{}).get('verified')is True
        and e.get('native_error_fence',{}).get('accepted')is True
        and q.integer_equal(11,old._floor(project)), 'Uncached native saved11 and exact prefix proof required')
    return proof


def native_save(hfss,simir,project,prepared,*,backend,owned_pid,port):
    from .coax_lf_continuation_run import reopened_identity
    from .coax_lf_continuation_query import error_fence
    root=Path(prepared['root']);project=Path(project).resolve()
    require(prepared['project_path']==str(project)and prepared['native_EditSetup_calls']==0,
        'Same copied COW project required')
    evidence=dict(schema='metaclaw.coax-lf-native-saved-preopen-floor/1',run_id=prepared['run_id'],
        project_path=str(project),original_minimum_passes=2,continued_minimum_passes=11,
        actual_EditSetup_calls=0,copied_project_cow_delta_only=True,native_Save_returned_true=False,
        other_saved_setup_controls_unchanged=False,physical_qualified=False)
    try:
        with error_fence(hfss,backend,root/'native-save-errors')as fence:
            identity=reopened_identity(hfss,project,owned_pid=owned_pid,port=port,output=root/'native-identity.json')
            require(q.integer_equal(11,old._floor(project)),'Opened owned copy floor changed')
            require(hfss.save_project()is True,'Native Save of copied floor11 failed')
            evidence['native_Save_returned_true']=True
            after=old._setup_block(project)
            evidence['saved_setup_delta']=old.saved_setup_delta(prepared['before_setup'].encode('utf-8'),after)
            evidence['other_saved_setup_controls_unchanged']=True
            sync=old.resident_synchronization(project,identity,owned_pid=owned_pid,port=port,
                output=root/'sync-after-native-save.json')
            evidence['durable_prefix_and_mesh']=old.verify_snapshot(project,root/'durable-before-open',
                prepared['durable_rows'],resident_proof=sync)
            evidence['selected_byte_exclusions']=prepared['selected_byte_exclusions']
            public=project.parent/'CanonicalDesign.aedtresults/HFSSDesign1.asol'
            old._same_files(public,root/'public-ASOL-before.native')
            evidence['public_ASOL_prefix']=dict(verified=True,comparison='whole exact direct bytes',
                bytes=public.stat().st_size,unknown_native_metadata_drift_admitted=False,
                completed_partial_fields_matrices_source_maps_not_dropped=True)
        evidence['native_error_fence']=fence
        proof=FloorProof(str(project),prepared['run_id'],c.original_source(simir),evidence)
        return validate(proof,simir,project)
    except BaseException as error:
        evidence['failure']=dict(type=type(error).__name__,message=str(error));raise
    finally:write(root/'native-save-terminal.json',evidence)


def bind_native_prefix(lineage,observation,proof):
    """Reuse exact original reader outputs; historical numeric queries are not authority."""
    require(observation.get('accepted')is True and observation.get('native_error_fence',{}).get('accepted')is True,
        'Complete error-free current native query required')
    before=lineage['complete_prefix_observation']['blocks'];after=observation['blocks']
    a=before['raw-profile']['value']['observed'];b=after['raw-profile']['value']['observed']
    for key in('completed_passes','incomplete_passes','matrix_rows','recovery_rows'):
        require(a[key]==b[key],'Original independent native prefix changed before engine: '+key)
    require(b['completed_passes']==list(range(1,9)),'Only complete original1..8 admitted before engine')
    for key in('current-mesh','field-database'):
        require(before[key]['value']==after[key]['value'],'Original mesh/public field identity changed before engine')
    require(before['source-definition']['value']['cache']==after['source-definition']['value']['cache'],
        'Original source-owned cache definition changed')
    value=dict(verified=True,completed_prefix=list(range(1,9)),incomplete9_retained_not_fresh=True,
        independent_matrix_recovery_mesh_field_and_cache_source_unchanged=True,
        historical_error_bearing_numeric_values_used_as_authority=False,
        new_error_free_prefix_numeric_acquisition_required=True,public_ASOL=proof.evidence['public_ASOL_prefix'])
    proof.evidence['preengine_lineage_verified']=True
    return value
