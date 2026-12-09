import stat
import zipfile
from copy import deepcopy
import pytest
from metaclaw_core import rfdesign, yaml_io
from metaclaw_core.rfdesign.archive import inspect_archive, write_archive


def test_relocated_draft_roundtrip_and_identity(tmp_path):
    project=rfdesign.create_project()
    bundle=rfdesign.export_bundle(project,[rfdesign.evaluate_beam_analytical(project,{'register_word':0x8001,'target':{'theta_rad':0,'phi_rad':0}})])
    path=tmp_path/'space Ω'/'array.zip'
    manifest=write_archive(bundle,path)
    moved=tmp_path/'moved.zip';path.rename(moved)
    result=inspect_archive(moved)
    assert result['reopened']['project']==project
    assert result['manifest']==manifest and manifest['delivery_state']=='draft'
    assert result['reopened']['evaluations']==bundle['evaluations']
    with pytest.raises(rfdesign.RfDesignError,match='destination exists'):
        write_archive(bundle,moved)


def test_cancel_never_publishes_or_leaves_partial(tmp_path):
    path=tmp_path/'cancel.zip'
    with pytest.raises(rfdesign.RfDesignError,match='cancelled'):
        write_archive(rfdesign.export_bundle(rfdesign.create_project()),path,cancel_check=lambda:True)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('name', ['../escape','/absolute','C:/drive','normal/../escape','nested//escape'])
def test_rejects_unsafe_archive_members_without_extraction(tmp_path,name):
    path=tmp_path/'bad.zip'
    with zipfile.ZipFile(path,'w') as z:z.writestr(name,'data')
    with pytest.raises(rfdesign.RfDesignError,match='unsafe'):
        inspect_archive(path)


def test_symlink_and_expansion_ceiling_rejected(tmp_path,monkeypatch):
    path=tmp_path/'link.zip';info=zipfile.ZipInfo('link')
    info.create_system=3;info.external_attr=(stat.S_IFLNK|0o777)<<16
    with zipfile.ZipFile(path,'w') as z:z.writestr(info,'elsewhere')
    with pytest.raises(rfdesign.RfDesignError,match='regular'):
        inspect_archive(path)
    path=tmp_path/'large.zip'
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:z.writestr('data','x'*1000)
    monkeypatch.setattr('metaclaw_core.rfdesign.archive.MAX_MEMBER_BYTES',100)
    with pytest.raises(rfdesign.RfDesignError,match='expanded member'):
        inspect_archive(path)


def test_manifest_cannot_relabel_design(tmp_path):
    path=tmp_path/'valid.zip';write_archive(rfdesign.export_bundle(rfdesign.create_project()),path)
    with zipfile.ZipFile(path) as z:members={name:z.read(name) for name in z.namelist()}
    manifest=yaml_io.loads(members['manifest.yaml'].decode());manifest['architecture']='single_die_aip'
    members['manifest.yaml']=yaml_io.dumps(manifest).encode()
    altered=tmp_path/'altered.zip'
    with zipfile.ZipFile(altered,'w') as z:
        for name,data in members.items():z.writestr(name,data)
    with pytest.raises(rfdesign.RfDesignError,match='identity'):
        inspect_archive(altered)


def test_bad_history_returns_structured_error(tmp_path):
    bundle=rfdesign.export_bundle(rfdesign.create_project())
    bundle['project']['idempotency']={'bad':{'result_revision_id':'bad','result_state_revision':0,'scope':'design','operations':[]}}
    assert rfdesign.reopen_bundle(bundle)['issues'][0]['code']=='INVALID_HISTORY'
    with pytest.raises(rfdesign.RfDesignError,match='fails replay'):
        write_archive(bundle,tmp_path/'bad.zip')


def test_unsupported_compression_rejected(tmp_path):
    path=tmp_path/'unsupported.zip'
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_BZIP2) as z:z.writestr('data','abc')
    with pytest.raises(rfdesign.RfDesignError,match='unsupported archive compression'):
        inspect_archive(path)


def test_external_geometry_warning_does_not_block_inspection(tmp_path):
    from metaclaw_core.rfdesign import process_geometry
    project=rfdesign.create_project()
    binding=process_geometry.make_binding(project,'process_external',['pa_ch_00'])
    edited=rfdesign.apply_transaction(project,{'expected_revision_id':'rev_0001','idempotency_key':'bind',
        'operations':[{'op':'bind_process_geometry','binding':binding}]})
    bundle=rfdesign.export_bundle(edited['project'])
    manifest=write_archive(bundle,tmp_path/'external.zip')
    assert manifest['inspection_warnings'][0]['code']=='PROCESS_GEOMETRY_EXTERNAL'
    inspected=inspect_archive(tmp_path/'external.zip')
    assert inspected['reopened']['verification']['history_replayed']
    assert inspected['reopened']['issues'][0]['severity']=='warning'


def test_routing_attachment_retains_binding_and_rejects_another_revision(tmp_path):
    from metaclaw_core.rfdesign import process_geometry
    project=rfdesign.create_project();binding=process_geometry.make_binding(project,'process_fixture',['pa_ch_00'])
    edited=rfdesign.apply_transaction(project,{'expected_revision_id':'rev_0001','idempotency_key':'bind',
        'operations':[{'op':'bind_process_geometry','binding':binding}]})
    summary={'component_count':1,'master_count':1,'terminal_contact_count':0,'missing_contact_count':0,
        'open_net_count':1,'unexpected_join_count':0,'incomplete_via_count':0,'unassigned_external_group_count':0,
        'missing_device_terminal_count':1,'blocked_component_count':1,'blocker_codes':['PHYSICAL_NET_OPEN'],
        'solver_dispatch_permitted':False,'physical_qualified':False,'scope':'Synthetic archive boundary fixture',
        'counts_scope':'instance_weighted; each repeated master counts once per canonical instance'}
    projection={'schema':'metahz.rfic-array-process-projection/1','units':'m','artifact_id':'process_fixture',
        'source_revision_id':'rev_0001','architecture':project['architecture'],'technology_ref':binding['technology_ref'],
        'physical_qualified':False,'fabrication_ready':False,'solver_admission':'blocked','fit_passed':True,'fit_issues':[],
        'source_layers':[{'id':'metal','z_min_m':0.,'thickness_m':1e-6}],
        'masters':{'master':{'id':'master','polygons':[{'id':'polygon','layer_id':'metal','external_em_included':False,
            'z_min_m':0.,'thickness_m':1e-6,'outer_m':[[0.,0.],[1e-6,0.],[0.,1e-6]],'holes_m':[]}]}},
        'instances':[{'component_id':'pa_ch_00','channel_id':'ch_00','body_id':'die','master_id':'master',
            'rotation_rad':0.,'scale':1,'translation_m':[0.,0.,0.],'fits_reserved_footprint':True}],
        'routing_audit_summary':summary}
    bundle=rfdesign.export_bundle(edited['project'],process_geometry_artifacts={'process_fixture':projection})
    audit={'schema':'metahz.rfic-process-routing-audit/1','artifact_id':'process_fixture','design_id':project['design_id'],
        'design_revision_id':'rev_0001','architecture':project['architecture'],'summary':summary,
        'fabrication_ready':False,'native_rf_launches':0,'instances':[{'component_id':'pa_ch_00'}],'masters':{'master':{}}}
    path=tmp_path/'audited.zip';write_archive(bundle,path,routing_audit=audit)
    assert inspect_archive(path)['routing_audit']==audit
    bad=deepcopy(audit);bad['design_revision_id']='rev_0002'
    with pytest.raises(rfdesign.RfDesignError,match='identity'):
        write_archive(bundle,tmp_path/'wrong.zip',routing_audit=bad)
