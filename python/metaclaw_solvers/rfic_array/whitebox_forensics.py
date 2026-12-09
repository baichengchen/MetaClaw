"""Revision-bound crosswalk of real BEOL open-net reports and circuit intent.

Labels never join islands. Recognized devices are relationships between their
terminals, not conducting bridges. This module does not replace foundry LVS.
"""
from copy import deepcopy
import csv
import json
from pathlib import Path


def crosswalk(audit,project,*,source_report,layout_projection=None):
    """Retain one finding per original open net per actual canonical instance."""
    binding=project.get('process_geometry_binding',{})
    if binding.get('artifact_id')!=audit.get('artifact_id'):
        raise ValueError('Audit is not the artifact bound to this project')
    if binding.get('source_revision_id')!=audit.get('design_revision_id') or project['architecture']!=audit['architecture']:
        raise ValueError('Audit source revision/architecture mismatch')
    if project['design_id']!=audit['design_id']:raise ValueError('Audit design mismatch')
    rows=[];groups={};physical={t['id']:t for i in (layout_projection or {}).get('instances',[]) for t in i['terminals']}
    for instance in audit['instances']:
        cid=instance['component_id'];mid=instance['master_id'];master=audit['masters'][mid]
        representative=master['representative_component_id']
        def scoped(identity):
            if not identity.startswith(representative+'.'):raise ValueError('Unscoped original terminal/island identity')
            return cid+identity[len(representative):]
        report=master['report'];contact={r['id']:r for r in report['terminal_contacts']}
        for net in report['nets']:
            if net['status']!='open':continue
            terminals=[scoped(t) for t in net['terminal_ids']]
            partitions=[]
            for gid in net['conductive_group_ids']:
                members=[scoped(t) for t in net['terminal_ids'] if contact[t]['conductive_group_id']==gid]
                partitions.append({'id':scoped(gid),'terminal_ids':members})
            control=net['net'] in ('SEL','SEL_N')
            cause='GATE_RESISTOR_OMISSION_AND_PIN_NET_MISMATCH' if control else 'RETURN_TIES_AND_SHARED_RETURN_UNROUTED' if net['net']=='0' else 'SELECTOR_SIGNAL_ESCAPE_UNROUTED'
            fid=f"{audit['artifact_id']}:{cid}:open_net:{net['net']}"
            row=dict(original_id=fid,canonical_id=f'open.{cid}.{net["net"]}',
                original_locator=f'masters/{mid}/report/nets[net={net["net"]}];instances[component_id={cid}]',
                original_report=source_report,artifact_id=audit['artifact_id'],architecture=audit['architecture'],
                source_revision_id=audit['design_revision_id'],bound_project_revision_id=project['revision']['design_revision_id'],
                component_id=cid,master_id=mid,type='physical_net_open',severity='error',original_net=net['net'],
                count_semantics='one open logical net per canonical instance; not island count, missing bridges or report markers',
                intended_terminal_ids=terminals,extracted_partitions=partitions,parent_transform=deepcopy(instance),
                coordinates=[deepcopy(physical[t]) for t in terminals if t in physical],
                root_cause=cause,status='diagnosed_unresolved',fixed=False,
                expected_connection='Physical same-net paths through legal conductors/vias; never bridge device terminals across different nets',
                observed_geometry='Separate original BEOL conducting partitions; matching labels did not join them',
                proposed_edit='Generate source-owned gate resistor and separate control/gate routing; preserve old net mismatch in history' if control else
                    'Generate local process legal signal/return routes with exact terminal anchors and verified transition clearances',
                blocked_gates=['actual_device_aware_lvs','local_drc','physical_routing','merged_rf_requalification'],
                evidence_scope='Existing exact BEOL connectivity plus local circuit source diagnosis; no new extraction or LVS')
            rows.append(row);groups.setdefault(cause,[]).append(fid)
    if len(rows)!=audit['summary']['open_net_count']:
        raise ValueError('Original open-net count semantics do not reproduce instance-weighted report')
    if len({r['original_id'] for r in rows})!=len(rows):raise ValueError('Duplicate original findings')
    return dict(schema='metahz.rfic-whitebox-open-crosswalk/1',source_report=source_report,
        artifact_id=audit['artifact_id'],source_revision_id=audit['design_revision_id'],
        bound_project_revision_id=project['revision']['design_revision_id'],count_semantics='instance_weighted_open_nets',
        original_count=len(rows),diagnosed_count=len(rows),fixed_count=0,unresolved_count=len(rows),
        findings=rows,root_cause_groups=[dict(cause=k,finding_ids=v,count=len(v)) for k,v in sorted(groups.items())],
        additional_baseline_blockers={k:audit['summary'][k] for k in ('missing_device_terminal_count','unassigned_external_group_count','blocked_component_count')},
        physical_qualified=False,fabrication_ready=False,device_aware_lvs_run=False,native_rf_launches=0)


def write_crosswalk(report,destination):
    root=Path(destination);root.mkdir(parents=True,exist_ok=False)
    (root/'open-net-baseline.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (root/'root-cause-groups.json').write_text(json.dumps(report['root_cause_groups'],indent=2),encoding='utf-8')
    fields=['original_id','canonical_id','component_id','original_net','root_cause','status','fixed','original_locator']
    with (root/'finding-crosswalk.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        writer.writerows({k:r[k] for k in fields} for r in report['findings'])
    # Empty fixes is explicit: geometry source changes do not erase old findings.
    (root/'repair-log.jsonl').write_text(json.dumps({'action':'baseline_diagnosis','original_count':report['original_count'],
        'fixed_count':0,'status':'physical_repairs_not_verified'})+'\n',encoding='utf-8')
    return root
