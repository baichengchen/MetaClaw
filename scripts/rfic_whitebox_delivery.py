"""Export a private inspection candidate; never mutate the live workspace."""
import argparse
from pathlib import Path
from datetime import datetime, timezone
from metaclaw_core import rfdesign, yaml_io
from metaclaw_core.rfdesign import process_geometry
from metaclaw_core.rfdesign.archive import write_archive

parser = argparse.ArgumentParser()
parser.add_argument('--worker-dir', required=True)
parser.add_argument('--out-dir', required=True)
args = parser.parse_args()
worker = Path(args.worker_dir)
destination = Path(args.out_dir)
destination.mkdir(parents=True, exist_ok=False)
request = yaml_io.read_yaml(worker/'request.yaml', max_bytes=16*1024**2)
source = request['project']
projection = yaml_io.read_yaml(worker/'geometry/geometry-projection.json', max_bytes=16*1024**2, max_nodes=2_000_000)
audit = yaml_io.read_yaml(worker/'geometry/routing-audit.json', max_bytes=16*1024**2, max_nodes=2_000_000)
binding = process_geometry.make_binding(source, projection['artifact_id'], [i['component_id'] for i in projection['instances']])
transaction = {'expected_revision_id':source['revision']['design_revision_id'],
    'idempotency_key':'inspect_'+projection['artifact_id'],
    'operations':[{'op':'bind_process_geometry', 'binding':binding}]}
result = rfdesign.apply_transaction(source, transaction)
assert result['status'] == 'applied', result
candidate = result['project']
bundle = rfdesign.export_bundle(candidate, [], process_geometry_artifacts={projection['artifact_id']:projection})
reopened = rfdesign.reopen_bundle(bundle)
assert not reopened['issues'], reopened['issues']
yaml_io.write_yaml(destination/'source-project.yaml', source, max_bytes=16*1024**2)
yaml_io.write_yaml(destination/'inspection-transaction.yaml', transaction)
yaml_io.write_yaml(destination/'candidate-project.yaml', candidate, max_bytes=16*1024**2)
yaml_io.write_yaml(destination/'candidate-bundle.yaml', bundle, max_bytes=16*1024**2)
receipt = write_archive(bundle, destination/'candidate-inspection.zip', routing_audit=audit)
yaml_io.write_yaml(destination/'delivery.yaml', {
    'created_at':datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
    'source_worker_directory':str(worker), 'source_revision':source['revision']['design_revision_id'],
    'inspection_candidate_revision':candidate['revision']['design_revision_id'],
    'live_workspace_mutated':False, 'adoption_into_live_workspace':False,
    'physical_qualified':False, 'fabrication_ready':False, 'new_rf_solver_dispatches':0,
    'bound_process_artifact':projection['artifact_id'], 'routing_summary':audit['summary'],
    'archive':receipt,
    'scope':'Private canonical display-binding transaction for offline inspection only; original live revision8 and original archive retained'})
print({'bundle':str(destination/'candidate-bundle.yaml'), 'bytes':(destination/'candidate-bundle.yaml').stat().st_size,
       'live_workspace_mutated':False, 'physical_qualified':False})
