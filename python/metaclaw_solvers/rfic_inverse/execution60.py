"""Physical60 stage execution in the existing bounded ADO ledger and journal.

The implemented native stage replays actual static/DC/18-column evidence. It
does not launch a model, substitute the legacy50GHz evaluator, or qualify EM.
Readiness uses the same existing feedback controller, which stops before search
while the physical provider is unavailable. Recorded summaries are display
history; only a fresh original-data reader may supply reusable numerical data.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

from metaclaw_core.ado.campaign import CampaignLedger
from metaclaw_core.ado.controller import domain_feedback_controller
from .contract60 import STUDY_ID, validate_scene, validate_specification
from .completion60 import assess_completion

INPUT_ID = 'physical60_inputs'
STAGE_KIND = 'physical60_native_stage'


def _inputs(root):
    values=[]
    for name,limit in (('candidate.json',16*2**20),('specification.json',2*2**20)):
        path=root/name
        if path.is_symlink() or not path.is_file() or path.stat().st_size>limit:
            raise ValueError('Original bounded physical study input required: '+name)
        values.append(json.loads(path.read_text(encoding='utf-8')))
    validate_scene(values[0]);validate_specification(values[1])
    return tuple(values)


class PhysicalStudyExecution:
    """A stage executor with persistent failures and no automatic retry budget.

    A new ledger requires the caller's explicit allocation. Existing allocation
    and candidate/specification snapshots cannot be replaced on resume. The
    Native evidence is read in an owned worker with a wall and memory ceiling.
    """
    def __init__(self, root, *, allocation=None):
        if Path(root).is_symlink() or (Path(root)/'execution').is_symlink():
            raise ValueError('Original study and execution directory must not redirect')
        self.root=Path(root).resolve(strict=True)
        self.scene,self.specification=_inputs(self.root)
        if not (self.root/'execution'/'ado.sqlite3').exists() and allocation is None:
            raise ValueError('New physical stage execution requires an explicit finite allocation')
        if allocation is not None:
            CampaignLedger.validate_allocation(allocation)
            if allocation['campaign_id']==INPUT_ID or allocation['campaign_id'].startswith('stage_'):
                raise ValueError('Campaign identity collides with physical stage records')
        self.ledger=CampaignLedger(self.root/'execution',allocation)
        self.store=self.ledger.store
        bound=dict(id=INPUT_ID,schema='metahz.rfic60-execution-inputs/1',
            study_id=STUDY_ID,candidate=self.scene,specification=self.specification)
        try:
            previous=self.store.get(INPUT_ID)
        except KeyError:
            previous=self.store.save('physical60_inputs',bound,None,'physical60_inputs_frozen')
        if any(previous.get(k)!=v for k,v in bound.items()):
            raise ValueError('Recorded physical candidate or specification changed; original execution retained')
        self.input_revision=previous['revision']
        if self.input_revision!=1:
            raise ValueError('Physical execution inputs must be the immutable first revision')

    def _unchanged(self):
        if _inputs(self.root)!=(self.scene,self.specification):
            raise ValueError('Physical study inputs changed during execution')

    def readiness(self):
        from .study60 import readiness
        self._unchanged()
        checks=self.root/'physical-checks'
        result=readiness(self.scene,self.specification,
            physical_checks=checks if checks.is_dir() else None)
        result['recorded_native_stages']=self.stage_history()
        result['recorded_stages_are_reusable_proof']=False
        return result

    def stage_history(self):
        """Inert display projection; no saved flags can unlock the evaluator."""
        records=[]
        for row in self.store.list(STAGE_KIND):
            if (row.get('candidate_id')!=self.scene['candidate_id']
                    or row.get('input_revision')!=self.input_revision):
                raise ValueError('Recorded native stage belongs to different physical inputs')
            records.append(dict(id=row['id'],updated_at=row['updated_at'],
                execution_id=row['execution_id'],recorded_summary=deepcopy(row['summary']),
                raw_evidence_revalidated_now=False,eligible=False))
        return records

    def replay_native(self, packet, *, timeout_seconds, memory_budget_bytes, checkpoint=None):
        """Execute the original reader and persist its actual partial outcome."""
        from .replay60 import run_owned_reader, _validate_proof
        if (type(timeout_seconds) not in (int,float) or not math.isfinite(timeout_seconds)
                or not 30<=timeout_seconds<=600):
            raise ValueError('Explicit bounded original native replay duration required')
        if (type(memory_budget_bytes) is not int or memory_budget_bytes<256*2**20
                or memory_budget_bytes>self.ledger.allocation['ram_bytes']):
            raise ValueError('Native replay must fit the original ledger memory allocation')
        self._unchanged()
        with self.ledger.run(family='retained_native',case='Original physical60 static/DC/18-column replay',
                engine='native_evidence60 original-data reader',timeout_seconds=math.ceil(timeout_seconds),
                resources=dict(native_launches=0,model_calls=0,memory_bytes=memory_budget_bytes),
                heavy=False,serialize_family=True) as execution:
            output=self.root/('native-replay-'+execution['id'])
            result=run_owned_reader(packet,expected_scene=self.scene,memory_budget_bytes=memory_budget_bytes,
                timeout_seconds=timeout_seconds,output=output,checkpoint=checkpoint)
            self._unchanged()
            proof=result['verification']
            _validate_proof(proof,self.scene)
            if (proof.get('candidate_id')!=self.scene['candidate_id']
                    or proof.get('independent_replay_passed') is not True
                    or proof.get('original_native_DC_replayed') is not True
                    or proof.get('all_six_devices_replayed') is not True
                    or proof.get('independent_native_columns')!=18
                    or proof.get('native_runs')!=0 or proof.get('factorization_runs')!=0):
                raise ValueError('Complete fresh native stage reader result required')
            summary=dict(status='blocked_EM',native_dc_replayed=True,native_terminal_columns_replayed=18,
                devices_replayed=6,frequencies_hz=deepcopy(proof['frequencies_hz']),
                total_supply_power_W=proof['total_supply_power_W'],DC_metrics=deepcopy(proof['DC_metrics']),
                physical_interface_qualified=False,full_layout_RF_verified=False,
                eligible=False,RF_metrics=None,new_native_launches=0,model_calls=0,completed_model_rounds=0,
                reason='Complete calibrated16-source passive EM response and numerical qualification are absent')
            stage=dict(id='stage_'+execution['id'],schema='metahz.rfic60-native-stage/1',
                study_id=STUDY_ID,candidate_id=self.scene['candidate_id'],input_revision=self.input_revision,
                execution_id=execution['id'],packet_at_replay=str(Path(packet).resolve()),
                replay_output=output.name,summary=summary,verification=deepcopy(proof),
                supervision=deepcopy(result['supervision']))
        # The ledger closes the replay before the stage can be projected as a
        # completed reader. Failure/crash leaves its original charge intact.
        saved=self.store.save(STAGE_KIND,stage,None,'original_native_stage_replayed')
        return dict(stage=saved,verification=proof,completion=self.completion(),
            status='blocked_EM',eligible=False,metrics=None,output=str(output))

    def completion(self):
        return assess_completion(dict(study_id=STUDY_ID,candidate_id=self.scene['candidate_id'],
            candidate=self.scene,specification=self.specification),self.specification)

    def record_search_readiness(self):
        """Persist the real readiness stop through the existing ADO controller.

        No model is loaded because the full physical evaluator is not connected.
        This method must never pass readiness based on saved native-stage flags.
        """
        from .sft60 import SftRficAdoDomain
        self._unchanged()
        campaign=dict(id=self.ledger.allocation['campaign_id'],study_id=STUDY_ID,
            candidate_id=self.scene['candidate_id'],input_entity=INPUT_ID,input_revision=self.input_revision,
            specification=self.specification,search=dict(
                maximum_rounds=self.specification['planning_allocation']['feedback_rounds_max'],minimum_live_rounds=3,
                stagnation_rounds=4,improvement_resolution=0.,
                maximum_finalists=self.specification['planning_allocation']['finalists_max']))
        domain=SftRficAdoDomain(campaign,self,self.ledger,self.root,client=None)
        state=domain_feedback_controller(self.store,campaign,domain).run()
        if state['status']!='blocked' or state['live_feedback_rounds']!=0:
            raise RuntimeError('Unconnected physical provider must stop before a model or RF round')
        return dict(state=state,completion=self.completion(),native_stages=self.stage_history(),
            model_calls=0,native_launches=0,ready=False)
